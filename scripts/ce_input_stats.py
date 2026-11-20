#!/usr/bin/env python
"""How much of the review text does the cross-encoder actually read? (CPU only)

The cross-encoder query text keeps, of every review, its first words within a
shared word budget (src.data.allocate_budget: short reviews whole, the budget
left is shared by the long ones), joins the reviews in their given order, and
the tokenizer then cuts the end at q_max_len tokens. This script measures what
is lost on the way, and how much new text the K2 "tail" view
(scripts/stage6_crossencoder.py --review_view tail: reverse order, last words
of each review) would add. It also reports how often the metadata side is cut
at i_max_len tokens. No model is run; only the tokenizer of the trained
cross-encoder is used.

Usage (from the repository root):
    python scripts/ce_input_stats.py
    python scripts/ce_input_stats.py --model_dir outputs/crossencoder/k1/model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from scripts.stage3_biencoder import WORDS_PER_TOKEN  # noqa: E402
from scripts.stage6_crossencoder import query_texts  # noqa: E402
from src import config  # noqa: E402
from src.data import (  # noqa: E402
    allocate_budget,
    build_item_index,
    gold_indices,
    item_text,
    load_catalog,
    load_test,
    load_train,
    make_split,
    review_texts,
)


def log(message: str = "") -> None:
    print(message, flush=True)


def token_lengths(tokenizer, texts, batch: int = 2048) -> np.ndarray:
    out = []
    for start in range(0, len(texts), batch):
        enc = tokenizer(list(texts[start:start + batch]), add_special_tokens=False,
                        truncation=False)
        out.extend(len(ids) for ids in enc["input_ids"])
    return np.asarray(out, dtype=np.int64)


def pct(values: np.ndarray, qs=(50, 90, 99)) -> str:
    return " / ".join("{:.0f}".format(np.percentile(values, q)) for q in qs)


def word_coverage(instances, budget: int) -> dict:
    """Word-level view of the budget: kept by head, new in tail, union."""
    total = kept_head = new_tail = 0
    over = with_new = 0
    for inst in instances:
        lengths = [len(t.split()) for t in review_texts(inst)]
        head = allocate_budget(lengths, budget)
        tail = allocate_budget(lengths[::-1], budget)[::-1]  # same reviews, tail view order
        n_total = sum(lengths)
        overlap = [max(0, h + t - n) for h, t, n in zip(head, tail, lengths)]
        new = sum(t - o for t, o in zip(tail, overlap))
        total += n_total
        kept_head += sum(head)
        new_tail += new
        over += int(n_total > budget)
        with_new += int(new > 0)
    n = len(instances)
    return {"queries": n, "over_budget": over / n, "with_new_tail_words": with_new / n,
            "words_total": total, "head_share": kept_head / total,
            "tail_new_share": new_tail / total, "union_share": (kept_head + new_tail) / total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", default=None,
                        help="trained cross-encoder (tokenizer + crossencoder_meta.json); "
                             "default outputs/crossencoder/k1/model")
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    model_dir = Path(args.model_dir) if args.model_dir else \
        config.OUTPUT_DIR / "crossencoder" / "k1" / "model"
    with (model_dir / "crossencoder_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    q_max, i_max = int(meta["q_max_len"]), int(meta["i_max_len"])
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer.model_max_length = 10 ** 9  # counting only; silences the >512 warning
    budget = int(q_max * WORDS_PER_TOKEN)

    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    _, id2idx = build_item_index(catalog)
    _, val_pos = make_split(len(train))
    val = [train[int(p)] for p in val_pos]
    log("Cross-encoder input: {} review tokens (word budget {} = {} x {}), {} metadata tokens".format(
        q_max, budget, q_max, WORDS_PER_TOKEN, i_max))

    report = {"q_max_len": q_max, "i_max_len": i_max, "word_budget": budget}
    for name, instances in (("val", val), ("test", test)):
        cov = word_coverage(instances, budget)
        head_tok = token_lengths(tokenizer, query_texts(instances, q_max, "head"))
        tail_tok = token_lengths(tokenizer, query_texts(instances, q_max, "tail"))
        cut = head_tok > q_max
        cov.update({
            "head_tokens_p50_p90_p99": pct(head_tok),
            "head_cut_at_max_len": float(cut.mean()),
            "head_tokens_cut_mean_when_cut": float((head_tok[cut] - q_max).mean()) if cut.any() else 0.0,
            "tail_cut_at_max_len": float((tail_tok > q_max).mean()),
        })
        report[name] = cov
        log("")
        log("[{}] {:,} queries".format(name, cov["queries"]))
        log("  review words over the budget          : {:.1%} of queries".format(cov["over_budget"]))
        log("  review words kept by the default view : {:.1%} of all review words".format(
            cov["head_share"]))
        log("  new words in the tail view            : {:.1%} of all review words "
            "({:.1%} of queries get any)".format(cov["tail_new_share"], cov["with_new_tail_words"]))
        log("  kept by head + tail together          : {:.1%}".format(cov["union_share"]))
        log("  default view tokens p50 / p90 / p99   : {} (limit {})".format(
            cov["head_tokens_p50_p90_p99"], q_max))
        log("  default view cut at {} tokens        : {:.1%} of queries, {:.0f} tokens lost "
            "on average when cut (the end of the last reviews)".format(
                q_max, cov["head_cut_at_max_len"], cov["head_tokens_cut_mean_when_cut"]))
        log("  tail view cut at {} tokens           : {:.1%} of queries".format(
            q_max, cov["tail_cut_at_max_len"]))

    item_tok = token_lengths(tokenizer, [item_text(item) for item in catalog])
    gold_val = gold_indices(val, id2idx)
    meta_report = {}
    for name, rows in (("catalog", np.arange(len(catalog))), ("validation gold", gold_val)):
        lengths = item_tok[rows]
        cut = lengths > i_max
        meta_report[name] = {"tokens_p50_p90_p99": pct(lengths), "cut": float(cut.mean()),
                             "tokens_cut_mean_when_cut": float((lengths[cut] - i_max).mean())
                             if cut.any() else 0.0}
        log("")
        log("Metadata ({}): tokens p50 / p90 / p99 {}; cut at {} tokens for {:.1%} "
            "({:.0f} tokens lost on average when cut, the end of the description)".format(
                name, meta_report[name]["tokens_p50_p90_p99"], i_max, meta_report[name]["cut"],
                meta_report[name]["tokens_cut_mean_when_cut"]))
    report["metadata"] = meta_report

    out = config.OUTPUT_DIR / "crossencoder" / "input_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("")
    log("Report written to {}".format(out))


if __name__ == "__main__":
    main()
