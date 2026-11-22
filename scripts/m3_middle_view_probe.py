#!/usr/bin/env python
"""M3, step 1: does a third ("middle") review view help the bi-encoders? (validation only)

Since R2 the bi-encoder query embedding is the L2-normalized mean of two views
of the review set: the first words of every review (head) and, in reverse
review order, the last words of every review (tail). With the bi-encoder budget
of int(256 x 0.74) = 189 words the two views together read 67.4% of the
validation review words. scripts/middle_view_coverage.py measured that a window
of the same per-review size centred in the middle of each review adds another
11.2% (validation and test), above the 10% rule fixed before that run. For the
cross-encoder budget (236 words) it adds only 9.4%, so the cross-encoder keeps
its two views and only the bi-encoders are probed here.

Middle view (fixed before the run): reviews in their original order; every
review gets the same share of the word budget as in the head view
(src.data.allocate_budget) and keeps the window of that size centred in the
review, i.e. words [(n - h) // 2, (n - h) // 2 + h) of a review with n words
and share h. Reviews that fit the budget whole are kept whole, as in the other
two views. Query embedding of the "three" variant: L2-normalized mean of the
three L2-normalized views, each rounded to float16 like the stored embeddings
(equal weights, nothing tuned). No model is retrained and the item embeddings
are unchanged.

The script encodes the 2,000 validation queries in the tail and middle views
with both fine-tuned bi-encoders, rebuilds the validation candidates exactly
like Stage 4 and compares with the current system (R2, two views):
  * each bi-encoder alone over the full catalog (R@1/10/50/100, MRR),
  * candidate recall of the union,
  * the stored three-way fusion (configs/<hybrid_tag>_best.json, weights
    unchanged),
  * the Stage 4 listwise reranker on retrieval features only (5-fold CV x 3
    repeats, out-of-fold), the same protocol as scripts/r2_query_views_probe.py.

Variants: "base" (the stored two-view embeddings of <run>_r2, i.e. the
current candidates), "three" (three views for both bi-encoders; the
pre-registered candidate) and, for information only, three views for one
bi-encoder.

Decision rule for "three", fixed before the run (the R2 step-1 rule): go to
step 2 (three-view embeddings for all queries, Stage 4 rebuild, cross-encoder
re-scoring of the changed top-50 pairs, Stage 8) only if
  * the best retrieval-only reranker R@10 (mean of the repeats, best of linear
    and mlp16) rises by at least 0.005 over "base",
  * the scores averaged over the repeats gain more validation queries than they
    lose, and
  * the candidate recall does not drop.

Sanity checks printed first: the middle windows add the share of review words
that middle_view_coverage.py reported (bi-encoder budget: 67.4% -> 78.6%); the
stored head embedding plus a re-encoded tail reproduces the stored two-view
embedding (cosine ~1); the rebuilt "base" candidates equal the stored
outputs/<hybrid_tag>/raw_val.npz.

The tail and middle embeddings of the validation queries are saved under
outputs/biencoder/<run>/embeddings_middle/ for the step-2 check.

Usage (from the repository root, GPU, a few minutes):
    python scripts/m3_middle_view_probe.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.r2_query_views_probe import (  # noqa: E402
    build_val_raw,
    paired,
    top10_hits,
    view_texts,
)
from scripts.stage1_bm25 import (  # noqa: E402
    analyzer_key,
    limit_reviews,
    load_best_config,
    tokenize_catalog,
    tokenize_reviews,
)
from scripts.stage3_biencoder import WORDS_PER_TOKEN  # noqa: E402
from scripts.stage4_hybrid import (  # noqa: E402
    evaluate_scores,
    fused_scores,
    fusion_config_path,
    load_raw,
)
from scripts.stage5_category import load_fusion_config  # noqa: E402
from src import config  # noqa: E402
from src.biencoder import QUERY_SIDE, embed_texts, load_biencoder  # noqa: E402
from src.bm25 import BM25Index, build_field_matrices, build_query_counts, query_matrix  # noqa: E402
from src.data import (  # noqa: E402
    allocate_budget,
    build_item_index,
    gold_indices,
    load_catalog,
    load_train,
    make_split,
    review_texts,
)
from src.dense import dense_search, get_device, l2_normalize  # noqa: E402
from src.evalu import format_metrics, rank_metrics, recall_at_k  # noqa: E402
from src.rerank import (  # noqa: E402
    build_features,
    cross_val_predict,
    gold_columns,
    retrieval_feature_names,
    stack_features,
)
from src.text import TokenTransform  # noqa: E402

MIN_GAIN = 0.005
RERANKERS = [("linear", 0), ("mlp16", 16)]
# middle_view_coverage.log, bi-encoder budget, validation
EXPECTED_COVERAGE = {"head_tail_share": 0.674, "middle_new_share": 0.112}


def log(message: str = "") -> None:
    print(message, flush=True)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


# --------------------------------------------------------------------------- #
# The middle view
# --------------------------------------------------------------------------- #
def middle_windows(lengths, budget_words: int):
    """[start, end) word window of every review: the head share, centred."""
    head = allocate_budget(lengths, budget_words)
    windows = []
    for n, h in zip(lengths, head):
        start = (n - h) // 2
        windows.append((start, start + h))
    return windows


def middle_query_text(reviews, budget_words: int, sep: str = " | ") -> str:
    """Third view of a review set: original order, the middle words of every review."""
    words = [str(t).split() for t in reviews]
    windows = middle_windows([len(w) for w in words], budget_words)
    parts = [" ".join(w[a:b]) for w, (a, b) in zip(words, windows) if b > a]
    return sep.join(parts)


def middle_texts(instances, q_max_len: int):
    budget = int(q_max_len * WORDS_PER_TOKEN)
    return [middle_query_text(review_texts(inst), budget) for inst in instances]


def coverage_check(instances, budget_words: int) -> dict:
    """Share of review words read by head + tail, and the new words of the middle window.

    Same arithmetic as scripts/middle_view_coverage.py, but on the windows that
    middle_query_text actually keeps.
    """
    total = head_tail = middle_new = 0
    for inst in instances:
        lengths = [len(str(t).split()) for t in review_texts(inst)]
        head = allocate_budget(lengths, budget_words)
        tail = allocate_budget(lengths[::-1], budget_words)[::-1]  # as in the tail view
        for n, h, t, (m0, m1) in zip(lengths, head, tail, middle_windows(lengths, budget_words)):
            total += n
            head_tail += min(n, h + t)
            gap0, gap1 = h, n - t  # words neither head nor tail reads: [gap0, gap1)
            if gap1 > gap0:
                middle_new += max(0, min(m1, gap1) - max(m0, gap0))
    return {"head_tail_share": head_tail / total, "middle_new_share": middle_new / total,
            "all_three_share": (head_tail + middle_new) / total}


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
def as_stored(x: np.ndarray) -> np.ndarray:
    """Round to float16 and back, as every embedding on disk is stored."""
    return x.astype(np.float16).astype(np.float32)


def combine_views(*views: np.ndarray) -> np.ndarray:
    """L2-normalized mean of L2-normalized views, rounded like a stored file."""
    total = np.zeros_like(views[0], dtype=np.float32)
    for v in views:
        total += l2_normalize(as_stored(v))
    return as_stored(l2_normalize(total))


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (l2_normalize(a) * l2_normalize(b)).sum(axis=1)


def encode_views(run: str, two_run: str, val, val_pos, base_out: Path, device,
                 batch_tokens: int) -> dict:
    """Stored head / two-view embeddings + new tail and middle embeddings (validation)."""
    run_dir = base_out / "biencoder" / run
    two_dir = base_out / "biencoder" / two_run / "embeddings"
    for path in (run_dir / "model", run_dir / "embeddings" / "train_queries.f16.npy",
                 two_dir / "train_queries.f16.npy", two_dir / "items.f16.npy"):
        if not path.exists():
            raise FileNotFoundError("{} not found (needed for run {}).".format(path, run))
    model, tokenizer, meta = load_biencoder(run_dir / "model", device)
    q_max = int(meta.get("q_max_len", 256))
    head = np.load(run_dir / "embeddings" / "train_queries.f16.npy").astype(np.float32)[val_pos]
    two = np.load(two_dir / "train_queries.f16.npy").astype(np.float32)[val_pos]
    items = np.load(two_dir / "items.f16.npy").astype(np.float32)
    batch = max(1, batch_tokens // q_max)
    fp16 = device.type == "cuda"
    tail = embed_texts(model, tokenizer, view_texts(val, q_max, "tail"), q_max, batch,
                       QUERY_SIDE, device, fp16=fp16, desc=run + " tail")
    middle = embed_texts(model, tokenizer, middle_texts(val, q_max), q_max, batch,
                         QUERY_SIDE, device, fp16=fp16, desc=run + " middle")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tail, middle = as_stored(tail), as_stored(middle)
    assert head.shape == two.shape == tail.shape == middle.shape, \
        (head.shape, two.shape, tail.shape, middle.shape)

    rebuilt_two = combine_views(head, tail)
    check = row_cosine(rebuilt_two, two)
    three = combine_views(head, tail, middle)
    out_dir = run_dir / "embeddings_middle"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_queries.f16.npy", middle.astype(np.float16))
    np.save(out_dir / "val_tail_queries.f16.npy", tail.astype(np.float16))
    np.save(out_dir / "val_positions.npy", np.asarray(val_pos, dtype=np.int64))
    log("  {:<10} q_max_len {} | stored head + new tail vs stored {}: cosine min {:.5f} "
        "mean {:.5f}".format(run, q_max, two_run, float(check.min()), float(check.mean())))
    log("  {:<10} cosine means: head-middle {:.3f} | tail-middle {:.3f} | head-tail {:.3f} | "
        "two-view vs three-view {:.3f}".format(
            "", float(row_cosine(head, middle).mean()), float(row_cosine(tail, middle).mean()),
            float(row_cosine(head, tail).mean()), float(row_cosine(two, three).mean())))
    return {"items": items, "two": two, "three": three, "middle": l2_normalize(middle),
            "q_max": q_max, "check_cos_min": float(check.min()),
            "check_cos_mean": float(check.mean())}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dense_run", default="main", help="first bi-encoder (model run)")
    parser.add_argument("--dense_run2", default="contriever", help="second bi-encoder (model run)")
    parser.add_argument("--base_suffix", default="_r2",
                        help="suffix of the runs that hold the current two-view embeddings")
    parser.add_argument("--hybrid_tag", default="hybrid3r2", help="current Stage 4 candidates")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv_repeats", type=int, default=3)
    parser.add_argument("--rr_epochs", type=int, default=300)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--batch_tokens", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--cpu", action="store_true", help="leave the GPU to another job")
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    config.set_seed(args.seed)
    t_start = time.time()
    device = torch.device("cpu") if args.cpu else get_device()
    base_out = config.OUTPUT_DIR
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    r1, r2 = args.dense_run, args.dense_run2
    two1, two2 = r1 + args.base_suffix, r2 + args.base_suffix

    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    _, id2idx = build_item_index(catalog)
    n_items = len(catalog)
    gold_all = gold_indices(train, id2idx)
    _, val_pos = make_split(len(train))
    val = [train[int(p)] for p in val_pos]
    gold = gold_all[val_pos]
    report = {"runs": [r1, r2], "base_runs": [two1, two2], "hybrid_tag": args.hybrid_tag}

    # ------------------------------------------------------------------ #
    section("0. Review text read by the views, and sanity checks")
    emb = {run: encode_views(run, run + args.base_suffix, val, val_pos, base_out, device,
                             args.batch_tokens) for run in (r1, r2)}
    report["embedding_check"] = {run: {"cos_min": emb[run]["check_cos_min"],
                                       "cos_mean": emb[run]["check_cos_mean"]} for run in (r1, r2)}
    report["coverage"] = {}
    for q_max in sorted({emb[r1]["q_max"], emb[r2]["q_max"]}):
        budget = int(q_max * WORDS_PER_TOKEN)
        cov = coverage_check(val, budget)
        report["coverage"][str(q_max)] = cov
        log("  query budget {} tokens = {} words: head + tail read {:.1%} of the review words, "
            "the middle window adds {:.1%} (all three {:.1%}); expected {:.1%} / {:.1%}".format(
                q_max, budget, cov["head_tail_share"], cov["middle_new_share"],
                cov["all_three_share"], EXPECTED_COVERAGE["head_tail_share"],
                EXPECTED_COVERAGE["middle_new_share"]))

    cfg, found = load_best_config(config.CONFIG_DIR / "bm25_best.json")
    if not found:
        raise FileNotFoundError("configs/bm25_best.json not found")
    t0 = time.time()
    transform = TokenTransform(*analyzer_key(cfg))
    mats, vocab = build_field_matrices(tokenize_catalog(catalog), transform)
    index = BM25Index(mats)
    tokens = limit_reviews(tokenize_reviews(val), int(cfg["n_reviews"]))
    q_sparse = query_matrix(build_query_counts(tokens, vocab, transform), cfg["query_mode"],
                            cfg["k3"])
    log("  BM25 index and validation queries ready ({:.1f}s)".format(time.time() - t0))

    variants = {
        "base": (emb[r1]["two"], emb[r2]["two"]),
        "three": (emb[r1]["three"], emb[r2]["three"]),
        "three_" + r1: (emb[r1]["three"], emb[r2]["two"]),
        "three_" + r2: (emb[r1]["two"], emb[r2]["three"]),
    }
    raws = {}
    for name, (d1, d2) in variants.items():
        raws[name] = build_val_raw(cfg, index, q_sparse, d1, emb[r1]["items"], d2,
                                   emb[r2]["items"], args.k, device, args.chunk)
    stored = load_raw(base_out / args.hybrid_tag / "raw_val.npz", config.VAL_SIZE, args.k,
                      two1, two2)
    if stored is None:
        log("  WARNING: stored {}/raw_val.npz not found or of another setting".format(
            args.hybrid_tag))
    else:
        same = float((stored["cand"] == raws["base"]["cand"]).all(axis=1).mean())
        diff = max(float(np.abs(stored[key] - raws["base"][key]).max())
                   for key in ("bm25", "dense", "dense2"))
        log("  rebuilt base vs stored {}/raw_val: identical candidate rows {:.2%}, max score "
            "difference {:.2e} (should be 100% / ~0)".format(args.hybrid_tag, same, diff))
        report["sanity_base_vs_stored"] = {"identical_rows": same, "max_score_diff": diff}

    # ------------------------------------------------------------------ #
    section("1. Each bi-encoder alone over the full catalog (validation)")
    single = {}
    labels = {"two": "head + tail", "three": "head + tail + middle", "middle": "middle only"}
    for run in (r1, r2):
        for view in ("two", "three", "middle"):
            res = dense_search(emb[run][view], emb[run]["items"], topk=100, gold=gold,
                               device=device)
            m = recall_at_k(res.indices, gold, ks=(1, 10, 50, 100))
            m.update(rank_metrics(res.gold_rank))
            single["{}/{}".format(run, view)] = m
            log("  {:<32} {}".format("{} {}".format(run, labels[view]), format_metrics(m)))
    report["single"] = single

    # ------------------------------------------------------------------ #
    section("2. Candidates and the stored three-way fusion (weights unchanged)")
    fusion_cfg = load_fusion_config(fusion_config_path(args.hybrid_tag))
    log("  fusion: {}".format(fusion_cfg))
    fusion, fusion_hits = {}, {}
    for name, raw in raws.items():
        target = gold_columns(raw["cand"], raw["valid"], gold)
        scores = fused_scores(fusion_cfg, raw)
        m, _, _, _ = evaluate_scores(scores, raw, gold, n_items, 100)
        m["candidate_recall"] = float((target >= 0).mean())
        fusion[name] = m
        fusion_hits[name] = top10_hits(scores, raw, gold)
        g, lost, se = paired(fusion_hits["base"], fusion_hits[name])
        log("  {:<18} candidate recall {:.4f} | fusion {} | vs base +{} / -{} (se {:.4f})".format(
            name, m["candidate_recall"], format_metrics(m), g, lost, se))
    report["fusion"] = fusion

    # ------------------------------------------------------------------ #
    section("3. Listwise reranker on retrieval features ({}-fold CV x {} repeats, "
            "out-of-fold)".format(args.folds, args.cv_repeats))
    best, best_hits, rr = {}, {}, {}
    for name, raw in raws.items():
        target = gold_columns(raw["cand"], raw["valid"], gold)
        names = retrieval_feature_names(raw)
        x = stack_features(build_features(raw, args.k), names)
        assert x.shape == (len(val), raw["cand"].shape[1], len(names)), x.shape
        assert np.isfinite(x).all(), "non-finite features"
        for cfg_name, hidden in RERANKERS:
            oofs, r10s = [], []
            for r in range(args.cv_repeats):
                oof = cross_val_predict(x, raw["valid"], target, n_folds=args.folds,
                                        seed=args.seed + 1000 * r, hidden=hidden,
                                        epochs=args.rr_epochs, device=device)
                oofs.append(oof)
                r10s.append(float(top10_hits(oof, raw, gold).mean()))
            hits = top10_hits(np.mean(oofs, axis=0), raw, gold)
            key = "{}/{}".format(name, cfg_name)
            rr[key] = {"r10_per_repeat": r10s, "r10_mean": float(np.mean(r10s)),
                       "r10_averaged_scores": float(hits.mean())}
            log("  {:<24} R@10 per repeat {} | mean {:.4f} | averaged scores {:.4f}".format(
                key, " ".join("{:.4f}".format(v) for v in r10s), np.mean(r10s), hits.mean()))
            if name not in best or np.mean(r10s) > best[name]["r10_mean"]:
                best[name] = {"config": cfg_name, "r10_mean": float(np.mean(r10s))}
                best_hits[name] = hits
    report["reranker"] = rr

    # ------------------------------------------------------------------ #
    section("Decision (variant 'three')")
    for name in raws:
        g, lost, se = paired(best_hits["base"], best_hits[name])
        log("  {:<18} best reranker {} R@10 {:.4f} ({:+.4f}) | averaged scores +{} / -{} "
            "(se {:.4f}) | candidate recall {:.4f}".format(
                name, best[name]["config"], best[name]["r10_mean"],
                best[name]["r10_mean"] - best["base"]["r10_mean"], g, lost, se,
                fusion[name]["candidate_recall"]))
    gain = best["three"]["r10_mean"] - best["base"]["r10_mean"]
    g, lost, _ = paired(best_hits["base"], best_hits["three"])
    recall_ok = fusion["three"]["candidate_recall"] >= fusion["base"]["candidate_recall"]
    passed = gain >= MIN_GAIN and g > lost and recall_ok
    log("  rule: gain {:+.4f} >= {:.3f}: {} | gained {} > lost {}: {} | candidate recall not "
        "lower: {}".format(gain, MIN_GAIN, gain >= MIN_GAIN, g, lost, g > lost, recall_ok))
    log("DECISION: {}".format(
        "PASS - go to step 2 (three-view embeddings for all queries, Stage 4 rebuild, "
        "CE re-scoring of the changed pairs, Stage 8)" if passed
        else "STOP - a middle view does not help the retrievers enough"))
    report.update({"best": best, "gain": gain, "gained": g, "lost": lost,
                   "candidate_recall_ok": recall_ok, "pass": passed,
                   "minutes": round((time.time() - t_start) / 60.0, 2)})
    out = base_out / "biencoder" / "m3_probe.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("Report written to {} ({:.1f} min)".format(out, (time.time() - t_start) / 60.0))


if __name__ == "__main__":
    main()
