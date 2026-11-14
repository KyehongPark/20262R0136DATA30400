#!/usr/bin/env python
"""Stage 2 - zero-shot dense retrieval with bert-base-uncased (no training).

Variants compared on the validation split (search space = full catalog):
  item text : full  = title | store | features | description (256 tokens)
              title = title only (64 tokens)
  query     : avg    = encode each review separately (128 tokens), then average
              concat = concatenate the 5 reviews under a shared word budget (512 tokens)
  pooling   : mean / cls
  post      : none / center / whiten (all dims) / whiten (256 dims)

The post-processing statistics are label-free: they are fitted on the catalog
embeddings and on the (unlabeled) test query embeddings.

Modes
-----
tune : encode everything (cached on disk), evaluate all variants, write
       configs/dense_zs_best.json.
run  : apply the selected config -> validation metrics, per-instance top-10,
       cached top-K candidates and submission CSVs.

Usage (from the repository root):
    python scripts/stage2_dense_zeroshot.py --mode tune [--smoke]
    python scripts/stage2_dense_zeroshot.py --mode run  [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import config  # noqa: E402
from src.data import (  # noqa: E402
    as_text,
    build_item_index,
    concat_reviews,
    gold_indices,
    item_text,
    load_catalog,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.dense import (  # noqa: E402
    POOLINGS,
    Encoder,
    PostProcessor,
    dense_search,
    get_device,
    load_embeddings,
    save_embeddings,
)
from src.evalu import format_metrics, rank_metrics, recall_at_k, write_jsonl  # noqa: E402
from src.submit import validate_submission, write_submission  # noqa: E402

MODEL_NAME = "bert-base-uncased"
CONCAT_WORDS = 380  # ~500 wordpieces for the concatenated query
ITEM_KINDS = ("full", "title")
QUERY_KINDS = ("concat", "avg")
POST_VARIANTS = [("none", None), ("center", None), ("whiten", None), ("whiten", 256)]

DEFAULT_CFG = {"item": "full", "query": "concat", "pooling": "mean", "post": "none", "dim": None}

RESULT_COLUMNS = [
    "item", "query", "pooling", "post", "dim",
    "recall@1", "recall@10", "recall@50", "recall@100", "recall@1000",
    "mrr", "median_rank",
]


def log(message: str) -> None:
    print(message, flush=True)


def max_len_for(kind: str) -> int:
    if kind == "items_full":
        return 256
    if kind == "items_title":
        return 64
    if kind.endswith("_avg"):
        return 128
    if kind.endswith("_concat"):
        return 512
    raise ValueError("Unknown embedding kind: {}".format(kind))


def cfg_str(cfg: dict) -> str:
    post = cfg["post"]
    if post == "whiten":
        post = "whiten({})".format(cfg["dim"] if cfg.get("dim") else "all")
    return "item={} query={} pool={} post={}".format(
        cfg["item"], cfg["query"], cfg["pooling"], post)


def selection_key(metrics: dict):
    return (round(metrics["recall@10"], 6), round(metrics["recall@100"], 6), metrics["mrr"])


def load_best_config(path: Path):
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        cfg = copy.deepcopy(DEFAULT_CFG)
        cfg.update(payload.get("config", payload))
        return cfg, True
    return copy.deepcopy(DEFAULT_CFG), False


# --------------------------------------------------------------------------- #
# Data and embeddings
# --------------------------------------------------------------------------- #
def load_problem(args):
    """Return catalog, validation instances, test instances, item ids, gold rows."""
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    _, val_idx = make_split(len(train))
    val = [train[i] for i in val_idx]
    if args.smoke:
        # Tiny problem: 128 queries per split and ~2,100 catalog items.
        val, test = val[:128], test[:128]
        _, full_id2idx = build_item_index(catalog)
        rows = sorted(set(range(2000)) | {full_id2idx[inst["item_id"]] for inst in val})
        catalog = [catalog[r] for r in rows]
    item_ids, id2idx = build_item_index(catalog)
    gold = gold_indices(val, id2idx)
    return catalog, val, test, item_ids, gold


def build_texts(catalog, val, test) -> Dict[str, List[str]]:
    texts = {
        "items_full": [item_text(item) for item in catalog],
        "items_title": [as_text(item.get("title")) for item in catalog],
    }
    for split, instances in (("val", val), ("test", test)):
        per_instance = [review_texts(inst) for inst in instances]
        flat = [text for reviews in per_instance for text in reviews]
        assert len(flat) == config.N_REVIEWS * len(instances)
        texts[split + "_avg"] = flat
        texts[split + "_concat"] = [
            concat_reviews(reviews, CONCAT_WORDS) for reviews in per_instance
        ]
    return texts


class EmbeddingStore:
    """Computes embeddings on demand and caches them on disk (float16)."""

    def __init__(self, encoder: Encoder, cache_dir: Path, texts: Dict[str, List[str]],
                 tokens_per_batch: int, force: bool):
        self.encoder = encoder
        self.cache_dir = cache_dir
        self.texts = texts
        self.tokens_per_batch = int(tokens_per_batch)
        self.force = bool(force)
        self.encode_seconds = 0.0
        self._memo: Dict[str, Dict[str, np.ndarray]] = {}

    def get(self, kind: str) -> Dict[str, np.ndarray]:
        if kind in self._memo:
            return self._memo[kind]
        texts = self.texts[kind]
        max_len = max_len_for(kind)
        is_avg = kind.endswith("_avg")
        n_rows = len(texts) // config.N_REVIEWS if is_avg else len(texts)
        prefix = self.cache_dir / "{}_L{}".format(kind, max_len)
        embs = None if self.force else load_embeddings(prefix, expected_rows=n_rows)
        if embs is None:
            batch_size = max(1, self.tokens_per_batch // max_len)
            t0 = time.time()
            raw = self.encoder.encode(texts, max_length=max_len, batch_size=batch_size,
                                      desc=kind)
            if is_avg:
                # (n * 5, H) -> (n, 5, H) -> mean over the 5 reviews -> (n, H)
                raw = {
                    p: raw[p].reshape(n_rows, config.N_REVIEWS, -1).mean(axis=1)
                    for p in POOLINGS
                }
            embs = save_embeddings(prefix, raw)
            seconds = time.time() - t0
            self.encode_seconds += seconds
            log("  [encoded] {:<12} {:,} rows ({:.1f}s)".format(kind, n_rows, seconds))
        else:
            log("  [cache]   {:<12} {:,} rows".format(kind, n_rows))
        for p in POOLINGS:
            assert embs[p].shape[0] == n_rows and embs[p].ndim == 2, embs[p].shape
        self._memo[kind] = embs
        return embs


def make_store(args, out_dir: Path, texts, device) -> EmbeddingStore:
    encoder = Encoder(MODEL_NAME, device=device, fp16=not args.no_fp16)
    return EmbeddingStore(encoder, out_dir / "embeddings", texts,
                          tokens_per_batch=args.tokens_per_batch, force=args.force)


def evaluate(store: EmbeddingStore, cfg: dict, gold: np.ndarray, device, topk: int):
    """Fit the post-processing, search validation queries, return everything."""
    pooling = cfg["pooling"]
    items = store.get("items_" + cfg["item"])[pooling]
    q_val = store.get("val_" + cfg["query"])[pooling]
    q_test = store.get("test_" + cfg["query"])[pooling]
    post = PostProcessor(cfg["post"], cfg.get("dim")).fit(items, q_test)
    items_p = post.items(items)
    result = dense_search(post.queries(q_val), items_p, topk=topk, gold=gold, device=device)
    metrics = recall_at_k(result.indices, gold, ks=(1, 10, 50, 100))
    metrics.update(rank_metrics(result.gold_rank))
    return metrics, result, post, items_p


def describe_device(device) -> None:
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        log("Device: {} ({:.1f} GB)".format(props.name, props.total_memory / 1024 ** 3))
    else:
        log("WARNING: CUDA is not available; encoding on CPU will be very slow.")


# --------------------------------------------------------------------------- #
# Mode: tune
# --------------------------------------------------------------------------- #
def mode_tune(args) -> None:
    config.set_seed()
    t_start = time.time()
    device = get_device()
    describe_device(device)
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / ("dense_zs_smoke" if args.smoke else "dense_zs")
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog, val, test, _, gold = load_problem(args)
    log("Problem: {:,} items, {:,} validation queries, {:,} test queries".format(
        len(catalog), len(val), len(test)))
    texts = build_texts(catalog, val, test)
    store = make_store(args, out_dir, texts, device)

    # Encode everything first; the heaviest setting (512 tokens) goes first so
    # that a memory problem shows up immediately.
    log("Encoding (cached under {}):".format(out_dir / "embeddings"))
    for kind in ("test_concat", "val_concat", "items_full", "test_avg", "val_avg",
                 "items_title"):
        store.get(kind)
    log("Encoding time: {:.1f} min".format(store.encode_seconds / 60.0))

    rows = []
    best_cfg, best_metrics = None, None
    for item_kind in ITEM_KINDS:
        for query_kind in QUERY_KINDS:
            for pooling in POOLINGS:
                for post_mode, dim in POST_VARIANTS:
                    cfg = {"item": item_kind, "query": query_kind, "pooling": pooling,
                           "post": post_mode, "dim": dim}
                    metrics, _, _, _ = evaluate(store, cfg, gold, device, topk=100)
                    row = dict(cfg)
                    row["dim"] = dim if dim else ""
                    for name in RESULT_COLUMNS[5:]:
                        row[name] = round(float(metrics[name]), 6)
                    rows.append(row)
                    log("  {:<52} {}".format(cfg_str(cfg), format_metrics(metrics)))
                    if best_metrics is None or selection_key(metrics) > selection_key(best_metrics):
                        best_cfg, best_metrics = cfg, metrics

    results_path = out_dir / "tuning_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    if args.smoke:
        config_path = out_dir / "best_config.json"
    else:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config_path = config.CONFIG_DIR / "dense_zs_best.json"
    payload = {
        "config": best_cfg,
        "model": MODEL_NAME,
        "val_metrics": {k: round(float(v), 6) for k, v in best_metrics.items()},
        "n_val_queries": len(val),
        "note": "Selected by scripts/stage2_dense_zeroshot.py --mode tune.",
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    raw_metrics, _, _, _ = evaluate(store, DEFAULT_CFG, gold, device, topk=100)
    log("")
    log("=" * 78)
    log("Zero-shot dense summary ({} variants, {:.1f} min total, {:.1f} min encoding)".format(
        len(rows), (time.time() - t_start) / 60.0, store.encode_seconds / 60.0))
    log("=" * 78)
    log("plain   : {}".format(format_metrics(raw_metrics)))
    log("          ({})".format(cfg_str(DEFAULT_CFG)))
    log("best    : {}".format(format_metrics(best_metrics)))
    log("best cfg: {}".format(cfg_str(best_cfg)))
    log("results -> {}".format(results_path))
    log("config  -> {}".format(config_path))


# --------------------------------------------------------------------------- #
# Mode: run
# --------------------------------------------------------------------------- #
def mode_run(args) -> None:
    config.set_seed()
    t_start = time.time()
    device = get_device()
    describe_device(device)
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / ("dense_zs_smoke" if args.smoke else "dense_zs")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg, found = load_best_config(config.CONFIG_DIR / "dense_zs_best.json")
    if not found:
        log("WARNING: configs/dense_zs_best.json not found -> using the plain default config.")
    log("Dense zero-shot config: {}".format(cfg_str(cfg)))

    catalog, val, test, item_ids, gold = load_problem(args)
    titles = [as_text(item.get("title")) for item in catalog]
    texts = build_texts(catalog, val, test)
    store = make_store(args, out_dir, texts, device)
    test_query_ids = [inst["query_id"] for inst in test]

    variants = [("dense_zs", cfg)]
    if cfg["post"] != "none":
        plain = dict(cfg)
        plain.update({"post": "none", "dim": None})
        variants.append(("dense_zs_raw", plain))

    summary = {"model": MODEL_NAME, "variants": {}}
    for name, variant in variants:
        metrics, res_val, post, items_p = evaluate(store, variant, gold, device, topk=args.topk)
        log("VALIDATION [{}] ({:,} queries): {}".format(name, len(val), format_metrics(metrics)))
        log("    {}".format(cfg_str(variant)))

        q_test = store.get("test_" + variant["query"])[variant["pooling"]]
        res_test = dense_search(post.queries(q_test), items_p, topk=args.topk, device=device)

        sub_path = None
        if not args.smoke:
            ranked = [
                [item_ids[int(d)] for d in row[:config.TOP_K]] for row in res_test.indices
            ]
            sub_path = base_out / "submissions" / name / "{}_final.csv".format(config.STUDENT_ID)
            write_submission(sub_path, test_query_ids, ranked)
            n_rows = validate_submission(sub_path, item_ids, test_query_ids)
            log("    submission validated ({:,} rows) -> {}".format(n_rows, sub_path))
        summary["variants"][name] = {
            "config": variant,
            "validation": metrics,
            "submission": str(sub_path) if sub_path else None,
        }

        if name != "dense_zs":
            continue
        # Caches and per-instance outputs only for the selected variant.
        np.savez_compressed(
            out_dir / "val_top{}.npz".format(args.topk),
            query_ids=np.asarray([inst["query_id"] for inst in val]),
            indices=res_val.indices, scores=res_val.scores,
            gold=gold, gold_rank=res_val.gold_rank,
        )
        np.savez_compressed(
            out_dir / "test_top{}.npz".format(args.topk),
            query_ids=np.asarray(test_query_ids),
            indices=res_test.indices, scores=res_test.scores,
        )
        records = []
        for pos, inst in enumerate(val):
            g = int(gold[pos])
            top = res_val.indices[pos, :config.TOP_K]
            top_scores = res_val.scores[pos, :config.TOP_K]
            records.append({
                "query_id": inst["query_id"],
                "gold_item_id": item_ids[g],
                "gold_title": titles[g],
                "category_path": inst.get("category_path"),
                "gold_rank": int(res_val.gold_rank[pos]) + 1,
                "hit@10": bool((top == g).any()),
                "top10": [
                    {
                        "rank": rank + 1,
                        "item_id": item_ids[int(d)],
                        "title": titles[int(d)],
                        "score": round(float(s), 4),
                    }
                    for rank, (d, s) in enumerate(zip(top, top_scores))
                ],
            })
        write_jsonl(out_dir / "val_top10.jsonl", records)
        log("    per-instance validation outputs -> {}".format(out_dir / "val_top10.jsonl"))

    summary["minutes"] = round((time.time() - t_start) / 60.0, 2)
    summary["encode_minutes"] = round(store.encode_seconds / 60.0, 2)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("Done in {:.1f} min ({:.1f} min encoding). Metrics -> {}".format(
        (time.time() - t_start) / 60.0, store.encode_seconds / 60.0, out_dir / "metrics.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["tune", "run"])
    parser.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    parser.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny end-to-end run (real sequence lengths and batch sizes)")
    parser.add_argument("--topk", type=int, default=100, help="candidates cached per query")
    parser.add_argument("--tokens_per_batch", type=int, default=65536,
                        help="batch_size = tokens_per_batch // max_length")
    parser.add_argument("--no_fp16", action="store_true", help="disable fp16 autocast")
    parser.add_argument("--force", action="store_true", help="ignore cached embeddings")
    args = parser.parse_args()

    if args.mode == "tune":
        mode_tune(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
