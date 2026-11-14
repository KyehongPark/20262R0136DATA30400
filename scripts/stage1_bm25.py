#!/usr/bin/env python
"""Stage 1 - BM25 retrieval.

Modes
-----
verify : compare the sparse implementation with rank-bm25 on a small subset.
tune   : greedy coordinate search of the BM25 settings on the validation split
         (search space = full 50,000-item catalog). Writes configs/bm25_best.json.
run    : apply the selected config and write validation metrics, per-instance
         top-10 outputs, cached top-K candidates (train / test) and a
         submission CSV.

Usage (from the repository root):
    python scripts/stage1_bm25.py --mode verify
    python scripts/stage1_bm25.py --mode tune [--smoke]
    python scripts/stage1_bm25.py --mode run  [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.bm25 import (  # noqa: E402
    BM25Index,
    build_field_matrices,
    build_query_counts,
    invert_vocab,
    query_matrix,
)
from src.data import (  # noqa: E402
    ITEM_FIELDS,
    as_text,
    build_item_index,
    gold_indices,
    item_fields,
    load_catalog,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.evalu import format_metrics, rank_metrics, recall_at_k, write_jsonl  # noqa: E402
from src.submit import validate_submission, write_submission  # noqa: E402
from src.text import TokenTransform, tokenize  # noqa: E402

DEFAULT_CFG = {
    "remove_stop": True,
    "stem": False,
    "bigram": False,
    "weights": {"title": 1.0, "store": 1.0, "features": 1.0, "description": 1.0},
    "k1": 1.2,
    "b": 0.75,
    "query_mode": "tf",
    "k3": 2.0,
    "n_reviews": config.N_REVIEWS,
}

# The first search selected values on the edge of the original grid
# (k1=3.6, b=0.9, store=3, features=0.5), so the ranges were extended.
GRID = {
    "title": [2.0, 3.0, 5.0, 8.0],
    "store": [0.0, 2.0, 3.0, 5.0, 8.0],
    "features": [0.25, 0.5, 2.0],
    "description": [0.0, 0.25, 0.5, 2.0],
    "k1": [1.2, 2.4, 3.6, 5.0, 7.0, 10.0],
    "b": [0.5, 0.75, 0.9, 1.0],
}

SMOKE_GRID = {
    "title": [2.0],
    "store": [0.0],
    "features": [0.5],
    "description": [0.5],
    "k1": [1.2],
    "b": [0.5, 0.75],
}

QUERY_MODE_VARIANTS = [
    ("q=tf", {"query_mode": "tf", "k3": 2.0}),
    ("q=binary", {"query_mode": "binary", "k3": 2.0}),
    ("q=log", {"query_mode": "log", "k3": 2.0}),
    ("q=sat(k3=2)", {"query_mode": "sat", "k3": 2.0}),
    ("q=sat(k3=8)", {"query_mode": "sat", "k3": 8.0}),
    ("q=rf", {"query_mode": "rf", "k3": 2.0}),
]

RESULT_COLUMNS = [
    "stage", "tag", "remove_stop", "stem", "bigram",
    "w_title", "w_store", "w_features", "w_description",
    "k1", "b", "query_mode", "k3", "n_reviews",
    "recall@1", "recall@10", "recall@50", "recall@100", "recall@1000",
    "mrr", "median_rank", "seconds",
]


def log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
def merged(cfg: dict, updates: dict) -> dict:
    out = copy.deepcopy(cfg)
    for key, value in updates.items():
        if key == "weights":
            out["weights"].update(value)
        else:
            out[key] = value
    return out


def cfg_key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


def analyzer_key(cfg: dict) -> Tuple[bool, bool, bool]:
    return (bool(cfg["remove_stop"]), bool(cfg["stem"]), bool(cfg["bigram"]))


def cfg_str(cfg: dict) -> str:
    w = cfg["weights"]
    mode = cfg["query_mode"]
    if mode == "sat":
        mode = "sat(k3={:g})".format(cfg["k3"])
    return (
        "stop={} stem={} bi={} w=({:g},{:g},{:g},{:g}) k1={:g} b={:g} q={} nrev={}".format(
            int(cfg["remove_stop"]), int(cfg["stem"]), int(cfg["bigram"]),
            w["title"], w["store"], w["features"], w["description"],
            cfg["k1"], cfg["b"], mode, cfg["n_reviews"],
        )
    )


def selection_key(metrics: dict) -> Tuple[float, float, float]:
    """Primary: Recall@10. Tie-breakers: Recall@100 (candidate quality), MRR."""
    return (round(metrics["recall@10"], 6), round(metrics["recall@100"], 6), metrics["mrr"])


def load_best_config(path: Path) -> Tuple[dict, bool]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return merged(DEFAULT_CFG, payload.get("config", payload)), True
    return copy.deepcopy(DEFAULT_CFG), False


# --------------------------------------------------------------------------- #
# Tokenization
# --------------------------------------------------------------------------- #
def tokenize_catalog(catalog: Sequence[dict]) -> Dict[str, List[List[str]]]:
    out: Dict[str, List[List[str]]] = {name: [] for name in ITEM_FIELDS}
    for item in catalog:
        fields = item_fields(item)
        for name in ITEM_FIELDS:
            out[name].append(tokenize(fields[name]))
    return out


def tokenize_reviews(instances: Sequence[dict]) -> List[List[List[str]]]:
    return [[tokenize(text) for text in review_texts(inst)] for inst in instances]


def limit_reviews(review_tokens, n_reviews: int):
    if n_reviews >= config.N_REVIEWS:
        return review_tokens
    return [reviews[:n_reviews] for reviews in review_tokens]


class Workspace:
    """Caches one BM25 index and one query matrix set per analyzer variant."""

    def __init__(self, catalog_tokens, query_tokens):
        self.catalog_tokens = catalog_tokens
        self.query_tokens = query_tokens
        self._indexes = {}
        self._queries = {}

    def index(self, key):
        if key not in self._indexes:
            t0 = time.time()
            transform = TokenTransform(*key)
            mats, vocab = build_field_matrices(self.catalog_tokens, transform)
            self._indexes[key] = (BM25Index(mats), vocab, transform)
            nnz = sum(int(m.nnz) for m in mats.values())
            log("    [index] {}: vocab={:,} nnz={:,} ({:.1f}s)".format(
                transform.name, len(vocab), nnz, time.time() - t0))
        return self._indexes[key]

    def queries(self, key, n_reviews: int):
        qkey = (key, int(n_reviews))
        if qkey not in self._queries:
            _, vocab, transform = self.index(key)
            tokens = limit_reviews(self.query_tokens, int(n_reviews))
            self._queries[qkey] = build_query_counts(tokens, vocab, transform)
        return self._queries[qkey]


# --------------------------------------------------------------------------- #
# Mode: tune
# --------------------------------------------------------------------------- #
def mode_tune(args) -> None:
    config.set_seed()
    t_start = time.time()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / ("bm25_smoke" if args.smoke else "bm25")
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    _, id2idx = build_item_index(catalog)
    _, val_idx = make_split(len(train))
    val = [train[i] for i in val_idx]
    if args.smoke:
        val = val[:200]
    gold = gold_indices(val, id2idx)
    log("Tuning on {:,} validation queries against {:,} catalog items".format(
        len(val), len(catalog)))

    t0 = time.time()
    workspace = Workspace(tokenize_catalog(catalog), tokenize_reviews(val))
    log("Base tokenization done ({:.1f}s)".format(time.time() - t0))

    rows: List[dict] = []
    cache: Dict[str, dict] = {}

    def evaluate(cfg: dict, stage: str, tag: str) -> dict:
        key = cfg_key(cfg)
        if key in cache:
            return cache[key]
        t_eval = time.time()
        akey = analyzer_key(cfg)
        index, _, _ = workspace.index(akey)
        counts = workspace.queries(akey, cfg["n_reviews"])
        index.set_params(cfg["weights"], cfg["k1"], cfg["b"])
        q = query_matrix(counts, cfg["query_mode"], cfg["k3"])
        result = index.search(q, topk=100, gold=gold, chunk=args.chunk)
        metrics = recall_at_k(result.indices, gold, ks=(1, 10, 50, 100))
        metrics.update(rank_metrics(result.gold_rank))
        metrics["seconds"] = time.time() - t_eval
        cache[key] = metrics
        w = cfg["weights"]
        row = {
            "stage": stage, "tag": tag,
            "remove_stop": int(cfg["remove_stop"]), "stem": int(cfg["stem"]),
            "bigram": int(cfg["bigram"]),
            "w_title": w["title"], "w_store": w["store"],
            "w_features": w["features"], "w_description": w["description"],
            "k1": cfg["k1"], "b": cfg["b"], "query_mode": cfg["query_mode"],
            "k3": cfg["k3"], "n_reviews": cfg["n_reviews"],
        }
        for name in ("recall@1", "recall@10", "recall@50", "recall@100", "recall@1000",
                     "mrr", "median_rank", "seconds"):
            row[name] = round(float(metrics[name]), 6)
        rows.append(row)
        log("  [{:<16}] {:<22} {}  ({:.1f}s)".format(
            stage, tag, format_metrics(metrics), metrics["seconds"]))
        return metrics

    def sweep(stage: str, base_cfg: dict, variants) -> dict:
        """Evaluate variants of base_cfg and return the best config (base included)."""
        best_cfg, best_metrics = base_cfg, evaluate(base_cfg, stage, "base")
        for tag, updates in variants:
            candidate = merged(base_cfg, updates)
            metrics = evaluate(candidate, stage, tag)
            if selection_key(metrics) > selection_key(best_metrics):
                best_cfg, best_metrics = candidate, metrics
        log("  -> best after {}: {}".format(stage, cfg_str(best_cfg)))
        return best_cfg

    grid = SMOKE_GRID if args.smoke else GRID
    best = copy.deepcopy(DEFAULT_CFG)
    evaluate(best, "baseline", "default")

    best = sweep("analyzer:stem", best, [("stem", {"stem": True})])
    best = sweep("analyzer:bigram", best, [("bigram", {"bigram": True})])
    best = sweep("query_mode", best, QUERY_MODE_VARIANTS)
    for field in ITEM_FIELDS:
        variants = [
            ("{}={:g}".format(field, w), {"weights": {field: w}}) for w in grid[field]
        ]
        best = sweep("weight:" + field, best, variants)
    kb_variants = [
        ("k1={:g},b={:g}".format(k1, b), {"k1": k1, "b": b})
        for k1 in grid["k1"] for b in grid["b"]
    ]
    best = sweep("k1_b", best, kb_variants)
    best = sweep("query_mode:2nd", best, QUERY_MODE_VARIANTS)
    best_metrics = cache[cfg_key(best)]

    # Ablations around the selected config (reported only, never selected).
    log("Ablations (not used for selection):")
    w_best = best["weights"]
    ablations = [
        ("equal_field_weights",
         {"weights": {"title": 1.0, "store": 1.0, "features": 1.0, "description": 1.0}}),
        ("title_only", {"weights": {"store": 0.0, "features": 0.0, "description": 0.0}}),
        ("no_store", {"weights": {"store": 0.0}}),
        ("first_review_only", {"n_reviews": 1}),
        ("first_3_reviews", {"n_reviews": 3}),
    ]
    if w_best["store"] + w_best["features"] + w_best["description"] > 0:
        ablations.append(("no_title", {"weights": {"title": 0.0}}))
    if not args.skip_slow_ablation:
        ablations.append(("no_stopword_removal", {"remove_stop": False}))
    for tag, updates in ablations:
        evaluate(merged(best, updates), "ablation", tag)

    results_path = out_dir / "tuning_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    if args.smoke:
        config_path = out_dir / "best_config.json"
    else:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config_path = config.CONFIG_DIR / "bm25_best.json"
    payload = {
        "config": best,
        "val_metrics": {k: round(float(v), 6) for k, v in best_metrics.items()},
        "n_val_queries": len(val),
        "note": "Selected by scripts/stage1_bm25.py --mode tune (seed 42 validation split).",
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    log("")
    log("=" * 78)
    log("BM25 tuning summary ({} configs, {:.1f} min)".format(
        len(rows), (time.time() - t_start) / 60.0))
    log("=" * 78)
    log("default : {}".format(format_metrics(cache[cfg_key(DEFAULT_CFG)])))
    log("best    : {}".format(format_metrics(best_metrics)))
    log("best cfg: {}".format(cfg_str(best)))
    log("results -> {}".format(results_path))
    log("config  -> {}".format(config_path))


# --------------------------------------------------------------------------- #
# Mode: run
# --------------------------------------------------------------------------- #
def mode_run(args) -> None:
    config.set_seed()
    t_start = time.time()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / ("bm25_smoke" if args.smoke else "bm25")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg, found = load_best_config(config.CONFIG_DIR / "bm25_best.json")
    if not found:
        log("WARNING: configs/bm25_best.json not found -> using the default BM25 config.")
    log("BM25 config: {}".format(cfg_str(cfg)))

    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    titles = [as_text(item.get("title")) for item in catalog]
    train_idx, val_idx = make_split(len(train))
    if args.smoke:
        train = [train[i] for i in val_idx[:200]]
        val_pos = np.arange(len(train))
        train_pos = np.arange(0)
        test = test[:300]
    else:
        val_pos, train_pos = val_idx, train_idx
    gold = gold_indices(train, id2idx)

    t0 = time.time()
    transform = TokenTransform(*analyzer_key(cfg))
    mats, vocab = build_field_matrices(tokenize_catalog(catalog), transform)
    index = BM25Index(mats)
    index.set_params(cfg["weights"], cfg["k1"], cfg["b"])
    inv_vocab = invert_vocab(vocab)
    log("Index built: vocab={:,} ({:.1f}s)".format(len(vocab), time.time() - t0))

    def encode(instances):
        tokens = limit_reviews(tokenize_reviews(instances), int(cfg["n_reviews"]))
        counts = build_query_counts(tokens, vocab, transform)
        return query_matrix(counts, cfg["query_mode"], cfg["k3"])

    # ---- labeled queries (validation + training part) -------------------- #
    t0 = time.time()
    q_train = encode(train)
    res = index.search(q_train, topk=args.topk, gold=gold, chunk=args.chunk)
    log("Searched {:,} labeled queries ({:.1f}s)".format(len(train), time.time() - t0))

    def metrics_for(positions) -> dict:
        m = recall_at_k(res.indices[positions], gold[positions], ks=(1, 10, 50, 100))
        m.update(rank_metrics(res.gold_rank[positions]))
        return m

    val_metrics = metrics_for(val_pos)
    log("VALIDATION ({:,} queries): {}".format(len(val_pos), format_metrics(val_metrics)))
    train_metrics = None
    if len(train_pos) > 0:
        train_metrics = metrics_for(train_pos)
        log("TRAIN PART ({:,} queries, not used for tuning): {}".format(
            len(train_pos), format_metrics(train_metrics)))

    np.savez_compressed(
        out_dir / "train_top{}.npz".format(args.topk),
        query_ids=np.asarray([inst["query_id"] for inst in train]),
        indices=res.indices,
        scores=res.scores,
        gold=gold,
        gold_rank=res.gold_rank,
        val_positions=val_pos,
        train_positions=train_pos,
    )

    # ---- per-instance validation outputs for the case study -------------- #
    records = []
    for pos in val_pos:
        pos = int(pos)
        inst = train[pos]
        g = int(gold[pos])
        top = res.indices[pos, :config.TOP_K]
        top_scores = res.scores[pos, :config.TOP_K]
        query_row = q_train[pos]
        records.append({
            "query_id": inst["query_id"],
            "gold_item_id": item_ids[g],
            "gold_title": titles[g],
            "category_path": inst.get("category_path"),
            "gold_rank": int(res.gold_rank[pos]) + 1,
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
            "gold_terms": index.explain(query_row, g, inv_vocab),
            "top1_terms": index.explain(query_row, int(top[0]), inv_vocab),
        })
    write_jsonl(out_dir / "val_top10.jsonl", records)
    log("Per-instance validation outputs -> {}".format(out_dir / "val_top10.jsonl"))

    # ---- test queries ----------------------------------------------------- #
    t0 = time.time()
    q_test = encode(test)
    res_test = index.search(q_test, topk=args.topk, gold=None, chunk=args.chunk)
    log("Searched {:,} test queries ({:.1f}s)".format(len(test), time.time() - t0))
    test_query_ids = [inst["query_id"] for inst in test]
    np.savez_compressed(
        out_dir / "test_top{}.npz".format(args.topk),
        query_ids=np.asarray(test_query_ids),
        indices=res_test.indices,
        scores=res_test.scores,
    )

    sub_path = None
    if not args.smoke:
        ranked = [
            [item_ids[int(d)] for d in row[:config.TOP_K]] for row in res_test.indices
        ]
        sub_path = base_out / "submissions" / "bm25" / "{}_final.csv".format(config.STUDENT_ID)
        write_submission(sub_path, test_query_ids, ranked)
        n_rows = validate_submission(sub_path, item_ids, test_query_ids)
        log("Submission validated ({:,} rows) -> {}".format(n_rows, sub_path))

    summary = {
        "config": cfg,
        "validation": val_metrics,
        "train_part": train_metrics,
        "n_val": int(len(val_pos)),
        "n_train_part": int(len(train_pos)),
        "submission": str(sub_path) if sub_path else None,
        "minutes": round((time.time() - t_start) / 60.0, 2),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("Done in {:.1f} min. Metrics -> {}".format(
        (time.time() - t_start) / 60.0, out_dir / "metrics.json"))


# --------------------------------------------------------------------------- #
# Mode: verify
# --------------------------------------------------------------------------- #
def mode_verify(args) -> None:
    """Check scores against rank-bm25 (same idf table, k1, b) on a small subset."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        log("rank-bm25 is not installed; skipping verification.")
        return
    config.set_seed()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    _, id2idx = build_item_index(catalog)
    _, val_idx = make_split(len(train))
    queries = [train[i] for i in val_idx[:20]]

    # Subset = first 2,000 items plus the gold items of the 20 queries.
    rows = list(range(2000))
    for inst in queries:
        g = id2idx[inst["item_id"]]
        if g >= 2000:
            rows.append(g)
    transform = TokenTransform(remove_stop=True, stem=False, bigram=False)
    base_docs = []
    for r in rows:
        fields = item_fields(catalog[r])
        base_docs.append(tokenize(" ".join(fields[name] for name in ITEM_FIELDS)))
    corpus = [transform(doc) for doc in base_docs]

    k1, b = 1.5, 0.75
    reference = BM25Okapi(corpus, k1=k1, b=b)

    mats, vocab = build_field_matrices({"all": base_docs}, transform)
    inv_vocab = invert_vocab(vocab)
    index = BM25Index(mats)
    idf = np.asarray([reference.idf.get(term, 0.0) for term in inv_vocab], dtype=np.float64)
    index.set_params({"all": 1.0}, k1, b, idf_override=idf)

    review_tokens = tokenize_reviews(queries)
    counts = build_query_counts(review_tokens, vocab, transform)
    ours = (query_matrix(counts, "tf") @ index.Wt).toarray()

    theirs = []
    for reviews in review_tokens:
        flat = [t for tokens in reviews for t in transform(tokens)]
        theirs.append(reference.get_scores(flat))
    theirs = np.asarray(theirs, dtype=np.float64)

    max_abs = float(np.abs(ours - theirs).max())
    scale = float(np.abs(theirs).max())
    same_top10 = 0
    for i in range(len(queries)):
        a = np.argsort(-ours[i], kind="stable")[:10]
        c = np.argsort(-theirs[i], kind="stable")[:10]
        same_top10 += int(set(a.tolist()) == set(c.tolist()))
    log("rank-bm25 check on {} docs x {} queries".format(len(rows), len(queries)))
    log("  max |score diff| = {:.6f} (max score {:.3f})".format(max_abs, scale))
    log("  identical top-10 sets: {} / {}".format(same_top10, len(queries)))
    ok = max_abs <= 1e-3 * max(scale, 1.0)
    log("  RESULT: {}".format("PASS" if ok else "MISMATCH - please report this output"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["verify", "tune", "run"])
    parser.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    parser.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny end-to-end run to catch errors before the full run")
    parser.add_argument("--topk", type=int, default=100, help="candidates cached per query")
    parser.add_argument("--chunk", type=int, default=256, help="queries scored per batch")
    parser.add_argument("--skip_slow_ablation", action="store_true",
                        help="skip the (slow) no-stopword-removal ablation in tune mode")
    args = parser.parse_args()

    if args.mode == "verify":
        mode_verify(args)
    elif args.mode == "tune":
        mode_tune(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
