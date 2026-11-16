#!/usr/bin/env python
"""Stage 4 - hybrid retrieval: score fusion and a listwise feature reranker.

Candidates of a query = union of the BM25 top-k and the bi-encoder top-k
(k = 100 by default), with exact scores and ranks from both retrievers.
With --dense_run2 a second bi-encoder (for example the fine-tuned contriever)
is added as a third retriever: the union has up to 3k items and the fusion
weights are searched on the three-way simplex.

1. Score fusion, tuned on the 2,000 validation queries:
   weighted reciprocal rank fusion and weighted sums of normalized scores.
2. Learned reranker: a small MLP over retrieval features trained with a
   listwise softmax cross-entropy loss. The bi-encoder has seen the 18,000
   training queries, so its scores on them are over-optimistic; the reranker
   is therefore trained only on validation queries and evaluated with K-fold
   cross-validation (out-of-fold predictions). The model applied to the test
   queries is trained on all validation queries.

Requires: configs/bm25_best.json (Stage 1) and
          outputs/biencoder/<dense_run>/embeddings/ (Stage 3).

The selected settings go to configs/<tag>_best.json (configs/hybrid_best.json
for the default tag), which the later stages read through --hybrid_tag.

Usage (from the repository root):
    python scripts/stage4_hybrid.py --smoke
    python scripts/stage4_hybrid.py
    python scripts/stage4_hybrid.py --dense_run2 contriever --tag hybrid3
"""
from __future__ import annotations

import argparse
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

from scripts.stage1_bm25 import (  # noqa: E402
    analyzer_key,
    limit_reviews,
    load_best_config,
    tokenize_catalog,
    tokenize_reviews,
)
from src import config  # noqa: E402
from src.bm25 import BM25Index, build_field_matrices, build_query_counts, query_matrix  # noqa: E402
from src.data import (  # noqa: E402
    as_text,
    build_item_index,
    gold_indices,
    load_catalog,
    load_test,
    load_train,
    make_split,
)
from src.dense import get_device  # noqa: E402
from src.evalu import format_metrics, per_instance_records, recall_at_k, write_jsonl  # noqa: E402
from src.fuse import (  # noqa: E402
    collect_candidates,
    gather_sparse_scores,
    minmax_norm,
    rank_candidates,
    rrf_scores,
    rrf_scores3,
    zscore_norm,
)
from src.rerank import (  # noqa: E402
    FEATURE_GROUPS,
    build_features,
    cross_val_predict,
    fit_reranker,
    gold_columns,
    predict_reranker,
    retrieval_feature_names,
    stack_features,
)
from src.submit import validate_submission, write_submission  # noqa: E402
from src.text import TokenTransform  # noqa: E402

FIELD_VARIANTS = {
    "bm25_title": {"title": 1.0},
    "bm25_store": {"store": 1.0},
    "bm25_body": {"features": 1.0, "description": 1.0},
}
RRF_K = [5.0, 10.0, 20.0, 60.0]
WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RERANKER_CONFIGS = [("linear", 0), ("mlp16", 16), ("mlp32", 32), ("mlp64", 64)]
THREE_WAY_METHODS = [("zscore", ""), ("minmax", ""), ("rrf", 60.0)]


def log(message: str) -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dense_run", default="main", help="run name under outputs/biencoder/")
    p.add_argument("--dense_run2", default="",
                   help="optional second bi-encoder run, used as a third retriever")
    p.add_argument("--k", type=int, default=100, help="candidates taken from each retriever")
    p.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    p.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    p.add_argument("--tag", default="hybrid", help="output folder / submission name prefix")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=300, help="full-batch reranker epochs")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--force", action="store_true", help="recompute cached candidate features")
    p.add_argument("--smoke", action="store_true", help="200 val / 300 test queries, tiny reranker")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Candidate features (cached)
# --------------------------------------------------------------------------- #
def dense_label(dense_run: str, dense_run2: str = "") -> str:
    """Name stored in the candidate cache: 'main' or 'main+contriever'."""
    return "{}+{}".format(dense_run, dense_run2) if dense_run2 else dense_run


def load_raw(path: Path, n_rows: int, k: int, dense_run: str, dense_run2: str = ""):
    """Load cached candidate arrays if they match the current setting."""
    if not path.exists():
        return None
    data = np.load(path)
    raw = {name: data[name] for name in data.files}
    width = (3 if dense_run2 else 2) * k
    ok = (
        raw["cand"].shape == (n_rows, width)
        and str(raw.get("dense_run", "")) == dense_label(dense_run, dense_run2)
        and all(name in raw for name in FIELD_VARIANTS)
        and ("dense2" in raw) == bool(dense_run2)
    )
    if not ok:
        return None
    raw.pop("dense_run", None)
    return raw


def build_raw(args, out_dir: Path, catalog, val, test, val_dense, test_dense, item_emb,
              device, val_dense2=None, test_dense2=None,
              item_emb2=None) -> Dict[str, Dict[str, np.ndarray]]:
    """Union candidates and raw scores for the validation and test queries."""
    splits = {"val": (val, val_dense), "test": (test, test_dense)}
    second = {"val": val_dense2, "test": test_dense2}
    raws = {}
    if not args.force:
        for name, (instances, _) in splits.items():
            raws[name] = load_raw(out_dir / "raw_{}.npz".format(name), len(instances),
                                  args.k, args.dense_run, args.dense_run2)
        if all(raw is not None for raw in raws.values()):
            log("Candidate features loaded from cache ({})".format(out_dir))
            return raws

    cfg, found = load_best_config(config.CONFIG_DIR / "bm25_best.json")
    if not found:
        log("WARNING: configs/bm25_best.json not found -> default BM25 config.")
    t0 = time.time()
    transform = TokenTransform(*analyzer_key(cfg))
    mats, vocab = build_field_matrices(tokenize_catalog(catalog), transform)
    index = BM25Index(mats)
    log("BM25 index rebuilt: vocab={:,} ({:.1f}s)".format(len(vocab), time.time() - t0))

    sparse_queries = {}
    for name, (instances, _) in splits.items():
        tokens = limit_reviews(tokenize_reviews(instances), int(cfg["n_reviews"]))
        counts = build_query_counts(tokens, vocab, transform)
        sparse_queries[name] = query_matrix(counts, cfg["query_mode"], cfg["k3"])

    index.set_params(cfg["weights"], cfg["k1"], cfg["b"])
    raws = {}
    for name, (instances, dense) in splits.items():
        t0 = time.time()
        raws[name] = collect_candidates(sparse_queries[name], index.Wt, dense, item_emb,
                                        args.k, device, chunk=args.chunk,
                                        q_dense2=second[name], item_emb2=item_emb2)
        log("  [{}] union candidates for {:,} queries ({:.1f}s)".format(
            name, len(instances), time.time() - t0))

    for feature, weights in FIELD_VARIANTS.items():
        index.set_params(weights, cfg["k1"], cfg["b"])
        for name in splits:
            t0 = time.time()
            scores, row_max = gather_sparse_scores(sparse_queries[name], index.Wt,
                                                   raws[name]["cand"], chunk=args.chunk)
            raws[name][feature] = scores
            raws[name][feature + "_max"] = row_max
            log("  [{}] {} scores ({:.1f}s)".format(name, feature, time.time() - t0))

    for name, raw in raws.items():
        np.savez_compressed(out_dir / "raw_{}.npz".format(name),
                            dense_run=np.asarray(dense_label(args.dense_run, args.dense_run2)),
                            **raw)
    return raws


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def evaluate_scores(scores, raw, gold, n_items: int, topk: int):
    rows, sorted_scores, gold_rank = rank_candidates(scores, raw["valid"], raw["cand"], gold=gold,
                                                     topk=topk, missing_rank=n_items)
    metrics = recall_at_k(rows, gold, ks=(1, 10, 50, 100))
    metrics["mrr"] = float((1.0 / (gold_rank + 1.0)).mean())
    return metrics, rows, sorted_scores, gold_rank


def better(a: dict, b: dict) -> bool:
    """True if metrics a beat metrics b (Recall@10, then MRR)."""
    if b is None:
        return True
    return (round(a["recall@10"], 6), a["mrr"]) > (round(b["recall@10"], 6), b["mrr"])


def fusion_scores(method: str, weight: float, param: float, feats, raw,
                  weight2: float = 0.0) -> np.ndarray:
    """weight = weight of BM25, weight2 = weight of the second dense retriever;
    the first dense retriever gets the rest (1 - weight - weight2)."""
    if weight2 > 0.0:
        if "dense2" not in raw:
            raise ValueError("weight2 > 0 needs candidates built with --dense_run2.")
        rest = max(0.0, 1.0 - weight - weight2)
        if method == "rrf":
            return rrf_scores3(raw["bm25_rank"], raw["dense_rank"], raw["dense2_rank"],
                               k=param, weight_a=weight, weight_c=weight2)
        if method == "minmax":
            return (weight * feats["bm25_norm_raw"] + rest * feats["dense_norm_raw"]
                    + weight2 * feats["dense2_norm_raw"]).astype(np.float32)
        if method == "zscore":
            return (weight * feats["bm25_z"] + rest * feats["dense_z"]
                    + weight2 * feats["dense2_z"]).astype(np.float32)
        raise ValueError(method)
    if method == "rrf":
        return rrf_scores(raw["bm25_rank"], raw["dense_rank"], k=param, weight_a=weight)
    if method == "minmax":
        return weight * feats["bm25_norm_raw"] + (1.0 - weight) * feats["dense_norm_raw"]
    if method == "zscore":
        return weight * feats["bm25_z"] + (1.0 - weight) * feats["dense_z"]
    raise ValueError(method)


def fusion_inputs(raw) -> Dict[str, np.ndarray]:
    feats = {
        "bm25_norm_raw": minmax_norm(raw["bm25"], raw["bm25_top1"], raw["bm25_topk"]),
        "dense_norm_raw": minmax_norm(raw["dense"], raw["dense_top1"], raw["dense_topk"]),
        "bm25_z": zscore_norm(raw["bm25"], raw["valid"]),
        "dense_z": zscore_norm(raw["dense"], raw["valid"]),
    }
    if "dense2" in raw:
        feats["dense2_norm_raw"] = minmax_norm(raw["dense2"], raw["dense2_top1"],
                                               raw["dense2_topk"])
        feats["dense2_z"] = zscore_norm(raw["dense2"], raw["valid"])
    return feats


def fused_scores(fusion_cfg: dict, raw) -> np.ndarray:
    """Fusion score of every candidate for a stored fusion setting."""
    return fusion_scores(fusion_cfg["method"], fusion_cfg["bm25_weight"], fusion_cfg["param"],
                         fusion_inputs(raw), raw, float(fusion_cfg.get("dense2_weight", 0.0)))


def fusion_config_path(tag: str) -> Path:
    """configs/hybrid_best.json for the default tag, configs/<tag>_best.json otherwise."""
    return config.CONFIG_DIR / "{}_best.json".format(tag)


def load_embeddings(base_out: Path, run: str, n_items: int, n_train: int, n_test: int):
    """(item, train-query, test-query) embeddings of a Stage 3 run, float32."""
    emb_dir = base_out / "biencoder" / run / "embeddings"
    if not emb_dir.exists():
        raise FileNotFoundError(
            "{} not found. Run scripts/stage3_biencoder.py --run_name {} first.".format(
                emb_dir, run))
    item_emb = np.load(emb_dir / "items.f16.npy").astype(np.float32)  # (50000, H)
    train_emb = np.load(emb_dir / "train_queries.f16.npy").astype(np.float32)  # (20000, H)
    test_emb = np.load(emb_dir / "test_queries.f16.npy").astype(np.float32)  # (n_test, H)
    assert item_emb.shape[0] == n_items, item_emb.shape
    assert train_emb.shape[0] == n_train, train_emb.shape
    assert test_emb.shape[0] == n_test, "test embeddings do not cover test_queries.json"
    return item_emb, train_emb, test_emb


def main() -> None:
    args = parse_args()
    config.set_seed(args.seed)
    t_start = time.time()
    device = get_device()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / (args.tag + "_smoke" if args.smoke else args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Data and cached dense embeddings
    # ------------------------------------------------------------------ #
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    titles = [as_text(item.get("title")) for item in catalog]
    n_items = len(item_ids)
    gold_all = gold_indices(train, id2idx)
    _, val_pos = make_split(len(train))

    three_way = bool(args.dense_run2)
    item_emb, train_emb, test_emb = load_embeddings(base_out, args.dense_run, n_items,
                                                    len(train), len(test))
    item_emb2, train_emb2, test_emb2 = None, None, None
    if three_way:
        item_emb2, train_emb2, test_emb2 = load_embeddings(base_out, args.dense_run2, n_items,
                                                           len(train), len(test))

    if args.smoke:
        val_pos = val_pos[:200]
        test = test[:300]
        test_emb = test_emb[:300]
        if three_way:
            test_emb2 = test_emb2[:300]
        args.folds = 2
        args.epochs = 30
    val = [train[i] for i in val_pos]
    val_gold = gold_all[val_pos]
    val_emb = train_emb[val_pos]
    val_emb2 = train_emb2[val_pos] if three_way else None
    test_query_ids = [inst["query_id"] for inst in test]
    topk = min(100, args.k)
    width = (3 if three_way else 2) * args.k
    log("Hybrid: dense_run={}  k={}  val={:,}  test={:,}".format(
        dense_label(args.dense_run, args.dense_run2), args.k, len(val), len(test)))

    raws = build_raw(args, out_dir, catalog, val, test, val_emb, test_emb, item_emb, device,
                     val_dense2=val_emb2, test_dense2=test_emb2, item_emb2=item_emb2)
    raw_val, raw_test = raws["val"], raws["test"]
    assert raw_val["cand"].shape == (len(val), width), raw_val["cand"].shape
    assert raw_test["cand"].shape == (len(test), width), raw_test["cand"].shape

    target = gold_columns(raw_val["cand"], raw_val["valid"], val_gold)  # (n_val,)
    summary = {"dense_run": args.dense_run, "dense_run2": args.dense_run2, "k": args.k,
               "n_val": len(val)}
    log("")
    log("Candidates per query: {:.1f} distinct items (k={} from each retriever)".format(
        float(raw_val["valid"].sum(axis=1).mean()), args.k))
    log("Candidate recall (upper bound for any reranker): {:.4f}".format(
        float((target >= 0).mean())))
    summary["candidate_recall"] = float((target >= 0).mean())

    # ------------------------------------------------------------------ #
    # 1. Single retrievers and score fusion on validation
    # ------------------------------------------------------------------ #
    fuse_val = fusion_inputs(raw_val)
    rows: List[dict] = []

    def record(method: str, weight, param, metrics: dict, weight2=0.0) -> None:
        row = {"method": method, "bm25_weight": weight, "dense2_weight": weight2, "param": param}
        row.update({name: round(float(value), 6) for name, value in metrics.items()})
        rows.append(row)

    bm25_metrics, _, _, _ = evaluate_scores(-raw_val["bm25_rank"].astype(np.float32),
                                            raw_val, val_gold, n_items, topk)
    dense_metrics, _, _, _ = evaluate_scores(-raw_val["dense_rank"].astype(np.float32),
                                             raw_val, val_gold, n_items, topk)
    record("bm25_only", 1.0, "", bm25_metrics)
    record("dense_only", 0.0, "", dense_metrics)
    log("")
    log("  {:<26} {}".format("BM25 only", format_metrics(bm25_metrics)))
    log("  {:<26} {}".format("Bi-encoder only", format_metrics(dense_metrics)))
    dense2_metrics = None
    if three_way:
        dense2_metrics, _, _, _ = evaluate_scores(-raw_val["dense2_rank"].astype(np.float32),
                                                  raw_val, val_gold, n_items, topk)
        record("dense2_only", 0.0, "", dense2_metrics, 1.0)
        log("  {:<26} {}".format("Second bi-encoder only", format_metrics(dense2_metrics)))

    best_fusion, best_fusion_metrics = None, None
    grid = [("rrf", w, k_rrf) for k_rrf in RRF_K for w in WEIGHTS[2:9]]
    grid += [("minmax", w, "") for w in WEIGHTS[1:10]]
    grid += [("zscore", w, "") for w in WEIGHTS[1:10]]
    for method, weight, param in grid:
        scores = fusion_scores(method, weight, param, fuse_val, raw_val)
        metrics, _, _, _ = evaluate_scores(scores, raw_val, val_gold, n_items, topk)
        record(method, weight, param, metrics)
        label = "{} w_bm25={:.1f}{}".format(
            method, weight, " k={:g}".format(param) if method == "rrf" else "")
        log("  {:<26} {}".format(label, format_metrics(metrics)))
        if better(metrics, best_fusion_metrics):
            best_fusion = {"method": method, "bm25_weight": weight, "param": param}
            best_fusion_metrics = metrics
    if three_way:
        # Three retrievers: BM25 weight w, second bi-encoder weight w2, the first
        # bi-encoder gets 1 - w - w2 (0 = that retriever is left out of the score).
        best_two_way = dict(best_fusion_metrics)
        tried = []
        for method, param in THREE_WAY_METHODS:
            for w2 in WEIGHTS[1:10]:
                for weight in WEIGHTS[0:10]:
                    if weight + w2 > 1.0 + 1e-9:
                        continue
                    scores = fusion_scores(method, weight, param, fuse_val, raw_val, w2)
                    metrics, _, _, _ = evaluate_scores(scores, raw_val, val_gold, n_items, topk)
                    record(method, weight, param, metrics, w2)
                    tried.append((metrics, method, weight, w2, param))
                    if better(metrics, best_fusion_metrics):
                        best_fusion = {"method": method, "bm25_weight": weight, "param": param,
                                       "dense2_weight": w2}
                        best_fusion_metrics = metrics
        tried.sort(key=lambda t: (round(t[0]["recall@10"], 6), t[0]["mrr"]), reverse=True)
        log("")
        log("Three-way fusion, 15 best of {} settings (w = BM25, w2 = second bi-encoder, "
            "first bi-encoder = 1 - w - w2):".format(len(tried)))
        for metrics, method, weight, w2, param in tried[:15]:
            label = "{} w={:.1f} w2={:.1f} rest={:.1f}".format(
                method, weight, w2, max(0.0, 1.0 - weight - w2))
            log("  {:<30} {}".format(label, format_metrics(metrics)))
        log("  best two-way (BM25 + first bi-encoder): {}".format(format_metrics(best_two_way)))
        summary["best_two_way_fusion_metrics"] = best_two_way
    log("  -> best fusion: {}  {}".format(best_fusion, format_metrics(best_fusion_metrics)))

    with (out_dir / "fusion_results.csv").open("w", newline="", encoding="utf-8") as f:
        columns = ["method", "bm25_weight", "dense2_weight", "param", "recall@1", "recall@10",
                   "recall@50", "recall@100", "mrr"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # ------------------------------------------------------------------ #
    # 2. Listwise reranker: K-fold cross-validation on validation queries
    # ------------------------------------------------------------------ #
    feats_val = build_features(raw_val, args.k)
    feats_test = build_features(raw_test, args.k)
    all_names = retrieval_feature_names(raw_val)
    x_val = stack_features(feats_val, all_names)  # (n_val, C, F)
    assert x_val.shape == (len(val), width, len(all_names)), x_val.shape
    assert np.isfinite(x_val).all(), "non-finite reranker features"

    log("")
    log("Listwise reranker ({}-fold CV on validation, out-of-fold metrics):".format(args.folds))
    reranker_results = {}
    best_rr, best_rr_metrics, best_oof = None, None, None
    for name, hidden in RERANKER_CONFIGS:
        t0 = time.time()
        oof = cross_val_predict(x_val, raw_val["valid"], target, n_folds=args.folds,
                                seed=args.seed, hidden=hidden, epochs=args.epochs)
        metrics, _, _, _ = evaluate_scores(oof, raw_val, val_gold, n_items, topk)
        reranker_results[name] = metrics
        log("  {:<26} {}  ({:.1f}s)".format(name + " (all features)", format_metrics(metrics),
                                            time.time() - t0))
        if better(metrics, best_rr_metrics):
            best_rr, best_rr_metrics, best_oof = {"name": name, "hidden": hidden}, metrics, oof

    log("Feature ablation with {} (out-of-fold):".format(best_rr["name"]))
    ablations = {
        "scores only": FEATURE_GROUPS["scores"],
        "scores + ranks": FEATURE_GROUPS["scores"] + FEATURE_GROUPS["ranks"],
        "scores + fields": FEATURE_GROUPS["scores"] + FEATURE_GROUPS["fields"],
    }
    if three_way:
        ablations["without second bi-encoder"] = (
            FEATURE_GROUPS["scores"] + FEATURE_GROUPS["ranks"] + FEATURE_GROUPS["fields"])
    ablation_results = {}
    for label, names in ablations.items():
        x_sub = stack_features(feats_val, names)
        oof = cross_val_predict(x_sub, raw_val["valid"], target, n_folds=args.folds,
                                seed=args.seed, hidden=best_rr["hidden"], epochs=args.epochs)
        metrics, _, _, _ = evaluate_scores(oof, raw_val, val_gold, n_items, topk)
        ablation_results[label] = metrics
        log("  {:<26} {}".format(label, format_metrics(metrics)))

    # ------------------------------------------------------------------ #
    # 3. Apply to test, write outputs
    # ------------------------------------------------------------------ #
    fusion_val_scores = fused_scores(best_fusion, raw_val)
    fusion_test_scores = fused_scores(best_fusion, raw_test)

    fitted = fit_reranker(x_val, raw_val["valid"], target, hidden=best_rr["hidden"],
                          epochs=args.epochs, seed=args.seed)
    x_test = stack_features(feats_test, all_names)  # (n_test, C, F)
    assert np.isfinite(x_test).all(), "non-finite reranker features (test)"
    rerank_test_scores = predict_reranker(fitted, x_test)

    outputs = {
        "fusion": (fusion_val_scores, fusion_test_scores, best_fusion_metrics),
        "rerank": (best_oof, rerank_test_scores, best_rr_metrics),
    }
    summary["submissions"] = {}
    for name, (val_scores, test_scores, metrics) in outputs.items():
        _, val_rows, val_sorted, val_rank = evaluate_scores(val_scores, raw_val, val_gold,
                                                           n_items, topk)
        records = per_instance_records(val, val_gold, val_rows, val_sorted, val_rank,
                                       item_ids, titles, top_k=config.TOP_K)
        write_jsonl(out_dir / "val_top10_{}.jsonl".format(name), records)
        test_rows, test_sorted, _ = rank_candidates(test_scores, raw_test["valid"],
                                                    raw_test["cand"], topk=topk)
        np.savez_compressed(
            out_dir / "ranked_{}.npz".format(name),
            val_indices=val_rows, val_scores=val_sorted, val_gold=val_gold, val_gold_rank=val_rank,
            test_indices=test_rows, test_scores=test_sorted,
            test_query_ids=np.asarray(test_query_ids),
        )
        if not args.smoke:
            ranked = [[item_ids[int(d)] for d in row[:config.TOP_K]] for row in test_rows]
            sub_path = base_out / "submissions" / "{}_{}".format(args.tag, name) \
                / "{}_final.csv".format(config.STUDENT_ID)
            write_submission(sub_path, test_query_ids, ranked)
            n_rows = validate_submission(sub_path, item_ids, test_query_ids)
            log("Submission [{}] validated ({:,} rows) -> {}".format(name, n_rows, sub_path))
            summary["submissions"][name] = str(sub_path)

    summary.update({
        "bm25_only": bm25_metrics,
        "dense_only": dense_metrics,
        "dense2_only": dense2_metrics,
        "best_fusion": best_fusion,
        "best_fusion_metrics": best_fusion_metrics,
        "reranker_cv": reranker_results,
        "best_reranker": best_rr,
        "best_reranker_metrics": best_rr_metrics,
        "feature_ablation": ablation_results,
        "features": all_names,
        "minutes": round((time.time() - t_start) / 60.0, 2),
    })
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not args.smoke:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        payload = {"fusion": best_fusion, "reranker": best_rr, "features": all_names,
                   "k": args.k, "dense_run": args.dense_run}
        if three_way:
            payload["dense_run2"] = args.dense_run2
        with fusion_config_path(args.tag).open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    log("")
    log("=" * 78)
    log("Stage 4 summary (validation, {:,} queries, {:.1f} min)".format(
        len(val), (time.time() - t_start) / 60.0))
    log("=" * 78)
    log("BM25 only          : {}".format(format_metrics(bm25_metrics)))
    log("Bi-encoder only    : {}".format(format_metrics(dense_metrics)))
    if three_way:
        log("Second bi-encoder  : {}".format(format_metrics(dense2_metrics)))
    log("Best fusion        : {}".format(format_metrics(best_fusion_metrics)))
    log("                     {}".format(best_fusion))
    log("Listwise reranker  : {}  ({}, out-of-fold)".format(
        format_metrics(best_rr_metrics), best_rr["name"]))
    log("Candidate recall   : {:.4f}".format(summary["candidate_recall"]))
    log("Outputs -> {}".format(out_dir))


if __name__ == "__main__":
    main()
