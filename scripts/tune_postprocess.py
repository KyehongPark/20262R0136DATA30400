#!/usr/bin/env python
"""Tune and check the one-to-one post-processing of the final scores (P1).

The corrections in src/postprocess.py compare the queries of a set with each
other, so their effect depends on which queries share the catalog. Two labeled
measurements are reported for every setting, both on the 2,000 validation
queries of the Stage 8 simulation grid:

  alone   the correction is run on the validation queries only. Their gold
          items are all different, so the one-to-one assumption holds by
          construction, but 2,000 queries collide far less often than 19,858.
  pool    the validation grid and the test grid are stacked into one set of
          21,858 queries, the correction is run on the whole set and Recall is
          read on the validation rows. No test label exists or is used.

The pool looked like the more realistic setting, but it breaks the assumption
it is supposed to test. A validation gold item is a training item; training
items can be test answers, and the test grid was scored with the reviews of
that very item in the memory. Such a test query claims the item with good
reason and with high confidence, and the validation query is penalized for a
rival that the real test set does not contain. Section 2 measures how much of
the pool result comes from those test claims. Parameters are therefore selected
on 'alone' by default (--select_on).

Outputs:
  outputs/postprocess/tune_report.json       every number printed below
  outputs/submissions/<hybrid_tag>_<variant>_<method>/<STUDENT_ID>_final.csv
      test submission of each method; the correction is run on the test
      queries alone, exactly as scripts/stage9_final.py --postprocess does
  configs/postprocess_best.json              selected parameters per method,
      written only with --write_config. The committed file holds the setting of
      the final submission (inverted softmax, T = 1, strength = 1); a plain
      re-run of this script on another score grid does not change it.

Usage (from the repository root):
    python scripts/tune_postprocess.py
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

from src import config  # noqa: E402
from src.data import build_item_index, load_catalog, load_test  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402
from src.postprocess import (  # noqa: E402
    PARAMS_PATH,
    candidate_log_probs,
    capped_sinkhorn,
    inverted_softmax,
)
from src.submit import validate_submission, write_submission  # noqa: E402

METHODS = {"inverted_softmax": inverted_softmax, "capped_sinkhorn": capped_sinkhorn}
# Mild settings first: ties in validation Recall@10 go to the earlier entry.
GRID = {
    "inverted_softmax": [{"temperature": t, "strength": s}
                         for t in (1.0, 2.0, 0.5) for s in (0.25, 0.5, 1.0, 2.0)],
    "capped_sinkhorn": [{"temperature": t, "iters": k}
                        for t in (1.0, 2.0, 0.5) for k in (3, 20)],
}
# Setting used for the breakdown of Section 2 (p(i | q) * P(q | i), no tuning).
REFERENCE = ("inverted_softmax", {"temperature": 1.0, "strength": 1.0})
CLAIM_BINS = (("< 0.1", 0.0, 0.1), ("0.1 - 0.5", 0.1, 0.5), (">= 0.5", 0.5, 1.01))


def log(message: str = "") -> None:
    print(message, flush=True)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


# --------------------------------------------------------------------------- #
# Grids
# --------------------------------------------------------------------------- #
def load_grid(path: Path) -> dict:
    with np.load(path) as data:
        grid = {key: data[key] for key in data.files}
    grid["valid"] = grid["valid"].astype(bool)
    assert grid["cand"].shape == grid["valid"].shape == grid["scores"].shape, \
        (path, grid["cand"].shape, grid["valid"].shape, grid["scores"].shape)
    assert int(grid["valid"].sum(axis=1).min()) >= config.TOP_K, \
        "{}: a query has fewer than {} candidates".format(path, config.TOP_K)
    return grid


def pad_width(x: np.ndarray, width: int, fill) -> np.ndarray:
    if x.shape[1] == width:
        return x
    out = np.full((x.shape[0], width), fill, dtype=x.dtype)
    out[:, :x.shape[1]] = x
    return out


def stack_grids(a: dict, b: dict):
    """Rows of ``a`` followed by rows of ``b`` as one (cand, valid, scores) grid."""
    width = max(a["cand"].shape[1], b["cand"].shape[1])
    parts = []
    for key, fill in (("cand", 0), ("valid", False), ("scores", 0.0)):
        parts.append(np.concatenate([pad_width(a[key], width, fill),
                                     pad_width(b[key], width, fill)], axis=0))
    return tuple(parts)


def candidate_probs(grid: dict, temperature: float = 1.0) -> np.ndarray:
    """p(q, .) of every query over its candidates, 0 on padding, (n, C)."""
    log_p = candidate_log_probs(grid["scores"], grid["valid"], temperature)
    return np.where(grid["valid"], np.exp(log_p), 0.0)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def corrected(method: str, cand, valid, scores, n_items: int, params: dict) -> np.ndarray:
    # float32 like src.postprocess.apply_postprocess, so Stage 9 ranks identically.
    return METHODS[method](cand, valid, scores, n_items, **params).astype(np.float32)


def top_rows(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray) -> np.ndarray:
    rows, _, _ = rank_candidates(scores, valid, cand, topk=config.TOP_K)
    return rows.astype(np.int64)


def hit_flags(rows: np.ndarray, gold: np.ndarray):
    """(gold is first, gold is in the top 10), both (n,) bool."""
    hit = rows == np.asarray(gold)[:, None]
    return hit[:, 0], hit.any(axis=1)


def paired(base_hit: np.ndarray, new_hit: np.ndarray):
    """(gained, lost, paired standard error of the change in the hit rate)."""
    gained = int((~base_hit & new_hit).sum())
    lost = int((base_hit & ~new_hit).sum())
    return gained, lost, float(np.sqrt(gained + lost) / len(base_hit))


def collision_stats(rows: np.ndarray, n_items: int) -> dict:
    """How crowded are the predictions? Needs no labels.

    forced_top1_errors: if every item answers at most one query, an item that
    is first for k queries makes at least k - 1 of them wrong at rank 1.
    """
    top1 = rows[:, 0]
    first = np.bincount(top1, minlength=n_items)
    listed = np.bincount(rows.ravel(), minlength=n_items)
    return {
        "queries_sharing_top1": float((first[top1] >= 2).mean()),
        "forced_top1_errors": float(np.maximum(first - 1, 0).sum() / len(top1)),
        "max_top1_count": int(first.max()),
        "max_top10_count": int(listed.max()),
        "distinct_top1_items": int((first > 0).sum()),
    }


def log_collisions(label: str, stats: dict) -> None:
    log("  {:<40} share top-1 with another query {:>6.2%} | forced top-1 errors {:>6.2%} | "
        "distinct top-1 items {:>6,} | max top-1 {:>3} | max top-10 {:>3}".format(
            label, stats["queries_sharing_top1"], stats["forced_top1_errors"],
            stats["distinct_top1_items"], stats["max_top1_count"], stats["max_top10_count"]))


def describe(params: dict) -> str:
    short = {"temperature": "T", "strength": "strength", "iters": "iters"}
    return ", ".join("{}={:g}".format(short.get(key, key), value)
                     for key, value in params.items())


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="mem_full", choices=["mem_full", "mem_matched"],
                        help="Stage 8 test grid to correct")
    parser.add_argument("--select_on", default="alone", choices=["alone", "pool"],
                        help="validation measurement used to pick the parameters")
    parser.add_argument("--memory_tag", default="memory", help="Stage 8 output folder")
    parser.add_argument("--hybrid_tag", default="hybrid", help="prefix of the submission folders")
    parser.add_argument("--write_config", action="store_true",
                        help="store the selected parameters in configs/postprocess_best.json")
    parser.add_argument("--val_npz", default=None,
                        help="validation grid (default: outputs/<memory_tag>/scores_val_mem.npz)")
    parser.add_argument("--test_npz", default=None,
                        help="test grid (default: outputs/<memory_tag>/scores_test_<variant>.npz)")
    parser.add_argument("--no_submission", action="store_true",
                        help="only report, do not write test submissions")
    parser.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    parser.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    memory_dir = base_out / args.memory_tag
    val_path = Path(args.val_npz) if args.val_npz else memory_dir / "scores_val_mem.npz"
    test_path = Path(args.test_npz) if args.test_npz \
        else memory_dir / "scores_test_{}.npz".format(args.variant)
    for path in (val_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                "{} not found. Both grids are written by scripts/stage8_memory.py; if only "
                "the validation grid is missing, Stage 8 was run before it saved that file "
                "and has to be run once more.".format(path))

    catalog = load_catalog(data_dir)
    test = load_test(data_dir)
    item_ids, _ = build_item_index(catalog)
    n_items = len(item_ids)
    test_query_ids = [inst["query_id"] for inst in test]

    val = load_grid(val_path)
    tst = load_grid(test_path)
    assert "gold" in val, "{} has no gold column".format(val_path)
    gold = np.asarray(val["gold"]).astype(np.int64)
    n_val, n_test = val["cand"].shape[0], tst["cand"].shape[0]
    assert n_test == len(test) == config.N_TEST, "test grid does not cover the test set"
    assert len(gold) == n_val
    pool_cand, pool_valid, pool_scores = stack_grids(val, tst)
    log("Validation grid: {} ({:,} x {})".format(val_path, n_val, val["cand"].shape[1]))
    log("Test grid:       {} ({:,} x {})".format(test_path, n_test, tst["cand"].shape[1]))
    log("Pool:            {:,} queries, {:,} catalog items".format(n_val + n_test, n_items))

    def validation_hits(method: str, params: dict):
        """Top-1 / top-10 hits of the validation queries: (alone, pool)."""
        alone = corrected(method, val["cand"], val["valid"], val["scores"], n_items, params)
        alone_hits = hit_flags(top_rows(val["cand"], val["valid"], alone), gold)
        pooled = corrected(method, pool_cand, pool_valid, pool_scores, n_items, params)[:n_val]
        pool_hits = hit_flags(top_rows(pool_cand[:n_val], pool_valid[:n_val], pooled), gold)
        return alone_hits, pool_hits

    # ----------------------------------------------------------------------- #
    section("1. Validation Recall@10: correction run on validation alone vs on the pool")
    base_val_rows = top_rows(val["cand"], val["valid"], val["scores"])
    base_r1, base_r10 = hit_flags(base_val_rows, gold)
    log("no correction: R@1={:.4f}  R@10={:.4f}".format(base_r1.mean(), base_r10.mean()))
    log("")
    log("  +gained/-lost = validation queries whose gold item enters / leaves the top 10;")
    log("  se = sqrt(gained + lost) / n, the paired standard error of the change.")
    log("")
    log("  {:<17} {:<22} | {:>6} {:>8} {:>9} {:>7} | {:>6} {:>8} {:>9} {:>7}".format(
        "method", "parameters", "alone", "change", "+g/-l", "se", "pool", "change", "+g/-l", "se"))
    table = []
    for method, settings in GRID.items():
        for order, params in enumerate(settings):
            (a_r1, a_r10), (p_r1, p_r10) = validation_hits(method, params)
            a_gain, a_lost, a_se = paired(base_r10, a_r10)
            p_gain, p_lost, p_se = paired(base_r10, p_r10)
            row = {
                "method": method, "order": order, "params": params,
                "alone_r1": float(a_r1.mean()), "alone_r10": float(a_r10.mean()),
                "alone_change": float(a_r10.mean() - base_r10.mean()),
                "alone_gained": a_gain, "alone_lost": a_lost, "alone_se": a_se,
                "pool_r1": float(p_r1.mean()), "pool_r10": float(p_r10.mean()),
                "pool_change": float(p_r10.mean() - base_r10.mean()),
                "pool_gained": p_gain, "pool_lost": p_lost, "pool_se": p_se,
            }
            table.append(row)
            log("  {:<17} {:<22} | {:>6.4f} {:>+8.4f} {:>9} {:>7.4f} | "
                "{:>6.4f} {:>+8.4f} {:>9} {:>7.4f}".format(
                    method, describe(params),
                    row["alone_r10"], row["alone_change"],
                    "+{}/-{}".format(a_gain, a_lost), a_se,
                    row["pool_r10"], row["pool_change"],
                    "+{}/-{}".format(p_gain, p_lost), p_se))
        log("")

    key = args.select_on
    best = {}
    for method in GRID:
        rows = [row for row in table if row["method"] == method]
        best[method] = max(rows, key=lambda r: (r[key + "_r10"], r[key + "_r1"], -r["order"]))
        b = best[method]
        verdict = "above 2 se" if b[key + "_change"] > 2.0 * b[key + "_se"] \
            else "within 2 se (noise level)"
        log("best {:<17} {:<22} {} R@10 {:.4f} ({:+.4f}, {})".format(
            method, describe(b["params"]), key, b[key + "_r10"], b[key + "_change"], verdict))
    log("Selected on '{}'. The best setting is picked on the same 2,000 queries, so its gain "
        "is optimistic.".format(key))

    # ----------------------------------------------------------------------- #
    section("2. Test queries that claim a validation gold item")
    # How far can a claim be trusted? Precision of the top-1 item by its probability.
    p_val = candidate_probs(val)
    top1_p = p_val.max(axis=1)
    log("Validation, no correction: is a confident top-1 item correct? (T=1)")
    log("  {:<12} {:>7} {:>13}".format("top-1 prob.", "queries", "precision@1"))
    calibration = []
    for label, lo, hi in CLAIM_BINS:
        mask = (top1_p >= lo) & (top1_p < hi)
        prec = float(base_r1[mask].mean()) if mask.any() else float("nan")
        calibration.append({"bin": label, "n": int(mask.sum()), "precision@1": prec})
        log("  {:<12} {:>7,} {:>13.4f}".format(label, int(mask.sum()), prec))

    # Strongest probability any test query gives to each catalog item.
    rows_test = np.where(tst["valid"], tst["cand"], 0).astype(np.int64)
    claim = np.zeros(n_items, dtype=np.float64)
    np.maximum.at(claim, rows_test.ravel(), candidate_probs(tst).ravel())
    gold_claim = claim[gold]

    ref_method, ref_params = REFERENCE
    (_, ref_alone), (_, ref_pool) = validation_hits(ref_method, ref_params)
    log("")
    log("Validation queries grouped by the strongest claim of a test query on their gold item")
    log("(correction: {} with {}):".format(ref_method, describe(ref_params)))
    log("  {:<12} {:>7} {:>7} | {:>10} {:>13} {:>12}".format(
        "test claim", "queries", "share", "R@10 none", "alone change", "pool change"))
    claim_groups = []
    for label, lo, hi in CLAIM_BINS:
        mask = (gold_claim >= lo) & (gold_claim < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        group = {
            "bin": label, "n": n, "share": n / float(n_val),
            "r10_none": float(base_r10[mask].mean()),
            "alone_change": float(ref_alone[mask].mean() - base_r10[mask].mean()),
            "pool_change": float(ref_pool[mask].mean() - base_r10[mask].mean()),
        }
        claim_groups.append(group)
        log("  {:<12} {:>7,} {:>7.2%} | {:>10.4f} {:>+13.4f} {:>+12.4f}".format(
            label, n, group["share"], group["r10_none"], group["alone_change"],
            group["pool_change"]))
    log("A strong claim on a validation gold item comes from a test query that either shares")
    log("the gold item (possible only because the item is a training item) or is confidently")
    log("wrong. The precision table above says how often the second case happens.")

    # ----------------------------------------------------------------------- #
    section("3. Test predictions: crowding before and after (no labels involved)")
    base_test_rows = top_rows(tst["cand"], tst["valid"], tst["scores"])
    stats = {"none": collision_stats(base_test_rows, n_items)}
    log_collisions("no correction", stats["none"])
    report_test = {}
    for method in GRID:
        params = best[method]["params"]
        new_scores = corrected(method, tst["cand"], tst["valid"], tst["scores"], n_items, params)
        rows = top_rows(tst["cand"], tst["valid"], new_scores)
        stats[method] = collision_stats(rows, n_items)
        log_collisions("{} ({})".format(method, describe(params)), stats[method])
        kept = (rows[:, :, None] == base_test_rows[:, None, :]).any(axis=2).sum(axis=1)
        report_test[method] = {
            "params": params,
            "top1_changed": float((rows[:, 0] != base_test_rows[:, 0]).mean()),
            "top10_set_changed": float((kept < config.TOP_K).mean()),
            "mean_items_kept_in_top10": float(kept.mean()),
        }
        log("      top-1 changed for {:.2%} of the test queries | top-10 set changed for {:.2%} | "
            "{:.2f} of 10 items kept on average".format(
                report_test[method]["top1_changed"], report_test[method]["top10_set_changed"],
                report_test[method]["mean_items_kept_in_top10"]))
        if not args.no_submission:
            ranked = [[item_ids[int(d)] for d in row] for row in rows]
            out_path = base_out / "submissions" \
                / "{}_{}_{}".format(args.hybrid_tag, args.variant, method) \
                / "{}_final.csv".format(config.STUDENT_ID)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_submission(out_path, test_query_ids, ranked)
            n_rows = validate_submission(out_path, item_ids, test_query_ids)
            report_test[method]["submission"] = str(out_path)
            log("      submission validated ({:,} rows) -> {}".format(n_rows, out_path))

    # ----------------------------------------------------------------------- #
    if args.write_config:
        PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        selected = {
            "variant": args.variant,
            "selected_on": "validation Recall@10, correction run on: {}".format(key),
            "validation_recall@10_no_correction": float(base_r10.mean()),
        }
        for method in GRID:
            selected[method] = dict(best[method]["params"])
            selected[method + "_validation_recall@10"] = best[method][key + "_r10"]
        PARAMS_PATH.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")

    report_dir = base_out / "postprocess"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "val_grid": str(val_path), "test_grid": str(test_path), "select_on": key,
        "validation_no_correction": {"R@1": float(base_r1.mean()), "R@10": float(base_r10.mean())},
        "validation_table": table, "best": best,
        "top1_calibration": calibration, "claims_on_validation_gold": claim_groups,
        "test_crowding": stats, "test_changes": report_test,
    }
    (report_dir / "tune_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                 encoding="utf-8")
    log("")
    if args.write_config:
        log("Selected parameters -> {}".format(PARAMS_PATH))
    else:
        log("configs/postprocess_best.json left as it is (use --write_config to replace it).")
    log("Full report         -> {}".format(report_dir / "tune_report.json"))
    log("Done in {:.1f} s.".format(time.time() - t_start))


if __name__ == "__main__":
    main()
