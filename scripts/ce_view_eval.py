#!/usr/bin/env python
"""Validation check before the test scoring: does adding cross-encoder runs help?

Compares the current ensemble (--base_runs) with the ensemble that also holds
--new_runs, on the 2,000 validation queries and their fused top-50. Every run
is a ce_val.npz of outputs/crossencoder/<run>/ for the same candidate rows;
an ensemble is the mean of its runs, combined exactly like
scripts/ce_average_runs.py (--how raw for views of one model, --how scaled
for different models).

  1. Cross-encoder order alone inside the top-50: R@1, R@10, MRR, and the
     validation queries gained / lost at R@10 against the base ensemble.
  2. The Stage 6 "base+ce" listwise reranker (retrieval + cross-encoder
     features, 5-fold CV x 3 repeats, out-of-fold) for base, new and base+new.
     It holds no memory feature, so the Stage 8 simulation does not affect it.

Decision rules, fixed before the run:
  ADD      go on to the test scoring with base+new if it raises the best
           base+ce reranker R@10 (mean over the repeats) by at least 0.005
           over base AND, on the scores averaged over the repeats, gains more
           validation queries than it loses.
  REPLACE  only checked when ADD fails: use new instead of base if new alone
           passes the same two conditions AND its cross-encoder order alone
           has a higher R@10 than base (a better reranker number without a
           better cross-encoder is treated as selection noise).

Usage (from the repository root):
    python scripts/ce_view_eval.py --base_runs k1 --new_runs k1_tail                  # K2
    python scripts/ce_view_eval.py --base_runs k1,k1_tail --new_runs k3,k3_tail \\
        --how scaled                                                                  # K3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from scripts.ce_average_runs import CE_ROOT, run_scales  # noqa: E402
from scripts.stage4_hybrid import evaluate_scores  # noqa: E402
from scripts.stage6_crossencoder import (  # noqa: E402
    CE_FEATURES,
    RERANKER_CONFIGS,
    ce_feature_pack,
    load_ce_scores,
    load_context,
    to_grid,
)
from src import config  # noqa: E402
from src.dense import get_device  # noqa: E402
from src.evalu import format_metrics  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402
from src.rerank import (  # noqa: E402
    build_features,
    cross_val_predict,
    gold_columns,
    retrieval_feature_names,
    stack_features,
)

MIN_GAIN = 0.005


def log(message: str = "") -> None:
    print(message, flush=True)


def ce_only(scores: np.ndarray, rows: np.ndarray, gold: np.ndarray) -> dict:
    """Cross-encoder order inside the scored top-N: hits and reciprocal ranks."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(rows, order, axis=1)
    hit = ranked == gold[:, None]
    found = hit.any(axis=1)
    rank = np.where(found, hit.argmax(axis=1) + 1, 0)
    return {"top1": ranked[:, 0], "hit1": rank == 1, "hit10": found & (rank <= 10),
            "rr": np.where(found, 1.0 / np.maximum(rank, 1), 0.0)}


def top10_hits(scores, raw, gold) -> np.ndarray:
    rows, _, _ = rank_candidates(scores, raw["valid"], raw["cand"], topk=config.TOP_K)
    return (np.asarray(rows) == gold[:, None]).any(axis=1)


def paired(a: np.ndarray, b: np.ndarray) -> tuple:
    gained, lost = int((~a & b).sum()), int((a & ~b).sum())
    return gained, lost, float(np.sqrt(gained + lost) / len(a))


def split_runs(text: str):
    return [r.strip() for r in text.split(",") if r.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_runs", default="k1", help="current ensemble (comma-separated)")
    parser.add_argument("--new_runs", default="k1_tail", help="runs to add (comma-separated)")
    parser.add_argument("--how", default="raw", choices=["raw", "scaled"])
    parser.add_argument("--hybrid_tag", default="hybrid3")
    parser.add_argument("--dense_run", default="main")
    parser.add_argument("--dense_run2", default="contriever")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--rerank_n", type=int, default=50)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv_repeats", type=int, default=3)
    parser.add_argument("--rr_epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    config.set_seed(args.seed)
    t_start = time.time()
    device = get_device()
    base_runs, new_runs = split_runs(args.base_runs), split_runs(args.new_runs)
    if not base_runs or not new_runs or set(base_runs) & set(new_runs):
        raise SystemExit("--base_runs and --new_runs must be non-empty and disjoint")

    ctx_args = SimpleNamespace(data_dir=args.data_dir, hybrid_tag=args.hybrid_tag, k=args.k,
                               dense_run=args.dense_run, dense_run2=args.dense_run2,
                               rerank_n=args.rerank_n, smoke=False, micro_batch=1, accum=1)
    ctx = load_context(ctx_args, config.OUTPUT_DIR)
    rows, gold, raw_val = ctx.top_val, np.asarray(ctx.val_gold), ctx.raw_val

    scales = run_scales(base_runs + new_runs, args.how)
    single = {}
    for run in base_runs + new_runs:
        path = CE_ROOT / run / "ce_val.npz"
        s = load_ce_scores(path, rows)
        if s is None or s.shape[1] < args.rerank_n:
            raise FileNotFoundError("{} does not hold scores for the same validation top-{} "
                                    "(different candidates or run).".format(path, args.rerank_n))
        single[run] = s[:, :args.rerank_n].astype(np.float64) / scales[run]
    combos = {
        "base": np.mean([single[r] for r in base_runs], axis=0),
        "new": np.mean([single[r] for r in new_runs], axis=0),
        "base+new": np.mean([single[r] for r in base_runs + new_runs], axis=0),
    }
    log("base = {} | new = {} | combined as {}{}".format(
        "+".join(base_runs), "+".join(new_runs), args.how,
        "" if args.how == "raw" else " (scales: {})".format(
            ", ".join("{} {:.3f}".format(r, s) for r, s in scales.items()))))

    # ------------------------------------------------------------------ #
    log("=" * 78)
    log("1. Cross-encoder order alone, validation top-{} ({:,} queries)".format(
        args.rerank_n, len(gold)))
    log("=" * 78)
    log("  ceiling (gold inside the top-{}): {:.4f}".format(
        args.rerank_n, float((rows == gold[:, None]).any(axis=1).mean())))
    only = {name: ce_only(s, rows, gold) for name, s in {**single, **combos}.items()}
    log("  same CE top-1 for base and new: {:.1%} of queries".format(
        float((only["base"]["top1"] == only["new"]["top1"]).mean())))
    report = {"base_runs": base_runs, "new_runs": new_runs, "how": args.how, "scales": scales,
              "ce_only": {}, "reranker": {}}
    for name in list(single) + list(combos):
        o = only[name]
        g, l, se = paired(only["base"]["hit10"], o["hit10"])
        report["ce_only"][name] = {"r1": float(o["hit1"].mean()), "r10": float(o["hit10"].mean()),
                                   "mrr": float(o["rr"].mean()), "gained": g, "lost": l, "se": se}
        log("  {:<10} R@1 {:.4f}  R@10 {:.4f}  MRR {:.4f}  | vs base: +{} / -{} (se {:.4f})".format(
            name, o["hit1"].mean(), o["hit10"].mean(), o["rr"].mean(), g, l, se))

    # ------------------------------------------------------------------ #
    log("")
    log("=" * 78)
    log("2. base+ce listwise reranker ({}-fold CV x {} repeats, out-of-fold)".format(
        args.folds, args.cv_repeats))
    log("=" * 78)
    target = gold_columns(raw_val["cand"], raw_val["valid"], gold)
    base_feats = build_features(raw_val, args.k)
    names = retrieval_feature_names(raw_val) + CE_FEATURES
    topk = min(100, args.k)
    best, averaged_hits = {}, {}
    for combo, scores in combos.items():
        grid, scored = to_grid(raw_val["cand"], raw_val["valid"], rows, scores.astype(np.float32))
        pack = ce_feature_pack(grid, scored, ctx.base_val)
        feats = dict(base_feats)
        feats.update({name: pack[name] for name in CE_FEATURES})
        x = stack_features(feats, names)
        assert np.isfinite(x).all(), "non-finite features"
        for cfg_name, hidden in RERANKER_CONFIGS:
            oofs, r10s = [], []
            for r in range(args.cv_repeats):
                oof = cross_val_predict(x, raw_val["valid"], target, n_folds=args.folds,
                                        seed=args.seed + 1000 * r, hidden=hidden,
                                        epochs=args.rr_epochs, device=device)
                oofs.append(oof)
                r10s.append(float(top10_hits(oof, raw_val, gold).mean()))
            averaged = np.mean(oofs, axis=0)
            hits = top10_hits(averaged, raw_val, gold)
            metrics, _, _, _ = evaluate_scores(averaged, raw_val, gold, ctx.n_items, topk)
            key = "{}/{}".format(combo, cfg_name)
            report["reranker"][key] = {"r10_per_repeat": r10s, "r10_mean": float(np.mean(r10s)),
                                       "r10_averaged_scores": float(hits.mean())}
            log("  {:<16} R@10 per repeat {} | mean {:.4f} | averaged scores: {}".format(
                key, " ".join("{:.4f}".format(v) for v in r10s), np.mean(r10s),
                format_metrics(metrics)))
            if combo not in best or np.mean(r10s) > best[combo]["r10_mean"]:
                best[combo] = {"config": cfg_name, "r10_mean": float(np.mean(r10s))}
                averaged_hits[combo] = hits

    # ------------------------------------------------------------------ #
    gain = best["base+new"]["r10_mean"] - best["base"]["r10_mean"]
    g, l, se = paired(averaged_hits["base"], averaged_hits["base+new"])
    passed = gain >= MIN_GAIN and g > l
    log("")
    log("best base: {} R@10 {:.4f} | best new: {} {:.4f} | best base+new: {} {:.4f}".format(
        best["base"]["config"], best["base"]["r10_mean"], best["new"]["config"],
        best["new"]["r10_mean"], best["base+new"]["config"], best["base+new"]["r10_mean"]))
    log("base+new vs base: R@10 {:+.4f} (rule: >= +{:.3f}) | averaged scores +{} / -{} queries "
        "(paired se {:.4f})".format(gain, MIN_GAIN, g, l, se))
    gain_r = best["new"]["r10_mean"] - best["base"]["r10_mean"]
    g_r, l_r, se_r = paired(averaged_hits["base"], averaged_hits["new"])
    ce_new, ce_base = report["ce_only"]["new"]["r10"], report["ce_only"]["base"]["r10"]
    replace = (not passed) and gain_r >= MIN_GAIN and g_r > l_r and ce_new > ce_base
    log("new alone vs base: R@10 {:+.4f} | averaged scores +{} / -{} (paired se {:.4f}) | "
        "CE-only R@10 {:.4f} vs {:.4f}".format(gain_r, g_r, l_r, se_r, ce_new, ce_base))
    if passed:
        decision = "ADD - score the test queries with the new runs and use base+new"
    elif replace:
        decision = "REPLACE - score the test queries with the new runs and use them instead of base"
    else:
        decision = "STOP - the new runs do not help enough; skip the test scoring"
    log("DECISION: {}".format(decision))
    report.update({"best": best, "gain": gain, "paired_gained": g, "paired_lost": l,
                   "paired_se": se, "pass": passed, "replace": replace,
                   "replace_gain": gain_r, "decision": decision.split(" ")[0],
                   "minutes": round((time.time() - t_start) / 60.0, 2)})
    out = CE_ROOT / "eval_{}__plus__{}.json".format("+".join(base_runs), "+".join(new_runs))
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("Report written to {} ({:.1f} min)".format(out, (time.time() - t_start) / 60.0))


if __name__ == "__main__":
    main()
