#!/usr/bin/env python
"""E1 - ensembling the Stage 8 reranker (rules fixed before the run, see README Stage 8).

Reads the final-set reranker inputs that Stage 8 saved with --dump_feats
(outputs/<dump_tag>/rerank_inputs_mem_full.npz) and fits, on the same 2,000
validation queries and the same 5-fold protocol:

  ref : mlp16, repeats 0-2 (seeds 42, 1042, 2042) - must reproduce K6
  E1  : linear + mlp16, 10 repeats each, raw logits averaged
  E2  : LightGBM LambdaRank, fixed hyper-parameters, 10 repeats
  E3  : linear + mlp16 + E2, equal weights

With --no_lgb only ref and E1 are fitted (no LightGBM needed). --out_prefix
names the output folders (<prefix>_<variant>/) and the report, so that runs on
different Stage 8 inputs do not overwrite each other; --min_gain sets rule 1.

The listwise rerankers give softmax logits, and Stage 9 (inverted softmax P1,
T = 1) reads them as such. LambdaRank scores have another scale, so they are
multiplied by one global factor that gives them the same mean per-query
standard deviation as the K6 reranker on validation.

Every variant writes outputs/e1_<name>/scores_val_mem.npz (same keys as
Stage 8, so compare_val_grids.py and stage9_final.py can read it) and
scores_test_mem_full.npz. The pre-registered gate is printed at the end.
CPU is enough; the listwise rerankers use the GPU when there is one.

Usage (from the repository root):
    python scripts/e1_ensemble.py --smoke
    python scripts/e1_ensemble.py
    # on the final system (K7): second Kaggle submission
    python scripts/e1_ensemble.py --dump_tag memory_k7dump --ref_tag memory_k7 \
        --out_prefix e1k7 --no_lgb --min_gain 0.0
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
from src.dense import get_device  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402
from src.rerank import cross_val_predict, fit_reranker, predict_reranker  # noqa: E402

MIN_GAIN = 0.005       # rule 1: R@10 >= reference + 0.005
MAX_GROUP_DROP = 0.005  # rule 3: seen / unseen may not drop by more than this
LGB_PARAMS = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=15,
                  min_child_samples=50, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                  reg_lambda=1.0, deterministic=True, force_col_wise=True, n_jobs=4,
                  verbose=-1)
SIMPLICITY = ["E1", "E2", "E3"]  # tie-break order of the pre-registration


def log(message: str = "") -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump_tag", default="memory_e1dump",
                   help="Stage 8 tag that was run with --dump_feats")
    p.add_argument("--ref_tag", default="memory_s1k5r2n100_m5",
                   help="Stage 8 tag of the current final system (reference A)")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--rr_epochs", type=int, default=300, help="same as Stage 8")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--out_prefix", default="e1",
                   help="output folders <prefix>_<variant>/ and <prefix>_report.json")
    p.add_argument("--no_lgb", action="store_true",
                   help="skip LightGBM LambdaRank (E2, E3)")
    p.add_argument("--min_gain", type=float, default=MIN_GAIN,
                   help="rule 1: R@10 >= reference + min_gain")
    p.add_argument("--smoke", action="store_true",
                   help="200 val / 300 test queries, 2 repeats, 2 folds, short fits")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def gold_rank(scores, valid, cand, gold, depth: int = 100) -> np.ndarray:
    rows, _, _ = rank_candidates(scores, valid, cand, topk=depth)
    hit = np.asarray(rows) == np.asarray(gold)[:, None]
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, depth + 1)


def summary(rank: np.ndarray, seen: np.ndarray) -> dict:
    out = {}
    for name, mask in (("all", np.ones(len(rank), dtype=bool)), ("seen", seen),
                       ("unseen", ~seen)):
        out[name] = {"r1": float((rank[mask] == 1).mean()),
                     "r10": float((rank[mask] <= 10).mean()),
                     "r50": float((rank[mask] <= 50).mean())}
    return out


def paired(rank_a: np.ndarray, rank_b: np.ndarray, mask: np.ndarray) -> dict:
    ha, hb = rank_a[mask] <= 10, rank_b[mask] <= 10
    gained, lost = int((~ha & hb).sum()), int((ha & ~hb).sum())
    return {"gained": gained, "lost": lost,
            "paired_se": float(np.sqrt(gained + lost) / max(1, int(mask.sum())))}


def per_query_std(scores: np.ndarray, valid: np.ndarray) -> float:
    masked = np.where(valid, scores, np.nan).astype(np.float64)
    return float(np.nanmean(np.nanstd(masked, axis=1)))


def flat_rows(x: np.ndarray, valid: np.ndarray):
    """Valid candidate rows of the queries, query by query (row-major order)."""
    return x[valid], valid.sum(axis=1).astype(np.int64)


def lgb_fit(x, valid, labels, seed: int, params: dict):
    import lightgbm as lgb
    rows, groups = flat_rows(x, valid)
    y = labels[valid].astype(np.int32)
    model = lgb.LGBMRanker(random_state=seed, **params)
    model.fit(rows, y, group=groups)
    return model


def lgb_predict(model, x, valid) -> np.ndarray:
    out = np.zeros(valid.shape, dtype=np.float64)
    out[valid] = model.predict(x[valid])
    return out.astype(np.float32)


def lgb_oof(x, valid, labels, n_folds: int, seed: int, params: dict) -> np.ndarray:
    n = x.shape[0]
    folds = np.array_split(np.random.RandomState(seed).permutation(n), n_folds)
    oof = np.zeros(valid.shape, dtype=np.float32)
    for held in folds:
        train_mask = np.ones(n, dtype=bool)
        train_mask[held] = False
        model = lgb_fit(x[train_mask], valid[train_mask], labels[train_mask], seed, params)
        oof[held] = lgb_predict(model, x[held], valid[held])
    return oof


def save_variant(out_dir: Path, d: dict, val_scores, test_scores) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "scores_val_mem.npz", cand=d["val_cand"],
                        valid=d["val_valid_raw"], scores=val_scores.astype(np.float32),
                        gold=d["gold"], seen=d["seen"])
    np.savez_compressed(out_dir / "scores_test_mem_full.npz", cand=d["test_cand"],
                        valid=d["test_valid_raw"], scores=test_scores.astype(np.float32))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    config.set_seed(args.seed)
    t_start = time.time()
    device = get_device()
    dump_path = config.OUTPUT_DIR / args.dump_tag / "rerank_inputs_mem_full.npz"
    with np.load(dump_path, allow_pickle=False) as data:
        d = {key: data[key] for key in data.files}
    d["val_valid_raw"], d["test_valid_raw"] = d["val_valid"], d["test_valid"]
    names = [str(v) for v in d["names"]]
    k6_hidden = int(d["k6_hidden"])
    lgb_params = dict(LGB_PARAMS)
    folds, repeats, epochs = args.folds, args.repeats, args.rr_epochs
    if args.smoke:
        for key in ("x_val", "val_cand", "val_valid", "val_valid_raw", "target", "gold", "seen"):
            d[key] = d[key][:200]
        for key in ("x_test", "test_cand", "test_valid", "test_valid_raw", "test_query_ids"):
            d[key] = d[key][:300]
        folds, repeats, epochs = 2, 2, 30
        lgb_params["n_estimators"] = 30
    x_val, x_test = d["x_val"], d["x_test"]
    val_valid = d["val_valid"].astype(bool)
    test_valid = d["test_valid"].astype(bool)
    seen = d["seen"].astype(bool)
    gold = np.asarray(d["gold"])
    labels = (d["val_cand"] == gold[:, None]) & val_valid  # (n_val, C)
    n_val, n_cand, n_feat = x_val.shape
    assert x_test.shape[1:] == (n_cand, n_feat), (x_val.shape, x_test.shape)
    assert val_valid.shape == (n_val, n_cand) and test_valid.shape == x_test.shape[:2]
    assert len(names) == n_feat and gold.shape == (n_val,) and seen.shape == (n_val,)
    assert np.isfinite(x_val).all() and np.isfinite(x_test).all(), "non-finite features"
    assert int(labels.sum(axis=1).max()) <= 1, "an item appears twice among the candidates"
    log("Inputs {}: validation {} x {} x {} features, test {} queries; K6 reranker hidden={}; "
        "gold among candidates {:.4f}".format(dump_path, n_val, n_cand, n_feat, x_test.shape[0],
                                               k6_hidden, float(labels.any(axis=1).mean())))
    log("Device for the listwise rerankers: {}".format(device))

    def rank_of(scores):
        return gold_rank(scores, d["val_valid_raw"], d["val_cand"], gold)

    # ---- listwise rerankers (same calls and seeds as Stage 8) -------------- #
    oofs = {"linear": [], "mlp16": []}
    tests = {"linear": [], "mlp16": []}
    for cfg_name, hidden in (("linear", 0), ("mlp16", 16)):
        t0 = time.time()
        for r in range(repeats):
            seed = args.seed + 1000 * r
            oofs[cfg_name].append(np.asarray(cross_val_predict(
                x_val, d["val_valid_raw"], d["target"], n_folds=folds, seed=seed,
                hidden=hidden, epochs=epochs, device=device), dtype=np.float32))
            fitted = fit_reranker(x_val, d["val_valid_raw"], d["target"], hidden=hidden,
                                  epochs=epochs, seed=seed, device=device)
            tests[cfg_name].append(np.asarray(predict_reranker(fitted, x_test), dtype=np.float32))
        per_repeat = [float((rank_of(o) <= 10).mean()) for o in oofs[cfg_name]]
        log("{:<7} R@10 per repeat: {} ({:.1f} min)".format(
            cfg_name, " ".join("{:.4f}".format(v) for v in per_repeat), (time.time() - t0) / 60))

    # ---- LightGBM LambdaRank ------------------------------------------------ #
    lgb_oofs, lgb_tests = [], []
    if not args.no_lgb:
        t0 = time.time()
        for r in range(repeats):
            seed = args.seed + 1000 * r
            lgb_oofs.append(lgb_oof(x_val, val_valid, labels, folds, seed, lgb_params))
            model = lgb_fit(x_val, val_valid, labels, seed, lgb_params)
            lgb_tests.append(lgb_predict(model, x_test, test_valid))
        per_repeat = [float((rank_of(o) <= 10).mean()) for o in lgb_oofs]
        log("lgbm    R@10 per repeat: {} ({:.1f} min)".format(
            " ".join("{:.4f}".format(v) for v in per_repeat), (time.time() - t0) / 60))

    n_ref = min(3, repeats)
    k6_name = "mlp16" if k6_hidden == 16 else "linear"
    ref_val = np.mean(oofs[k6_name][:n_ref], axis=0)
    ref_test = np.mean(tests[k6_name][:n_ref], axis=0)
    lin_val, lin_test = np.mean(oofs["linear"], axis=0), np.mean(tests["linear"], axis=0)
    mlp_val, mlp_test = np.mean(oofs["mlp16"], axis=0), np.mean(tests["mlp16"], axis=0)
    variants = {
        "ref": (ref_val, ref_test),
        "E1": ((lin_val + mlp_val) / 2.0, (lin_test + mlp_test) / 2.0),
    }
    scale = None
    if not args.no_lgb:
        lgb_val, lgb_test = np.mean(lgb_oofs, axis=0), np.mean(lgb_tests, axis=0)
        scale = per_query_std(ref_val, val_valid) / max(per_query_std(lgb_val, val_valid), 1e-12)
        log("LambdaRank scale factor (match the reference per-query std): {:.4f}".format(scale))
        lgb_val, lgb_test = lgb_val * scale, lgb_test * scale
        variants["E2"] = (lgb_val, lgb_test)
        variants["E3"] = ((lin_val + mlp_val + lgb_val) / 3.0,
                          (lin_test + mlp_test + lgb_test) / 3.0)

    # ---- reference A and the sanity check ---------------------------------- #
    with np.load(config.OUTPUT_DIR / args.ref_tag / "scores_val_mem.npz") as data:
        a = {key: data[key] for key in data.files}
    if args.smoke:
        a = {key: value[:200] for key, value in a.items()}
    if not (np.array_equal(a["gold"], gold) and np.array_equal(a["cand"], d["val_cand"])):
        raise ValueError("the reference grid holds other queries or candidates")
    rank_a = gold_rank(a["scores"], a["valid"], a["cand"], a["gold"])
    sum_a = summary(rank_a, seen)
    rank_ref = rank_of(ref_val)
    log("")
    log("Sanity: re-fit K6 reranker ({}, {} repeats) vs stored {}: max |score diff| {:.2e}, "
        "R@10 {:.4f} vs {:.4f}, top-10 hit differs on {} queries".format(
            k6_name, n_ref, args.ref_tag, float(np.abs(ref_val - a["scores"]).max()),
            float((rank_ref <= 10).mean()), sum_a["all"]["r10"],
            int(((rank_ref <= 10) != (rank_a <= 10)).sum())))

    # ---- gate ---------------------------------------------------------------- #
    out_root = config.OUTPUT_DIR
    report = {"reference": {"tag": args.ref_tag, **sum_a}, "dump_tag": args.dump_tag,
              "variants": {}, "lgb_params": None if args.no_lgb else lgb_params,
              "lgb_scale": scale, "repeats": repeats, "folds": folds,
              "min_gain": args.min_gain, "smoke": bool(args.smoke)}
    log("")
    log("{:<4} | {:>7} {:>7} {:>7} | {:>8} {:>8} | {:>11} {:>7} | rule1 rule2 rule3".format(
        "", "R@1", "R@10", "R@50", "seen", "unseen", "+gain/-lost", "se"))
    passed = []
    threshold = sum_a["all"]["r10"] + args.min_gain
    for name, (val_scores, test_scores) in variants.items():
        rank_b = rank_of(val_scores)
        s = summary(rank_b, seen)
        pr = paired(rank_a, rank_b, np.ones(n_val, dtype=bool))
        rule1 = s["all"]["r10"] >= threshold - 1e-9
        rule2 = pr["gained"] > pr["lost"]
        rule3 = all(s[g]["r10"] >= sum_a[g]["r10"] - MAX_GROUP_DROP - 1e-9
                    for g in ("seen", "unseen"))
        entry = dict(s, paired=pr, seen_paired=paired(rank_a, rank_b, seen),
                     unseen_paired=paired(rank_a, rank_b, ~seen),
                     rule1=bool(rule1), rule2=bool(rule2), rule3=bool(rule3))
        report["variants"][name] = entry
        log("{:<4} | {:>7.4f} {:>7.4f} {:>7.4f} | {:>8.4f} {:>8.4f} | {:>11} {:>7.4f} | "
            "{:>5} {:>5} {:>5}".format(
                name, s["all"]["r1"], s["all"]["r10"], s["all"]["r50"], s["seen"]["r10"],
                s["unseen"]["r10"], "+{}/-{}".format(pr["gained"], pr["lost"]),
                pr["paired_se"], "ok" if rule1 else "no", "ok" if rule2 else "no",
                "ok" if rule3 else "no"))
        tag = args.out_prefix + ("_smoke_{}" if args.smoke else "_{}")
        save_variant(out_root / tag.format(name.lower()), d, val_scores, test_scores)
        if name != "ref" and rule1 and rule2 and rule3:
            passed.append(name)
    log("Reference A ({}): R@10 {:.4f}, seen {:.4f}, unseen {:.4f}; rule 1 threshold {:.4f}".format(
        args.ref_tag, sum_a["all"]["r10"], sum_a["seen"]["r10"], sum_a["unseen"]["r10"],
        threshold))
    if passed:
        top = max(report["variants"][n]["all"]["r10"] for n in passed)
        close = [n for n in passed if report["variants"][n]["all"]["r10"] >= top - 0.001 + 1e-12]
        chosen = sorted(close, key=SIMPLICITY.index)[0]
        log("E1 gate: PASS -> selected {} (outputs/{}_{}/)".format(
            chosen, args.out_prefix, chosen.lower()))
    else:
        chosen = None
        log("E1 gate: STOP -> no variant passes; the reference system stays")
    report["selected"] = chosen
    report["minutes"] = round((time.time() - t_start) / 60.0, 2)
    out = out_root / (args.out_prefix + ("_smoke_report.json" if args.smoke else "_report.json"))
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("Report written to {} ({:.1f} min)".format(out, report["minutes"]))


if __name__ == "__main__":
    main()
