#!/usr/bin/env python
"""Stage 7 - diagnostics of two test-set assumptions.

NOTHING is applied here: no submission is written and no model output is
changed. The script only measures, with the provided files and our own
predictions, whether two assumptions are plausible and how much they could be
worth, so that the decision to use them can be taken on evidence (and cleared
with the course staff first).

Hypothesis (i)  : the gold items of the test queries are disjoint from the
                  20,000 items that are gold items in train_gold.json.
Hypothesis (ii) : every catalog item is the gold item of at most one test
                  query (in train_gold.json every item appears exactly once).

Part A - evidence for (i): where do top-1 predictions land?
    For reference queries with known gold items (always train items):
        a = P(top-1 is a train item)
        b = P(top-1 is a train item and is NOT the gold item)
    For the test queries: f = P(top-1 is a train item).
    If test gold items are never train items, f should be close to b.
    If they were train items like the reference queries, f would be close to a.
    pi = (f - b) / (a - b) estimates the share of test queries whose gold
    item is a train item.
Part B - evidence for (ii): how often do two queries share the same top-1 item?
    Train queries (one query per item by construction) versus test queries,
    with the label-free BM25 ranker and a similar number of queries.
Part C - simulations on labeled queries of what the assumptions could be worth:
    (i)  removing the known training items from the candidates of the
         validation queries (their gold items are not among those items);
    (ii) one-to-one aware re-scoring across queries (column normalization and
         capped Sinkhorn).

Usage (from the repository root):
    python scripts/stage7_diagnose.py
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
from src.data import (  # noqa: E402
    build_item_index,
    gold_indices,
    load_catalog,
    load_test,
    load_train,
    make_split,
)

FRACTIONS = (0.1, 0.3, 0.6, 1.0)  # confidence bins: top 10%, next 20%, next 30%, rest
BM25_TEMPERATURES = (0.03, 0.05, 0.1, 0.2)  # on min-max normalized scores
SYSTEM_TEMPERATURES = (0.5, 1.0, 2.0)  # on reranker logits


def log(message: str = "") -> None:
    print(message, flush=True)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def margin(scores: np.ndarray, relative: bool) -> np.ndarray:
    """Confidence of a ranked list (n, K): gap between the best two scores."""
    gap = scores[:, 0].astype(np.float64) - scores[:, 1].astype(np.float64)
    if relative:  # BM25 scores grow with the query length
        gap = gap / np.maximum(np.abs(scores[:, 0].astype(np.float64)), 1e-9)
    return gap


def quantile_bins(conf: np.ndarray):
    """[('all', mask), ('0-10%', mask), ...] from most to least confident."""
    n = len(conf)
    order = np.argsort(-conf, kind="stable")
    bins = [("all", np.ones(n, dtype=bool))]
    start, prev = 0, 0.0
    for frac in FRACTIONS:
        end = int(round(frac * n))
        mask = np.zeros(n, dtype=bool)
        mask[order[start:end]] = True
        bins.append(("{:.0f}-{:.0f}%".format(100 * prev, 100 * frac), mask))
        start, prev = end, frac
    return bins


def recall_at(top: np.ndarray, gold: np.ndarray, ks=(1, 10)) -> dict:
    hit = top == np.asarray(gold)[:, None]
    return {"R@{}".format(k): float(hit[:, :k].any(axis=1).mean()) for k in ks}


def rank_lists(cand: np.ndarray, score: np.ndarray, valid: np.ndarray, topk: int = 10) -> np.ndarray:
    """Top-k catalog rows of each query by score among the valid slots (-1 = none)."""
    masked = np.where(valid, score, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")[:, :topk]
    top = np.take_along_axis(cand, order, axis=1).astype(np.int64)
    kept = np.take_along_axis(valid, order, axis=1)
    top[~kept] = -1
    return top


def row_softmax(score: np.ndarray, valid: np.ndarray, temperature: float,
                normalize: bool) -> np.ndarray:
    """P(item | query) over the valid candidates of each query, (n, K)."""
    x = score.astype(np.float64)
    if normalize:  # min-max inside each list
        hi = np.where(valid, x, -np.inf).max(axis=1, keepdims=True)
        lo = np.where(valid, x, np.inf).min(axis=1, keepdims=True)
        hi = np.where(np.isfinite(hi), hi, 0.0)
        lo = np.where(np.isfinite(lo), lo, 0.0)
        x = (x - lo) / np.maximum(hi - lo, 1e-9)
    x = x / float(temperature)
    top = np.where(valid, x, -np.inf).max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    e = np.where(valid, np.exp(np.minimum(x - top, 0.0)), 0.0)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def column_normalized(cand: np.ndarray, p: np.ndarray, n_items: int) -> np.ndarray:
    """p(q, i)^2 / sum_q' p(q', i): items claimed by several queries are down-weighted."""
    col = np.bincount(cand.ravel(), weights=p.ravel(), minlength=n_items)
    return p * p / np.maximum(col[cand], 1e-300)


def capped_sinkhorn(cand: np.ndarray, p: np.ndarray, n_items: int, iters: int = 10) -> np.ndarray:
    """Alternately cap the probability mass an item receives at 1 and
    re-normalize every query (a soft one-to-one assignment)."""
    p = p.copy()
    for _ in range(iters):
        col = np.bincount(cand.ravel(), weights=p.ravel(), minlength=n_items)
        p = p / np.maximum(col[cand], 1.0)
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)
    col = np.bincount(cand.ravel(), weights=p.ravel(), minlength=n_items)
    return p / np.maximum(col[cand], 1.0)


# --------------------------------------------------------------------------- #
# Part A
# --------------------------------------------------------------------------- #
def landing_table(title, ref_top1, ref_gold, ref_conf, test_top1, test_conf,
                  is_train_item, share_train: float) -> list:
    log("")
    log(title)
    log("  bin        n_ref  prec@1 |     a      b |  n_test      f  (+-se) |"
        " expected f: disjoint uniform same-as-ref | implied pi")
    rows = []
    for (label, ref_mask), (_, test_mask) in zip(quantile_bins(ref_conf), quantile_bins(test_conf)):
        top1, gold = ref_top1[ref_mask], ref_gold[ref_mask]
        correct = top1 == gold
        in_train = is_train_item[top1]
        prec = float(correct.mean())
        a = float(in_train.mean())
        b = float((in_train & ~correct).mean())
        n_test = int(test_mask.sum())
        f = float(is_train_item[test_top1[test_mask]].mean())
        se = float(np.sqrt(max(f * (1.0 - f), 0.0) / max(n_test, 1)))
        pi = (f - b) / max(a - b, 1e-9)
        uniform = share_train * a + (1.0 - share_train) * b
        rows.append({"bin": label, "n_ref": int(ref_mask.sum()), "prec@1": prec, "a": a, "b": b,
                     "n_test": n_test, "f": f, "se": se, "implied_pi": pi})
        log("  {:<8} {:>7} {:>7.3f} | {:>5.3f}  {:>5.3f} | {:>7} {:>6.3f} ({:.3f}) |"
            "             {:>7.3f} {:>7.3f} {:>11.3f} | {:>+9.3f}".format(
                label, int(ref_mask.sum()), prec, a, b, n_test, f, se, b, uniform, a, pi))
    return rows


# --------------------------------------------------------------------------- #
# Part B
# --------------------------------------------------------------------------- #
def collision_table(title, name, top1, conf, n_items: int, gold=None) -> list:
    log("")
    log("{} - {} ({:,} queries)".format(title, name, len(top1)))
    rows = []
    order = np.argsort(-conf, kind="stable")
    for frac in (1.0, 0.6, 0.3, 0.1):
        subset = order[:int(round(frac * len(top1)))]
        picks = top1[subset]
        counts = np.bincount(picks, minlength=n_items)
        shared = float((counts[picks] > 1).mean())
        row = {"most_confident": frac, "n": int(len(picks)),
               "distinct_top1": int((counts > 0).sum()), "share_colliding": shared}
        line = "  most confident {:>4.0f}%: n={:>6}  distinct top-1 items={:>6}  " \
               "queries sharing their top-1 with another query: {:.4f}".format(
                   100 * frac, len(picks), row["distinct_top1"], shared)
        if gold is not None:
            row["prec@1"] = float((picks == gold[subset]).mean())
            line += "  (prec@1={:.3f})".format(row["prec@1"])
        rows.append(row)
        log(line)
    return rows


# --------------------------------------------------------------------------- #
# Part C
# --------------------------------------------------------------------------- #
def simulate_one_to_one(title, cand, score, valid, gold, n_items: int, temperatures,
                        normalize: bool) -> dict:
    log("")
    log(title)
    base = recall_at(rank_lists(cand, score, valid), gold)
    log("  {:<40} R@1={:.4f}  R@10={:.4f}".format("no correction", base["R@1"], base["R@10"]))
    results = {"no correction": base}
    for temperature in temperatures:
        p = row_softmax(score, valid, temperature, normalize)
        for name, fn in (("column-normalized", column_normalized),
                         ("capped Sinkhorn", capped_sinkhorn)):
            metrics = recall_at(rank_lists(cand, fn(cand, p, n_items), valid), gold)
            label = "{} (T={:g})".format(name, temperature)
            results[label] = metrics
            log("  {:<40} R@1={:.4f}  R@10={:.4f}  (R@10 {:+.4f})".format(
                label, metrics["R@1"], metrics["R@10"], metrics["R@10"] - base["R@10"]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system_npz", default=None,
                        help="ranked_*.npz of the system to analyse (default: "
                             "outputs/crossencoder/main/ranked_ce_rerank.npz)")
    parser.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    parser.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    config.set_seed(args.seed)
    t_start = time.time()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    system_path = Path(args.system_npz) if args.system_npz \
        else base_out / "crossencoder" / "main" / "ranked_ce_rerank.npz"
    bm25_train_path = base_out / "bm25" / "train_top100.npz"
    bm25_test_path = base_out / "bm25" / "test_top100.npz"
    for path in (system_path, bm25_train_path, bm25_test_path):
        if not path.exists():
            raise FileNotFoundError("Required file not found: {}".format(path))

    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    _, id2idx = build_item_index(catalog)
    n_items = len(catalog)
    gold_all = gold_indices(train, id2idx)  # (20000,)
    fit_pos, val_pos = make_split(len(train))

    is_train_item = np.zeros(n_items, dtype=bool)
    is_train_item[gold_all] = True  # 20,000 items with a training instance
    is_fit_item = np.zeros(n_items, dtype=bool)
    is_fit_item[gold_all[fit_pos]] = True  # 18,000 items of the non-validation instances
    share_train = float(is_train_item.mean())

    bm25_train = np.load(bm25_train_path)
    bm25_test = np.load(bm25_test_path)
    system = np.load(system_path)
    assert np.array_equal(bm25_train["gold"], gold_all), "BM25 cache is not aligned with train"
    assert bm25_test["indices"].shape[0] == len(test)
    assert np.array_equal(system["val_gold"], gold_all[val_pos]), "system file: validation mismatch"
    assert system["test_indices"].shape[0] == len(test)

    b_train_idx, b_train_sc = bm25_train["indices"], bm25_train["scores"]  # (20000, 100)
    b_test_idx, b_test_sc = bm25_test["indices"], bm25_test["scores"]  # (19858, 100)
    s_val_idx, s_val_sc = system["val_indices"], system["val_scores"]  # (2000, 100)
    s_test_idx, s_test_sc = system["test_indices"], system["test_scores"]  # (19858, 100)
    val_gold = gold_all[val_pos]
    log("Catalog {:,} items | train items {:,} ({:.1%}) | test queries {:,} | system: {}".format(
        n_items, int(is_train_item.sum()), share_train, len(test), system_path))
    report = {"system": str(system_path), "share_train_items": share_train}

    # ------------------------------------------------------------------ #
    section("PART A - hypothesis (i): are test gold items disjoint from the train items?")
    log("a = P(top-1 is a train item), b = P(top-1 is a train item but not the gold item),")
    log("f = P(top-1 of a TEST query is a train item). Disjoint -> f ~ b; same as reference -> f ~ a.")
    report["A_bm25"] = landing_table(
        "BM25 (not trained). Reference = all 20,000 train queries.",
        b_train_idx[:, 0], gold_all, margin(b_train_sc, True),
        b_test_idx[:, 0], margin(b_test_sc, True), is_train_item, share_train)
    report["A_system"] = landing_table(
        "Final system. Reference = 2,000 validation queries (out-of-fold ranking).",
        s_val_idx[:, 0], val_gold, margin(s_val_sc, False),
        s_test_idx[:, 0], margin(s_test_sc, False), is_train_item, share_train)
    in_top10_test = float(is_train_item[s_test_idx[:, :10]].sum(axis=1).mean())
    in_top10_val = float(is_train_item[s_val_idx[:, :10]].sum(axis=1).mean())
    log("")
    log("Train items inside the final top-10: test {:.2f} per query, validation {:.2f} per query".format(
        in_top10_test, in_top10_val))
    report["train_items_in_top10"] = {"test": in_top10_test, "validation": in_top10_val}

    # ------------------------------------------------------------------ #
    section("PART B - hypothesis (ii): is every item the answer of at most one test query?")
    log("Train queries have one query per item by construction. If test items were shared by")
    log("several queries, confident test predictions would collide far more often than train ones.")
    report["B_bm25_train"] = collision_table(
        "BM25", "train queries", b_train_idx[:, 0], margin(b_train_sc, True), n_items, gold_all)
    report["B_bm25_test"] = collision_table(
        "BM25", "test queries", b_test_idx[:, 0], margin(b_test_sc, True), n_items)
    report["B_system_test"] = collision_table(
        "Final system", "test queries", s_test_idx[:, 0], margin(s_test_sc, False), n_items)
    report["B_system_val"] = collision_table(
        "Final system", "validation queries (10x fewer queries: not comparable in level)",
        s_val_idx[:, 0], margin(s_val_sc, False), n_items, val_gold)

    # ------------------------------------------------------------------ #
    section("PART C - simulations on labeled queries (nothing is applied to the test set)")
    all_valid_val = np.ones(s_val_idx.shape, dtype=bool)
    keep_val = ~is_fit_item[s_val_idx]  # drop the 18,000 non-validation train items
    before = recall_at(rank_lists(s_val_idx, s_val_sc, all_valid_val), val_gold)
    after = recall_at(rank_lists(s_val_idx, s_val_sc, keep_val), val_gold)
    log("C1. Analogue of (i) on validation: the gold items of the validation queries are not among")
    log("    the 18,000 other train items, so those items are removed from the candidates.")
    log("  final system   before: R@1={:.4f} R@10={:.4f}   after: R@1={:.4f} R@10={:.4f}   "
        "(R@10 {:+.4f}; min candidates left {})".format(
            before["R@1"], before["R@10"], after["R@1"], after["R@10"],
            after["R@10"] - before["R@10"], int(keep_val.sum(axis=1).min())))
    report["C1_system"] = {"before": before, "after": after}

    b_val_idx, b_val_sc = b_train_idx[val_pos], b_train_sc[val_pos]
    keep_b_val = ~is_fit_item[b_val_idx]
    b_before = recall_at(rank_lists(b_val_idx, b_val_sc, np.ones(b_val_idx.shape, dtype=bool)), val_gold)
    b_after = recall_at(rank_lists(b_val_idx, b_val_sc, keep_b_val), val_gold)
    log("  BM25           before: R@1={:.4f} R@10={:.4f}   after: R@1={:.4f} R@10={:.4f}   "
        "(R@10 {:+.4f})".format(b_before["R@1"], b_before["R@10"], b_after["R@1"],
                                b_after["R@10"], b_after["R@10"] - b_before["R@10"]))
    report["C1_bm25"] = {"before": b_before, "after": b_after}

    log("")
    log("C2. One-to-one aware re-scoring. BM25 on the 20,000 train queries is the only labeled")
    log("    setting with as many queries as the test set and scores that were not trained on them.")
    all_valid_train = np.ones(b_train_idx.shape, dtype=bool)
    report["C2_bm25_full"] = simulate_one_to_one(
        "BM25, 20,000 train queries, full catalog (50,000 items):",
        b_train_idx, b_train_sc, all_valid_train, gold_all, n_items, BM25_TEMPERATURES, True)

    rng = np.random.RandomState(args.seed)
    other_rows = np.flatnonzero(~is_train_item)
    allowed = is_train_item.copy()
    allowed[rng.choice(other_rows, size=10_000, replace=False)] = True  # 30,000 items in total
    keep_train = allowed[b_train_idx]
    report["C2_bm25_reduced"] = simulate_one_to_one(
        "BM25, 20,000 train queries, catalog reduced to 30,000 items (20,000 gold items + 10,000 "
        "others;\n  the query/item ratio the test set would have if (i) holds):",
        b_train_idx, b_train_sc, keep_train, gold_all, n_items, BM25_TEMPERATURES, True)

    log("")
    log("C3. Final system on validation (only 2,000 queries compete, so the effect is a lower bound")
    log("    for a set of 19,858 queries; the best temperature is picked on the same queries).")
    report["C3_system_full"] = simulate_one_to_one(
        "Final system, validation, all candidates:",
        s_val_idx, s_val_sc, all_valid_val, val_gold, n_items, SYSTEM_TEMPERATURES, False)
    report["C3_system_removed"] = simulate_one_to_one(
        "Final system, validation, 18,000 other train items removed:",
        s_val_idx, s_val_sc, keep_val, val_gold, n_items, SYSTEM_TEMPERATURES, False)

    with (out_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("")
    log("No submission was written. Report -> {}  ({:.1f}s)".format(
        out_dir / "report.json", time.time() - t_start))


if __name__ == "__main__":
    main()
