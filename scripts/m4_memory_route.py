#!/usr/bin/env python
"""M4: calibrated memory route (D1 diagnostic, then an optional M4a rewrite).

Why
---
The Stage 8 reranker learns how much to trust the training-review memory from a
3-vs-2 simulation on validation queries. On the test set the memory runs 5-vs-5 and
is much stronger, so the weight the reranker learned can be off in either direction.

The null distribution of a memory match in the real 5-vs-5 regime can be measured
exactly. Every item appears once in train_gold.json, so the five reviews of a
training instance, searched against the stored review sets of the other 19,999
training items, never meet their own item. Comparing the test statistics with that
null gives, without any label:
  * pi0  - the share of test queries whose answer is not a training item;
  * lfdr - per test query, the chance that its best memory match is only a chance
           match (local false discovery rate).

M4a inserts the best memory match into the submitted top-10 of the queries where the
match is confident (lfdr <= 0.2) but missing, and drops the 10th item. The new CSV is
written only if the gate fixed in claude/m4_preregistration.md passes.

No test label is read. Review text is never printed. CPU only, about 10-15 minutes.

Usage
-----
    mkdir -p outputs/logs
    python scripts/m4_memory_route.py 2>&1 | tee outputs/logs/m4_memory_route.log
"""

import argparse
import csv
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

SEED = 42
STUDENT_ID = "2022320112"
TOP_K = 10

# BM25 over the stored review sets. k1 and b follow configs/memory_best.json of
# Stage 8; k3 is the query-term saturation used in Stage 1.
K1, B, K3 = 2.4, 0.9, 2.0
MAX_DF = 0.5  # terms found in more than half of the stored sets carry almost no signal

# Decision constants, fixed before the first run (claude/m4_preregistration.md).
STATISTICS = ("log_ratio", "gap_z", "top_z")
POWER_P = 1e-3
STOREY_LAMBDA = 0.5
PROMOTE_LFDR = 0.2
TOP1_LFDR = 0.05
COST_RANK10 = 0.02
GATE_QUERIES = 100.0
CHECK_PI0_MIN = 0.95
CHECK_SHARE_MAX = 0.005
P_EDGES = np.array([0.0, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2,
                    2.5e-2, 5e-2, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
LFDR_BUCKETS = ((0.0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0))
INFO_THRESHOLDS = (0.05, PROMOTE_LFDR, 0.5)

FIELDS = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]

_BR = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_TEXT_KEYS = ("title", "text", "summary", "body", "review", "content")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def review_to_text(review):
    if isinstance(review, str):
        text = review
    elif isinstance(review, dict):
        parts = [review[k] for k in _TEXT_KEYS if isinstance(review.get(k), str)]
        if not parts:
            parts = [v for v in review.values() if isinstance(v, str)]
        text = " ".join(parts)
    else:
        text = str(review)
    return _BR.sub(" ", text)


def instance_text(instance):
    return " ".join(review_to_text(r) for r in instance["reviews"])


def describe_review_schema(instances, name):
    # Only the structure is printed, never the text itself.
    first = instances[0]["reviews"][0]
    if isinstance(first, dict):
        print(f"[{name}] review entries are dicts with keys {sorted(first.keys())}")
    else:
        print(f"[{name}] review entries are {type(first).__name__}")


def print_rules():
    print("=" * 78)
    print("M4 calibrated memory route - constants fixed before the run")
    print(f"  BM25 k1={K1} b={B} k3={K3} max_df={MAX_DF} | statistics {STATISTICS}")
    print(f"  statistic choice: most test queries at p <= {POWER_P}")
    print(f"  pi0: Storey lambda={STOREY_LAMBDA} | lfdr: binned, monotone in p")
    print(f"  machinery check: pi0 >= {CHECK_PI0_MIN}, share lfdr<={PROMOTE_LFDR} <= {CHECK_SHARE_MAX}")
    print(f"  promote: lfdr <= {PROMOTE_LFDR} and missing from top-10 "
          f"(rank 1 if lfdr <= {TOP1_LFDR}, else rank 10)")
    print(f"  expected gain E = sum(1 - lfdr) - {COST_RANK10} x promotions; "
          f"write CSV only if E >= {GATE_QUERIES:.0f}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# BM25 over stored review sets
# ---------------------------------------------------------------------------
def bm25_doc_weights(counts, k1, b):
    W = counts.astype(np.float32, copy=True).tocsr()
    dl = np.asarray(W.sum(axis=1)).ravel()
    avgdl = float(dl.mean())
    norm = (k1 * (1.0 - b + b * dl / avgdl)).astype(np.float32)
    rows = np.repeat(np.arange(W.shape[0]), np.diff(W.indptr))
    tf = W.data
    W.data = (tf * (k1 + 1.0) / (tf + norm[rows])).astype(np.float32)
    return W, avgdl


def bm25_query_weights(counts, idf, k3):
    Q = counts.astype(np.float32, copy=True).tocsr()
    Q.data = (Q.data * (k3 + 1.0) / (Q.data + k3)).astype(np.float32)
    Q = Q @ sp.diags(idf.astype(np.float32))
    return Q.tocsr()


def memory_search(Q, W_T, chunk, exclude_self, label):
    """Top-10 stored sets per query plus the mean / sd of the score over the store.

    With exclude_self=True, query row i is the stored set i itself (training
    instances), and that column is left out of everything."""
    n_q, n_d = Q.shape[0], W_T.shape[1]
    s_top = np.empty((n_q, TOP_K), np.float32)
    i_top = np.empty((n_q, TOP_K), np.int32)
    mu = np.empty(n_q, np.float64)
    sd = np.empty(n_q, np.float64)
    n_valid = n_d - 1 if exclude_self else n_d
    t0 = time.time()
    n_chunks = (n_q + chunk - 1) // chunk
    for c, lo in enumerate(range(0, n_q, chunk)):
        hi = min(lo + chunk, n_q)
        S = (Q[lo:hi] @ W_T).toarray()
        rows = np.arange(hi - lo)
        if exclude_self:
            cols = np.arange(lo, hi)
            S[rows, cols] = 0.0  # out of the sums below
        tot = S.sum(axis=1, dtype=np.float64)
        sq = np.square(S, dtype=np.float64).sum(axis=1)
        m = tot / n_valid
        mu[lo:hi] = m
        sd[lo:hi] = np.sqrt(np.maximum(sq / n_valid - m * m, 1e-12))
        if exclude_self:
            S[rows, cols] = -np.inf  # and out of the ranking
        part = np.argpartition(-S, TOP_K - 1, axis=1)[:, :TOP_K]
        vals = np.take_along_axis(S, part, axis=1)
        order = np.lexsort((part, -vals))  # score desc, then index asc
        i_top[lo:hi] = np.take_along_axis(part, order, axis=1)
        s_top[lo:hi] = np.take_along_axis(vals, order, axis=1)
        if (c + 1) % 5 == 0 or hi == n_q:
            print(f"  {label}: chunk {c + 1}/{n_chunks} ({time.time() - t0:.0f} s)")
    return s_top, i_top, mu, sd


def match_statistics(s_top, mu, sd):
    s1 = s_top[:, 0].astype(np.float64)
    s2 = s_top[:, 1].astype(np.float64)
    return {
        "log_ratio": np.log((s1 + 1e-6) / (s2 + 1e-6)),
        "gap_z": (s1 - s2) / sd,
        "top_z": (s1 - mu) / sd,
    }


# ---------------------------------------------------------------------------
# null calibration
# ---------------------------------------------------------------------------
def empirical_k(ref_sorted, x):
    """p = k / (n_ref + 1) with k = 1 + number of reference values >= x."""
    return 1 + (len(ref_sorted) - np.searchsorted(ref_sorted, x, side="left"))


def storey_pi0(p):
    return float(min(1.0, (p > STOREY_LAMBDA).mean() / (1.0 - STOREY_LAMBDA)))


def bin_edges_in_k(n_ref):
    # p takes the values k / m, k = 1..m, each with null probability 1 / m.
    m = n_ref + 1
    k_hi = np.floor(P_EDGES[1:] * m + 1e-9).astype(np.int64)
    k_lo = np.floor(P_EDGES[:-1] * m + 1e-9).astype(np.int64)
    return k_hi, (k_hi - k_lo) / m


def binned_lfdr(k, n_ref, pi0):
    k_hi, mass = bin_edges_in_k(n_ref)
    b = np.searchsorted(k_hi, k, side="left")
    counts = np.bincount(b, minlength=len(mass))
    raw = np.zeros(len(mass))
    nz = counts > 0
    raw[nz] = np.minimum(1.0, pi0 * mass[nz] * len(k) / counts[nz])
    lfdr_bin = np.maximum.accumulate(raw)  # an lfdr may not fall as p grows
    return lfdr_bin[b], counts, mass, lfdr_bin


def null_on_null(null_vals):
    ref = np.sort(null_vals[0::2])
    probe = null_vals[1::2]
    k = empirical_k(ref, probe)
    p = k / (len(ref) + 1)
    pi0 = storey_pi0(p)
    lf = binned_lfdr(k, len(ref), pi0)[0]
    return pi0, float((lf <= PROMOTE_LFDR).mean()), float((p <= 0.01).mean())


# ---------------------------------------------------------------------------
# promotion plan
# ---------------------------------------------------------------------------
def plan_promotions(lfdr, strength, mem_idx, rank, threshold):
    """Confident queries whose best memory item is missing from their top-10.

    An item answers at most one query, so when several confident queries claim the
    same item only the strongest claim is kept."""
    confident = np.flatnonzero(lfdr <= threshold)
    best = {}
    for q in confident:
        j = int(mem_idx[q])
        key = (float(lfdr[q]), -float(strength[q]), int(q))
        if j not in best or key < best[j][0]:
            best[j] = (key, int(q))
    winners = np.array(sorted(q for _, q in best.values()), dtype=np.int64)
    n_claimed_twice = int(sum(1 for q in confident) - len(winners))
    promote = winners[rank[winners] == 0] if len(winners) else winners
    return promote, n_claimed_twice, len(confident)


def expected_gain(lfdr, promote):
    return float(np.sum(1.0 - lfdr[promote]) - COST_RANK10 * len(promote))


# ---------------------------------------------------------------------------
# submission files
# ---------------------------------------------------------------------------
def read_submission(path, test_qids, catalog_ids):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    assert fields == FIELDS, f"unexpected columns in {path}: {fields}"
    assert [r["query_id"] for r in rows] == test_qids, "row order differs from test_queries.json"
    lists = [[r[f] for f in FIELDS[1:]] for r in rows]
    for lst in lists:
        assert len(set(lst)) == TOP_K and all(i in catalog_ids for i in lst)
    return lists


def write_submission(path, test_qids, lists, catalog_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for qid, lst in zip(test_qids, lists):
            writer.writerow([qid] + list(lst))
    assert read_submission(path, test_qids, catalog_ids) == [list(l) for l in lists]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_histogram(path, null_vals, test_vals, name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, histogram skipped")
        return
    lo = min(np.percentile(null_vals, 0.1), np.percentile(test_vals, 0.1))
    hi = max(null_vals.max(), np.percentile(test_vals, 99.5))
    bins = np.linspace(lo, hi, 80)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.hist(null_vals, bins=bins, density=True, histtype="step", linewidth=1.4,
            label="null: training instance vs other training items")
    ax.hist(test_vals, bins=bins, density=True, histtype="step", linewidth=1.4,
            label="test queries")
    ax.set_yscale("log")
    ax.set_xlabel(f"best memory match ({name})")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Histogram saved to {path}")


# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="M4 calibrated memory route")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--final_csv", default=f"outputs/final_s1k2r2/{STUDENT_ID}_final.csv")
    ap.add_argument("--out_dir", default="outputs/m4")
    ap.add_argument("--out_csv", default=f"outputs/final_m4/{STUDENT_ID}_final.csv")
    ap.add_argument("--chunk", type=int, default=1000, help="queries scored per block")
    ap.add_argument("--no_write", action="store_true", help="diagnostic only, never write a CSV")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print_rules()

    # --- data -------------------------------------------------------------
    data_dir = Path(args.data_dir)
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    catalog_ids = {str(item["item_id"]) for item in load_json(data_dir / "catalog.json")}
    store_ids = [str(inst["item_id"]) for inst in train]
    test_qids = [str(inst["query_id"]) for inst in test]
    assert len(set(store_ids)) == len(store_ids), "the null needs one training instance per item"
    assert all(i in catalog_ids for i in store_ids)
    assert all(len(inst["reviews"]) == 5 for inst in train)
    assert all(len(inst["reviews"]) == 5 for inst in test)
    describe_review_schema(train, "train_gold")
    describe_review_schema(test, "test_queries")
    n_store, n_test = len(store_ids), len(test_qids)
    print(f"Store: {n_store:,} training items, each exactly once | test queries: {n_test:,}")

    # Read the submitted file first so that a wrong path fails before the search.
    lists = read_submission(Path(args.final_csv), test_qids, catalog_ids)
    print(f"Submitted top-10 lists read from {args.final_csv}")

    # --- BM25 index over stored review sets --------------------------------
    t = time.time()
    vec = CountVectorizer(lowercase=True, stop_words="english",
                          token_pattern=r"(?u)\b\w\w+\b", max_df=MAX_DF, dtype=np.float32)
    D = vec.fit_transform([instance_text(x) for x in train]).tocsr()
    T = vec.transform([instance_text(x) for x in test]).tocsr()
    df = np.bincount(D.indices, minlength=D.shape[1]).astype(np.float64)
    idf = np.log1p((n_store - df + 0.5) / (df + 0.5))
    # A training query is its own stored set, so every one of its terms has df >= 1.
    # Leaving that set out: N -> N - 1 and df -> df - 1.
    idf_loo = np.log1p((n_store - df + 0.5) / (df - 0.5))
    W, avgdl = bm25_doc_weights(D, K1, B)
    W_T = W.T.tocsr()
    Q_train = bm25_query_weights(D, idf_loo, K3)
    Q_test = bm25_query_weights(T, idf, K3)
    n_empty = int((T.getnnz(axis=1) == 0).sum())
    print(f"Index: {D.shape[1]:,} terms, mean stored-set length {avgdl:.1f} indexed tokens, "
          f"test queries without any indexed term {n_empty} ({time.time() - t:.1f} s)")

    # --- memory search -----------------------------------------------------
    print("\nMemory search")
    s_tr, i_tr, mu_tr, sd_tr = memory_search(Q_train, W_T, args.chunk, True, "null")
    s_te, i_te, mu_te, sd_te = memory_search(Q_test, W_T, args.chunk, False, "test")
    null_stats = match_statistics(s_tr, mu_tr, sd_tr)
    test_stats = match_statistics(s_te, mu_te, sd_te)

    # --- statistic choice --------------------------------------------------
    print(f"\n[Statistic choice] test queries beyond the null at p <= {POWER_P}")
    power = {}
    for name in STATISTICS:
        ref = np.sort(null_stats[name])
        k = empirical_k(ref, test_stats[name])
        power[name] = int((k / (len(ref) + 1) <= POWER_P).sum())
        print(f"  {name:<10s} {power[name]:>7,d}   "
              f"null median {np.median(null_stats[name]):.3f} | test median {np.median(test_stats[name]):.3f}")
    stat = max(STATISTICS, key=lambda s: (power[s], -STATISTICS.index(s)))
    print(f"  -> using {stat}")

    # --- machinery check ---------------------------------------------------
    print("\n[Machinery check] null split by row parity (even = reference, odd = probe)")
    check_ok = False
    check = {}
    for name in STATISTICS:
        pi0_c, share_c, p01_c = null_on_null(null_stats[name])
        ok = pi0_c >= CHECK_PI0_MIN and share_c <= CHECK_SHARE_MAX
        check[name] = {"pi0": pi0_c, "share_lfdr_le_promote": share_c, "share_p_le_0.01": p01_c, "ok": ok}
        if name == stat:
            check_ok = ok
        print(f"  {name:<10s} pi0 {pi0_c:.3f} | share p<=0.01 {p01_c:.4f} | "
              f"share lfdr<={PROMOTE_LFDR} {share_c:.4f} | {'ok' if ok else 'FAIL'}"
              f"{'   <- used' if name == stat else ''}")

    # --- pi0 and lfdr on the test queries ----------------------------------
    ref = np.sort(null_stats[stat])
    n_ref = len(ref)
    k_te = empirical_k(ref, test_stats[stat])
    p_te = k_te / (n_ref + 1)
    pi0 = storey_pi0(p_te)
    lfdr, counts, mass, lfdr_bin = binned_lfdr(k_te, n_ref, pi0)
    n_train_answered = (1.0 - pi0) * n_test
    print(f"\n[pi0] {pi0:.4f} -> test queries whose answer is a training item: "
          f"about {n_train_answered:,.0f} ({1.0 - pi0:.1%})")
    print("  p-value bin            null mass  expected null  observed     lfdr")
    bins_table = []
    for j in range(len(mass)):
        exp_null = pi0 * mass[j] * n_test
        print(f"  ({P_EDGES[j]:<7.4g}, {P_EDGES[j + 1]:<7.4g}]  {mass[j]:9.5f}  {exp_null:13.1f}  "
              f"{counts[j]:8d}  {lfdr_bin[j]:7.4f}")
        bins_table.append({"lo": float(P_EDGES[j]), "hi": float(P_EDGES[j + 1]), "null_mass": float(mass[j]),
                           "expected_null": float(exp_null), "observed": int(counts[j]),
                           "lfdr": float(lfdr_bin[j])})
    flat = []
    for a, b in ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)):
        n_ab = int(((p_te > a) & (p_te <= b)).sum())
        flat.append({"lo": a, "hi": b, "observed": n_ab, "ratio_to_null": n_ab / max(pi0 * n_test * 0.2, 1e-9)})
    print("  flatness on (0.2, 1]: observed / expected null = "
          + ", ".join(f"{f['ratio_to_null']:.2f}" for f in flat))

    # --- compare with the submitted top-10 ---------------------------------
    store_set = set(store_ids)
    mem_idx = i_te[:, 0].astype(np.int64)
    mem_item = [store_ids[j] for j in mem_idx]
    rank = np.array([lst.index(m) + 1 if m in lst else 0 for lst, m in zip(lists, mem_item)])
    top1_train = np.array([lst[0] in store_set for lst in lists])

    print("\n[Submitted top-10 vs best memory match]")
    print("  lfdr bucket   queries   mem rank 1   rank 2-10   absent   final top-1 is a train item")
    buckets = []
    for lo, hi in LFDR_BUCKETS:
        sel = (lfdr <= hi) if lo == 0.0 else ((lfdr > lo) & (lfdr <= hi))
        n = int(sel.sum())
        r1 = int((sel & (rank == 1)).sum())
        r210 = int((sel & (rank >= 2)).sum())
        ab = int((sel & (rank == 0)).sum())
        tt = float(top1_train[sel].mean()) if n else float("nan")
        print(f"  ({lo:.2f}, {hi:.2f}]  {n:8,d}  {r1:11,d}  {r210:10,d}  {ab:7,d}   {tt:.3f}")
        buckets.append({"lo": lo, "hi": hi, "queries": n, "rank1": r1, "rank2_10": r210,
                        "absent": ab, "share_top1_train": tt})
    over = top1_train & (lfdr > 0.5) & (rank != 1)
    print(f"  final top-1 is a training item: {int(top1_train.sum()):,} ({top1_train.mean():.3f}); "
          f"of these with lfdr > 0.5 and a different best memory item: {int(over.sum()):,}")

    # --- promotions and gate -----------------------------------------------
    print("\n[Promotion plan]  threshold  confident  claimed twice  promotions  expected net gain E")
    plans = {}
    for thr in INFO_THRESHOLDS:
        promote_t, n_twice, n_conf = plan_promotions(lfdr, test_stats[stat], mem_idx, rank, thr)
        gain_t = expected_gain(lfdr, promote_t)
        plans[thr] = (promote_t, n_twice, n_conf, gain_t)
        tag = "   <- pre-registered" if thr == PROMOTE_LFDR else ""
        print(f"                  {thr:>9.2f}  {n_conf:9,d}  {n_twice:13,d}  {len(promote_t):10,d}  "
              f"{gain_t:9.1f} queries ({gain_t / n_test:+.4f}){tag}")
    promote, n_twice, n_conf, gain = plans[PROMOTE_LFDR]
    n_top1 = int((lfdr[promote] <= TOP1_LFDR).sum())
    passed = bool(check_ok and gain >= GATE_QUERIES)
    print(f"\n[Gate] machinery check {'ok' if check_ok else 'FAIL'} | E = {gain:.1f} "
          f"(needs >= {GATE_QUERIES:.0f}) -> {'PASS' if passed else 'STOP'}")

    sha = None
    changed = 0
    if passed and not args.no_write:
        new_lists = [list(lst) for lst in lists]
        for q in promote:
            item = store_ids[mem_idx[q]]
            if lfdr[q] <= TOP1_LFDR:
                new_lists[q] = [item] + new_lists[q][:TOP_K - 1]
            else:
                new_lists[q] = new_lists[q][:TOP_K - 1] + [item]
        out_csv = Path(args.out_csv)
        sha = write_submission(out_csv, test_qids, new_lists, catalog_ids)
        changed = sum(a != b for a, b in zip(lists, new_lists))
        print(f"M4a file written: {out_csv} | rows changed {changed:,} "
              f"(inserted at rank 1: {n_top1:,}, at rank 10: {len(promote) - n_top1:,}) | sha256 {sha}")
        print(f"Expected Kaggle change if the estimate holds: about {gain / n_test:+.4f}; "
              f"adoption bar: public >= 0.80953")
    elif passed:
        print("--no_write given: no file written")
    else:
        print("No file written. Submit nothing for M4.")

    # --- save --------------------------------------------------------------
    np.savez_compressed(out_dir / "m4_test_memory.npz", query_id=np.array(test_qids),
                        mem_top10=i_te, mem_scores=s_te, mu=mu_te, sd=sd_te, p=p_te, lfdr=lfdr,
                        rank_in_final=rank, promoted=promote,
                        **{f"stat_{k}": v for k, v in test_stats.items()})
    np.savez_compressed(out_dir / "m4_null.npz", mem_top10=i_tr, mem_scores=s_tr, mu=mu_tr, sd=sd_tr,
                        **{f"stat_{k}": v for k, v in null_stats.items()})
    summary = {
        "params": {"k1": K1, "b": B, "k3": K3, "max_df": MAX_DF, "vocab": int(D.shape[1]),
                   "avgdl": avgdl, "n_store": n_store, "n_test": n_test},
        "power": power, "statistic": stat, "machinery_check": check,
        "pi0": pi0, "est_test_answered_by_train_item": n_train_answered,
        "p_bins": bins_table, "flatness": flat, "lfdr_buckets": buckets,
        "top1_train_share": float(top1_train.mean()), "possible_over_trust": int(over.sum()),
        "plans": {str(thr): {"confident": v[2], "claimed_twice": v[1], "promotions": int(len(v[0])),
                             "expected_gain": v[3]} for thr, v in plans.items()},
        "gate": {"threshold": GATE_QUERIES, "expected_gain": gain, "passed": passed},
        "out_csv": args.out_csv if sha else None, "sha256": sha, "rows_changed": int(changed),
        "minutes": (time.time() - t_start) / 60.0,
    }
    with open(out_dir / "m4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_histogram(out_dir / "m4_null_vs_test.png", null_stats[stat], test_stats[stat], stat)
    print(f"\nSaved {out_dir}/m4_test_memory.npz, m4_null.npz, m4_summary.json "
          f"| total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
