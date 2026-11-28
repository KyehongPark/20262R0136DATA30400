#!/usr/bin/env python
"""D2: do review timestamps and ratings tell a product apart from its look-alikes?

All stages so far read only the review text. The review entries also carry
'timestamp', 'rating', 'helpful_vote' and 'verified_purchase'. Reviews of one product
are written during its selling life, so two review sets of the same product should be
closer in time (and in rating) than review sets of similar-sounding products, for
example two generations of one model.

Labeled measurement (training labels only):
  * every training instance is split once (seed 42) into 3 query reviews and 2
    stored reviews - the regime of the Stage 8 simulation;
  * the 3 query reviews are searched with the BM25 scorer of m4_memory_route.py
    against the 2 stored reviews of all 20,000 training items; the right stored
    set is the instance's own 2 reviews;
  * inside the BM25 top-20 of each query, the right stored set is compared with
    the other 19 sets on time and rating;
  * a logistic model on [BM25 z, time, rating] is fit on the even-indexed queries
    and evaluated on the odd ones (R@1 / R@5 of the right set vs BM25 order).
Informational, label-free: the 5-vs-5 test regime against the exact null of M4
(time distance to the best memory match), read from outputs/m4/*.npz if present.

Gate (claude/b1_d2_preregistration.md): odd-query R@1 gain of the full model >= 0.03
-> PASS (M5: time / rating agreement as extra memory features in Stage 8).

CPU only, a few minutes. Review text is never printed.

Usage (from the repository root):
    python scripts/d2_review_meta_probe.py 2>&1 | tee outputs/logs/d2_review_meta_probe.log
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.m4_memory_route import (  # noqa: E402
    B, K1, K3, MAX_DF, bm25_doc_weights, bm25_query_weights, load_json, review_to_text, set_seed)

SEED = 42
TOP_N = 20
Q_REV, S_REV = 3, 2
GATE_R1 = 0.03
FILL_DAYS = 36500.0
FILL_RATING = 4.0
FEATURES = ("bm25_z", "log_dt_median", "log_dt_min", "d_rating")
VARIANTS = {
    "bm25 only": ("bm25_z",),
    "bm25 + time": ("bm25_z", "log_dt_median", "log_dt_min"),
    "bm25 + rating": ("bm25_z", "d_rating"),
    "full (gate)": FEATURES,
}
LOWER_IS_BETTER = {"bm25_z": False, "log_dt_median": True, "log_dt_min": True, "d_rating": True}


# ---------------------------------------------------------------------------
# review metadata
# ---------------------------------------------------------------------------
def to_days(value):
    """Days since 1970 from an epoch number (s / ms / us) or a date string."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        try:
            return float(np.datetime64(str(value), "D").astype(np.int64))
        except (TypeError, ValueError):
            return np.nan
    if not np.isfinite(v) or v <= 0:
        return np.nan
    if v > 1e14:
        v /= 1e6
    elif v > 1e11:
        v /= 1e3
    return v / 86400.0


def to_float(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def review_meta(instances):
    n = len(instances)
    ts = np.full((n, 5), np.nan)
    rt = np.full((n, 5), np.nan)
    for i, inst in enumerate(instances):
        for j, r in enumerate(inst["reviews"][:5]):
            if isinstance(r, dict):
                ts[i, j] = to_days(r.get("timestamp"))
                rt[i, j] = to_float(r.get("rating"))
    return ts, rt


def pair_features(tq, rq, ts_store, rt_store, idx):
    """Time / rating agreement of every (query, stored set) pair.

    tq, rq: (n, a) query review days / ratings; ts_store, rt_store: (n_store, b);
    idx: (n, k) stored-set rows. Returns {name: (n, k)}."""
    tc = ts_store[idx]                                        # (n, k, b)
    diff = np.abs(tq[:, None, :, None] - tc[:, :, None, :])   # (n, k, a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        dt_min = np.nanmin(diff.reshape(diff.shape[0], diff.shape[1], -1), axis=2)
        dt_med = np.abs(np.nanmedian(tq, axis=1)[:, None] - np.nanmedian(tc, axis=2))
        d_rating = np.abs(np.nanmean(rq, axis=1)[:, None] - np.nanmean(rt_store[idx], axis=2))
    dt_min = np.where(np.isfinite(dt_min), dt_min, FILL_DAYS)
    dt_med = np.where(np.isfinite(dt_med), dt_med, FILL_DAYS)
    d_rating = np.where(np.isfinite(d_rating), d_rating, FILL_RATING)
    return {"log_dt_median": np.log1p(dt_med), "log_dt_min": np.log1p(dt_min), "d_rating": d_rating}


# ---------------------------------------------------------------------------
# retrieval and evaluation
# ---------------------------------------------------------------------------
def search_top(Q, W_T, top_n, chunk=1000):
    """BM25 top-n stored sets and their z-scores over the whole store."""
    n = Q.shape[0]
    idx = np.empty((n, top_n), np.int64)
    z = np.empty((n, top_n), np.float64)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        S = (Q[lo:hi] @ W_T).toarray()
        mu = S.mean(axis=1, dtype=np.float64)
        sd = np.sqrt(np.maximum(np.square(S, dtype=np.float64).mean(axis=1) - mu * mu, 1e-12))
        part = np.argpartition(-S, top_n - 1, axis=1)[:, :top_n]
        vals = np.take_along_axis(S, part, axis=1)
        order = np.lexsort((part, -vals))  # score desc, then index asc
        idx[lo:hi] = np.take_along_axis(part, order, axis=1)
        z[lo:hi] = (np.take_along_axis(vals, order, axis=1) - mu[:, None]) / sd[:, None]
    return idx, z


def recall_from_positions(pos):
    return {"R@1": float((pos < 1).mean()), "R@5": float((pos < 5).mean()),
            "R@20": float((pos < TOP_N).mean())}


def within_query_auc(values, true_slot, mask, lower_better):
    """Mean over queries of P(right set beats a random other top-n set), ties 1/2."""
    sel = np.flatnonzero(mask & (true_slot >= 0))
    v = values[sel]
    r = np.arange(len(sel))
    tv = v[r, true_slot[sel]][:, None]
    others = np.ones(v.shape, dtype=bool)
    others[r, true_slot[sel]] = False
    better = (tv < v) if lower_better else (tv > v)
    score = (better + 0.5 * (tv == v)) * others
    return float((score.sum(axis=1) / others.sum(axis=1)).mean())


def fit_model(feats, names, true_slot, mask):
    sel = np.flatnonzero(mask & (true_slot >= 0))
    X = np.stack([feats[f][sel] for f in names], axis=2).reshape(-1, len(names))
    y = np.zeros((len(sel), TOP_N), dtype=np.int64)
    y[np.arange(len(sel)), true_slot[sel]] = 1
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    clf.fit((X - mu) / sd, y.ravel())
    return clf, mu, sd


def evaluate_model(feats, names, model, true_slot, mask):
    clf, mu, sd = model
    sel = np.flatnonzero(mask)
    X = np.stack([feats[f][sel] for f in names], axis=2)         # (m, k, F)
    s = ((X - mu) / sd) @ clf.coef_[0] + clf.intercept_[0]       # (m, k)
    order = np.argsort(-s, axis=1, kind="stable")                # ties keep BM25 order
    slot = true_slot[sel]
    pos = np.full(len(sel), TOP_N)
    found = slot >= 0
    pos[found] = np.argmax(order[found] == slot[found][:, None], axis=1)
    return recall_from_positions(pos)


def describe_days(days):
    days = np.asarray(days, dtype=np.float64)
    days = days[np.isfinite(days)]
    if len(days) == 0:
        return "n/a"
    q = np.percentile(days, [10, 25, 50, 75, 90])
    return " / ".join(f"{v:,.0f}" for v in q)


# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="D2 review timestamps / ratings probe")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--m4_dir", default="outputs/m4")
    ap.add_argument("--out_dir", default="outputs/d2")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(f"D2 review metadata probe - fixed before the run: split {Q_REV} query / {S_REV} stored "
          f"reviews (seed {SEED}), BM25 top-{TOP_N}, gate: full-model R@1 gain >= {GATE_R1}")
    print("=" * 78)

    data_dir = Path(args.data_dir)
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    n = len(train)
    ts, rt = review_meta(train)
    ts_te, rt_te = review_meta(test)
    for name, a, b in (("train", ts, rt), ("test", ts_te, rt_te)):
        years = 1970.0 + np.nanpercentile(a, [1, 50, 99]) / 365.25
        print(f"[{name}] reviews with a timestamp {np.isfinite(a).mean():.4f}, with a rating "
              f"{np.isfinite(b).mean():.4f} | review years p1 / median / p99: "
              f"{years[0]:.1f} / {years[1]:.1f} / {years[2]:.1f} | mean rating {np.nanmean(b):.2f}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        span = np.nanmax(ts, axis=1) - np.nanmin(ts, axis=1)
    print(f"[train] time span of the 5 reviews of one item, days p10/p25/p50/p75/p90: "
          f"{describe_days(span)}")

    # --- split and BM25 ---------------------------------------------------
    rng = np.random.RandomState(SEED)
    perm = np.argsort(rng.rand(n, 5), axis=1)
    qa, sb = perm[:, :Q_REV], perm[:, Q_REV:]
    rows = np.arange(n)[:, None]
    tq, rq = ts[rows, qa], rt[rows, qa]
    tsb, rsb = ts[rows, sb], rt[rows, sb]
    q_text = [" ".join(review_to_text(train[i]["reviews"][j]) for j in qa[i]) for i in range(n)]
    s_text = [" ".join(review_to_text(train[i]["reviews"][j]) for j in sb[i]) for i in range(n)]
    vec = CountVectorizer(lowercase=True, stop_words="english",
                          token_pattern=r"(?u)\b\w\w+\b", max_df=MAX_DF, dtype=np.float32)
    D = vec.fit_transform(s_text).tocsr()
    Qc = vec.transform(q_text).tocsr()
    df = np.bincount(D.indices, minlength=D.shape[1]).astype(np.float64)
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    W, _ = bm25_doc_weights(D, K1, B)
    W_T = W.T.tocsr()
    Q = bm25_query_weights(Qc, idf, K3)
    t = time.time()
    idx, z = search_top(Q, W_T, TOP_N)
    hit = idx == np.arange(n)[:, None]
    true_slot = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    bm25_pos = np.where(true_slot >= 0, true_slot, TOP_N)
    print(f"\nBM25 {Q_REV} vs {S_REV} reviews over {n:,} stored sets ({time.time() - t:.0f} s): "
          f"right set R@1 {np.mean(bm25_pos < 1):.4f} | R@5 {np.mean(bm25_pos < 5):.4f} | "
          f"R@20 {np.mean(bm25_pos < TOP_N):.4f}")

    feats = pair_features(tq, rq, tsb, rsb, idx)
    feats["bm25_z"] = z
    even = (np.arange(n) % 2) == 0
    odd = ~even
    inside = true_slot >= 0

    # --- descriptive --------------------------------------------------------
    print("\n[Right stored set vs the other top-20 sets] (queries whose right set is in the top-20)")
    print("  feature          right: median     others: median    within-query AUC (odd queries)")
    r_ix = np.flatnonzero(inside)
    other_mask = np.ones(idx.shape, dtype=bool)
    other_mask[r_ix, true_slot[r_ix]] = False
    other_mask[~inside] = False
    auc = {}
    for f in FEATURES:
        right_vals = feats[f][r_ix, true_slot[r_ix]]
        other_vals = feats[f][other_mask]
        auc[f] = within_query_auc(feats[f], true_slot, odd, LOWER_IS_BETTER[f])
        print(f"  {f:<15s}  {np.median(right_vals):14.3f}  {np.median(other_vals):17.3f}  {auc[f]:14.4f}")
    dt_right = np.expm1(feats["log_dt_median"][r_ix, true_slot[r_ix]])
    dt_other = np.expm1(feats["log_dt_median"][other_mask])
    print(f"  |median time difference| in days, p10/p25/p50/p75/p90: right {describe_days(dt_right)} "
          f"| others {describe_days(dt_other)}")

    # --- models -------------------------------------------------------------
    print("\n[Re-ranking the BM25 top-20] fit on even queries, evaluated on all odd queries")
    base = recall_from_positions(bm25_pos[odd])
    print(f"  {'BM25 order':<16s} R@1 {base['R@1']:.4f} | R@5 {base['R@5']:.4f} | R@20 {base['R@20']:.4f}")
    results = {}
    for label, names in VARIANTS.items():
        model = fit_model(feats, names, true_slot, even)
        res = evaluate_model(feats, names, model, true_slot, odd)
        coefs = ", ".join(f"{f} {c:+.3f}" for f, c in zip(names, model[0].coef_[0]))
        results[label] = dict(res, coef={f: float(c) for f, c in zip(names, model[0].coef_[0])})
        print(f"  {label:<16s} R@1 {res['R@1']:.4f} ({res['R@1'] - base['R@1']:+.4f}) | "
              f"R@5 {res['R@5']:.4f} ({res['R@5'] - base['R@5']:+.4f}) | standardized coef: {coefs}")
    gain = results["full (gate)"]["R@1"] - base["R@1"]
    passed = bool(gain >= GATE_R1)
    print(f"\n[Gate] full-model R@1 gain {gain:+.4f} (needs >= {GATE_R1}) -> {'PASS' if passed else 'STOP'}")

    # --- informational: 5-vs-5 test regime vs the exact null of M4 -----------
    regime = None
    m4_dir = Path(args.m4_dir)
    if (m4_dir / "m4_test_memory.npz").exists() and (m4_dir / "m4_null.npz").exists():
        te = np.load(m4_dir / "m4_test_memory.npz")
        nu = np.load(m4_dir / "m4_null.npz")
        top_te = te["mem_top10"][:, :1].astype(np.int64)
        top_nu = nu["mem_top10"][:, :1].astype(np.int64)
        assert len(top_te) == len(test) and len(top_nu) == n
        dt_te = np.expm1(pair_features(ts_te, rt_te, ts, rt, top_te)["log_dt_median"][:, 0])
        dt_nu = np.expm1(pair_features(ts, rt, ts, rt, top_nu)["log_dt_median"][:, 0])
        lfdr = te["lfdr"]
        print("\n[5 vs 5, best memory match] |median time difference| in days, p10/p25/p50/p75/p90")
        print(f"  null (training instance vs other items): {describe_days(dt_nu)}")
        print(f"  test, all queries                      : {describe_days(dt_te)}")
        print(f"  test, M4 lfdr <= 0.5                   : {describe_days(dt_te[lfdr <= 0.5])}")
        print(f"  test, M4 lfdr > 0.5                    : {describe_days(dt_te[lfdr > 0.5])}")
        regime = {}
        for d in (30, 90, 365):
            regime[d] = {"null": float((dt_nu <= d).mean()), "test": float((dt_te <= d).mean()),
                         "test_lfdr_le_0.5": float((dt_te[lfdr <= 0.5] <= d).mean())}
            print(f"  share within {d:>3d} days: null {regime[d]['null']:.4f} | test {regime[d]['test']:.4f} "
                  f"| test lfdr<=0.5 {regime[d]['test_lfdr_le_0.5']:.4f}")
    else:
        print(f"\n(no M4 outputs under {m4_dir}; 5-vs-5 view skipped)")

    summary = {"bm25_odd": base, "models_odd": results, "auc_odd": auc, "gain_r1": gain,
               "gate": GATE_R1, "passed": passed, "bm25_all": recall_from_positions(bm25_pos),
               "regime_5v5": regime, "minutes": (time.time() - t_start) / 60.0}
    with open(out_dir / "d2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_dir}/d2_summary.json | total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
