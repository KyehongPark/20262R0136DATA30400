#!/usr/bin/env python
"""Graph line, Phase 0: are the near misses siblings of the top 10? (CPU, validation only)

Pre-registered in claude/gnn_preregistration.md (section 3) before any graph
run. The definitions and thresholds below are copied from there; they are not
tuned on these numbers.

Why. Every catalog item is its own class, so edges between similar items join
different items that compete for the same query (heterophily with respect to
the target). A one-hop graph feature can still help in two ways. G3 adds, over
the cross-encoder top-50 of a query, the low-pass signal A_hat X (product-line
evidence) and the high-pass signal X - A_hat X (how a candidate differs from
its siblings), with the reranker MLP as the learned weight (SGC: one
propagation step, computed once). That can only lift a near miss into the top
10 if near-miss gold items sit close to the current top 10 more often than the
other candidates at the same ranks. G2 (two-hop neighbour memory) further needs
that close top-10 item to carry stored training reviews. This script measures
both on the final Stage 8 validation grid. It trains nothing, reads no test
data and changes no prediction; validation labels are used only to measure.

Inputs:
  outputs/<memory_tag>/scores_val_mem.npz   out-of-fold scores of the final
      reranker averaged over the CV repeats (the ranking that
      scripts/compare_val_grids.py reads), candidates, gold items and the
      simulated "seen" flags
  outputs/biencoder/<emb_run>/embeddings/items.f16.npy   item embeddings of
      the contriever bi-encoder (catalog text only), cosine similarity
  data/catalog.json (store names), data/train_gold.json (memory membership,
      rebuilt exactly as Stage 8 builds the simulated memory)
  outputs/<hybrid_tag>/raw_val.npz, configs/<hybrid_tag>_best.json
      (informational part only: the cross-encoder top-50 of Phase 1)

Definitions:
  top10(q)  the 10 best candidates of q by the final averaged score
  s(c)      max over t in top10(q), t != c, of cos(c, t)
  N         near-miss queries: gold item at final rank 11-50
  control   every non-gold candidate at final rank 11-50 of the queries in N
  tau*      90th percentile of s over the control set, so the control share
            with s >= tau* is 10% by construction. Frozen in
            outputs/graph/g0_tau.json and reused unchanged in Phase 1.

Rule G3: share of near-miss gold items with s(gold) >= tau* >= 0.20 (lift >= 2
         over the control) AND at least 50 such queries -> PASS, else STOP.
Rule G2: unseen-simulated near-miss queries only. m(c) = 1 if some item of
         top10(q) that has stored reviews in the simulation has cos >= tau*
         with c. PASS if the share of gold items with m = 1 >= 2.0 x the control
         share (same definition on the control candidates of these queries)
         AND at least 25 such queries, else STOP.
Phase 1 variants allowed by the outcome: (a) G3 if G3 passed, (b) G3 + G2 if
both passed, (c) G2 alone only if G2 passed and G3 failed.

Informational only (no decision): gold rank buckets, quantiles of s, the seen /
unseen split, same-store versions of both rules, rank-1 siblings of the hits at
rank 2-10, and the shape of the Phase 1 graph (cross-encoder top-50 at tau*).

Usage (from the repository root; CPU, about a minute):
    python scripts/g0_graph_error_anatomy.py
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

from scripts.stage4_hybrid import fused_scores, fusion_config_path, load_raw  # noqa: E402
from scripts.stage5_category import load_fusion_config  # noqa: E402
from src import config  # noqa: E402
from src.data import (  # noqa: E402
    as_text,
    build_item_index,
    gold_indices,
    load_catalog,
    load_train,
    make_split,
)
from src.dense import l2_normalize  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402

TOP = config.TOP_K          # 10
DEPTH = 50                  # final ranks needed by the definitions
NEAR_LO, NEAR_HI = 11, 50   # 1-based final ranks of a near miss
CONTROL_QUANTILE = 0.90
G3_MIN_SHARE, G3_MIN_QUERIES = 0.20, 50
G2_MIN_LIFT, G2_MIN_QUERIES = 2.0, 25
BUCKETS = [("1", 1, 1), ("2-10", 2, 10), ("11-20", 11, 20), ("21-50", 21, 50),
           ("51-100", 51, 100), ("101+ (in candidates)", 101, 10 ** 9)]


def log(message: str = "") -> None:
    print(message, flush=True)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def describe(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"n": 0}
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return {"n": int(len(values)), "mean": float(values.mean()), "p10": float(q[0]),
            "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]), "p90": float(q[4])}


def fmt_quantiles(d: dict) -> str:
    if d.get("n", 0) == 0:
        return "n/a"
    return "n={n:,} mean={mean:.3f} p10={p10:.3f} p25={p25:.3f} median={p50:.3f} " \
           "p75={p75:.3f} p90={p90:.3f}".format(**d)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def load_grid(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError("{} not found. Run Stage 8 for this tag first.".format(path))
    with np.load(path) as data:
        grid = {key: data[key] for key in data.files}
    for key in ("cand", "valid", "scores", "gold", "seen"):
        if key not in grid:
            raise KeyError("{} has no '{}'".format(path, key))
    grid["valid"] = grid["valid"].astype(bool)
    grid["seen"] = grid["seen"].astype(bool)
    grid["gold"] = grid["gold"].astype(np.int64)
    return grid


def load_item_embeddings(path: Path, n_items: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError("{} not found.".format(path))
    emb = l2_normalize(np.load(path).astype(np.float32))
    assert emb.shape[0] == n_items, (emb.shape, n_items)
    return emb


def store_ids(catalog) -> np.ndarray:
    """Integer id of every item's store name (lower-cased), -1 when empty."""
    names = [as_text(item.get("store")).strip().lower() for item in catalog]
    table = {}
    out = np.full(len(names), -1, dtype=np.int64)
    for i, name in enumerate(names):
        if name:
            out[i] = table.setdefault(name, len(table))
    return out


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def top10_similarities(rows: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """cos(c, t) for the first DEPTH ranked items c and the top-10 items t: (n, DEPTH, TOP)."""
    n = rows.shape[0]
    sims = np.empty((n, DEPTH, TOP), dtype=np.float32)
    for q in range(n):
        e = emb[rows[q, :DEPTH]]  # (DEPTH, H)
        sims[q] = e @ e[:TOP].T
    return sims


def gold_vs_control(flag: np.ndarray, near: np.ndarray, gpos: np.ndarray, control: np.ndarray,
                    subset: np.ndarray) -> dict:
    """Share of near-miss gold items and of control candidates for which flag is set.

    flag: (n, DEPTH) bool per ranked position; near / subset: (n,) bool;
    gpos: (n,) 0-based gold position; control: (n, DEPTH) bool.
    """
    q = np.flatnonzero(near & subset)
    gold_flag = flag[q, gpos[q]]
    ctrl_flag = flag[control & subset[:, None]]
    gold_share = float(gold_flag.mean()) if len(q) else float("nan")
    ctrl_share = float(ctrl_flag.mean()) if ctrl_flag.size else float("nan")
    lift = gold_share / ctrl_share if ctrl_share > 0 else float("inf")
    return {"queries": int(len(q)), "gold_count": int(gold_flag.sum()), "gold_share": gold_share,
            "control_n": int(ctrl_flag.size), "control_share": ctrl_share, "lift": lift}


def fmt_rule(label: str, r: dict) -> str:
    return "  {:<34} gold {:.3f} ({:,} of {:,} queries) | control {:.3f} (n={:,}) | " \
           "lift {:.2f}".format(label, r["gold_share"], r["gold_count"], r["queries"],
                                r["control_share"], r["control_n"], r["lift"])


def phase1_graph_shape(args, base_out: Path, grid: dict, emb: np.ndarray, tau: float,
                       near: np.ndarray) -> dict:
    """Degree statistics of the Phase 1 graph (cross-encoder top-50, edges cos >= tau*)."""
    raw = load_raw(base_out / args.hybrid_tag / "raw_val.npz", config.VAL_SIZE, args.k,
                   args.dense_run, args.dense_run2)
    if raw is None:
        log("  {}/raw_val.npz not found or of another setting: skipped".format(args.hybrid_tag))
        return {}
    if not np.array_equal(raw["cand"], grid["cand"]):
        log("  candidates of {} differ from the Stage 8 grid: skipped".format(args.hybrid_tag))
        return {}
    fusion_cfg = load_fusion_config(fusion_config_path(args.hybrid_tag))
    top, _, _ = rank_candidates(fused_scores(fusion_cfg, raw), raw["valid"], raw["cand"],
                                topk=args.rerank_n)
    top = top.astype(np.int64)  # (n, rerank_n) items scored by the cross-encoder
    degree = np.empty(top.shape, dtype=np.int64)
    for q in range(top.shape[0]):
        e = emb[top[q]]
        sim = e @ e.T
        np.fill_diagonal(sim, -np.inf)
        degree[q] = (sim >= tau).sum(axis=1)
    gold = grid["gold"]
    in_top = top == gold[:, None]  # (n, rerank_n)
    q_near = np.flatnonzero(near)
    near_in = in_top[q_near].any(axis=1)
    q_in = q_near[near_in]
    gold_deg = degree[q_in][in_top[q_in]]
    ctrl_deg = degree[q_in][~in_top[q_in]]
    out = {"rerank_n": int(args.rerank_n),
           "mean_degree": float(degree.mean()), "median_degree": float(np.median(degree)),
           "isolated_share": float((degree == 0).mean()),
           "queries_with_an_edge": float((degree > 0).any(axis=1).mean()),
           "near_miss_gold_in_ce_top": float(near_in.mean()) if len(q_near) else float("nan"),
           "near_miss_gold_degree": describe(gold_deg.astype(np.float64)),
           "near_miss_other_degree": describe(ctrl_deg.astype(np.float64))}
    log("  graph over the cross-encoder top-{}: mean degree {:.2f}, median {:.0f}, isolated "
        "nodes {:.1%}, queries with at least one edge {:.1%}".format(
            args.rerank_n, out["mean_degree"], out["median_degree"], out["isolated_share"],
            out["queries_with_an_edge"]))
    log("  near-miss gold items inside the cross-encoder top-{}: {:.1%} (graph features are 0 "
        "outside it)".format(args.rerank_n, out["near_miss_gold_in_ce_top"]))
    log("  degree of those gold items: {}".format(fmt_quantiles(out["near_miss_gold_degree"])))
    log("  degree of the other candidates of the same queries: {}".format(
        fmt_quantiles(out["near_miss_other_degree"])))
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--memory_tag", default="memory_s1k2r2", help="Stage 8 output folder")
    parser.add_argument("--emb_run", default="contriever_r2",
                        help="bi-encoder run whose item embeddings define cosine similarity")
    parser.add_argument("--hybrid_tag", default="hybrid3r2", help="Stage 4 candidates")
    parser.add_argument("--dense_run", default="main_r2", help="as in the Stage 4 run")
    parser.add_argument("--dense_run2", default="contriever_r2", help="as in the Stage 4 run")
    parser.add_argument("--k", type=int, default=100, help="must match the Stage 4 run")
    parser.add_argument("--rerank_n", type=int, default=50, help="cross-encoder depth")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--overwrite_tau", action="store_true",
                        help="replace a frozen outputs/graph/g0_tau.json that differs")
    args = parser.parse_args()
    t_start = time.time()
    base_out = config.OUTPUT_DIR
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    out_dir = base_out / "graph"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"memory_tag": args.memory_tag, "emb_run": args.emb_run}

    # ------------------------------------------------------------------ #
    section("0. Inputs and sanity checks")
    grid = load_grid(base_out / args.memory_tag / "scores_val_mem.npz")
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    _, id2idx = build_item_index(catalog)
    n_items = len(catalog)
    gold_all = gold_indices(train, id2idx)
    fit_pos, val_pos = make_split(len(train))
    gold, seen = grid["gold"], grid["seen"]
    n = len(gold)
    if not np.array_equal(gold, gold_all[val_pos]):
        raise ValueError("the grid's gold items are not the validation split of train_gold.json")
    expected_seen = np.zeros(n, dtype=bool)  # same draw as scripts/stage8_memory.py
    expected_seen[np.random.RandomState(args.seed).permutation(n)[:n // 2]] = True
    if not np.array_equal(seen, expected_seen):
        raise ValueError("the grid's 'seen' flags differ from the Stage 8 draw")
    emb = load_item_embeddings(base_out / "biencoder" / args.emb_run / "embeddings" /
                               "items.f16.npy", n_items)
    log("  grid {}: {:,} queries x {} candidate slots | item embeddings {} {}".format(
        args.memory_tag, n, grid["cand"].shape[1], args.emb_run, emb.shape))

    # Memory membership in the simulation: the 18,000 other training instances
    # store 2 reviews each, and the "seen" validation items store their own 2.
    has_mem = np.zeros(n_items, dtype=bool)
    has_mem[gold_all[fit_pos]] = True
    has_mem[gold[seen]] = True
    assert not has_mem[gold[~seen]].any(), "unseen validation items must have no memory"

    width = grid["cand"].shape[1]
    rows, sorted_scores, rank0 = rank_candidates(grid["scores"], grid["valid"], grid["cand"],
                                                 gold=gold, topk=width)
    assert np.isfinite(sorted_scores[:, :DEPTH]).all(), "fewer than 50 valid candidates"
    rows = rows.astype(np.int64)
    rank = np.where(rank0 < width, rank0 + 1, 0)  # 1-based final rank, 0 = not a candidate
    gpos = np.where(rank > 0, rank - 1, -1)

    def hit(lo: int, hi: int) -> np.ndarray:
        return (rank >= lo) & (rank <= hi)

    sanity = {"r1": float(hit(1, 1).mean()), "r10": float(hit(1, TOP).mean()),
              "r50": float(hit(1, 50).mean()), "candidate_recall": float((rank > 0).mean())}
    report["sanity"] = sanity
    log("  final ranking: R@1 {r1:.4f} R@10 {r10:.4f} R@50 {r50:.4f} candidate recall "
        "{candidate_recall:.4f}".format(**sanity))
    log("  (expected for memory_s1k2r2: 0.4235 / 0.7405 / 0.9100 / 0.9760)")

    buckets = {}
    for group, mask in (("all", np.ones(n, dtype=bool)), ("seen", seen), ("unseen", ~seen)):
        counts = {label: int((hit(lo, hi) & mask).sum()) for label, lo, hi in BUCKETS}
        counts["not in candidates"] = int(((rank == 0) & mask).sum())
        buckets[group] = counts
        log("  gold rank buckets [{:<6}] {}".format(group, " | ".join(
            "{} {}".format(k, v) for k, v in counts.items())))
    report["gold_rank_buckets"] = buckets

    # ------------------------------------------------------------------ #
    section("1. Similarity of every ranked item to the top 10")
    t0 = time.time()
    sims = top10_similarities(rows, emb)  # (n, DEPTH, TOP)
    own = np.arange(TOP)
    sims_other = sims.copy()
    sims_other[:, own, own] = -np.inf  # an item is not its own sibling
    s = sims_other.max(axis=2)  # (n, DEPTH)
    stores = store_ids(catalog)[rows[:, :DEPTH]]  # (n, DEPTH)
    same_store = (stores[:, :, None] == stores[:, None, :TOP]) & (stores[:, :, None] >= 0)
    same_store[:, own, own] = False
    mem_top = has_mem[rows[:, :TOP]]  # (n, TOP)
    log("  done in {:.1f}s; top-10 slots with stored reviews: seen queries {:.1%}, unseen "
        "{:.1%}".format(time.time() - t0, mem_top[seen].mean(), mem_top[~seen].mean()))

    near = hit(NEAR_LO, NEAR_HI)
    pos = np.arange(DEPTH)
    band = (pos >= NEAR_LO - 1) & (pos <= NEAR_HI - 1)
    control = near[:, None] & band[None, :] & (pos[None, :] != gpos[:, None])  # (n, DEPTH)
    ctrl_s = s[control]
    if not near.any() or ctrl_s.size == 0:
        raise ValueError("no near-miss queries: nothing to measure")
    tau = float(np.quantile(ctrl_s, CONTROL_QUANTILE))
    q_near = np.flatnonzero(near)
    gold_s = s[q_near, gpos[q_near]]
    log("  near-miss queries (gold at final rank {}-{}): {:,} ({:.1%}); control candidates: "
        "{:,}".format(NEAR_LO, NEAR_HI, len(q_near), near.mean(), ctrl_s.size))
    log("  tau* = {:.6f} (90th percentile of s over the control set)".format(tau))
    report["n_near"] = int(len(q_near))
    report["tau"] = tau
    report["s_quantiles"] = {"near_miss_gold": describe(gold_s), "control": describe(ctrl_s)}
    log("  s of near-miss gold items: {}".format(
        fmt_quantiles(report["s_quantiles"]["near_miss_gold"])))
    log("  s of control candidates  : {}".format(fmt_quantiles(report["s_quantiles"]["control"])))

    tau_path = out_dir / "g0_tau.json"
    if tau_path.exists() and not args.overwrite_tau:
        with tau_path.open("r", encoding="utf-8") as f:
            frozen = float(json.load(f)["tau"])
        if abs(frozen - tau) > 1e-6:
            raise SystemExit("tau* = {:.6f} differs from the frozen value {:.6f} in {}; the "
                             "inputs changed. Check them before using --overwrite_tau.".format(
                                 tau, frozen, tau_path))
        log("  tau* agrees with the frozen value in {}".format(tau_path))
    else:
        with tau_path.open("w", encoding="utf-8") as f:
            json.dump({"tau": tau, "definition": "90th percentile of s(c) = max cos(c, t), t in "
                       "top10(q), over the non-gold candidates at final rank 11-50 of the "
                       "near-miss validation queries", "memory_tag": args.memory_tag,
                       "emb_run": args.emb_run}, f, indent=2)
        log("  tau* frozen in {}".format(tau_path))

    # ------------------------------------------------------------------ #
    section("2. Pre-registered rules")
    everyone = np.ones(n, dtype=bool)
    sibling = s >= tau
    g3 = gold_vs_control(sibling, near, gpos, control, everyone)
    g3_pass = g3["gold_share"] >= G3_MIN_SHARE and g3["gold_count"] >= G3_MIN_QUERIES
    log(fmt_rule("G3  s >= tau* (all near misses)", g3))
    log("      rule: gold share >= {:.2f} and >= {} queries -> {}".format(
        G3_MIN_SHARE, G3_MIN_QUERIES, "PASS" if g3_pass else "STOP"))

    mem_sibling = ((sims_other >= tau) & mem_top[:, None, :]).any(axis=2)  # (n, DEPTH)
    g2 = gold_vs_control(mem_sibling, near, gpos, control, ~seen)
    g2_pass = (g2["gold_share"] >= G2_MIN_LIFT * g2["control_share"]
               and g2["gold_count"] >= G2_MIN_QUERIES)
    log(fmt_rule("G2  memory sibling (unseen only)", g2))
    log("      rule: gold share >= {:.1f} x control share and >= {} queries -> {}".format(
        G2_MIN_LIFT, G2_MIN_QUERIES, "PASS" if g2_pass else "STOP"))
    report["rules"] = {"G3": dict(g3, passed=bool(g3_pass)), "G2": dict(g2, passed=bool(g2_pass))}

    # ------------------------------------------------------------------ #
    section("3. Informational (no decision)")
    info = {}
    for group, mask in (("seen", seen), ("unseen", ~seen)):
        info["G3_" + group] = gold_vs_control(sibling, near, gpos, control, mask)
        log(fmt_rule("G3 on {} near misses".format(group), info["G3_" + group]))
    info["G3_same_store"] = gold_vs_control(same_store.any(axis=2), near, gpos, control, everyone)
    log(fmt_rule("G3 same store as a top-10 item", info["G3_same_store"]))
    store_mem = (same_store & mem_top[:, None, :]).any(axis=2)
    info["G2_same_store"] = gold_vs_control(store_mem, near, gpos, control, ~seen)
    log(fmt_rule("G2 same store, memory item (unseen)", info["G2_same_store"]))
    info["G2_seen"] = gold_vs_control(mem_sibling, near, gpos, control, seen)
    log(fmt_rule("G2 definition on seen near misses", info["G2_seen"]))

    # Hits at rank 2-10: is the rank-1 item a sibling of the gold item?
    q2 = np.flatnonzero(hit(2, TOP))
    gold_r1 = sims[q2, gpos[q2], 0] >= tau
    other = ((pos >= 1) & (pos < TOP))[None, :] & (pos[None, :] != gpos[q2][:, None])
    other_r1 = sims[q2][:, :, 0][other] >= tau
    info["rank1_sibling_of_hits_2_10"] = {
        "queries": int(len(q2)), "gold_share": float(gold_r1.mean()) if len(q2) else float("nan"),
        "other_share": float(other_r1.mean()) if other_r1.size else float("nan")}
    log("  hits at rank 2-10: {:,} queries; rank-1 item is a sibling (cos >= tau*) of the gold "
        "item for {:.1%}, of the other items at rank 2-10 for {:.1%}".format(
            len(q2), info["rank1_sibling_of_hits_2_10"]["gold_share"],
            info["rank1_sibling_of_hits_2_10"]["other_share"]))
    try:
        info["phase1_graph"] = phase1_graph_shape(args, base_out, grid, emb, tau, near)
    except Exception as exc:  # informational only: never block the decision
        log("  Phase 1 graph shape skipped: {}: {}".format(type(exc).__name__, exc))
        info["phase1_graph"] = {"error": str(exc)}
    report["informational"] = info

    # ------------------------------------------------------------------ #
    section("Decision")
    if g3_pass and g2_pass:
        variants = ["(a) G3", "(b) G3 + G2"]
    elif g3_pass:
        variants = ["(a) G3"]
    elif g2_pass:
        variants = ["(c) G2 alone"]
    else:
        variants = []
    log("DECISION G3: {}".format("PASS" if g3_pass else "STOP"))
    log("DECISION G2: {}".format("PASS" if g2_pass else "STOP"))
    log("Phase 1 variants: {}".format(", ".join(variants) if variants
                                      else "none - the graph line stops here"))
    report.update({"phase1_variants": variants,
                   "minutes": round((time.time() - t_start) / 60.0, 2)})
    out = out_dir / "g0_report.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("Report written to {} ({:.1f} min)".format(out, (time.time() - t_start) / 60.0))


if __name__ == "__main__":
    main()
