#!/usr/bin/env python
"""Stage 8 - training reviews as a second description of an item (k-NN memory).

Stage 7 showed that many test queries are about products that also have a
training instance. For such a product the five training reviews describe the
item in the same language as the query, so "query reviews vs the stored
training reviews of a candidate" is strong extra evidence. This is ordinary
nearest-neighbour use of the labeled training set: no test label is involved
and no item is removed from the candidates.

Memory score: BM25 between the query reviews and the review set stored for an
item (src/memory.py). The resulting features are added to the listwise reranker.

Validation. No validation item has training reviews, so "seen product" queries
are simulated with the 2,000 validation instances:
  * the memory holds 2 random reviews of each of the 18,000 other training
    instances;
  * a random half of the validation instances ("seen") also store 2 of their
    own reviews; the other half ("unseen") store nothing;
  * the memory features of a validation query use only its other 3 reviews,
    so a query never meets its own text in the memory;
  * the features are averaged over several random draws of these subsets.
The catalog features (BM25, bi-encoder, cross-encoder) are the cached ones
computed from all 5 reviews, exactly as for the test queries.

Test. The memory holds all 20,000 training instances. Two variants are written:
  matched : average over random draws of 3 query reviews against 2 stored
            reviews - the regime the reranker was trained in;
  full    : 5 query reviews against 5 stored reviews - more evidence, but
            stronger than anything the reranker saw in the simulation.

Requires: outputs/hybrid/raw_{val,test}.npz (Stage 4) and
          outputs/crossencoder/<ce_run>/ce_{val,test}.npz with --rerank_n columns
          (python scripts/stage6_crossencoder.py --mode predict --rerank_n 50).

Synthetic memory (strategy S1, optional, --syn_task). Products without
training reviews get no memory evidence at all. Stage 10 asked GPT-4o mini for
short shopper-style texts written from each product's metadata (never from
reviews); they form a second index (src/synmem.py) that holds exactly the
products without stored reviews of the regime:
  simulation : products that are not training items + the "unseen" half of
               the validation items;
  test       : products that are not training items.
Both regimes query it with all 5 reviews: the texts come from metadata, so a
query can never meet its own reviews there, and validation and test see the
same regime. The features are the memory features under a "syn_" prefix; the
feature set base+ce+mem+syn then becomes the final system of this stage.

Review dates (M5, optional, --time_feats). Reviews of one product are written
during its selling life, so the dates of the query reviews and of a candidate's
stored reviews agree more for the right product than for look-alikes (D2 probe:
within the BM25 top-20 of the stored sets, date agreement separates the right
set better than the text score). Two features per candidate with stored
reviews: closeness of the median dates and of the closest pair of dates
(src/memory.py, TIME_FEATURES). They are always computed with 3 query reviews
against 2 stored reviews, averaged over the random draws - in the simulation and
on the test set (the draws of the "matched" variant) - so the reranker sees the
same feature distribution in training and at test time. They are added on top
of the final feature set (base+ce+mem+syn+time).

Date-aware memory ranking (M6, optional, --date_rank, needs --time_feats). The
rank and margin features of the memory come from the text score alone. With
--date_rank the text top-K stored sets of every query are also re-ordered by
z_text + beta_med * closeness_median + beta_min * closeness_min, and four rank /
margin features of that order are added (src/memory.py, DATE_RANK_FEATURES).
beta is fit once, on training labels only: in the first simulation draw, each
of the 18,000 non-validation training items is queried with its 3 reviews that
are not stored, and a conditional logit over its text top-K learns how much a
date agreement is worth in z units. Like the date features, the M6 features are
always computed with 3 query reviews against 2 stored reviews (simulation, and
the 'matched' draws on the test set, used in both test variants).

The settings go to configs/<tag>_best.json (configs/memory_best.json by default).

Usage (from the repository root):
    python scripts/stage8_memory.py --smoke
    python scripts/stage8_memory.py
    python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2 --ce_run k1r2_tta --tag memory_s1k2r2_m5 \
        --syn_task syn_memory_v1 --time_feats
    python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2 --ce_run k5r2_tta --tag memory_s1k5r2_m6 \
        --syn_task syn_memory_v1 --time_feats --date_rank
    python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
        --ce_run r1 --tag memory3
    python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
        --ce_run k1 --tag memory_s1 --syn_task syn_memory_v1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from scripts.stage1_bm25 import analyzer_key, load_best_config  # noqa: E402
from scripts.stage4_hybrid import (  # noqa: E402
    better,
    evaluate_scores,
    fused_scores,
    fusion_config_path,
    load_raw,
)
from scripts.stage5_category import load_fusion_config  # noqa: E402
from scripts.stage6_crossencoder import (  # noqa: E402
    CE_FEATURES,
    ce_feature_pack,
    load_ce_scores,
    to_grid,
)
from src import config  # noqa: E402
from src.data import (  # noqa: E402
    as_text,
    build_item_index,
    gold_indices,
    load_catalog,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.dense import get_device  # noqa: E402
from src.evalu import format_metrics, per_instance_records, write_jsonl  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402
from src.llm_client import LLM_LOG_DIR  # noqa: E402
from src.memory import (  # noqa: E402
    DATE_RANK_FEATURES,
    DATE_RANK_TOP_K,
    MEM_FEATURES,
    TIME_FEATURES,
    build_memory,
    fit_date_weights,
    memory_features,
    memory_query,
    review_days,
    time_features,
)
from src.rerank import (  # noqa: E402
    build_features,
    cross_val_predict,
    fit_reranker,
    gold_columns,
    predict_reranker,
    retrieval_feature_names,
    stack_features,
)
from src.submit import validate_submission, write_submission  # noqa: E402
from src.synmem import SYN_FEATURES, build_syn_index, load_syn_tokens, to_syn_names  # noqa: E402
from src.text import TokenTransform, tokenize  # noqa: E402

N_REVIEWS = config.N_REVIEWS
Q_REVIEWS, M_REVIEWS = 3, 2  # reviews used by a query / stored in the memory
MEM_GRID = [(k1, b) for k1 in (1.2, 2.4, 3.6) for b in (0.5, 0.75, 0.9)]
RERANKER_CONFIGS = [("linear", 0), ("mlp16", 16)]
FIELD = {"reviews": 1.0}
M5_MIN_GAIN = 0.005  # pre-registered gate of the review-date features (claude/m5_preregistration.md)
M6_MIN_GAIN = 0.005  # pre-registered gate of the date-aware ranking (claude/m6_preregistration.md)


def log(message: str = "") -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dense_run", default="main", help="run name under outputs/biencoder/")
    p.add_argument("--dense_run2", default="",
                   help="second bi-encoder run of the Stage 4 candidates (if any)")
    p.add_argument("--ce_run", default="main", help="run name under outputs/crossencoder/")
    p.add_argument("--hybrid_tag", default="hybrid", help="Stage 4 output folder to read")
    p.add_argument("--tag", default="memory", help="output folder of this stage")
    p.add_argument("--k", type=int, default=100, help="must match the Stage 4 run")
    p.add_argument("--rerank_n", type=int, default=50, help="cross-encoder depth to use")
    p.add_argument("--draws", type=int, default=4, help="random review-subset draws to average")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cv_repeats", type=int, default=3)
    p.add_argument("--rr_epochs", type=int, default=300, help="feature-reranker epochs")
    p.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    p.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--smoke", action="store_true", help="200 val / 300 test queries, 1 draw")
    p.add_argument("--syn_task", default="",
                   help="task folder under llm_logs/ with the GPT-4o mini product texts "
                        "(e.g. syn_memory_v1); empty = no synthetic memory")
    p.add_argument("--time_feats", action="store_true",
                   help="M5: add the review-date features of src/memory.py (TIME_FEATURES) "
                        "on top of the final feature set")
    p.add_argument("--date_rank", action="store_true",
                   help="M6 (needs --time_feats): add the date-aware memory ranking features "
                        "(DATE_RANK_FEATURES) on top of the final feature set")
    p.add_argument("--val_only", action="store_true",
                   help="validation simulation only (no test cross-encoder scores needed): "
                        "writes <tag>/scores_val_mem.npz and metrics.json, then stops. Used "
                        "for a gate before any test scoring (K7)")
    p.add_argument("--dump_feats", action="store_true",
                   help="E1: also save the final-set reranker inputs (validation and the "
                        "mem_full test variant) to <tag>/rerank_inputs_mem_full.npz")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def subsets(rng: np.random.RandomState, n: int, total: int, size: int) -> np.ndarray:
    """(n, size) distinct random indices in [0, total) for every row."""
    return np.argsort(rng.rand(n, total), axis=1)[:, :size]


def pick(token_lists, indices) -> List[List[str]]:
    return [token_lists[int(j)] for j in indices]


def first_rows(arrays: Dict[str, np.ndarray], m: int) -> Dict[str, np.ndarray]:
    return {name: value[:m] for name, value in arrays.items()}


def catalog_features(raw, base, ce_scores, top, k: int) -> Dict[str, np.ndarray]:
    """Stage 4 retrieval features plus Stage 6 cross-encoder features, each (n, C)."""
    grid, scored = to_grid(raw["cand"], raw["valid"], top, ce_scores)
    pack = ce_feature_pack(grid, scored, base)
    feats = build_features(raw, k)
    for name in CE_FEATURES:
        feats[name] = pack[name]
    return feats


def tune_memory(index, q_seen, gold_docs: np.ndarray, grid):
    """Pick BM25 (k1, b) of the memory by the rank of the correct stored review set."""
    best, best_key, table = None, None, []
    for k1, b in grid:
        index.set_params(FIELD, k1, b)
        rank = index.search(q_seen, topk=10, gold=gold_docs).gold_rank
        row = {"k1": k1, "b": b, "R@1": float((rank < 1).mean()),
               "R@10": float((rank < 10).mean()), "R@100": float((rank < 100).mean())}
        table.append(row)
        log("    memory BM25 k1={:<4g} b={:<4g}  correct stored set: R@1={:.4f} R@10={:.4f} "
            "R@100={:.4f}".format(k1, b, row["R@1"], row["R@10"], row["R@100"]))
        key = (round(row["R@10"], 6), row["R@1"])
        if best_key is None or key > best_key:
            best, best_key = (k1, b), key
    return best, table


def accumulate(total, part, weight: float):
    if total is None:
        return {name: value.astype(np.float64) * weight for name, value in part.items()}
    for name, value in part.items():
        total[name] += value * weight
    return total


def simulate_memory(args, train_tokens, fit_pos, val_pos, seen, gold_all, val_gold,
                    n_items: int, transform, bm25_cfg, cand, grid, days=None,
                    date_rank: bool = False):
    """Memory features of the validation queries, averaged over random draws.

    days: optional (n_train, 5) review dates (M5); the date features then use the
    same query / stored review subsets as the text memory of each draw.
    date_rank (M6, needs days): fit beta on the non-validation training items in
    the first draw and add the date-aware ranking features in every draw.
    Returns (features, stats, BM25 params, tuning table, date-rank info or None)."""
    assert Q_REVIEWS + M_REVIEWS == N_REVIEWS
    assert days is not None or not date_rank, "--date_rank needs the review dates"
    feats_total, stats_total, params, table = None, None, None, []
    beta, dr_info = None, None
    seen_idx = np.flatnonzero(seen)
    for d in range(args.draws):
        rng = np.random.RandomState(args.seed + 101 * (d + 1))
        perm = subsets(rng, len(val_pos), N_REVIEWS, N_REVIEWS)  # (n_val, 5) random order
        q_tokens = [pick(train_tokens[int(p)], perm[v, :Q_REVIEWS]) for v, p in enumerate(val_pos)]
        fit_idx = subsets(rng, len(fit_pos), N_REVIEWS, M_REVIEWS)  # (18000, 2)
        doc_tokens = [pick(train_tokens[int(p)], fit_idx[a]) for a, p in enumerate(fit_pos)]
        doc_items = [int(gold_all[p]) for p in fit_pos]
        doc_days = None
        if days is not None:
            doc_days = [days[int(p)][fit_idx[a]] for a, p in enumerate(fit_pos)]
        for v in seen_idx:  # "seen" validation items store their other 2 reviews
            p = int(val_pos[v])
            doc_tokens.append(pick(train_tokens[p], perm[v, Q_REVIEWS:]))
            doc_items.append(int(gold_all[p]))
            if doc_days is not None:
                doc_days.append(days[p][perm[v, Q_REVIEWS:]])
        index, vocab = build_memory(doc_tokens, transform)
        doc_of_item = np.full(n_items, -1, dtype=np.int64)
        doc_of_item[np.asarray(doc_items, dtype=np.int64)] = np.arange(len(doc_items))
        q = memory_query(q_tokens, vocab, transform, bm25_cfg["query_mode"], bm25_cfg["k3"])
        if params is None:
            gold_docs = doc_of_item[val_gold[seen_idx]]
            assert (gold_docs >= 0).all(), "seen validation items must be stored"
            log("  Review-to-review retrieval for the 'seen' queries ({} query reviews vs {} stored "
                "reviews, {:,} stored sets):".format(Q_REVIEWS, M_REVIEWS, len(doc_items)))
            params, table = tune_memory(index, q[seen_idx], gold_docs, grid)
            log("  -> memory BM25: k1={:g} b={:g}".format(params[0], params[1]))
        index.set_params(FIELD, params[0], params[1])
        q_days, doc_days_arr = None, None
        if doc_days is not None:
            q_days = np.stack([days[int(p)][perm[v, :Q_REVIEWS]] for v, p in enumerate(val_pos)])
            doc_days_arr = np.stack(doc_days)
        if date_rank and beta is None:
            # Training labels only: every non-validation training item is queried
            # with its 3 reviews that are not stored in this draw; its own stored
            # set (row a of the index, same order as fit_pos) is the right answer.
            rest = np.array([[j for j in range(N_REVIEWS) if j not in set(row.tolist())]
                             for row in fit_idx])  # (n_fit, 3)
            fit_q = memory_query([pick(train_tokens[int(p)], rest[a]) for a, p in enumerate(fit_pos)],
                                 vocab, transform, bm25_cfg["query_mode"], bm25_cfg["k3"])
            fit_days = np.stack([days[int(p)][rest[a]] for a, p in enumerate(fit_pos)])
            t0 = time.time()
            beta, dr_info = fit_date_weights(fit_q, index.Wt, fit_days, doc_days_arr,
                                             np.arange(len(fit_pos)), top_k=DATE_RANK_TOP_K)
            log("  Date-aware ranking (M6): beta fit on {:,} training items ({} vs {} reviews, "
                "text top-{}; {:.0f}s)".format(dr_info["queries"], Q_REVIEWS, M_REVIEWS,
                                               dr_info["top_k"], time.time() - t0))
            log("    right stored set inside the text top-{}: {:.4f} | theta (z, med, min) = {} | "
                "beta_med {:.3f}, beta_min {:.3f} (z units per unit of closeness)".format(
                    dr_info["top_k"], dr_info["right_set_in_top_k"],
                    " / ".join("{:.4f}".format(v) for v in dr_info["theta"]),
                    dr_info["beta_med"], dr_info["beta_min"]))
            log("    right stored set, text order R@1 {:.4f} R@10 {:.4f} -> text + dates R@1 {:.4f} "
                "R@10 {:.4f} (in-sample, 3 parameters)".format(
                    dr_info["text_r1"], dr_info["text_r10"], dr_info["combined_r1"],
                    dr_info["combined_r10"]))
        dr_args = (q_days, doc_days_arr, beta, DATE_RANK_TOP_K) if date_rank else None
        feats, stats = memory_features(q, index.Wt, doc_of_item, cand, date_rank=dr_args)
        if doc_days is not None:
            feats.update(time_features(q_days, doc_days_arr, doc_of_item, cand))
        feats_total = accumulate(feats_total, feats, 1.0 / args.draws)
        stats_total = accumulate(stats_total, stats, 1.0 / args.draws)
    feats_avg = {name: value.astype(np.float32) for name, value in feats_total.items()}
    if dr_info is not None:
        dr_info["beta"] = [float(beta[0]), float(beta[1])]
    return feats_avg, stats_total, params, table, dr_info


def test_memory(args, train_tokens, test_tokens, gold_all, n_items: int, transform, bm25_cfg,
                params, cand, matched: bool, train_days=None, test_days=None, beta=None):
    """Memory features of the test queries against all 20,000 training instances.

    With beta (M6, matched variant only) the date-aware ranking features are
    added, computed with the review subsets of each draw."""
    assert beta is None or (matched and train_days is not None and test_days is not None)
    n_train, n_test = len(train_tokens), len(test_tokens)
    doc_of_item = np.full(n_items, -1, dtype=np.int64)
    doc_of_item[np.asarray(gold_all, dtype=np.int64)] = np.arange(n_train)
    draws = args.draws if matched else 1
    feats_total, stats_total = None, None
    for d in range(draws):
        if matched:
            rng = np.random.RandomState(args.seed + 7919 * (d + 1))
            doc_idx = subsets(rng, n_train, N_REVIEWS, M_REVIEWS)
            q_idx = subsets(rng, n_test, N_REVIEWS, Q_REVIEWS)
            doc_tokens = [pick(train_tokens[i], doc_idx[i]) for i in range(n_train)]
            q_tokens = [pick(test_tokens[i], q_idx[i]) for i in range(n_test)]
        else:
            doc_tokens, q_tokens = train_tokens, test_tokens
        index, vocab = build_memory(doc_tokens, transform)
        index.set_params(FIELD, params[0], params[1])
        q = memory_query(q_tokens, vocab, transform, bm25_cfg["query_mode"], bm25_cfg["k3"])
        dr_args = None
        if beta is not None:
            dr_args = (np.take_along_axis(test_days, q_idx, axis=1),
                       np.take_along_axis(train_days, doc_idx, axis=1), beta, DATE_RANK_TOP_K)
        feats, stats = memory_features(q, index.Wt, doc_of_item, cand, date_rank=dr_args)
        feats_total = accumulate(feats_total, feats, 1.0 / draws)
        stats_total = accumulate(stats_total, stats, 1.0 / draws)
    feats_avg = {name: value.astype(np.float32) for name, value in feats_total.items()}
    return feats_avg, stats_total


def test_time_features(args, train_days: np.ndarray, test_days: np.ndarray, gold_all,
                       n_items: int, cand) -> Dict[str, np.ndarray]:
    """Review-date features of the test candidates in the simulation regime.

    3 query reviews against 2 stored reviews, with the same random draws as the
    'matched' memory of test_memory (same seeds, same order of the two subset
    calls), averaged over the draws. Both test variants use these features."""
    n_train, n_test = len(train_days), len(test_days)
    doc_of_item = np.full(n_items, -1, dtype=np.int64)
    doc_of_item[np.asarray(gold_all, dtype=np.int64)] = np.arange(n_train)
    total = None
    for d in range(args.draws):
        rng = np.random.RandomState(args.seed + 7919 * (d + 1))
        doc_idx = subsets(rng, n_train, N_REVIEWS, M_REVIEWS)
        q_idx = subsets(rng, n_test, N_REVIEWS, Q_REVIEWS)
        feats = time_features(np.take_along_axis(test_days, q_idx, axis=1),
                              np.take_along_axis(train_days, doc_idx, axis=1),
                              doc_of_item, cand)
        total = accumulate(total, feats, 1.0 / args.draws)
    return {name: value.astype(np.float32) for name, value in total.items()}


def synthetic_memory(args, id2idx, n_items: int, is_train_item, seen, val_gold, val_tokens,
                     test_tokens, transform, bm25_cfg, raw_val, raw_test, grid):
    """Synthetic-memory features of the validation and test candidates.

    Index contents per regime (see the module docstring): simulation =
    products that are not training items + unseen validation items; test =
    products that are not training items. Queries use all 5 reviews.
    """
    task_dir = LLM_LOG_DIR / args.syn_task
    tokens, load_stats = load_syn_tokens(task_dir, id2idx)
    if not tokens:
        raise FileNotFoundError("No usable synthetic texts under {}. Run "
                                "scripts/stage10_generate_syn.py first.".format(task_dir))
    unseen_items = set(int(i) for i in val_gold[~seen])
    sim_rows = sorted(r for r in tokens if not is_train_item[r] or r in unseen_items)
    test_rows = sorted(r for r in tokens if not is_train_item[r])
    n_nontrain = int((~is_train_item).sum())
    unseen_cover = float(np.mean([int(i) in tokens for i in val_gold[~seen]]))
    log("")
    log("Synthetic memory ({}): {:,} products with texts from {:,} logged calls".format(
        args.syn_task, load_stats["products_with_tokens"], load_stats["calls"]))
    log("  products without training reviews covered: {:,} of {:,} ({:.1%}); unseen validation "
        "items covered: {:.1%}".format(len(test_rows), n_nontrain, len(test_rows) / n_nontrain,
                                       unseen_cover))
    log("  index size: simulation {:,} products, test {:,} products".format(
        len(sim_rows), len(test_rows)))

    # Simulation index; BM25 (k1, b) picked on the unseen queries whose gold item has texts.
    index, vocab, doc_of_item = build_syn_index(sim_rows, tokens, n_items, transform)
    q_val = memory_query(val_tokens, vocab, transform, bm25_cfg["query_mode"], bm25_cfg["k3"])
    tune_rows = np.flatnonzero(~seen & (doc_of_item[val_gold] >= 0))
    if len(tune_rows) == 0:
        raise ValueError("no unseen validation item has synthetic texts; check targets.json")
    log("  Synthetic-text retrieval for {:,} unseen queries (5 reviews vs the texts of {:,} "
        "products):".format(len(tune_rows), len(sim_rows)))
    params, table = tune_memory(index, q_val[tune_rows], doc_of_item[val_gold[tune_rows]], grid)
    log("  -> synthetic memory BM25: k1={:g} b={:g}".format(params[0], params[1]))
    index.set_params(FIELD, params[0], params[1])
    feats_val, stats_val = memory_features(q_val, index.Wt, doc_of_item, raw_val["cand"])
    cover_val = float(feats_val["mem_in"][raw_val["valid"].astype(bool)].mean())
    del index, q_val

    index, vocab, doc_of_item = build_syn_index(test_rows, tokens, n_items, transform)
    index.set_params(FIELD, params[0], params[1])
    q_test = memory_query(test_tokens, vocab, transform, bm25_cfg["query_mode"], bm25_cfg["k3"])
    feats_test, stats_test = memory_features(q_test, index.Wt, doc_of_item, raw_test["cand"])
    cover_test = float(feats_test["mem_in"][raw_test["valid"].astype(bool)].mean())
    log("  candidate slots with synthetic texts: validation {:.1%}, test {:.1%}".format(
        cover_val, cover_test))
    log("  standardized best synthetic match: simulation unseen {} | seen {} | test {}".format(
        describe(stats_val["top_z"][~seen]), describe(stats_val["top_z"][seen]),
        describe(stats_test["top_z"])))
    report = {"task": args.syn_task, "load": load_stats,
              "covered_non_training": len(test_rows), "non_training": n_nontrain,
              "unseen_validation_covered": unseen_cover,
              "index_simulation": len(sim_rows), "index_test": len(test_rows),
              "bm25": {"k1": params[0], "b": params[1], "grid": table},
              "candidate_slots_covered": {"val": cover_val, "test": cover_test}}
    return to_syn_names(feats_val), to_syn_names(feats_test), report


def top10_hits(scores, raw, gold) -> np.ndarray:
    rows, _, _ = rank_candidates(scores, raw["valid"], raw["cand"], topk=config.TOP_K)
    return (rows == np.asarray(gold)[:, None]).any(axis=1)


def grouped_metrics(oofs, raw, gold, groups, n_items: int, topk: int) -> Dict[str, dict]:
    out = {}
    for name, mask in groups.items():
        sub = {"valid": raw["valid"][mask], "cand": raw["cand"][mask]}
        collected = [evaluate_scores(oof[mask], sub, gold[mask], n_items, topk)[0] for oof in oofs]
        out[name] = {key: float(np.mean([m[key] for m in collected])) for key in collected[0]}
    return out


def ensemble_scores(feats_val, feats_test, names, raw_val, target, hidden: int, args, device):
    """Train on all validation queries (seed ensemble) and score the test candidates."""
    x_val = stack_features(feats_val, names)  # (n_val, C, F)
    x_test = stack_features(feats_test, names)  # (n_test, C, F)
    assert np.isfinite(x_val).all() and np.isfinite(x_test).all(), "non-finite features"
    scores = np.zeros(x_test.shape[:2], dtype=np.float32)
    for r in range(args.cv_repeats):
        fitted = fit_reranker(x_val, raw_val["valid"], target, hidden=hidden,
                              epochs=args.rr_epochs, seed=args.seed + 1000 * r, device=device)
        scores += predict_reranker(fitted, x_test) / float(args.cv_repeats)
    return scores


def describe(values: np.ndarray) -> str:
    if len(values) == 0:
        return "n/a"
    q10, q50, q90 = np.percentile(values, [10, 50, 90])
    return "p10={:.2f} median={:.2f} p90={:.2f}".format(q10, q50, q90)


def main() -> None:
    args = parse_args()
    if args.date_rank and not args.time_feats:
        raise ValueError("--date_rank (M6) is added on top of --time_feats (M5); give both.")
    config.set_seed(args.seed)
    t_start = time.time()
    device = get_device()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / (args.tag + "_smoke" if args.smoke else args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    hybrid_dir = base_out / args.hybrid_tag
    ce_dir = base_out / "crossencoder" / args.ce_run

    # ------------------------------------------------------------------ #
    # Data and cached catalog features (computed from all 5 reviews)
    # ------------------------------------------------------------------ #
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    titles = [as_text(item.get("title")) for item in catalog]
    n_items = len(item_ids)
    gold_all = gold_indices(train, id2idx)
    fit_pos, val_pos = make_split(len(train))
    is_train_item = np.zeros(n_items, dtype=bool)
    is_train_item[gold_all] = True

    raw_val = load_raw(hybrid_dir / "raw_val.npz", config.VAL_SIZE, args.k, args.dense_run,
                       args.dense_run2)
    raw_test = load_raw(hybrid_dir / "raw_test.npz", config.N_TEST, args.k, args.dense_run,
                        args.dense_run2)
    if raw_val is None or raw_test is None:
        raise FileNotFoundError(
            "Stage 4 candidates for dense_run={!r}, dense_run2={!r} not found under {}.".format(
                args.dense_run, args.dense_run2, hybrid_dir))
    fusion_cfg = load_fusion_config(fusion_config_path(args.hybrid_tag))
    feats_val, feats_test = None, None
    packs = {}
    for name, raw in (("val", raw_val), ("test", raw_test)):
        if args.val_only and name == "test":
            packs[name] = None  # no test cross-encoder scores in a validation-only run
            continue
        base = fused_scores(fusion_cfg, raw)
        top, _, _ = rank_candidates(base, raw["valid"], raw["cand"], topk=args.rerank_n)
        ce_scores = load_ce_scores(ce_dir / "ce_{}.npz".format(name), top)
        if ce_scores is None or ce_scores.shape[1] < args.rerank_n:
            raise FileNotFoundError(
                "Cross-encoder scores for the top-{} candidates are missing under {}. Run: "
                "python scripts/stage6_crossencoder.py --mode predict --rerank_n {}".format(
                    args.rerank_n, ce_dir, args.rerank_n))
        packs[name] = catalog_features(raw, base, ce_scores, top, args.k)
    feats_val, feats_test = packs["val"], packs["test"]

    if args.smoke:
        n_val_use, n_test_use = 200, 300
        val_pos, test = val_pos[:n_val_use], test[:n_test_use]
        raw_val, feats_val = first_rows(raw_val, n_val_use), first_rows(feats_val, n_val_use)
        raw_test = first_rows(raw_test, n_test_use)
        feats_test = None if feats_test is None else first_rows(feats_test, n_test_use)
        args.draws, args.folds, args.cv_repeats, args.rr_epochs = 1, 2, 1, 30
    n_val, n_test = len(val_pos), len(test)
    val = [train[i] for i in val_pos]
    val_gold = gold_all[val_pos]
    test_query_ids = [inst["query_id"] for inst in test]
    target = gold_columns(raw_val["cand"], raw_val["valid"], val_gold)
    topk = min(100, args.k)
    assert raw_val["cand"].shape[0] == n_val and raw_test["cand"].shape[0] == n_test

    bm25_cfg, found = load_best_config(config.CONFIG_DIR / "bm25_best.json")
    if not found:
        log("WARNING: configs/bm25_best.json not found -> default BM25 analyzer.")
    transform = TokenTransform(*analyzer_key(bm25_cfg))
    t0 = time.time()
    train_tokens = [[tokenize(text) for text in review_texts(inst)] for inst in train]
    test_tokens = [[tokenize(text) for text in review_texts(inst)] for inst in test]
    assert all(len(reviews) == N_REVIEWS for reviews in train_tokens)
    assert all(len(reviews) == N_REVIEWS for reviews in test_tokens)
    log("Tokenized {:,} train and {:,} test review sets ({:.1f}s)".format(
        len(train_tokens), len(test_tokens), time.time() - t0))
    train_days, test_days = None, None
    if args.time_feats:
        train_days = np.stack([review_days(inst) for inst in train])  # (n_train, 5), review order
        test_days = np.stack([review_days(inst) for inst in test])
        assert train_days.shape == (len(train), N_REVIEWS), train_days.shape
        assert test_days.shape == (len(test), N_REVIEWS), test_days.shape
        log("Review dates (M5): timestamp found for {:.4f} of the train and {:.4f} of the test "
            "reviews".format(float(np.isfinite(train_days).mean()),
                             float(np.isfinite(test_days).mean())))

    # ------------------------------------------------------------------ #
    # 1. Simulation on validation: half of the items are "seen"
    # ------------------------------------------------------------------ #
    seen = np.zeros(n_val, dtype=bool)
    seen[np.random.RandomState(args.seed).permutation(n_val)[:n_val // 2]] = True
    groups = {"all": np.ones(n_val, dtype=bool), "seen": seen, "unseen": ~seen}
    log("")
    log("Simulation: {:,} validation queries, {:,} 'seen' (2 of their reviews are stored), "
        "{} draws".format(n_val, int(seen.sum()), args.draws))
    grid = MEM_GRID[:1] if args.smoke else MEM_GRID
    mem_val, stats_val, params, mem_table, dr_info = simulate_memory(
        args, train_tokens, fit_pos, val_pos, seen, gold_all, val_gold, n_items, transform,
        bm25_cfg, raw_val["cand"], grid, days=train_days, date_rank=args.date_rank)
    feats_val = dict(feats_val)
    feats_val.update(mem_val)

    syn_on = bool(args.syn_task)
    syn_test, syn_report = None, {}
    if syn_on:
        val_tokens = [train_tokens[int(p)] for p in val_pos]  # all 5 reviews
        syn_val, syn_test, syn_report = synthetic_memory(
            args, id2idx, n_items, is_train_item, seen, val_gold, val_tokens, test_tokens,
            transform, bm25_cfg, raw_val, raw_test, grid)
        feats_val.update(syn_val)

    # ------------------------------------------------------------------ #
    # 2. Listwise reranker with / without the memory features
    # ------------------------------------------------------------------ #
    base_names = retrieval_feature_names(raw_val) + CE_FEATURES
    feature_sets = {"base+ce": base_names, "base+ce+mem": base_names + MEM_FEATURES}
    if syn_on:
        feature_sets["base+ce+mem+syn"] = base_names + MEM_FEATURES + SYN_FEATURES
    prev_set = "base+ce+mem+syn" if syn_on else "base+ce+mem"
    time_set = None
    if args.time_feats:
        time_set = prev_set + "+time"
        feature_sets[time_set] = feature_sets[prev_set] + TIME_FEATURES
    drank_set = None
    if args.date_rank:
        drank_set = time_set + "+drank"
        feature_sets[drank_set] = feature_sets[time_set] + DATE_RANK_FEATURES
    final_set = drank_set or time_set or prev_set
    log("")
    log("Listwise reranker ({}-fold CV x {} repeats, out-of-fold R@10 by query type):".format(
        args.folds, args.cv_repeats))
    cv_results = {}
    best = {}
    for set_name, names in feature_sets.items():
        x = stack_features(feats_val, names)  # (n_val, C, F)
        assert x.shape == (n_val, raw_val["cand"].shape[1], len(names)), x.shape
        assert np.isfinite(x).all(), "non-finite reranker features"
        for cfg_name, hidden in RERANKER_CONFIGS:
            oofs = [cross_val_predict(x, raw_val["valid"], target, n_folds=args.folds,
                                      seed=args.seed + 1000 * r, hidden=hidden,
                                      epochs=args.rr_epochs, device=device)
                    for r in range(args.cv_repeats)]
            metrics = grouped_metrics(oofs, raw_val, val_gold, groups, n_items, topk)
            # The test scores are an average over the same number of fits
            # (ensemble_scores), so the out-of-fold scores are averaged too.
            oof_mean = np.mean(oofs, axis=0).astype(np.float32)
            repeat_r10 = [evaluate_scores(oof, raw_val, val_gold, n_items, topk)[0]["recall@10"]
                          for oof in oofs]
            mean_r10 = evaluate_scores(oof_mean, raw_val, val_gold, n_items, topk)[0]["recall@10"]
            label = "{} / {}".format(set_name, cfg_name)
            cv_results[label] = dict(metrics, **{"recall@10_per_repeat": repeat_r10,
                                                 "recall@10_averaged_scores": mean_r10})
            log("  {:<22} all: {}".format(label, format_metrics(metrics["all"])))
            log("  {:<22} seen R@1={:.4f} R@10={:.4f} | unseen R@1={:.4f} R@10={:.4f}".format(
                "", metrics["seen"]["recall@1"], metrics["seen"]["recall@10"],
                metrics["unseen"]["recall@1"], metrics["unseen"]["recall@10"]))
            log("  {:<22} R@10 per repeat: {} | averaged scores: {:.4f}".format(
                "", " ".join("{:.4f}".format(v) for v in repeat_r10), mean_r10))
            if set_name not in best or better(metrics["all"], best[set_name]["metrics"]["all"]):
                best[set_name] = {"name": cfg_name, "hidden": hidden, "metrics": metrics,
                                  "oof": oof_mean}
    gain = best["base+ce+mem"]["metrics"]["all"]["recall@10"] \
        - best["base+ce"]["metrics"]["all"]["recall@10"]
    log("  -> memory features in the simulation: R@10 {:+.4f} (all queries)".format(gain))
    syn_gain, syn_paired = None, {}
    if syn_on:
        before = best["base+ce+mem"]["metrics"]
        after = best["base+ce+mem+syn"]["metrics"]
        syn_gain = after["all"]["recall@10"] - before["all"]["recall@10"]
        log("  -> synthetic memory on top: R@10 {:+.4f} (all) | seen {:+.4f} | unseen {:+.4f}".format(
            syn_gain, after["seen"]["recall@10"] - before["seen"]["recall@10"],
            after["unseen"]["recall@10"] - before["unseen"]["recall@10"]))
        # Paired view on the scores averaged over the repeats (what Stage 9 reads).
        hits_a = top10_hits(best["base+ce+mem"]["oof"], raw_val, val_gold)
        hits_b = top10_hits(best["base+ce+mem+syn"]["oof"], raw_val, val_gold)
        gained, lost = int((~hits_a & hits_b).sum()), int((hits_a & ~hits_b).sum())
        se = float(np.sqrt(gained + lost) / n_val)
        syn_paired = {"r10_before": float(hits_a.mean()), "r10_after": float(hits_b.mean()),
                      "gained": gained, "lost": lost, "paired_se": se}
        for name, mask in (("seen", seen), ("unseen", ~seen)):
            syn_paired[name] = {"gained": int((~hits_a & hits_b & mask).sum()),
                                "lost": int((hits_a & ~hits_b & mask).sum())}
        log("     averaged scores: R@10 {:.4f} -> {:.4f} | +{} / -{} queries (seen +{}/-{}, "
            "unseen +{}/-{}) | paired se {:.4f}".format(
                hits_a.mean(), hits_b.mean(), gained, lost, syn_paired["seen"]["gained"],
                syn_paired["seen"]["lost"], syn_paired["unseen"]["gained"],
                syn_paired["unseen"]["lost"], se))

    time_report = None
    if time_set is not None:
        before = best[prev_set]
        after = best[time_set]
        t_gain = after["metrics"]["all"]["recall@10"] - before["metrics"]["all"]["recall@10"]
        hits_a = top10_hits(before["oof"], raw_val, val_gold)
        hits_b = top10_hits(after["oof"], raw_val, val_gold)
        gained, lost = int((~hits_a & hits_b).sum()), int((hits_a & ~hits_b).sum())
        se = float(np.sqrt(gained + lost) / n_val)
        t_pass = bool(t_gain >= M5_MIN_GAIN and gained > lost)
        time_report = {
            "before_set": prev_set, "after_set": time_set,
            "before": {"name": before["name"], "r10_mean": before["metrics"]["all"]["recall@10"]},
            "after": {"name": after["name"], "r10_mean": after["metrics"]["all"]["recall@10"]},
            "gain_r10_mean": t_gain, "r10_averaged_before": float(hits_a.mean()),
            "r10_averaged_after": float(hits_b.mean()), "gained": gained, "lost": lost,
            "paired_se": se, "pass_same_run": t_pass,
            "seen": {"gained": int((~hits_a & hits_b & seen).sum()),
                     "lost": int((hits_a & ~hits_b & seen).sum())},
            "unseen": {"gained": int((~hits_a & hits_b & ~seen).sum()),
                       "lost": int((hits_a & ~hits_b & ~seen).sum())},
        }
        log("  -> review dates on top of {}: R@10 {:+.4f} (all) | seen {:+.4f} | unseen {:+.4f}".format(
            prev_set, t_gain,
            after["metrics"]["seen"]["recall@10"] - before["metrics"]["seen"]["recall@10"],
            after["metrics"]["unseen"]["recall@10"] - before["metrics"]["unseen"]["recall@10"]))
        log("     averaged scores: R@10 {:.4f} -> {:.4f} | +{} / -{} queries (seen +{}/-{}, "
            "unseen +{}/-{}) | paired se {:.4f}".format(
                hits_a.mean(), hits_b.mean(), gained, lost, time_report["seen"]["gained"],
                time_report["seen"]["lost"], time_report["unseen"]["gained"],
                time_report["unseen"]["lost"], se))
        log("     M5 gate, same run: mean R@10 gain >= {:.3f} and gains > losses -> {}".format(
            M5_MIN_GAIN, "PASS" if t_pass else "STOP"))

    drank_report = None
    if drank_set is not None:
        before = best[time_set]
        after = best[drank_set]
        d_gain = after["metrics"]["all"]["recall@10"] - before["metrics"]["all"]["recall@10"]
        hits_a = top10_hits(before["oof"], raw_val, val_gold)
        hits_b = top10_hits(after["oof"], raw_val, val_gold)
        gained, lost = int((~hits_a & hits_b).sum()), int((hits_a & ~hits_b).sum())
        se = float(np.sqrt(gained + lost) / n_val)
        d_pass = bool(d_gain >= M6_MIN_GAIN and gained > lost)
        drank_report = {
            "before_set": time_set, "after_set": drank_set, "fit": dr_info,
            "before": {"name": before["name"], "r10_mean": before["metrics"]["all"]["recall@10"]},
            "after": {"name": after["name"], "r10_mean": after["metrics"]["all"]["recall@10"]},
            "gain_r10_mean": d_gain, "r10_averaged_before": float(hits_a.mean()),
            "r10_averaged_after": float(hits_b.mean()), "gained": gained, "lost": lost,
            "paired_se": se, "pass_same_run": d_pass,
            "seen": {"gained": int((~hits_a & hits_b & seen).sum()),
                     "lost": int((hits_a & ~hits_b & seen).sum())},
            "unseen": {"gained": int((~hits_a & hits_b & ~seen).sum()),
                       "lost": int((hits_a & ~hits_b & ~seen).sum())},
        }
        log("  -> date-aware ranking on top of {}: R@10 {:+.4f} (all) | seen {:+.4f} | "
            "unseen {:+.4f}".format(
                time_set, d_gain,
                after["metrics"]["seen"]["recall@10"] - before["metrics"]["seen"]["recall@10"],
                after["metrics"]["unseen"]["recall@10"] - before["metrics"]["unseen"]["recall@10"]))
        log("     averaged scores: R@10 {:.4f} -> {:.4f} | +{} / -{} queries (seen +{}/-{}, "
            "unseen +{}/-{}) | paired se {:.4f}".format(
                hits_a.mean(), hits_b.mean(), gained, lost, drank_report["seen"]["gained"],
                drank_report["seen"]["lost"], drank_report["unseen"]["gained"],
                drank_report["unseen"]["lost"], se))
        log("     M6 gate, same run: mean R@10 gain >= {:.3f} and gains > losses -> {}".format(
            M6_MIN_GAIN, "PASS" if d_pass else "STOP"))

    if args.val_only:
        # Validation-only gate run: the out-of-fold grid (what compare_val_grids.py reads)
        # and the reranker table; nothing of the test set, no config file.
        oof = best[final_set]["oof"]
        np.savez_compressed(out_dir / "scores_val_mem.npz", cand=raw_val["cand"],
                            valid=raw_val["valid"], scores=oof, gold=val_gold, seen=seen)
        summary = {"val_only": True, "k": args.k, "rerank_n": args.rerank_n,
                   "draws": args.draws, "n_val": n_val, "ce_run": args.ce_run,
                   "reranker_cv": cv_results,
                   "best": {name: {"name": entry["name"], "hidden": entry["hidden"]}
                            for name, entry in best.items()},
                   "final_feature_set": final_set, "review_dates": time_report,
                   "features": feature_sets[final_set],
                   "minutes": round((time.time() - t_start) / 60.0, 2)}
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        log("")
        log("=" * 78)
        log("Stage 8 summary, VALIDATION ONLY ({:,} queries, {:.1f} min)".format(
            n_val, (time.time() - t_start) / 60.0))
        log("=" * 78)
        for set_name in feature_sets:
            m = best[set_name]["metrics"]
            log("{:<12} ({:<6}) R@10: all={:.4f}  seen={:.4f}  unseen={:.4f}".format(
                set_name, best[set_name]["name"], m["all"]["recall@10"], m["seen"]["recall@10"],
                m["unseen"]["recall@10"]))
        log("Outputs -> {} (scores_val_mem.npz, metrics.json)".format(out_dir))
        return

    # ------------------------------------------------------------------ #
    # 3. Test: memory = all 20,000 training instances
    # ------------------------------------------------------------------ #
    log("")
    t0 = time.time()
    mem_full, stats_full = test_memory(args, train_tokens, test_tokens, gold_all, n_items,
                                       transform, bm25_cfg, params, raw_test["cand"], matched=False)
    log("Test memory features, full (5 vs 5 reviews): {:.1f}s".format(time.time() - t0))
    t0 = time.time()
    beta = None if dr_info is None else np.asarray(dr_info["beta"], dtype=np.float64)
    mem_matched, stats_matched = test_memory(args, train_tokens, test_tokens, gold_all, n_items,
                                             transform, bm25_cfg, params, raw_test["cand"],
                                             matched=True, train_days=train_days,
                                             test_days=test_days, beta=beta)
    log("Test memory features, matched ({} vs {} reviews, {} draws): {:.1f}s".format(
        Q_REVIEWS, M_REVIEWS, args.draws, time.time() - t0))
    log("")
    log("Standardized score of the best stored match (how different is each regime?):")
    log("  simulation, seen queries    : {}".format(describe(stats_val["top_z"][seen])))
    log("  simulation, unseen queries  : {}".format(describe(stats_val["top_z"][~seen])))
    log("  test, matched               : {}".format(describe(stats_matched["top_z"])))
    log("  test, full                  : {}".format(describe(stats_full["top_z"])))

    time_test = None
    if args.time_feats:
        t0 = time.time()
        time_test = test_time_features(args, train_days, test_days, gold_all, n_items,
                                       raw_test["cand"])
        log("Test review-date features ({} vs {} reviews, {} draws, both variants): {:.1f}s".format(
            Q_REVIEWS, M_REVIEWS, args.draws, time.time() - t0))
        for name in TIME_FEATURES:
            in_val = feats_val["mem_in"] > 0.5
            in_test = mem_full["mem_in"] > 0.5
            log("  {:<11} mean over candidates with stored reviews: simulation {:.4f} | "
                "test {:.4f}".format(name, float(feats_val[name][in_val].mean()),
                                     float(time_test[name][in_test].mean())))
    if args.date_rank:
        # M6 features of both test variants: the matched draws (3 vs 2 reviews)
        time_test = dict(time_test)
        time_test.update({name: mem_matched[name] for name in DATE_RANK_FEATURES})
        in_val = feats_val["mem_in"] > 0.5
        in_test = mem_full["mem_in"] > 0.5
        for name in DATE_RANK_FEATURES:
            val_mask, test_mask = (in_val, in_test) if name in ("mem_c_logrank",
                                                                "mem_c_top_margin") \
                else (~in_val & raw_val["valid"].astype(bool), ~in_test & raw_test["valid"].astype(bool))
            log("  {:<18} mean over {} candidates: simulation {:.4f} | test {:.4f}".format(
                name, "stored" if name in ("mem_c_logrank", "mem_c_top_margin") else "other",
                float(feats_val[name][val_mask].mean()), float(time_test[name][test_mask].mean())))

    none_scores = ensemble_scores(feats_val, feats_test, feature_sets["base+ce"], raw_val, target,
                                  best["base+ce"]["hidden"], args, device)
    variants = {}
    for name, mem in (("mem_matched", mem_matched), ("mem_full", mem_full)):
        feats_variant = dict(feats_test)
        feats_variant.update(mem)
        if syn_on:
            feats_variant.update(syn_test)  # same 5-review regime in both variants
        if time_test is not None:
            feats_variant.update(time_test)  # always the simulation regime (3 vs 2)
        variants[name] = ensemble_scores(feats_val, feats_variant, feature_sets[final_set],
                                         raw_val, target, best[final_set]["hidden"], args,
                                         device)
        if args.dump_feats and name == "mem_full":
            # Inputs of the final reranker, so other rankers can be fit offline
            # on exactly the same features (scripts/e1_ensemble.py).
            names_final = feature_sets[final_set]
            dump_path = out_dir / "rerank_inputs_mem_full.npz"
            np.savez(dump_path,
                     x_val=stack_features(feats_val, names_final),
                     x_test=stack_features(feats_variant, names_final),
                     names=np.asarray(names_final),
                     val_cand=raw_val["cand"], val_valid=raw_val["valid"],
                     target=np.asarray(target), gold=val_gold, seen=seen,
                     test_cand=raw_test["cand"], test_valid=raw_test["valid"],
                     test_query_ids=np.asarray(test_query_ids),
                     k6_hidden=np.asarray(best[final_set]["hidden"]))
            log("Reranker inputs saved -> {}".format(dump_path))

    # ---- label-free checks on the test set -------------------------------- #
    none_rows, none_sorted, _ = rank_candidates(none_scores, raw_test["valid"], raw_test["cand"],
                                                topk=config.TOP_K)
    confidence = none_sorted[:, 0] - none_sorted[:, 1]
    confident = np.zeros(n_test, dtype=bool)
    confident[np.argsort(-confidence, kind="stable")[:max(1, n_test // 10)]] = True
    top1 = none_rows[:, 0].astype(np.int64)
    column = ((raw_test["cand"] == top1[:, None]) & raw_test["valid"]).argmax(axis=1)
    mem_rank = np.expm1(mem_full["mem_logrank"][np.arange(n_test), column])
    subset = confident & is_train_item[top1]
    log("")
    log("Most confident 10% of the test predictions without memory: {:,} queries, {:,} of them "
        "point to a train item.".format(int(confident.sum()), int(subset.sum())))
    agreement = {}
    if subset.any():
        agreement = {"R@1": float((mem_rank[subset] < 0.5).mean()),
                     "R@10": float((mem_rank[subset] < 9.5).mean())}
        log("  For those, the stored reviews of the predicted item rank (5 vs 5 reviews, among "
            "20,000 sets): top-1 {:.4f}, top-10 {:.4f}".format(agreement["R@1"], agreement["R@10"]))
    test_report = {"none": {"top1_train_item": float(is_train_item[top1].mean())}}
    log("  share of test top-1 predictions that are train items: without memory {:.4f}".format(
        test_report["none"]["top1_train_item"]))
    ranked = {}
    for name, scores in variants.items():
        rows, sorted_scores, _ = rank_candidates(scores, raw_test["valid"], raw_test["cand"],
                                                 topk=topk)
        ranked[name] = (rows, sorted_scores)
        top10 = rows[:, :config.TOP_K]
        changed_top1 = float((top10[:, 0] != none_rows[:, 0]).mean())
        changed_set = float((np.sort(top10, axis=1) != np.sort(none_rows, axis=1)).any(axis=1).mean())
        share = float(is_train_item[top10[:, 0].astype(np.int64)].mean())
        test_report[name] = {"top1_train_item": share, "top1_changed": changed_top1,
                             "top10_changed": changed_set}
        log("  {:<12} top-1 is a train item {:.4f} | top-1 changed {:.4f} | top-10 set changed "
            "{:.4f}".format(name, share, changed_top1, changed_set))

    # ------------------------------------------------------------------ #
    # 4. Outputs
    # ------------------------------------------------------------------ #
    oof = best[final_set]["oof"]
    # Out-of-fold score grid of the simulation (scores averaged over the CV
    # repeats): lets a later test-time step (scripts/stage9_final.py
    # --postprocess ...) be checked on labeled queries.
    np.savez_compressed(out_dir / "scores_val_mem.npz", cand=raw_val["cand"],
                        valid=raw_val["valid"], scores=oof, gold=val_gold, seen=seen)
    _, val_rows, val_sorted, val_rank = evaluate_scores(oof, raw_val, val_gold, n_items, topk)
    records = per_instance_records(val, val_gold, val_rows, val_sorted, val_rank, item_ids, titles,
                                   top_k=config.TOP_K)
    for j, record in enumerate(records):
        record["simulated_seen"] = bool(seen[j])
    write_jsonl(out_dir / "val_top10_memory.jsonl", records)

    summary = {"k": args.k, "rerank_n": args.rerank_n, "draws": args.draws, "n_val": n_val,
               "submissions": {}}
    for name, scores in variants.items():
        rows, sorted_scores = ranked[name]
        np.savez_compressed(out_dir / "ranked_{}.npz".format(name), test_indices=rows,
                            test_scores=sorted_scores, test_query_ids=np.asarray(test_query_ids))
        # full candidate grid, kept for later test-time steps
        np.savez_compressed(out_dir / "scores_test_{}.npz".format(name), cand=raw_test["cand"],
                            valid=raw_test["valid"], scores=scores)
        if not args.smoke:
            submission = [[item_ids[int(d)] for d in row[:config.TOP_K]] for row in rows]
            sub_path = base_out / "submissions" / "{}_{}".format(args.hybrid_tag, name) \
                / "{}_final.csv".format(config.STUDENT_ID)
            write_submission(sub_path, test_query_ids, submission)
            n_rows = validate_submission(sub_path, item_ids, test_query_ids)
            log("Submission [{}] validated ({:,} rows) -> {}".format(name, n_rows, sub_path))
            summary["submissions"][name] = str(sub_path)

    summary.update({
        "memory_bm25": {"k1": params[0], "b": params[1], "grid": mem_table},
        "reranker_cv": cv_results,
        "best": {name: {"name": entry["name"], "hidden": entry["hidden"]}
                 for name, entry in best.items()},
        "simulation_gain_r10": gain,
        "final_feature_set": final_set,
        "synthetic_memory": dict(syn_report, simulation_gain_r10=syn_gain, paired=syn_paired)
        if syn_on else None,
        "review_dates": time_report,
        "date_rank": drank_report,
        "confident_agreement": agreement,
        "test_report": test_report,
        "features": feature_sets[final_set],
        "minutes": round((time.time() - t_start) / 60.0, 2),
    })
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not args.smoke:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with (config.CONFIG_DIR / "{}_best.json".format(args.tag)).open(
                "w", encoding="utf-8") as f:
            best_cfg = {"memory_bm25": {"k1": params[0], "b": params[1]},
                        "reranker": summary["best"][final_set], "draws": args.draws,
                        "query_reviews": Q_REVIEWS, "memory_reviews": M_REVIEWS,
                        "rerank_n": args.rerank_n, "features": feature_sets[final_set]}
            if syn_on:
                best_cfg["synthetic_memory"] = {"task": args.syn_task,
                                                "bm25": {"k1": syn_report["bm25"]["k1"],
                                                         "b": syn_report["bm25"]["b"]}}
            json.dump(best_cfg, f, indent=2)

    log("")
    log("=" * 78)
    log("Stage 8 summary (simulation on {:,} validation queries, {:.1f} min)".format(
        n_val, (time.time() - t_start) / 60.0))
    log("=" * 78)
    for set_name in feature_sets:
        m = best[set_name]["metrics"]
        log("{:<12} ({:<6}) R@10: all={:.4f}  seen={:.4f}  unseen={:.4f}".format(
            set_name, best[set_name]["name"], m["all"]["recall@10"], m["seen"]["recall@10"],
            m["unseen"]["recall@10"]))
    log("Outputs -> {}".format(out_dir))


if __name__ == "__main__":
    main()
