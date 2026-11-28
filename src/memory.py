"""Training reviews as a second description of an item (nearest-neighbour memory).

Every training instance stores the reviews of one catalog item. A query is
compared with the stored review sets by BM25 (reviews against reviews), and
each candidate item that has a stored review set receives match features.
Items without stored reviews get neutral values plus two features that tell
how strong the best stored match of the query is.

Review dates (M5). Reviews of one product are written during its selling life,
so the dates of the query reviews and of the right stored set agree more than
the dates of look-alike products. ``time_features`` gives every candidate with
stored reviews two closeness values in [0, 1] (1 = same day, 0 = ten years or
more apart); candidates without stored reviews, or without dates, get 0.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .bm25 import BM25Index, build_field_matrices, build_query_counts, query_matrix

MEM_FEATURES = [
    "mem_in",            # 1 if the candidate item has a stored review set
    "mem_z",             # standardized match score of the candidate's review set
    "mem_logrank",       # log(1 + rank) of that review set among all stored sets
    "mem_top_margin",    # (best - second best) if the candidate is the best stored match
    "mem_other_top",     # for items without stored reviews: score of the best stored match
    "mem_other_margin",  # for items without stored reviews: (best - second best)
]

TIME_FEATURES = [
    "mem_tc_med",  # closeness of the median query date and the median stored date
    "mem_tc_min",  # closeness of the closest (query review, stored review) pair of dates
]
TIME_FAR_DAYS = 3650.0  # closeness reaches 0 at ten years


def _identity(tokens: Sequence[str]) -> List[str]:
    return list(tokens)


def build_memory(doc_review_tokens: Sequence[Sequence[Sequence[str]]], transform
                 ) -> Tuple[BM25Index, Dict[str, int]]:
    """BM25 index over review sets.

    doc_review_tokens[d][r] = base tokens of review r of stored set d. The
    analyzer is applied per review (no n-gram across two reviews).
    """
    docs = [[t for review in reviews for t in transform(review)]
            for reviews in doc_review_tokens]
    mats, vocab = build_field_matrices({"reviews": docs}, _identity)
    return BM25Index(mats), vocab


def memory_query(review_tokens: Sequence[Sequence[Sequence[str]]], vocab: Dict[str, int],
                 transform, query_mode: str, k3: float) -> sp.csr_matrix:
    """Query-term weights (n_queries, V) in the memory vocabulary."""
    counts = build_query_counts(review_tokens, vocab, transform)
    return query_matrix(counts, query_mode, k3)


def memory_features(q_sparse: sp.csr_matrix, wt: sp.csr_matrix, doc_of_item: np.ndarray,
                    cand: np.ndarray, chunk: int = 256
                    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Match features of every candidate.

    q_sparse    : (n, V) query weights; wt: (V, n_docs) weighted memory matrix.
    doc_of_item : (N,) index of the stored review set of each catalog item, -1 if none.
    cand        : (n, W) catalog rows of the candidates.
    Returns ({feature: (n, W)}, {"top_z": (n,), "margin": (n,)}).
    Scores are standardized per query over all stored review sets.
    """
    n, width = cand.shape
    n_docs = wt.shape[1]
    assert q_sparse.shape == (n, wt.shape[0]), (q_sparse.shape, wt.shape, n)
    out = {name: np.zeros((n, width), dtype=np.float32) for name in MEM_FEATURES}
    top_z = np.zeros(n, dtype=np.float32)
    margin = np.zeros(n, dtype=np.float32)
    ranks_template = np.arange(n_docs)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        s = (q_sparse[start:end] @ wt).toarray().astype(np.float64)  # (c, n_docs)
        z = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-6)
        order = np.argsort(-z, axis=1, kind="stable")  # (c, n_docs)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(ranks_template, order.shape), axis=1)
        z1 = np.take_along_axis(z, order[:, :1], axis=1)  # (c, 1) best stored match
        z2 = np.take_along_axis(z, order[:, 1:2], axis=1)  # (c, 1) second best
        gap = z1 - z2

        docs = doc_of_item[cand[start:end].astype(np.int64)]  # (c, W), -1 = no stored reviews
        in_mem = docs >= 0
        safe = np.where(in_mem, docs, 0)
        cand_z = np.take_along_axis(z, safe, axis=1)  # (c, W)
        cand_rank = np.take_along_axis(rank, safe, axis=1)  # (c, W)
        is_top = in_mem & (cand_rank == 0)

        out["mem_in"][start:end] = in_mem
        out["mem_z"][start:end] = np.where(in_mem, cand_z, 0.0)
        out["mem_logrank"][start:end] = np.where(in_mem, np.log1p(cand_rank), np.log1p(n_docs))
        out["mem_top_margin"][start:end] = np.where(is_top, gap, 0.0)
        out["mem_other_top"][start:end] = np.where(in_mem, 0.0, z1)
        out["mem_other_margin"][start:end] = np.where(in_mem, 0.0, gap)
        top_z[start:end] = z1[:, 0]
        margin[start:end] = gap[:, 0]
    return out, {"top_z": top_z, "margin": margin}


# --------------------------------------------------------------------------- #
# Review dates (M5)
# --------------------------------------------------------------------------- #
def _to_days(value) -> float:
    """Days since 1970 from an epoch number (seconds, ms or us) or a date string."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        try:
            return float(np.datetime64(str(value), "D").astype(np.int64))
        except (TypeError, ValueError):
            return float("nan")
    if not np.isfinite(v) or v <= 0:
        return float("nan")
    if v > 1e14:
        v /= 1e6
    elif v > 1e11:
        v /= 1e3
    return v / 86400.0


def review_days(instance) -> np.ndarray:
    """(n_reviews,) review dates of one instance in review order, NaN when missing."""
    return np.asarray([_to_days(r.get("timestamp")) if isinstance(r, dict) else float("nan")
                       for r in instance["reviews"]], dtype=np.float64)


def time_closeness(days: np.ndarray) -> np.ndarray:
    """1 for the same day, falling on a log scale to 0 at TIME_FAR_DAYS; 0 if unknown."""
    with np.errstate(invalid="ignore"):
        c = 1.0 - np.log1p(np.maximum(days, 0.0)) / np.log1p(TIME_FAR_DAYS)
    c = np.clip(c, 0.0, 1.0)
    return np.where(np.isfinite(c), c, 0.0)


def time_features(q_days: np.ndarray, doc_days: np.ndarray, doc_of_item: np.ndarray,
                  cand: np.ndarray, chunk: int = 2000) -> Dict[str, np.ndarray]:
    """Date agreement between each query and each candidate's stored reviews.

    q_days      : (n, a) dates of the query reviews in use.
    doc_days    : (n_docs, b) dates of the stored reviews of every stored set.
    doc_of_item : (N,) stored-set row of each catalog item, -1 if none.
    cand        : (n, W) catalog rows of the candidates.
    Returns {name: (n, W) float32} for TIME_FEATURES.
    """
    n, width = cand.shape
    assert q_days.shape[0] == n, (q_days.shape, cand.shape)
    assert doc_days.ndim == 2 and doc_days.shape[0] >= int(doc_of_item.max()) + 1
    out = {name: np.zeros((n, width), dtype=np.float32) for name in TIME_FEATURES}
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        docs = doc_of_item[cand[start:end].astype(np.int64)]  # (c, W)
        in_mem = docs >= 0
        stored = doc_days[np.where(in_mem, docs, 0)]  # (c, W, b)
        q = q_days[start:end]  # (c, a)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            diff = np.abs(q[:, None, :, None] - stored[:, :, None, :])  # (c, W, a, b)
            dt_min = np.nanmin(diff.reshape(end - start, width, -1), axis=2)
            dt_med = np.abs(np.nanmedian(q, axis=1)[:, None] - np.nanmedian(stored, axis=2))
        out["mem_tc_med"][start:end] = np.where(in_mem, time_closeness(dt_med), 0.0)
        out["mem_tc_min"][start:end] = np.where(in_mem, time_closeness(dt_min), 0.0)
    return out
