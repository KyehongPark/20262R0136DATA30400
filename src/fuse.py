"""Hybrid candidate generation (BM25 + dense) and score fusion.

Candidates of a query = union of the BM25 top-k and the dense top-k. Both
scores and both full-catalog ranks are computed exactly for every candidate,
including candidates that only one retriever returned.

All per-query arrays have a fixed width C = 2k. Slots k..2k-1 that repeat an
item already present in the BM25 half are flagged invalid.

A second dense retriever can be added. Its top-k fills the slots 2k..3k-1
(C = 3k), an item already listed by BM25 or the first dense retriever is
flagged invalid there, and its scores and ranks are stored under "dense2*".
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch


def _ranks_of(scores: torch.Tensor, cand_scores: torch.Tensor) -> torch.Tensor:
    """0-based rank of each candidate score = number of strictly larger scores.

    scores: (c, N) all catalog scores; cand_scores: (c, C). Returns (c, C).
    """
    sorted_asc, _ = torch.sort(scores, dim=1)
    not_greater = torch.searchsorted(sorted_asc, cand_scores.contiguous(), right=True)
    return scores.shape[1] - not_greater


@torch.inference_mode()
def collect_candidates(q_sparse: sp.csr_matrix, wt: sp.csr_matrix, q_dense: np.ndarray,
                       item_emb: np.ndarray, k: int, device: torch.device,
                       chunk: int = 256, q_dense2: Optional[np.ndarray] = None,
                       item_emb2: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Union candidates with exact BM25 / dense scores and ranks.

    q_sparse  : (n, V) BM25 query-term weights.
    wt        : (V, N) weighted term-document matrix (BM25Index.Wt).
    q_dense   : (n, H) normalized query embeddings.
    item_emb  : (N, H) normalized item embeddings.
    q_dense2, item_emb2 : the same for an optional second dense retriever.
    Returns arrays of shape (n, C) (per candidate) or (n,) (per query), with
    C = 2k, or 3k when the second dense retriever is given.
    """
    n = q_sparse.shape[0]
    n_items = item_emb.shape[0]
    second = q_dense2 is not None
    assert q_dense.shape[0] == n, (q_dense.shape, n)
    assert wt.shape == (q_sparse.shape[1], n_items), (wt.shape, q_sparse.shape, n_items)
    width = (3 if second else 2) * k
    items_t = torch.from_numpy(np.ascontiguousarray(item_emb, dtype=np.float32)).to(device)
    if second:
        assert item_emb2 is not None, "item_emb2 is required with q_dense2"
        assert q_dense2.shape[0] == n and item_emb2.shape[0] == n_items, \
            (q_dense2.shape, item_emb2.shape)
        items2_t = torch.from_numpy(np.ascontiguousarray(item_emb2, dtype=np.float32)).to(device)
    out = {
        "cand": np.empty((n, width), dtype=np.int32),
        "valid": np.empty((n, width), dtype=bool),
        "bm25": np.empty((n, width), dtype=np.float32),
        "dense": np.empty((n, width), dtype=np.float32),
        "bm25_rank": np.empty((n, width), dtype=np.int32),
        "dense_rank": np.empty((n, width), dtype=np.int32),
        "bm25_top1": np.empty(n, dtype=np.float32),
        "bm25_topk": np.empty(n, dtype=np.float32),
        "dense_top1": np.empty(n, dtype=np.float32),
        "dense_topk": np.empty(n, dtype=np.float32),
    }
    if second:
        out.update({
            "dense2": np.empty((n, width), dtype=np.float32),
            "dense2_rank": np.empty((n, width), dtype=np.int32),
            "dense2_top1": np.empty(n, dtype=np.float32),
            "dense2_topk": np.empty(n, dtype=np.float32),
        })
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sb = torch.from_numpy((q_sparse[start:end] @ wt).toarray()).to(device)  # (c, N)
        qd = torch.from_numpy(
            np.ascontiguousarray(q_dense[start:end], dtype=np.float32)).to(device)
        sd = qd @ items_t.T  # (c, N)
        top_b = torch.topk(sb, k, dim=1)
        top_d = torch.topk(sd, k, dim=1)
        cand = torch.cat([top_b.indices, top_d.indices], dim=1)  # (c, 2k)
        # dense candidates that the BM25 half already contains -> invalid slots
        dup = (top_d.indices.unsqueeze(2) == top_b.indices.unsqueeze(1)).any(dim=2)  # (c, k)
        valid = torch.cat([torch.ones_like(dup), ~dup], dim=1)  # (c, 2k)
        if second:
            qd2 = torch.from_numpy(
                np.ascontiguousarray(q_dense2[start:end], dtype=np.float32)).to(device)
            sd2 = qd2 @ items2_t.T  # (c, N)
            top_d2 = torch.topk(sd2, k, dim=1)
            # third block: items that neither earlier block lists
            dup2 = (top_d2.indices.unsqueeze(2) == cand.unsqueeze(1)).any(dim=2)  # (c, k)
            cand = torch.cat([cand, top_d2.indices], dim=1)  # (c, 3k)
            valid = torch.cat([valid, ~dup2], dim=1)  # (c, 3k)
        cand_b = sb.gather(1, cand)
        cand_d = sd.gather(1, cand)
        out["cand"][start:end] = cand.cpu().numpy()
        out["valid"][start:end] = valid.cpu().numpy()
        out["bm25"][start:end] = cand_b.cpu().numpy()
        out["dense"][start:end] = cand_d.cpu().numpy()
        out["bm25_rank"][start:end] = _ranks_of(sb, cand_b).cpu().numpy()
        out["dense_rank"][start:end] = _ranks_of(sd, cand_d).cpu().numpy()
        out["bm25_top1"][start:end] = top_b.values[:, 0].cpu().numpy()
        out["bm25_topk"][start:end] = top_b.values[:, -1].cpu().numpy()
        out["dense_top1"][start:end] = top_d.values[:, 0].cpu().numpy()
        out["dense_topk"][start:end] = top_d.values[:, -1].cpu().numpy()
        if second:
            cand_d2 = sd2.gather(1, cand)
            out["dense2"][start:end] = cand_d2.cpu().numpy()
            out["dense2_rank"][start:end] = _ranks_of(sd2, cand_d2).cpu().numpy()
            out["dense2_top1"][start:end] = top_d2.values[:, 0].cpu().numpy()
            out["dense2_topk"][start:end] = top_d2.values[:, -1].cpu().numpy()
    return out


def gather_sparse_scores(q_sparse: sp.csr_matrix, wt: sp.csr_matrix, cand: np.ndarray,
                         chunk: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Sparse scores of given candidates.

    Returns (scores (n, C) float32, per-query maximum over the catalog (n,)).
    """
    n, width = cand.shape
    scores = np.empty((n, width), dtype=np.float32)
    row_max = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        full = (q_sparse[start:end] @ wt).toarray()  # (c, N)
        scores[start:end] = np.take_along_axis(full, cand[start:end].astype(np.int64), axis=1)
        row_max[start:end] = full.max(axis=1)
    return scores, row_max


def minmax_norm(scores: np.ndarray, top1: np.ndarray, topk: np.ndarray) -> np.ndarray:
    """1.0 for the best catalog item of the query, 0.0 for its k-th best item."""
    span = np.maximum(top1 - topk, 1e-6)[:, None]
    return ((scores - topk[:, None]) / span).astype(np.float32)


def zscore_norm(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Standardize scores per query over its valid candidates."""
    weights = valid.astype(np.float64)
    count = np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
    mean = (scores * weights).sum(axis=1, keepdims=True) / count
    var = (((scores - mean) ** 2) * weights).sum(axis=1, keepdims=True) / count
    return ((scores - mean) / np.sqrt(np.maximum(var, 1e-12))).astype(np.float32)


def rrf_scores(rank_a: np.ndarray, rank_b: np.ndarray, k: float = 60.0,
               weight_a: float = 0.5) -> np.ndarray:
    """Weighted reciprocal rank fusion from 0-based ranks."""
    return (weight_a / (k + 1.0 + rank_a) + (1.0 - weight_a) / (k + 1.0 + rank_b)).astype(np.float32)


def rrf_scores3(rank_a: np.ndarray, rank_b: np.ndarray, rank_c: np.ndarray, k: float,
                weight_a: float, weight_c: float) -> np.ndarray:
    """Three-way weighted RRF; rank_b gets the weight 1 - weight_a - weight_c."""
    weight_b = max(0.0, 1.0 - weight_a - weight_c)
    return (weight_a / (k + 1.0 + rank_a) + weight_b / (k + 1.0 + rank_b)
            + weight_c / (k + 1.0 + rank_c)).astype(np.float32)


def rank_candidates(scores: np.ndarray, valid: np.ndarray, cand: np.ndarray,
                    gold: Optional[np.ndarray] = None, topk: int = 100,
                    missing_rank: int = 50_000):
    """Sort the candidates of every query by score (invalid slots last).

    Returns (rows (n, topk), sorted scores (n, topk), gold_rank (n,) or None).
    gold_rank is the 0-based position of the gold item in the sorted list, or
    ``missing_rank`` when the gold item is not among the candidates.
    """
    masked = np.where(valid, scores, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")
    rows_sorted = np.take_along_axis(cand, order, axis=1)
    scores_sorted = np.take_along_axis(masked, order, axis=1)
    gold_rank = None
    if gold is not None:
        valid_sorted = np.take_along_axis(valid, order, axis=1)
        hit = (rows_sorted == np.asarray(gold)[:, None]) & valid_sorted
        found = hit.any(axis=1)
        gold_rank = np.where(found, hit.argmax(axis=1), missing_rank).astype(np.int64)
    return rows_sorted[:, :topk], scores_sorted[:, :topk], gold_rank
