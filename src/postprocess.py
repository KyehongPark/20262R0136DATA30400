"""Test-time post-processing of the final score grid.

A post-processor takes the candidate grid of a set of queries and returns new
scores of the same shape:

    cand    (n, C) int    catalog row of every candidate slot
    valid   (n, C) bool   False for padding slots
    scores  (n, C) float  reranker logits, higher is better

"none" keeps the scores as they are. The other two look at all queries of the
set together. They rest on one assumption about the task: a catalog item is the
answer of at most one query. This holds for every item in train_gold.json, and
the label-free check of Stage 7 (Part B) supports it for the test set. Under
that assumption, if k queries rank the same item first, at least k - 1 of them
are wrong at rank 1, so the item should cost something for the queries that
compete for it. Both corrections are soft: they only re-weight scores and
never drop a candidate, so a wrong assumption for some items does limited
damage.

    inverted_softmax   log p(q, i) + strength * log P(q | i)
    capped_sinkhorn    alternately cap the demand of every item at 1 and
                       re-normalize every query

p(q, .) is the softmax of the logits of query q over its own candidates. The
reranker is trained with a listwise softmax loss, so its logits are only
defined up to a shift per query; they have to be turned into p(q, .) before
queries can be compared. demand(i) = sum_q p(q, i) is the expected number of
queries whose answer is item i, and P(q | i) = p(q, i) / demand(i) is the share
of that demand coming from query q (the inverted softmax). An item wanted by a
single query has P(q | i) = 1 and keeps its score.

Parameters are read from configs/postprocess_best.json (written by
scripts/tune_postprocess.py --write_config). Without that file the defaults
below are used.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict

import numpy as np

PostProcessor = Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]

PARAMS_PATH = Path(__file__).resolve().parents[1] / "configs" / "postprocess_best.json"
DEFAULT_PARAMS = {
    "inverted_softmax": {"temperature": 1.0, "strength": 1.0},
    "capped_sinkhorn": {"temperature": 1.0, "iters": 10},
}
TINY = 1e-300


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def candidate_log_probs(scores: np.ndarray, valid: np.ndarray, temperature: float) -> np.ndarray:
    """Log-softmax of every query over its valid candidates, (n, C) float64.

    Padding slots get 0.0 here; callers mask them with ``valid``.
    """
    x = np.where(valid, scores.astype(np.float64) / float(temperature), -np.inf)
    top = x.max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)  # a row without candidates
    shifted = x - top
    log_z = np.log(np.maximum(np.exp(shifted).sum(axis=1, keepdims=True), TINY))
    return np.where(valid, shifted - log_z, 0.0)


def item_demand(rows: np.ndarray, p: np.ndarray, n_items: int) -> np.ndarray:
    """demand(i) = sum over queries of p(q, i), (n_items,).

    ``rows`` must not contain negative values and ``p`` must be 0 on padding.
    """
    return np.bincount(rows.ravel(), weights=p.ravel(), minlength=n_items)


def _safe_rows(cand: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # Padding slots may hold any value (even -1); point them at row 0 with weight 0.
    return np.where(valid, cand, 0).astype(np.int64)


# --------------------------------------------------------------------------- #
# Joint corrections
# --------------------------------------------------------------------------- #
def inverted_softmax(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray, n_items: int,
                     temperature: float = 1.0, strength: float = 1.0) -> np.ndarray:
    """log p(q, i) + strength * log P(q | i).

    strength = 0 leaves the ranking untouched, strength = 1 is the product
    p(i | q) * P(q | i) (dual softmax), larger values trust P(q | i) more.
    """
    rows = _safe_rows(cand, valid)
    log_p = candidate_log_probs(scores, valid, temperature)
    p = np.where(valid, np.exp(log_p), 0.0)
    demand = item_demand(rows, p, n_items)
    log_share = log_p - np.log(np.maximum(demand, TINY))[rows]
    log_share = np.minimum(log_share, 0.0)  # a share is never above 1 (guards underflow)
    return np.where(valid, log_p + float(strength) * log_share, 0.0)


def capped_sinkhorn(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray, n_items: int,
                    temperature: float = 1.0, iters: int = 10) -> np.ndarray:
    """Soft one-to-one assignment.

    Each round scales down the items whose demand exceeds 1 and then makes
    every query sum to 1 again, so the probability taken away from a crowded
    item moves to the other candidates of the same query. Items with a demand
    below 1 are never pushed up. Returns the log of the final plan.
    """
    rows = _safe_rows(cand, valid)
    p = np.where(valid, np.exp(candidate_log_probs(scores, valid, temperature)), 0.0)
    for _ in range(int(iters)):
        p = p / np.maximum(item_demand(rows, p, n_items), 1.0)[rows]
        p = p / np.maximum(p.sum(axis=1, keepdims=True), TINY)
    p = p / np.maximum(item_demand(rows, p, n_items), 1.0)[rows]
    return np.where(valid, np.log(np.maximum(p, TINY)), 0.0)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def load_params(name: str) -> dict:
    """Defaults of a post-processor, overridden by configs/postprocess_best.json."""
    params = dict(DEFAULT_PARAMS[name])
    if PARAMS_PATH.exists():
        stored = json.loads(PARAMS_PATH.read_text(encoding="utf-8")).get(name, {})
        params.update({key: stored[key] for key in params if key in stored})
    return params


def _none(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray, n_items: int) -> np.ndarray:
    return scores


def _inverted_softmax(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray,
                      n_items: int) -> np.ndarray:
    return inverted_softmax(cand, valid, scores, n_items, **load_params("inverted_softmax"))


def _capped_sinkhorn(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray,
                     n_items: int) -> np.ndarray:
    return capped_sinkhorn(cand, valid, scores, n_items, **load_params("capped_sinkhorn"))


POSTPROCESSORS: Dict[str, PostProcessor] = {
    "none": _none,
    "inverted_softmax": _inverted_softmax,
    "capped_sinkhorn": _capped_sinkhorn,
}


def apply_postprocess(name: str, cand: np.ndarray, valid: np.ndarray, scores: np.ndarray,
                      n_items: int) -> np.ndarray:
    if name not in POSTPROCESSORS:
        raise ValueError("Unknown post-processor '{}'. Available: {}".format(
            name, sorted(POSTPROCESSORS)))
    out = np.asarray(POSTPROCESSORS[name](cand, valid, scores, n_items), dtype=np.float32)
    if out.shape != scores.shape:
        raise ValueError("Post-processor '{}' changed the score shape.".format(name))
    if not np.isfinite(out[valid]).all():
        raise FloatingPointError("Post-processor '{}' produced non-finite scores.".format(name))
    return out
