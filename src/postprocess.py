"""Optional test-time post-processing of the final score grid.

A post-processor receives the candidates and scores of ALL queries at once and
returns new scores of the same shape:

    fn(cand, valid, scores, n_items) -> scores

    cand   : (n_queries, C) catalog rows of the candidates
    valid  : (n_queries, C) False for padded / duplicate slots
    scores : (n_queries, C) final reranker scores (higher is better)
    n_items: number of catalog items

Only "none" is registered, so the pipeline output is exactly the reranker
ranking. A step that re-scores queries jointly (for example a one-to-one aware
re-scoring across the test queries) is NOT included: it relies on an assumption
about the test set and must be cleared with the course staff first. Adding one
later takes two lines: define the function here and register it in
POSTPROCESSORS; scripts/stage9_final.py then selects it with --postprocess.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

PostProcessor = Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]


def _none(cand: np.ndarray, valid: np.ndarray, scores: np.ndarray, n_items: int) -> np.ndarray:
    return scores


POSTPROCESSORS: Dict[str, PostProcessor] = {
    "none": _none,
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
