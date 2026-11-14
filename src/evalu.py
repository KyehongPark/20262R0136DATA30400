"""Evaluation helpers: Recall@K, rank statistics and per-instance dumps."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np


def recall_at_k(topk_idx, gold_idx, ks: Sequence[int] = (10, 50, 100)) -> Dict[str, float]:
    """Recall@K for single-answer retrieval.

    topk_idx : (n_queries, K_max) ranked catalog row indices, best first.
    gold_idx : (n_queries,) catalog row index of the correct item.
    """
    topk_idx = np.asarray(topk_idx)
    gold_idx = np.asarray(gold_idx)
    if topk_idx.shape[0] != gold_idx.shape[0]:
        raise ValueError("topk_idx and gold_idx must have the same number of rows.")
    out: Dict[str, float] = {}
    if topk_idx.shape[0] == 0:
        return {"recall@{}".format(k): 0.0 for k in ks}
    hits = topk_idx == gold_idx[:, None]
    for k in ks:
        if k > topk_idx.shape[1]:
            continue
        out["recall@{}".format(k)] = float(hits[:, :k].any(axis=1).mean())
    return out


def rank_metrics(gold_rank) -> Dict[str, float]:
    """Statistics from the 0-based rank of the gold item over the full catalog."""
    r = np.asarray(gold_rank, dtype=np.float64)
    if r.size == 0:
        return {"recall@1000": 0.0, "mrr": 0.0, "median_rank": 0.0, "mean_rank": 0.0}
    return {
        "recall@1000": float((r < 1000).mean()),
        "mrr": float((1.0 / (r + 1.0)).mean()),
        "median_rank": float(np.median(r) + 1.0),
        "mean_rank": float(r.mean() + 1.0),
    }


def format_metrics(metrics: Dict[str, float]) -> str:
    order = ["recall@1", "recall@10", "recall@50", "recall@100", "recall@1000", "mrr"]
    parts = []
    for key in order:
        if key in metrics:
            label = key.replace("recall", "R").upper() if key != "mrr" else "MRR"
            parts.append("{}={:.4f}".format(label, metrics[key]))
    if "median_rank" in metrics:
        parts.append("medRank={:.0f}".format(metrics["median_rank"]))
    return "  ".join(parts)


def write_jsonl(path, records: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
