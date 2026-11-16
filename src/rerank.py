"""Feature-based reranker trained with a listwise (softmax cross-entropy) loss.

For every query the candidates are scored by a small MLP over retrieval
features; the loss is the cross-entropy of the gold item under a softmax over
all valid candidates of that query (ListNet top-1 / listwise softmax).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .fuse import minmax_norm

FEATURE_GROUPS = {
    "scores": ["bm25_norm", "dense_norm", "dense_cos", "bm25_ratio"],
    "ranks": ["bm25_logrank", "dense_logrank", "rrf60", "in_bm25_topk", "in_dense_topk"],
    "fields": ["bm25_title", "bm25_store", "bm25_body"],
    # only when Stage 4 was run with a second dense retriever (--dense_run2)
    "dense2": ["dense2_norm", "dense2_cos", "dense2_logrank", "dense2_rr60", "in_dense2_topk"],
}


def retrieval_feature_names(raw: Dict[str, np.ndarray]) -> List[str]:
    """Retrieval features available for a candidate set, in a fixed order."""
    names = FEATURE_GROUPS["scores"] + FEATURE_GROUPS["ranks"] + FEATURE_GROUPS["fields"]
    if "dense2" in raw:
        names = names + FEATURE_GROUPS["dense2"]
    return list(names)


def _ratio(scores: np.ndarray, row_max: np.ndarray) -> np.ndarray:
    """Score relative to the best catalog score of the query (0 when no match)."""
    return (scores / np.maximum(row_max, 1e-6)[:, None]).astype(np.float32)


def build_features(raw: Dict[str, np.ndarray], k: int) -> Dict[str, np.ndarray]:
    """Per-candidate features, each of shape (n_queries, C)."""
    rb = raw["bm25_rank"].astype(np.float32)
    rd = raw["dense_rank"].astype(np.float32)
    feats = {
        "bm25_norm": np.clip(minmax_norm(raw["bm25"], raw["bm25_top1"], raw["bm25_topk"]), -2.0, None),
        "dense_norm": np.clip(minmax_norm(raw["dense"], raw["dense_top1"], raw["dense_topk"]), -2.0, None),
        "dense_cos": raw["dense"].astype(np.float32),
        "bm25_ratio": _ratio(raw["bm25"], raw["bm25_top1"]),
        "bm25_logrank": np.log1p(rb),
        "dense_logrank": np.log1p(rd),
        "rrf60": (60.0 / (61.0 + rb) + 60.0 / (61.0 + rd)).astype(np.float32),
        "in_bm25_topk": (rb < k).astype(np.float32),
        "in_dense_topk": (rd < k).astype(np.float32),
    }
    for name in FEATURE_GROUPS["fields"]:
        if name in raw:
            feats[name] = _ratio(raw[name], raw[name + "_max"])
    if "dense2" in raw:
        rd2 = raw["dense2_rank"].astype(np.float32)
        feats["dense2_norm"] = np.clip(
            minmax_norm(raw["dense2"], raw["dense2_top1"], raw["dense2_topk"]), -2.0, None)
        feats["dense2_cos"] = raw["dense2"].astype(np.float32)
        feats["dense2_logrank"] = np.log1p(rd2)
        feats["dense2_rr60"] = (60.0 / (61.0 + rd2)).astype(np.float32)
        feats["in_dense2_topk"] = (rd2 < k).astype(np.float32)
    return feats


def stack_features(feats: Dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    """(n_queries, C, F) float32 feature tensor in the given feature order."""
    return np.stack([feats[name] for name in names], axis=-1).astype(np.float32)


def gold_columns(cand: np.ndarray, valid: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Column of the gold item among each query's candidates, -1 if absent."""
    hit = (cand == np.asarray(gold)[:, None]) & valid
    return np.where(hit.any(axis=1), hit.argmax(axis=1), -1).astype(np.int64)


class ListwiseScorer(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        if hidden and hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(n_features, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
        else:
            self.net = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n, C, F) -> scores (n, C)."""
        return self.net(x).squeeze(-1)


def _resolve_device(device) -> torch.device:
    """None -> CUDA when available (full-batch MLP training is slow on few CPU cores)."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def fit_reranker(x: np.ndarray, valid: np.ndarray, target: np.ndarray, hidden: int = 32,
                 epochs: int = 300, lr: float = 0.01, weight_decay: float = 1e-4,
                 dropout: float = 0.1, seed: int = 42, device=None) -> dict:
    """Full-batch training on the queries whose gold item is among the candidates.

    x: (n, C, F), valid: (n, C) bool, target: (n,) gold column or -1.
    """
    device = _resolve_device(device)
    has_gold = target >= 0
    x_fit, valid_fit, target_fit = x[has_gold], valid[has_gold], target[has_gold]
    assert valid_fit[np.arange(len(target_fit)), target_fit].all(), "gold slot must be valid"
    flat = x_fit[valid_fit]  # (m, F) valid candidates only
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0) + 1e-6

    xn = torch.from_numpy(((x_fit - mu) / sd).astype(np.float32)).to(device)  # (n_fit, C, F)
    valid_t = torch.from_numpy(np.ascontiguousarray(valid_fit)).to(device)  # (n_fit, C)
    target_t = torch.from_numpy(target_fit.astype(np.int64)).to(device)  # (n_fit,)

    torch.manual_seed(seed)  # seeds the CPU and all CUDA generators
    model = ListwiseScorer(x.shape[-1], hidden=hidden, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    loss = None
    for _ in range(epochs):
        logits = model(xn).masked_fill(~valid_t, float("-inf"))  # (n_fit, C)
        loss = F.cross_entropy(logits, target_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return {"model": model, "mu": mu, "sd": sd, "device": device,
            "final_loss": float(loss.detach())}


@torch.inference_mode()
def predict_reranker(fitted: dict, x: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Scores (n, C) for every candidate (invalid slots are masked by the caller)."""
    device = fitted.get("device", torch.device("cpu"))
    out = np.empty(x.shape[:2], dtype=np.float32)
    for start in range(0, x.shape[0], chunk):
        end = min(start + chunk, x.shape[0])
        xn = torch.from_numpy(
            ((x[start:end] - fitted["mu"]) / fitted["sd"]).astype(np.float32)).to(device)
        out[start:end] = fitted["model"](xn).float().cpu().numpy()
    return out


def cross_val_predict(x: np.ndarray, valid: np.ndarray, target: np.ndarray, n_folds: int = 5,
                      seed: int = 42, **hparams) -> np.ndarray:
    """Out-of-fold reranker scores (n, C): every query is scored by a model
    that was trained without it."""
    n = x.shape[0]
    perm = np.random.RandomState(seed).permutation(n)
    folds: List[np.ndarray] = np.array_split(perm, n_folds)
    oof = np.zeros(x.shape[:2], dtype=np.float32)
    for f, held in enumerate(folds):
        train_mask = np.ones(n, dtype=bool)
        train_mask[held] = False
        fitted = fit_reranker(x[train_mask], valid[train_mask], target[train_mask],
                              seed=seed + f, **hparams)
        oof[held] = predict_reranker(fitted, x[held])
    return oof
