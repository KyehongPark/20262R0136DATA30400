"""Category signal.

- taxonomy helpers (class ids, coarse-level membership matrices)
- a multinomial logistic-regression (softmax) classifier trained on the GPU
  with mini-batch Adam, for sparse TF-IDF inputs or dense embedding inputs
- category-agreement features between a query's category distribution
  P(c | reviews) and each candidate item's distribution P(c | metadata)
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

CAT_SUFFIXES = ("agree", "logagree", "l1", "l2", "l3", "q_at_itop", "i_at_qtop")


# --------------------------------------------------------------------------- #
# Taxonomy
# --------------------------------------------------------------------------- #
def category_ids(taxonomy: Sequence[str]) -> Dict[str, int]:
    """Category path -> class id (line order of category_taxonomy.txt)."""
    return {path.strip(): i for i, path in enumerate(taxonomy)}


def level_matrices(taxonomy: Sequence[str], levels: Sequence[int] = (1, 2, 3)) -> Dict[int, np.ndarray]:
    """For each level L, a (n_categories, n_groups) one-hot matrix that maps a
    leaf category to its ancestor made of the first L path components."""
    out = {}
    for level in levels:
        prefixes = [
            " > ".join(part.strip() for part in path.split(">")[:level]) for path in taxonomy
        ]
        groups = {prefix: g for g, prefix in enumerate(dict.fromkeys(prefixes))}
        matrix = np.zeros((len(taxonomy), len(groups)), dtype=np.float32)
        for c, prefix in enumerate(prefixes):
            matrix[c, groups[prefix]] = 1.0
        out[int(level)] = matrix
    return out


# --------------------------------------------------------------------------- #
# Softmax classifier
# --------------------------------------------------------------------------- #
class FeatureSet:
    """Row-addressable feature matrix (scipy CSR or dense numpy array)."""

    def __init__(self, matrix):
        if sp.issparse(matrix):
            self.is_sparse = True
            self.matrix = sp.csr_matrix(matrix, dtype=np.float32)
        else:
            self.is_sparse = False
            self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self.n_rows, self.dim = self.matrix.shape

    def batch(self, rows, device: torch.device) -> torch.Tensor:
        """(len(rows), dim) tensor on the device: sparse COO or dense."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.is_sparse:
            sub = self.matrix[rows].tocoo()
            indices = torch.from_numpy(np.vstack([sub.row, sub.col]).astype(np.int64))
            values = torch.from_numpy(sub.data.astype(np.float32))
            size = (int(sub.shape[0]), int(sub.shape[1]))
            return torch.sparse_coo_tensor(indices, values, size=size).coalesce().to(device)
        return torch.from_numpy(self.matrix[rows]).to(device)


def standardize(matrix: np.ndarray) -> np.ndarray:
    """Zero mean / unit variance per column (label-free)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True) + 1e-6
    return ((matrix - mean) / std).astype(np.float32)


def _logits(xb: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """xb: (B, D) sparse or dense; weight: (D, C); bias: (C,) -> (B, C)."""
    if xb.is_sparse:
        return torch.sparse.mm(xb, weight) + bias
    return xb @ weight + bias


@torch.inference_mode()
def predict_proba(model: dict, feats: FeatureSet, rows, batch_size: int = 2048) -> np.ndarray:
    """Class probabilities (len(rows), C) float32."""
    rows = np.asarray(rows, dtype=np.int64)
    n_classes = model["weight"].shape[1]
    out = np.empty((len(rows), n_classes), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        xb = feats.batch(rows[start:end], model["device"])
        logits = _logits(xb, model["weight"], model["bias"])
        out[start:end] = torch.softmax(logits, dim=1).cpu().numpy()
    return out


def classification_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Top-1 / top-5 accuracy and negative log-likelihood."""
    labels = np.asarray(labels, dtype=np.int64)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    true_prob = probs[np.arange(len(labels)), labels]
    return {
        "acc@1": float((top5[:, 0] == labels).mean()),
        "acc@5": float((top5 == labels[:, None]).any(axis=1).mean()),
        "nll": float(-np.log(np.maximum(true_prob, 1e-12)).mean()),
    }


def fit_softmax(feats: FeatureSet, rows, labels, n_classes: int, device: torch.device,
                epochs: int, lr: float, batch_size: int = 512, seed: int = 42,
                dev_rows=None, dev_labels=None, patience: int = 2) -> dict:
    """Train logits = x @ W + b with cross-entropy.

    rows / labels   : training rows of ``feats`` and their class ids.
    dev_rows/labels : optional held-out rows; when given, training stops after
                      ``patience`` epochs without a better dev NLL and the best
                      weights are returned (``best_epoch`` tells how many
                      epochs they needed).
    """
    rows = np.asarray(rows, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    assert len(rows) == len(labels)
    labels_t = torch.from_numpy(labels).to(device)
    weight = torch.zeros(feats.dim, n_classes, device=device, requires_grad=True)
    bias = torch.zeros(n_classes, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=lr)
    rng = np.random.RandomState(seed)

    best = None
    bad_epochs = 0
    last_epoch = 0
    for epoch in range(1, epochs + 1):
        last_epoch = epoch
        perm = rng.permutation(len(rows))
        for start in range(0, len(rows), batch_size):
            idx = perm[start:start + batch_size]
            xb = feats.batch(rows[idx], device)  # (B, D)
            logits = _logits(xb, weight, bias)  # (B, C)
            loss = F.cross_entropy(logits, labels_t[torch.from_numpy(idx).to(device)])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if dev_rows is None:
            continue
        current = {"weight": weight.detach(), "bias": bias.detach(), "device": device}
        metrics = classification_metrics(predict_proba(current, feats, dev_rows), dev_labels)
        if best is None or metrics["nll"] < best["dev"]["nll"] - 1e-4:
            best = {"weight": weight.detach().clone(), "bias": bias.detach().clone(),
                    "epoch": epoch, "dev": metrics}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best is not None:
        return {"weight": best["weight"], "bias": best["bias"], "device": device,
                "best_epoch": best["epoch"], "dev": best["dev"]}
    return {"weight": weight.detach(), "bias": bias.detach(), "device": device,
            "best_epoch": last_epoch, "dev": None}


# --------------------------------------------------------------------------- #
# Agreement features
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def category_features(p_query: np.ndarray, p_items: np.ndarray, cand: np.ndarray,
                      level_mats: Dict[int, np.ndarray], device: torch.device,
                      prefix: str = "cat", chunk: int = 256) -> Dict[str, np.ndarray]:
    """Category agreement between each query and each of its candidates.

    p_query : (n, C)  P(category | reviews) per query.
    p_items : (N, C)  P(category | metadata) per catalog item.
    cand    : (n, W)  catalog rows of the candidates.
    Returns {prefix_<suffix>: (n, W)} with the suffixes in CAT_SUFFIXES:
      agree      sum_c P_q(c) * P_i(c)
      logagree   log(agree + 1e-6)
      l1/l2/l3   the same agreement after summing probabilities inside each
                 level-1/2/3 ancestor of the taxonomy
      q_at_itop  P_q at the item's most likely category
      i_at_qtop  P_i at the query's most likely category
    """
    n, width = cand.shape
    assert p_query.shape[0] == n, (p_query.shape, n)
    assert p_query.shape[1] == p_items.shape[1], (p_query.shape, p_items.shape)
    assert sorted(level_mats) == [1, 2, 3], "expected taxonomy levels 1, 2 and 3"
    out = {"{}_{}".format(prefix, s): np.empty((n, width), dtype=np.float32)
           for s in CAT_SUFFIXES}
    pi = torch.from_numpy(np.ascontiguousarray(p_items, dtype=np.float32)).to(device)  # (N, C)
    mats = {level: torch.from_numpy(m).to(device) for level, m in level_mats.items()}

    def put(suffix: str, start: int, end: int, value: torch.Tensor) -> None:
        out["{}_{}".format(prefix, suffix)][start:end] = value.float().cpu().numpy()

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        pq = torch.from_numpy(
            np.ascontiguousarray(p_query[start:end], dtype=np.float32)).to(device)  # (c, C)
        ci = torch.from_numpy(cand[start:end].astype(np.int64)).to(device)  # (c, W)
        pc = pi[ci]  # (c, W, C)
        agree = torch.einsum("cwk,ck->cw", pc, pq)  # (c, W)
        put("agree", start, end, agree)
        put("logagree", start, end, torch.log(agree + 1e-6))
        for level, m in mats.items():
            coarse = torch.einsum("cwg,cg->cw", pc @ m, pq @ m)  # (c, W)
            put("l{}".format(level), start, end, coarse)
        item_top = pc.argmax(dim=2)  # (c, W)
        put("q_at_itop", start, end, pq.gather(1, item_top))
        query_top = pq.argmax(dim=1)  # (c,)
        index = query_top.view(-1, 1, 1).expand(-1, width, 1)  # (c, W, 1)
        put("i_at_qtop", start, end, pc.gather(2, index).squeeze(2))
    return out
