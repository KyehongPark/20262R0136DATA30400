"""Dense retrieval utilities.

- ``Encoder``: batched BERT encoding (fp16 autocast, dynamic padding, texts
  sorted by length) returning mean-pooled and [CLS] embeddings.
- ``save_embeddings`` / ``load_embeddings``: float16 cache on disk.
- ``PostProcessor``: unsupervised post-processing fitted on embeddings only
  (no labels): none / centering / whitening.
- ``dense_search``: exact top-k inner-product search on the GPU.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from .bm25 import SearchResult

POOLINGS = ("mean", "cls")
POST_MODES = ("none", "center", "whiten")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Encoder:
    """Lazy wrapper around a Hugging Face BERT encoder (loaded on first use)."""

    def __init__(self, model_name_or_path, device: Optional[torch.device] = None,
                 fp16: bool = True):
        self.model_name_or_path = str(model_name_or_path)
        self.device = device if device is not None else get_device()
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            self._model = AutoModel.from_pretrained(self.model_name_or_path)
            self._model.to(self.device)
            self._model.eval()
        return self._tokenizer, self._model

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], max_length: int, batch_size: int,
               desc: str = "encode") -> Dict[str, np.ndarray]:
        """Return {"mean": (n, H), "cls": (n, H)} float32 arrays in input order.

        Texts are processed longest-first, so an out-of-memory error would
        appear in the very first batch instead of late in the run.
        """
        tokenizer, model = self._load()
        n = len(texts)
        hidden_size = int(model.config.hidden_size)
        out = {p: np.zeros((n, hidden_size), dtype=np.float32) for p in POOLINGS}
        order = sorted(range(n), key=lambda i: len(texts[i]), reverse=True)
        n_batches = (n + batch_size - 1) // batch_size
        log_every = max(1, n_batches // 5)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        for b in range(n_batches):
            idx = order[b * batch_size:(b + 1) * batch_size]
            enc = tokenizer(
                [str(texts[i]) for i in idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            if self.fp16:
                amp = torch.autocast(device_type="cuda", dtype=torch.float16)
            else:
                amp = contextlib.nullcontext()
            with amp:
                last = model(**enc).last_hidden_state  # (B, L, H)
            last = last.float()
            mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype)  # (B, L, 1)
            mean = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, H)
            cls = last[:, 0]  # (B, H)
            if b == 0:
                seq_len = enc["input_ids"].shape[1]
                assert last.shape == (len(idx), seq_len, hidden_size), last.shape
                assert mean.shape == (len(idx), hidden_size), mean.shape
                assert seq_len <= max_length, seq_len
            out["mean"][idx] = mean.cpu().numpy()
            out["cls"][idx] = cls.cpu().numpy()
            if (b + 1) % log_every == 0 or b + 1 == n_batches:
                done = min((b + 1) * batch_size, n)
                elapsed = time.time() - t0
                print("    [{}] {:,}/{:,} texts  {:.0f} texts/s".format(
                    desc, done, n, done / max(elapsed, 1e-6)), flush=True)

        if self.device.type == "cuda":
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            print("    [{}] max_length={} batch_size={} peak GPU memory={:.1f} GB".format(
                desc, max_length, batch_size, peak), flush=True)
        for p in POOLINGS:
            if not np.isfinite(out[p]).all():
                raise FloatingPointError("Non-finite values in '{}' embeddings.".format(p))
        return out


def _cache_paths(prefix) -> Dict[str, Path]:
    return {p: Path("{}.{}.f16.npy".format(prefix, p)) for p in POOLINGS}


def save_embeddings(prefix, embs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Store embeddings as float16 and return the float16-rounded float32 arrays.

    Returning the rounded values makes a fresh run and a cached run identical.
    """
    paths = _cache_paths(prefix)
    out = {}
    for p in POOLINGS:
        paths[p].parent.mkdir(parents=True, exist_ok=True)
        half = embs[p].astype(np.float16)
        np.save(paths[p], half)
        out[p] = half.astype(np.float32)
    return out


def load_embeddings(prefix, expected_rows: Optional[int] = None):
    """Load cached embeddings, or return None if missing / of the wrong size."""
    paths = _cache_paths(prefix)
    if not all(path.exists() for path in paths.values()):
        return None
    out = {p: np.load(paths[p]).astype(np.float32) for p in POOLINGS}
    if expected_rows is not None and any(e.shape[0] != expected_rows for e in out.values()):
        return None
    return out


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


class PostProcessor:
    """Label-free post-processing of embeddings before cosine similarity.

    none   : L2 normalization only.
    center : subtract the mean of each side (items / queries) separately,
             which removes the domain offset between metadata and reviews.
    whiten : centering + a shared whitening transform (optionally truncated to
             the top ``dim`` principal directions), as in BERT-whitening.
    """

    def __init__(self, mode: str = "none", dim: Optional[int] = None):
        if mode not in POST_MODES:
            raise ValueError("Unknown post-processing mode: {}".format(mode))
        self.mode = mode
        self.dim = dim
        self.mu_items = None
        self.mu_queries = None
        self.W = None

    def fit(self, items: np.ndarray, queries_ref: np.ndarray) -> "PostProcessor":
        """items: (n_items, H); queries_ref: (n_ref, H) unlabeled query embeddings."""
        self.mu_items = items.mean(axis=0, keepdims=True)
        self.mu_queries = queries_ref.mean(axis=0, keepdims=True)
        if self.mode == "whiten":
            xi = items - self.mu_items
            xq = queries_ref - self.mu_queries
            cov = (xi.T @ xi).astype(np.float64) + (xq.T @ xq).astype(np.float64)
            cov /= float(xi.shape[0] + xq.shape[0])
            eigval, eigvec = np.linalg.eigh(cov)  # ascending eigenvalues
            order = np.argsort(eigval)[::-1]
            eigval, eigvec = eigval[order], eigvec[:, order]
            k = int(self.dim) if self.dim else eigval.shape[0]
            k = min(k, eigval.shape[0])
            scale = 1.0 / np.sqrt(np.maximum(eigval[:k], 1e-9))
            self.W = (eigvec[:, :k] * scale[None, :]).astype(np.float32)  # (H, k)
        return self

    def _apply(self, x: np.ndarray, mu: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return l2_normalize(x)
        x = x - mu
        if self.mode == "whiten":
            x = x @ self.W
        return l2_normalize(x)

    def items(self, x: np.ndarray) -> np.ndarray:
        return self._apply(x, self.mu_items)

    def queries(self, x: np.ndarray) -> np.ndarray:
        return self._apply(x, self.mu_queries)


@torch.inference_mode()
def dense_search(queries: np.ndarray, items: np.ndarray, topk: int = 100,
                 gold: Optional[np.ndarray] = None,
                 device: Optional[torch.device] = None, chunk: int = 1024) -> SearchResult:
    """Exact inner-product top-k of every query against every item.

    queries: (n_queries, D), items: (n_items, D); both already post-processed.
    """
    if queries.shape[1] != items.shape[1]:
        raise ValueError("Query and item embeddings have different dimensions.")
    device = device if device is not None else get_device()
    items_t = torch.from_numpy(np.ascontiguousarray(items, dtype=np.float32)).to(device)
    n = queries.shape[0]
    topk = min(int(topk), items_t.shape[0])
    all_idx = np.empty((n, topk), dtype=np.int32)
    all_scores = np.empty((n, topk), dtype=np.float32)
    ranks = np.full(n, -1, dtype=np.int64) if gold is not None else None

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        q = torch.from_numpy(
            np.ascontiguousarray(queries[start:end], dtype=np.float32)).to(device)
        scores = q @ items_t.T  # (chunk, n_items)
        top_scores, top_idx = torch.topk(scores, k=topk, dim=1)
        all_idx[start:end] = top_idx.cpu().numpy()
        all_scores[start:end] = top_scores.cpu().numpy()
        if gold is not None:
            g = torch.from_numpy(np.asarray(gold[start:end], dtype=np.int64)).to(device)
            gold_scores = scores.gather(1, g.view(-1, 1))
            ranks[start:end] = (scores > gold_scores).sum(dim=1).cpu().numpy()
    return SearchResult(indices=all_idx, scores=all_scores, gold_rank=ranks)
