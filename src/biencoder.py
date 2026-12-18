"""Shared-BERT bi-encoder for review-set -> product retrieval.

Both sides (review sets and product metadata) are encoded by the same BERT,
mean-pooled and L2-normalized. The side is marked with BERT's segment
(token type) embedding: 0 = query (reviews), 1 = item (metadata).
"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

QUERY_SIDE = 0
ITEM_SIDE = 1
META_FILE = "biencoder_meta.json"


class BiEncoder(nn.Module):
    def __init__(self, model_name_or_path, dropout: Optional[float] = None,
                 side_token_type: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(str(model_name_or_path))
        if dropout is not None:
            cfg.hidden_dropout_prob = float(dropout)
            cfg.attention_probs_dropout_prob = float(dropout)
        self.bert = AutoModel.from_pretrained(str(model_name_or_path), config=cfg)
        self.side_token_type = bool(side_token_type)
        self.hidden_size = int(cfg.hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                side: int) -> torch.Tensor:
        """input_ids, attention_mask: (B, L) -> L2-normalized embeddings (B, H)."""
        if self.side_token_type:
            token_type_ids = torch.full_like(input_ids, int(side))
        else:
            token_type_ids = torch.zeros_like(input_ids)
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids)
        last = out.last_hidden_state.float()  # (B, L, H), pooled in float32
        mask = attention_mask.unsqueeze(-1).to(last.dtype)  # (B, L, 1)
        pooled = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, H)
        return F.normalize(pooled, p=2, dim=-1)


def amp_context(enabled: bool, dtype: Optional[torch.dtype] = None):
    """Autocast on CUDA (fp16 unless another dtype is given, e.g. bf16), or a no-op context."""
    if enabled:
        return torch.autocast(device_type="cuda", dtype=dtype or torch.float16)
    return contextlib.nullcontext()


def tokenize(tokenizer, texts: Sequence[str], max_length: int,
             device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    enc = tokenizer([str(t) for t in texts], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


@torch.inference_mode()
def embed_texts(model: BiEncoder, tokenizer, texts: Sequence[str], max_length: int,
                batch_size: int, side: int, device: torch.device, fp16: bool = True,
                desc: Optional[str] = None) -> np.ndarray:
    """Encode texts in eval mode -> (n, H) float32, L2-normalized, input order."""
    was_training = model.training
    model.eval()
    n = len(texts)
    out = np.zeros((n, model.hidden_size), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]), reverse=True)  # longest first
    use_amp = bool(fp16) and device.type == "cuda"
    t0 = time.time()
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        input_ids, attention_mask = tokenize(tokenizer, [texts[i] for i in idx],
                                             max_length, device)
        with amp_context(use_amp):
            emb = model(input_ids, attention_mask, side)
        if start == 0:
            assert emb.shape == (len(idx), model.hidden_size), emb.shape
        out[idx] = emb.float().cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite values in embeddings.")
    if desc:
        seconds = time.time() - t0
        print("    [embed] {:<10} {:,} texts ({:.1f}s)".format(desc, n, seconds), flush=True)
    if was_training:
        model.train()
    return out


def info_nce_loss(q: torch.Tensor, items: torch.Tensor, gold_ids: torch.Tensor,
                  cand_ids: torch.Tensor, temperature: float,
                  symmetric: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """InfoNCE over in-batch positives and hard negatives.

    q        : (B, H) normalized query embeddings.
    items    : (C, H) normalized item embeddings; rows 0..B-1 are the positives
               of queries 0..B-1, the remaining rows are hard negatives.
    gold_ids : (B,) catalog row of each query's positive.
    cand_ids : (C,) catalog row of each candidate item.

    query -> item : softmax over all C candidates (target = own positive).
    item -> query : softmax over the B queries for each positive item.
    A candidate that is the positive of query i but sits in another column
    (a sampled negative equal to i's gold item) is masked out for row i.
    """
    batch = q.shape[0]
    if items.shape[0] < batch or cand_ids.shape[0] != items.shape[0]:
        raise ValueError("items / cand_ids must contain the B positives first.")
    targets = torch.arange(batch, device=q.device)
    logits = (q @ items.T) / temperature  # (B, C)
    duplicate = cand_ids.unsqueeze(0) == gold_ids.unsqueeze(1)  # (B, C)
    duplicate[targets, targets] = False
    logits = logits.masked_fill(duplicate, float("-inf"))
    loss_q2i = F.cross_entropy(logits, targets)
    loss = loss_q2i
    stats = {"loss_q2i": float(loss_q2i.detach())}
    if symmetric:
        logits_i2q = (items[:batch] @ q.T) / temperature  # (B, B)
        loss_i2q = F.cross_entropy(logits_i2q, targets)
        loss = 0.5 * (loss_q2i + loss_i2q)
        stats["loss_i2q"] = float(loss_i2q.detach())
    stats["acc"] = float((logits.argmax(dim=1) == targets).float().mean().detach())
    return loss, stats


def save_biencoder(model: BiEncoder, tokenizer, out_dir, meta: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.bert.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    payload = dict(meta)
    payload["side_token_type"] = model.side_token_type
    with (out_dir / META_FILE).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_biencoder(path, device: torch.device):
    """Load a bi-encoder saved by ``save_biencoder`` -> (model, tokenizer, meta)."""
    from transformers import AutoTokenizer

    path = Path(path)
    meta = {}
    meta_path = path / META_FILE
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    model = BiEncoder(path, side_token_type=meta.get("side_token_type", True))
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model.to(device)
    model.eval()
    return model, tokenizer, meta
