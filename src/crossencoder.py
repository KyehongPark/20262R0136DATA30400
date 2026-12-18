"""BERT cross-encoder reranker.

A (review set, product) pair is encoded jointly as
    [CLS] reviews [SEP] product metadata [SEP]
(segment 0 = reviews, segment 1 = metadata) and scored by a linear head on the
pooled [CLS] representation. Training uses a listwise softmax cross-entropy
over one positive and several hard negatives per query.

Both sides are tokenized separately and only once, then concatenated per pair,
so scoring many candidates never re-tokenizes the same text.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .biencoder import amp_context


def load_cross_encoder(model_name_or_path, device: torch.device, dropout: Optional[float] = None):
    """Return (model, tokenizer); the model has a single-logit classification head."""
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    path = str(model_name_or_path)
    cfg = AutoConfig.from_pretrained(path, num_labels=1)
    if dropout is not None:
        cfg.hidden_dropout_prob = float(dropout)
        cfg.attention_probs_dropout_prob = float(dropout)
    model = AutoModelForSequenceClassification.from_pretrained(path, config=cfg)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model.to(device)
    return model, tokenizer


def encode_side(tokenizer, texts: Sequence[str], max_length: int,
                batch_size: int = 2048) -> List[List[int]]:
    """Token ids of each text without special tokens, truncated to max_length."""
    out: List[List[int]] = []
    for start in range(0, len(texts), batch_size):
        chunk = [str(t) for t in texts[start:start + batch_size]]
        enc = tokenizer(chunk, add_special_tokens=False, truncation=True, max_length=max_length)
        out.extend(enc["input_ids"])
    return out


def build_pair_batch(q_tokens: Sequence[Sequence[int]], i_tokens: Sequence[Sequence[int]],
                     tokenizer, device: torch.device
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a list of pairs -> (input_ids, attention_mask, token_type_ids), each (B, L)."""
    cls_id, sep_id, pad_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    n = len(q_tokens)
    assert n == len(i_tokens) and n > 0
    max_len = max(len(q) + len(i) + 3 for q, i in zip(q_tokens, i_tokens))
    input_ids = np.full((n, max_len), pad_id, dtype=np.int64)
    attention = np.zeros((n, max_len), dtype=np.int64)
    token_type = np.zeros((n, max_len), dtype=np.int64)
    for j, (q, i) in enumerate(zip(q_tokens, i_tokens)):
        seq = [cls_id] + list(q) + [sep_id] + list(i) + [sep_id]
        input_ids[j, :len(seq)] = seq
        attention[j, :len(seq)] = 1
        token_type[j, len(q) + 2:len(seq)] = 1  # metadata tokens and the final [SEP]
    return (torch.from_numpy(input_ids).to(device),
            torch.from_numpy(attention).to(device),
            torch.from_numpy(token_type).to(device))


def pair_logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor) -> torch.Tensor:
    """Relevance logit of every pair: (B, L) inputs -> (B,) float32."""
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                token_type_ids=token_type_ids)
    return out.logits.float().view(-1)


def listwise_loss(logits: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, float]:
    """Softmax cross-entropy over each query's candidates.

    logits: (n_queries * group_size,), each group is [positive, negatives...].
    Returns (loss, fraction of groups whose positive has the highest score).
    """
    scores = logits.view(-1, group_size)  # (n_queries, group_size)
    targets = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
    loss = F.cross_entropy(scores, targets)
    acc = float((scores.argmax(dim=1) == 0).float().mean().detach())
    return loss, acc


@torch.inference_mode()
def score_candidates(model, tokenizer, q_tokens: List[List[int]], i_tokens: List[List[int]],
                     cand_rows: np.ndarray, device: torch.device, batch_size: int = 256,
                     fp16: bool = True, desc: Optional[str] = None,
                     bf16: bool = False) -> np.ndarray:
    """Cross-encoder scores for every (query, candidate) pair.

    q_tokens  : token ids per query (n).
    i_tokens  : token ids per catalog item (N).
    cand_rows : (n, W) catalog rows to score for each query.
    Returns (n, W) float32 logits. Pairs are processed longest-first.
    bf16=True autocasts in bfloat16 instead of float16 (DeBERTa-v3 overflows in fp16).
    """
    was_training = model.training
    model.eval()
    n, width = cand_rows.shape
    assert len(q_tokens) == n, (len(q_tokens), n)
    q_len = np.asarray([len(q) for q in q_tokens], dtype=np.int64)
    i_len = np.asarray([len(t) for t in i_tokens], dtype=np.int64)
    pair_len = (q_len[:, None] + i_len[cand_rows.astype(np.int64)]).ravel()  # (n * W,)
    order = np.argsort(-pair_len, kind="stable")
    scores = np.empty(n * width, dtype=np.float32)
    use_amp = bool(fp16) and device.type == "cuda"
    n_batches = (len(order) + batch_size - 1) // batch_size
    log_every = max(1, n_batches // 10)
    t0 = time.time()
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        q_idx = idx // width
        c_idx = idx % width
        batch = build_pair_batch(
            [q_tokens[int(a)] for a in q_idx],
            [i_tokens[int(cand_rows[int(a), int(c)])] for a, c in zip(q_idx, c_idx)],
            tokenizer, device)
        with amp_context(use_amp, torch.bfloat16 if bf16 else None):
            logits = pair_logits(model, *batch)  # (B,)
        if b == 0:
            assert logits.shape == (len(idx),), logits.shape
        scores[idx] = logits.cpu().numpy()
        if desc and ((b + 1) % log_every == 0 or b + 1 == n_batches):
            done = min((b + 1) * batch_size, len(order))
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-6)
            print("    [{}] {:,}/{:,} pairs  {:.0f} pairs/s  ETA {:.1f} min".format(
                desc, done, len(order), rate, (len(order) - done) / max(rate, 1e-6) / 60.0),
                flush=True)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite cross-encoder scores.")
    if was_training:
        model.train()
    return scores.reshape(n, width)


@torch.inference_mode()
def score_pairs(model, tokenizer, q_tokens: List[List[int]], i_tokens: List[List[int]],
                pair_query: np.ndarray, pair_item: np.ndarray, device: torch.device,
                batch_size: int = 256, fp16: bool = True,
                desc: Optional[str] = None, bf16: bool = False) -> np.ndarray:
    """Cross-encoder logits for an explicit list of (query, catalog row) pairs.

    q_tokens   : token ids per query (n).
    i_tokens   : token ids per catalog item (N).
    pair_query : (P,) query index of every pair; pair_item: (P,) catalog row.
    Returns (P,) float32 logits in the given order. Used when only some pairs
    of a candidate grid are new; score_candidates scores a full grid.
    """
    pair_query = np.asarray(pair_query, dtype=np.int64)
    pair_item = np.asarray(pair_item, dtype=np.int64)
    n_pairs = len(pair_query)
    assert pair_item.shape == pair_query.shape, (pair_item.shape, pair_query.shape)
    scores = np.empty(n_pairs, dtype=np.float32)
    if n_pairs == 0:
        return scores
    was_training = model.training
    model.eval()
    q_len = np.asarray([len(q) for q in q_tokens], dtype=np.int64)
    i_len = np.asarray([len(t) for t in i_tokens], dtype=np.int64)
    order = np.argsort(-(q_len[pair_query] + i_len[pair_item]), kind="stable")
    use_amp = bool(fp16) and device.type == "cuda"
    n_batches = (n_pairs + batch_size - 1) // batch_size
    log_every = max(1, n_batches // 10)
    t0 = time.time()
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        batch = build_pair_batch([q_tokens[int(pair_query[j])] for j in idx],
                                 [i_tokens[int(pair_item[j])] for j in idx],
                                 tokenizer, device)
        with amp_context(use_amp, torch.bfloat16 if bf16 else None):
            logits = pair_logits(model, *batch)  # (B,)
        if b == 0:
            assert logits.shape == (len(idx),), logits.shape
        scores[idx] = logits.cpu().numpy()
        if desc and ((b + 1) % log_every == 0 or b + 1 == n_batches):
            done = min((b + 1) * batch_size, n_pairs)
            rate = done / max(time.time() - t0, 1e-6)
            print("    [{}] {:,}/{:,} new pairs  {:.0f} pairs/s  ETA {:.1f} min".format(
                desc, done, n_pairs, rate, (n_pairs - done) / max(rate, 1e-6) / 60.0),
                flush=True)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite cross-encoder scores.")
    if was_training:
        model.train()
    return scores
