"""Synthetic memory: GPT-4o mini texts as stand-in reviews for products without any.

The Stage 8 memory holds the training reviews of the 20,000 training items.
The other catalog products have no stored reviews, so the memory features can
only ever speak for training items. The synthetic memory is a second, separate
index over the shopper-style texts of src/llm_syn.py (written from metadata
only) for exactly the products that have no stored reviews in a given regime.
Its features are the Stage 8 memory features under a "syn_" prefix, so the
reranker can weight the two kinds of evidence differently.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .bm25 import BM25Index
from .llm_syn import collect_syn_texts, doc_texts
from .memory import MEM_FEATURES, build_memory
from .text import tokenize

SYN_FEATURES = ["syn_" + name[len("mem_"):] for name in MEM_FEATURES]


def to_syn_names(feats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {"syn_" + name[len("mem_"):]: value for name, value in feats.items()}


def load_syn_tokens(task_dir: Path, id2idx: Dict[str, int]) -> Tuple[Dict[int, List[List[str]]], dict]:
    """{catalog row: token lists of its synthetic texts} from the saved LLM answers."""
    texts, stats = collect_syn_texts(task_dir)
    tokens: Dict[int, List[List[str]]] = {}
    unknown = 0
    for item_id, entry in texts.items():
        row = id2idx.get(item_id)
        if row is None:
            unknown += 1
            continue
        docs = [tokenize(text) for text in doc_texts(entry)]
        docs = [d for d in docs if d]
        if docs:
            tokens[int(row)] = docs
    stats = dict(stats, unknown_item_ids=unknown, products_with_tokens=len(tokens))
    return tokens, stats


def build_syn_index(rows: Sequence[int], tokens: Dict[int, List[List[str]]], n_items: int,
                    transform) -> Tuple[BM25Index, Dict[str, int], np.ndarray]:
    """BM25 index over the synthetic texts of ``rows``; doc_of_item maps catalog row -> doc."""
    if len(rows) == 0:
        raise ValueError("no product with synthetic texts in this regime")
    index, vocab = build_memory([tokens[int(r)] for r in rows], transform)
    doc_of_item = np.full(n_items, -1, dtype=np.int64)
    doc_of_item[np.asarray(rows, dtype=np.int64)] = np.arange(len(rows))
    return index, vocab, doc_of_item
