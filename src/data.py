"""Data loading helpers for the review-to-product matching task."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from . import config
from .text import clean_text

CATALOG_FILE = "catalog.json"
TRAIN_FILE = "train_gold.json"
TEST_FILE = "test_queries.json"
TAXONOMY_FILE = "category_taxonomy.txt"

ITEM_FIELDS = ("title", "store", "features", "description")


def _resolve(data_dir) -> Path:
    return Path(data_dir) if data_dir is not None else config.DATA_DIR


def load_json(path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "Missing data file: {}. Put the provided files under ./data "
            "or set the DATA_DIR environment variable.".format(path)
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_catalog(data_dir=None) -> List[dict]:
    return load_json(_resolve(data_dir) / CATALOG_FILE)


def load_train(data_dir=None) -> List[dict]:
    return load_json(_resolve(data_dir) / TRAIN_FILE)


def load_test(data_dir=None) -> List[dict]:
    return load_json(_resolve(data_dir) / TEST_FILE)


def load_taxonomy(data_dir=None) -> List[str]:
    path = _resolve(data_dir) / TAXONOMY_FILE
    if not path.exists():
        raise FileNotFoundError("Missing data file: {}".format(path))
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def as_text(value) -> str:
    """Flatten a metadata value (str / list / dict / None) into a clean string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, (list, tuple)):
        parts = [as_text(v) for v in value]
        return " ".join(p for p in parts if p)
    if isinstance(value, dict):
        parts = [as_text(v) for v in value.values()]
        return " ".join(p for p in parts if p)
    return clean_text(str(value))


def item_fields(item: dict) -> Dict[str, str]:
    """Cleaned text of every metadata field of a catalog item."""
    return {name: as_text(item.get(name)) for name in ITEM_FIELDS}


def review_text(review) -> str:
    """Cleaned text of one review (dict with a 'text' key, or a plain string)."""
    if isinstance(review, dict):
        parts = [as_text(review.get("title")), as_text(review.get("text"))]
        return " ".join(p for p in parts if p)
    return as_text(review)


def review_texts(instance: dict) -> List[str]:
    return [review_text(r) for r in instance["reviews"]]


def build_item_index(catalog: Sequence[dict]) -> Tuple[List[str], Dict[str, int]]:
    """Return (item_ids in catalog order, item_id -> row index)."""
    item_ids = [item["item_id"] for item in catalog]
    id2idx = {item_id: i for i, item_id in enumerate(item_ids)}
    if len(id2idx) != len(item_ids):
        raise ValueError("catalog.json contains duplicated item_id values.")
    return item_ids, id2idx


def gold_indices(instances: Sequence[dict], id2idx: Dict[str, int]) -> np.ndarray:
    """Catalog row index of the gold item of every labeled instance."""
    return np.asarray([id2idx[inst["item_id"]] for inst in instances], dtype=np.int64)


def make_split(
    n_train: int, val_size: int = config.VAL_SIZE, seed: int = config.SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic train/validation split over positions in train_gold.json.

    Returns (train_positions, val_positions), both sorted. The split depends
    only on the file order and the seed, so it is identical on every machine.
    """
    if val_size >= n_train:
        raise ValueError("val_size must be smaller than the number of train instances.")
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_train)
    val_idx = np.sort(perm[:val_size])
    train_idx = np.sort(perm[val_size:])
    return train_idx, val_idx


def item_text(item: dict, fields: Sequence[str] = ITEM_FIELDS, sep: str = " | ") -> str:
    """Single text of a catalog item for dense encoders (empty fields skipped).

    The title comes first so that truncation removes the description first.
    """
    parts = [as_text(item.get(name)) for name in fields]
    return sep.join(p for p in parts if p)


def allocate_budget(lengths: Sequence[int], total: int) -> List[int]:
    """Water-filling split of a word budget over several texts.

    Short texts are kept whole and the remaining budget is shared equally by
    the longer ones, so no single long review can crowd out the others.
    """
    n = len(lengths)
    alloc = [0] * n
    remaining = int(total)
    order = sorted(range(n), key=lambda i: lengths[i])
    for rank, i in enumerate(order):
        share = remaining // (n - rank)
        alloc[i] = min(int(lengths[i]), share)
        remaining -= alloc[i]
    return alloc


def concat_reviews(texts: Sequence[str], total_words: int = 380, sep: str = " | ") -> str:
    """Concatenate the reviews of one instance under a shared word budget."""
    words = [t.split() for t in texts]
    alloc = allocate_budget([len(w) for w in words], total_words)
    parts = [" ".join(w[:a]) for w, a in zip(words, alloc) if a > 0]
    return sep.join(parts)
