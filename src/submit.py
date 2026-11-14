"""Submission writer and validator (same checks as dummy_baseline.ipynb)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

from . import config


def submission_fieldnames(top_k: int = config.TOP_K) -> List[str]:
    return ["query_id"] + ["item_id_{}".format(rank) for rank in range(1, top_k + 1)]


def write_submission(path, query_ids: Sequence, ranked_item_ids: Sequence[Sequence],
                     top_k: int = config.TOP_K) -> Path:
    """Write query_id,item_id_1..item_id_K rows in the given (test file) order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = submission_fieldnames(top_k)
    if len(query_ids) != len(ranked_item_ids):
        raise ValueError("query_ids and ranked_item_ids must have the same length.")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for query_id, items in zip(query_ids, ranked_item_ids):
            items = list(items)[:top_k]
            row = {"query_id": query_id}
            row.update({
                "item_id_{}".format(rank): item_id
                for rank, item_id in enumerate(items, start=1)
            })
            writer.writerow(row)
    return path


def validate_submission(path, catalog_item_ids: Sequence, test_query_ids: Sequence,
                        top_k: int = config.TOP_K) -> int:
    """Re-read the CSV and apply the dummy-baseline asserts. Returns the row count."""
    path = Path(path)
    fieldnames = submission_fieldnames(top_k)
    catalog_id_set = set(str(i) for i in catalog_item_ids)
    expected_ids = [str(q) for q in test_query_ids]

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert reader.fieldnames == fieldnames, "unexpected CSV header"
    assert len(rows) == len(expected_ids), "row count differs from the test set"
    assert [row["query_id"] for row in rows] == expected_ids, "query order differs"
    for row in rows:
        assert set(row) == set(fieldnames)
        predicted = [row["item_id_{}".format(rank)] for rank in range(1, top_k + 1)]
        assert len(set(predicted)) == top_k, "duplicated item ids in a row"
        assert all(item_id in catalog_id_set for item_id in predicted), "unknown item id"
    return len(rows)
