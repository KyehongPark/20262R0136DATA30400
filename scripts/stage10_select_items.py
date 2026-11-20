#!/usr/bin/env python
"""Stage 10a - choose the products that get synthetic memory texts (no API call).

Strategy S1 gives a synthetic memory to the products that have no stored
training reviews. Two groups are needed:

  validation items  the 2,000 held-out training items. In the Stage 8
                    simulation the "unseen" half of them has no stored
                    reviews, so they stand for the test products without
                    training reviews; the reranker learns the weight of the
                    synthetic features on them. All 2,000 are listed so the
                    seen / unseen split stays free.
  non-training      the catalog products that are not in train_gold.json.
  items             At test time these are exactly the products without
                    stored reviews.

Validation items come first, then the non-training items ordered by how many
validation / test candidate lists they appear in, so a budget stop leaves out
the least useful products.

Only item ids are read from train_gold.json; the reviews are dropped right
away and nothing here talks to an API. The list is written to
llm_logs/syn_memory_v1/targets.json and read by stage10_generate_syn.py,
which itself never opens train_gold.json or test_queries.json.

Usage (from the repository root):
    python scripts/stage10_select_items.py
    python scripts/stage10_select_items.py --only_candidates   # skip products in no list
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from scripts.stage4_hybrid import load_raw  # noqa: E402
from src import config  # noqa: E402
from src.data import build_item_index, load_catalog, load_train, make_split  # noqa: E402
from src.llm_syn import FIELD_WORDS, TASK, TASK_DIR, meta_text  # noqa: E402


def log(message: str = "") -> None:
    print(message, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hybrid_tag", default="hybrid3", help="Stage 4 candidates to count")
    parser.add_argument("--dense_run", default="main")
    parser.add_argument("--dense_run2", default="contriever")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--only_candidates", action="store_true",
                        help="list only the non-training products found in some candidate list")
    parser.add_argument("--force", action="store_true",
                        help="overwrite targets.json even if a generation plan exists")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    targets_path = TASK_DIR / "targets.json"
    if (TASK_DIR / "plan.json").exists() and not args.force:
        raise SystemExit("{} already exists, so generation has started from the current "
                         "targets.json. Use --force only if you really mean to change the "
                         "product list.".format(TASK_DIR / "plan.json"))

    catalog = load_catalog(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    n_items = len(item_ids)
    train = load_train(data_dir)
    train_item_ids = [inst["item_id"] for inst in train]
    del train  # only the item ids are kept
    train_rows = np.asarray([id2idx[i] for i in train_item_ids], dtype=np.int64)
    _, val_pos = make_split(len(train_item_ids))
    val_rows = train_rows[val_pos]
    is_train = np.zeros(n_items, dtype=bool)
    is_train[train_rows] = True
    nontrain_rows = np.flatnonzero(~is_train)

    hybrid_dir = base_out / args.hybrid_tag
    counts = {}
    for name, n in (("val", config.VAL_SIZE), ("test", config.N_TEST)):
        raw = load_raw(hybrid_dir / "raw_{}.npz".format(name), n, args.k, args.dense_run,
                       args.dense_run2)
        if raw is None:
            raise FileNotFoundError("Stage 4 candidates not found under {}".format(hybrid_dir))
        listed = raw["cand"][raw["valid"].astype(bool)].astype(np.int64)
        counts[name] = np.bincount(listed, minlength=n_items)
    in_lists = counts["val"] + counts["test"]

    order = sorted(nontrain_rows.tolist(), key=lambda r: (-int(in_lists[r]), r))
    if args.only_candidates:
        order = [r for r in order if in_lists[r] > 0]
    rows = val_rows.tolist() + order
    assert len(set(rows)) == len(rows)

    log("Catalog {:,} products: {:,} training items ({:,} of them validation), "
        "{:,} without training reviews".format(n_items, int(is_train.sum()), len(val_rows),
                                              len(nontrain_rows)))
    log("Non-training products in some candidate list: validation {:,}, test {:,}, either {:,}".format(
        int((counts["val"][nontrain_rows] > 0).sum()), int((counts["test"][nontrain_rows] > 0).sum()),
        int((in_lists[nontrain_rows] > 0).sum())))
    log("Products listed: {:,} ({:,} validation + {:,} non-training)".format(
        len(rows), len(val_rows), len(order)))
    for field, _ in FIELD_WORDS:
        empty = sum(1 for r in rows if not meta_text(catalog[r].get(field)))
        log("  empty {:<12} {:>6,} ({:.1%})".format(field, empty, empty / len(rows)))
    log("Calls needed for one pass: " + ", ".join(
        "{} per call -> {:,}".format(b, math.ceil(len(rows) / b)) for b in (30, 40, 50)))

    TASK_DIR.mkdir(parents=True, exist_ok=True)
    with targets_path.open("w", encoding="utf-8") as f:
        json.dump({"task": TASK, "item_ids": [item_ids[r] for r in rows],
                   "n_validation_items": len(val_rows), "n_non_training_items": len(order),
                   "only_candidates": bool(args.only_candidates)}, f, indent=1)
    log("Targets written to {}".format(targets_path))


if __name__ == "__main__":
    main()
