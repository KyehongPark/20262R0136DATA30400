#!/usr/bin/env python
"""Paired comparison of two Stage 8 validation grids.

Each grid (outputs/<tag>/scores_val_mem.npz) ranks the validation queries on
its own candidate set, so two systems with different candidates (for example
the current one and R2) can be compared query by query: Recall@1/10/50,
queries gained / lost at Recall@10, the paired standard error, and the same
for the simulated seen / unseen halves.

Usage (from the repository root):
    python scripts/compare_val_grids.py --a memory_s1k2 --b memory_s1k2r2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402


def load_grid(tag: str) -> dict:
    path = config.OUTPUT_DIR / tag / "scores_val_mem.npz"
    with np.load(path) as data:
        grid = {key: data[key] for key in data.files}
    for key in ("cand", "valid", "scores", "gold"):
        if key not in grid:
            raise KeyError("{} has no '{}'".format(path, key))
    grid["valid"] = grid["valid"].astype(bool)
    return grid


def gold_rank(grid: dict, depth: int = 100) -> np.ndarray:
    rows, _, _ = rank_candidates(grid["scores"], grid["valid"], grid["cand"], topk=depth)
    hit = np.asarray(rows) == np.asarray(grid["gold"])[:, None]
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, depth + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="Stage 8 tag of the current system")
    parser.add_argument("--b", required=True, help="Stage 8 tag of the new system")
    args = parser.parse_args()

    a, b = load_grid(args.a), load_grid(args.b)
    if not np.array_equal(a["gold"], b["gold"]):
        raise ValueError("the two grids hold different validation queries")
    seen = a["seen"].astype(bool) if "seen" in a else None
    ra, rb = gold_rank(a), gold_rank(b)
    report = {}
    groups = {"all": np.ones(len(ra), dtype=bool)}
    if seen is not None:
        groups.update({"seen": seen, "unseen": ~seen})
    print("{:<7} {:>5} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} | {:>11} {:>7}".format(
        "queries", "n", "A R@1", "A R@10", "A R@50", "B R@1", "B R@10", "B R@50",
        "+gain/-lost", "se"), flush=True)
    for name, mask in groups.items():
        ha, hb = ra[mask] <= 10, rb[mask] <= 10
        gained, lost = int((~ha & hb).sum()), int((ha & ~hb).sum())
        se = float(np.sqrt(gained + lost) / mask.sum())
        row = {"n": int(mask.sum()),
               "a": {"r1": float((ra[mask] == 1).mean()), "r10": float(ha.mean()),
                     "r50": float((ra[mask] <= 50).mean())},
               "b": {"r1": float((rb[mask] == 1).mean()), "r10": float(hb.mean()),
                     "r50": float((rb[mask] <= 50).mean())},
               "gained": gained, "lost": lost, "paired_se": se}
        report[name] = row
        print("{:<7} {:>5} | {:>8.4f} {:>8.4f} {:>8.4f} | {:>8.4f} {:>8.4f} {:>8.4f} | "
              "{:>11} {:>7.4f}".format(name, row["n"], row["a"]["r1"], row["a"]["r10"],
                                       row["a"]["r50"], row["b"]["r1"], row["b"]["r10"],
                                       row["b"]["r50"], "+{}/-{}".format(gained, lost), se),
              flush=True)
    out = config.OUTPUT_DIR / args.b / "compare_vs_{}.json".format(args.a)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Report written to {}".format(out), flush=True)


if __name__ == "__main__":
    main()
