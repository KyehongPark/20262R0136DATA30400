#!/usr/bin/env python
"""Compare two submission CSV files (for the fresh-clone reproduction check).

Usage:
    python scripts/compare_submissions.py A.csv B.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_submission(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader]
    return header, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()

    header_a, rows_a = read_submission(Path(args.first))
    header_b, rows_b = read_submission(Path(args.second))
    print("A: {} ({:,} rows)".format(args.first, len(rows_a)))
    print("B: {} ({:,} rows)".format(args.second, len(rows_b)))
    if header_a != header_b or len(rows_a) != len(rows_b):
        print("Different header or number of rows - the files are not comparable.")
        return
    if [r[0] for r in rows_a] != [r[0] for r in rows_b]:
        print("Different query order - the files are not comparable.")
        return

    n = len(rows_a)
    identical = sum(1 for a, b in zip(rows_a, rows_b) if a == b)
    same_top1 = sum(1 for a, b in zip(rows_a, rows_b) if a[1] == b[1])
    same_set = sum(1 for a, b in zip(rows_a, rows_b) if set(a[1:]) == set(b[1:]))
    overlap = sum(len(set(a[1:]) & set(b[1:])) for a, b in zip(rows_a, rows_b)) / float(n)
    print("identical rows (same 10 items, same order): {:,} / {:,} ({:.2%})".format(
        identical, n, identical / n))
    print("same top-10 set                           : {:,} / {:,} ({:.2%})".format(
        same_set, n, same_set / n))
    print("same top-1 item                           : {:,} / {:,} ({:.2%})".format(
        same_top1, n, same_top1 / n))
    print("average number of shared items in top-10  : {:.2f} / 10".format(overlap))


if __name__ == "__main__":
    main()
