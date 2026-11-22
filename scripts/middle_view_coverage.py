#!/usr/bin/env python
"""Would a third, "middle" view of the reviews add text? (CPU only, no model)

The two views in use keep, of every review, its first words (head) and its
last words (tail) within that review's share of the word budget
(src.data.allocate_budget). A third view would keep a window of the same size
centred in the middle of each review. This script counts, for the
cross-encoder budget (320 tokens -> 236 words) and the bi-encoder budget
(256 tokens -> 189 words), how many review words the middle window adds that
neither head nor tail already covers.

Decision rule, fixed before the run: a third view is worth trying only if it
adds at least 10% of all review words for the budget in question.

Usage (from the repository root):
    python scripts/middle_view_coverage.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.stage3_biencoder import WORDS_PER_TOKEN  # noqa: E402
from src import config  # noqa: E402
from src.data import allocate_budget, load_test, load_train, make_split, review_texts  # noqa: E402

BUDGETS = {"cross-encoder (320 tokens)": 320, "bi-encoder (256 tokens)": 256}
THRESHOLD = 0.10


def coverage(instances, budget: int) -> dict:
    total = head_tail = middle_new = 0
    with_new = 0
    for inst in instances:
        lengths = [len(t.split()) for t in review_texts(inst)]
        head = allocate_budget(lengths, budget)
        tail = allocate_budget(lengths[::-1], budget)[::-1]  # as in the tail view
        new_q = 0
        for n, h, t in zip(lengths, head, tail):
            total += n
            covered = n if h + t >= n else h + t
            head_tail += covered
            gap0, gap1 = h, n - t  # words neither head nor tail reads: [gap0, gap1)
            if gap1 <= gap0 or h == 0:
                continue
            m0 = (n - h) // 2  # middle window of the same size as the head share
            m1 = m0 + h
            new_q += max(0, min(m1, gap1) - max(m0, gap0))
        middle_new += new_q
        with_new += int(new_q > 0)
    n_q = len(instances)
    return {"queries": n_q, "review_words": total,
            "head_tail_share": head_tail / total,
            "middle_new_share": middle_new / total,
            "all_three_share": (head_tail + middle_new) / total,
            "queries_with_new_words": with_new / n_q}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    train = load_train(data_dir)
    test = load_test(data_dir)
    _, val_pos = make_split(len(train))
    splits = {"val": [train[int(p)] for p in val_pos], "test": test}

    report = {}
    for label, tokens in BUDGETS.items():
        budget = int(tokens * WORDS_PER_TOKEN)
        print("{} = {} words".format(label, budget), flush=True)
        report[label] = {}
        for name, instances in splits.items():
            c = coverage(instances, budget)
            report[label][name] = c
            print("  [{:<4}] head + tail {:.1%} | middle adds {:.1%} of all review words "
                  "({:.1%} of queries get any) | all three {:.1%}".format(
                      name, c["head_tail_share"], c["middle_new_share"],
                      c["queries_with_new_words"], c["all_three_share"]), flush=True)
        verdict = report[label]["val"]["middle_new_share"] >= THRESHOLD
        report[label]["worth_trying"] = verdict
        print("  -> {} (rule: middle adds >= {:.0%} on validation)".format(
            "worth trying" if verdict else "below the threshold: stop", THRESHOLD), flush=True)

    out = config.OUTPUT_DIR / "crossencoder" / "middle_view_coverage.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Report written to {}".format(out), flush=True)


if __name__ == "__main__":
    main()
