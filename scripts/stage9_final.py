#!/usr/bin/env python
"""Stage 9 - final submission file.

Reads the score grid of the selected system (written by Stage 8), applies the
post-processing step and writes

    outputs/final/<STUDENT_ID>_final.csv

with the checks of dummy_baseline.ipynb.

Post-processing is a named plug-in (src/postprocess.py). "none" keeps the
Stage 8 ranking. "inverted_softmax" (the final setting) and "capped_sinkhorn"
re-score the test queries jointly under the assumption that an item is the
answer of at most one query; their parameters are read from
configs/postprocess_best.json. The same step is also applied to the validation
score grid of Stage 8, so its effect can be read on labeled queries (the 2,000
validation queries alone collide much less often than the 19,858 test queries).

Usage (from the repository root):
    python scripts/stage9_final.py --postprocess inverted_softmax
    python scripts/stage9_final.py --postprocess inverted_softmax \
        --memory_tag memory3 --hybrid_tag hybrid3 --out_name final_r1   # another system
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.data import build_item_index, load_catalog, load_test  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402
from src.postprocess import POSTPROCESSORS, apply_postprocess  # noqa: E402
from src.submit import validate_submission, write_submission  # noqa: E402


def log(message: str = "") -> None:
    print(message, flush=True)


def recall_at_10(cand, valid, scores, gold) -> np.ndarray:
    """(n,) bool: is the gold item among the 10 best valid candidates?"""
    rows, _, _ = rank_candidates(scores, valid, cand, topk=config.TOP_K)
    return (rows == np.asarray(gold)[:, None]).any(axis=1)


def read_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return f.read().splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="mem_full", choices=["mem_full", "mem_matched"],
                        help="Stage 8 system used for the final submission")
    parser.add_argument("--postprocess", default="none", choices=sorted(POSTPROCESSORS),
                        help="test-time post-processing plug-in (src/postprocess.py)")
    parser.add_argument("--memory_tag", default="memory", help="Stage 8 output folder")
    parser.add_argument("--hybrid_tag", default="hybrid", help="prefix of the Stage 8 submissions")
    parser.add_argument("--out_name", default="final",
                        help="output folder under outputs/ (keeps the final file untouched "
                             "while another system is tried)")
    parser.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    parser.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    args = parser.parse_args()

    config.set_seed()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    memory_dir = base_out / args.memory_tag
    grid_path = memory_dir / "scores_test_{}.npz".format(args.variant)
    if not grid_path.exists():
        raise FileNotFoundError(
            "{} not found. Run scripts/stage8_memory.py first.".format(grid_path))

    catalog = load_catalog(data_dir)
    test = load_test(data_dir)
    item_ids, _ = build_item_index(catalog)
    n_items = len(item_ids)
    test_query_ids = [inst["query_id"] for inst in test]

    grid = np.load(grid_path)
    cand, valid, scores = grid["cand"], grid["valid"], grid["scores"]
    assert cand.shape == valid.shape == scores.shape, (cand.shape, valid.shape, scores.shape)
    assert cand.shape[0] == len(test) == config.N_TEST, "score grid does not cover the test set"
    assert int(valid.sum(axis=1).min()) >= config.TOP_K, "a query has fewer than 10 candidates"
    log("Final system: {}  post-processing: {}  ({:,} queries x {} candidate slots)".format(
        args.variant, args.postprocess, cand.shape[0], cand.shape[1]))

    final_scores = apply_postprocess(args.postprocess, cand, valid, scores, n_items)
    rows, _, _ = rank_candidates(final_scores, valid, cand, topk=config.TOP_K)
    ranked = [[item_ids[int(d)] for d in row] for row in rows]
    out_path = base_out / args.out_name / "{}_final.csv".format(config.STUDENT_ID)
    write_submission(out_path, test_query_ids, ranked)
    n_rows = validate_submission(out_path, item_ids, test_query_ids)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    log("Final submission validated ({:,} rows) -> {}".format(n_rows, out_path))
    log("sha256: {}".format(digest))
    info = {"variant": args.variant, "postprocess": args.postprocess, "rows": n_rows,
            "sha256": digest, "path": str(out_path)}

    # Effect of the post-processing step on labeled queries (Stage 8 simulation grid).
    val_path = memory_dir / "scores_val_mem.npz"
    if val_path.exists():
        val = np.load(val_path)
        before = recall_at_10(val["cand"], val["valid"], val["scores"], val["gold"])
        after_scores = apply_postprocess(args.postprocess, val["cand"], val["valid"],
                                         val["scores"], n_items)
        after = recall_at_10(val["cand"], val["valid"], after_scores, val["gold"])
        seen = val["seen"].astype(bool)
        info["validation"] = {
            "recall@10_before": float(before.mean()), "recall@10_after": float(after.mean()),
            "seen_after": float(after[seen].mean()), "unseen_after": float(after[~seen].mean()),
        }
        log("Validation simulation (out-of-fold, {:,} queries): R@10 {:.4f} -> {:.4f} with "
            "post-processing '{}'  (seen {:.4f}, unseen {:.4f})".format(
                len(before), before.mean(), after.mean(), args.postprocess,
                after[seen].mean(), after[~seen].mean()))
    else:
        log("Note: {} not found (written by the current scripts/stage8_memory.py); the "
            "validation check is skipped.".format(val_path))

    # Consistency with the Stage 8 submission of the same system.
    stage8_csv = base_out / "submissions" / "{}_{}".format(args.hybrid_tag, args.variant) \
        / "{}_final.csv".format(config.STUDENT_ID)
    if stage8_csv.exists():
        a, b = read_rows(out_path), read_rows(stage8_csv)
        same = sum(1 for x, y in zip(a, b) if x == y)
        info["identical_to_stage8_rows"] = same - 1 if same else 0  # header excluded
        log("Rows identical to the Stage 8 submission {}: {:,} / {:,}".format(
            stage8_csv, max(same - 1, 0), len(a) - 1))

    with (base_out / args.out_name / "final_info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
