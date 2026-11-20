#!/usr/bin/env python
"""Average the cross-encoder scores of several runs into a new run folder.

Every input run must hold ce_val.npz / ce_test.npz for exactly the same
candidate rows (same Stage 4 candidates and --rerank_n). The output has the
same format, so Stage 8 reads it like any other run.

  --how raw     mean of the raw logits. Right for views of ONE model (K2:
                k1 + k1_tail), which share a scale.
  --how scaled  each run is first divided by its own score scale, the standard
                deviation of its validation logits around each query's mean.
                Needed when the runs come from different models (K3): the
                listwise loss fixes logits only up to a shift per query, and the
                features Stage 8 builds are shift-invariant but not
                scale-invariant (ce_prob), so one model must not dominate by
                scale alone. The scale uses validation scores only (no label).

    python scripts/ce_average_runs.py --runs k1,k1_tail --out_run k1_tta
    python scripts/ce_average_runs.py --runs k1,k1_tail,k3,k3_tail --out_run ens4 --how scaled
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src import config  # noqa: E402

CE_ROOT = config.OUTPUT_DIR / "crossencoder"


def score_scale(scores: np.ndarray) -> float:
    """Spread of one run's logits around each query's mean (validation grid)."""
    centered = scores - scores.mean(axis=1, keepdims=True)
    return float(np.sqrt(np.mean(centered ** 2)))


def run_scales(runs: List[str], how: str) -> Dict[str, float]:
    if how == "raw":
        return {run: 1.0 for run in runs}
    scales = {}
    for run in runs:
        path = CE_ROOT / run / "ce_val.npz"
        if not path.exists():
            raise FileNotFoundError("{} (the scale of a run is measured on its validation "
                                    "scores)".format(path))
        scales[run] = score_scale(np.load(path)["scores"].astype(np.float64))
    return scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="comma-separated run names")
    parser.add_argument("--out_run", required=True)
    parser.add_argument("--how", default="raw", choices=["raw", "scaled"])
    parser.add_argument("--splits", default="val,test")
    args = parser.parse_args()

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    if len(runs) < 2:
        raise SystemExit("give at least two runs")
    if args.out_run in runs:
        raise SystemExit("--out_run must be a new folder")
    out_dir = CE_ROOT / args.out_run
    out_dir.mkdir(parents=True, exist_ok=True)
    scales = run_scales(runs, args.how)
    if args.how == "scaled":
        print("score scales: " + ", ".join("{} {:.4f}".format(r, s) for r, s in scales.items()),
              flush=True)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        rows, total = None, None
        for run in runs:
            path = CE_ROOT / run / "ce_{}.npz".format(split)
            if not path.exists():
                raise FileNotFoundError(path)
            data = np.load(path)
            part = data["scores"].astype(np.float64) / scales[run]
            if rows is None:
                rows, total = data["rows"], part
            else:
                if not np.array_equal(rows, data["rows"]):
                    raise ValueError("{} scores other candidate rows than {}".format(path, runs[0]))
                total = total + part
        mean = (total / len(runs)).astype(np.float32)
        assert mean.shape == rows.shape and np.isfinite(mean).all()
        np.savez_compressed(out_dir / "ce_{}.npz".format(split), rows=rows, scores=mean)
        print("[{}] {} x {} averaged over {} ({}) -> {}".format(
            split, rows.shape[0], rows.shape[1], ", ".join(runs), args.how, out_dir), flush=True)
    with (out_dir / "sources.json").open("w", encoding="utf-8") as f:
        json.dump({"runs": runs, "how": args.how, "scales": scales}, f, indent=2)


if __name__ == "__main__":
    main()
