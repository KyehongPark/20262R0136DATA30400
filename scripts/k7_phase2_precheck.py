#!/usr/bin/env python
"""Checks before K7 phase 2 (test scoring, about 12 h on one L4).

Everything here would otherwise only fail after the scoring. CPU, about a minute:
  1. G2 passed and the G1 decision (CE_SPEC line) is readable.
  2. The k7 model exists, is the epoch-2 model and was trained in bf16.
  3. Every run that phase 2 averages has validation and test scores on exactly
     the candidate rows phase 2 scores (hybrid3r2, fused top-100), so
     ce_average_runs.py cannot stop on mismatched rows after the scoring.
     k7 test scores may be missing (phase 2 makes them); if one exists (restart
     after an interruption) it must match too, and that view is skipped.
  4. Every file phase 2 writes is writable. Paths that resolve outside this
     clone (symlinks) are listed; the Stage 8 submission files must not point
     into another folder (they would overwrite that folder's files).
  5. Free disk space and an idle GPU.
Exit code 0 = ready, 1 = fix the listed problems first.

Usage (from the repository root):
    python scripts/k7_phase2_precheck.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config  # noqa: E402
from scripts.stage6_crossencoder import META_FILE, load_ce_scores, load_context  # noqa: E402

PAIRS_PER_SECOND = 93.6  # phase 1: 200,000 validation pairs per view in 35.6 min
problems = []


def bad(message: str) -> None:
    problems.append(message)
    print("PROBLEM: " + message, flush=True)


def ok(message: str) -> None:
    print("ok     : " + message, flush=True)


def note(message: str) -> None:
    print("note   : " + message, flush=True)


def inside_clone(path: Path) -> bool:
    real, root = path.resolve(), REPO_ROOT.resolve()
    return real == root or root in real.parents


def writable(path: Path) -> bool:
    """An existing file must be writable; a new file needs its nearest existing folder writable."""
    if path.exists():
        return os.access(path, os.W_OK)
    parent = path.parent
    while not parent.exists():
        parent = parent.parent
    return os.access(parent, os.W_OK | os.X_OK)


def main() -> int:
    out = config.OUTPUT_DIR
    ce_root = out / "crossencoder"

    # 1. gates ------------------------------------------------------------------
    g2_path = out / "k7_gate_g2.json"
    if not g2_path.exists() or not json.loads(g2_path.read_text(encoding="utf-8")).get("pass"):
        bad("{} missing or G2 not passed".format(g2_path))
        return 1
    ok("G2 passed ({})".format(g2_path))
    g1_log = out / "logs" / "k7_gate_g1.log"
    spec = [line.split() for line in g1_log.read_text(encoding="utf-8").splitlines()
            if line.startswith("CE_SPEC ")] if g1_log.exists() else []
    if len(spec) != 1 or len(spec[0]) != 4:
        bad("no single CE_SPEC line in {}".format(g1_log))
        return 1
    _, ce_run, runs_text, how = spec[0]
    runs = runs_text.split(",")
    ok("G1: Stage 8 reads {} = {} of {}".format(ce_run, how, ", ".join(runs)))

    # 2. model ------------------------------------------------------------------
    meta_path = ce_root / "k7" / "model" / META_FILE
    if not meta_path.exists():
        bad("{} not found".format(meta_path))
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("bf16"):
            bad("k7 model meta says bf16={} (expected true)".format(meta.get("bf16")))
        if meta.get("epoch") != 2 or "interrupted_at_step" in meta:
            bad("k7 model is not the finished epoch-2 model: {}".format(
                {k: meta.get(k) for k in ("epoch", "interrupted_at_step")}))
        else:
            ok("k7 model: epoch 2, bf16, base {}".format(meta.get("base_model")))

    # 3. candidate rows ----------------------------------------------------------
    ctx_args = SimpleNamespace(data_dir=None, hybrid_tag="hybrid3r2", k=100, dense_run="main_r2",
                               dense_run2="contriever_r2", rerank_n=100, smoke=False,
                               micro_batch=1, accum=1)
    ctx = load_context(ctx_args, out)
    to_score = 0
    for run in runs:
        for split, rows in (("val", ctx.top_val), ("test", ctx.top_test)):
            path = ce_root / run / "ce_{}.npz".format(split)
            if run.startswith("k7") and split == "test" and not path.exists():
                to_score += rows.size
                note("{} will be scored by phase 2 ({:,} pairs)".format(path, rows.size))
                continue
            scores = load_ce_scores(path, rows)
            if scores is None or scores.shape[1] < rows.shape[1]:
                bad("{} missing or not on the hybrid3r2 top-100 rows of {} ({} x {})".format(
                    path, split, rows.shape[0], rows.shape[1]))
            else:
                ok("{} matches the {} rows".format(path, split))
    if to_score:
        hours = to_score / PAIRS_PER_SECOND / 3600.0
        note("test scoring: {:,} pairs, about {:.1f} h at the phase-1 rate ({:.0f} pairs/s)".format(
            to_score, hours, PAIRS_PER_SECOND))

    # 4. outputs -------------------------------------------------------------------
    student = config.STUDENT_ID
    targets = [ce_root / "k7r2n100" / "args.json", ce_root / "k7r2n100" / "ce_test.npz",
               ce_root / "k7r2n100_tail" / "args.json", ce_root / "k7r2n100_tail" / "ce_test.npz",
               ce_root / ce_run / "ce_val.npz", ce_root / ce_run / "ce_test.npz",
               ce_root / ce_run / "sources.json",
               out / "memory_k7" / "metrics.json", out / "logs" / "stage8_k7.log",
               out / "final_k7" / "{}_final.csv".format(student),
               config.CONFIG_DIR / "memory_k7_best.json"]
    stage8_csvs = [out / "submissions" / "hybrid3r2_{}".format(v) / "{}_final.csv".format(student)
                   for v in ("mem_full", "mem_matched")]
    for path in targets + stage8_csvs:
        if not writable(path):
            bad("not writable: {} (-> {})".format(path, path.resolve()))
    for path in stage8_csvs:
        if not inside_clone(path):
            bad("{} resolves to {} outside this clone; Stage 8 would overwrite it. Make "
                "outputs/submissions a real folder of this clone first (see the guide).".format(
                    path, path.resolve()))
    outside = sorted({str(p.parent.resolve()) for p in targets if not inside_clone(p)})
    for folder in outside:
        note("phase 2 writes into {} (outside this clone, via a symlink)".format(folder))
    if not any("not writable" in p or "outside this clone" in p for p in problems):
        ok("all output paths writable; Stage 8 submission files stay inside this clone")
    final_default = out / "final" / "{}_final.csv".format(student)
    note("outputs/final/ is not written by phase 2 ({})".format(final_default))

    # 5. disk and GPU ----------------------------------------------------------------
    free_gb = shutil.disk_usage(out).free / 1024 ** 3
    (ok if free_gb >= 5 else bad)("free disk space {:.1f} GB (need >= 5)".format(free_gb))
    if shutil.which("nvidia-smi"):
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout
        apps = [line for line in apps.splitlines() if line.strip()]
        if apps:
            bad("the GPU is busy ({}); stop the other job first".format("; ".join(apps)))
        else:
            ok("GPU idle")

    print("", flush=True)
    if problems:
        print("PRECHECK FAILED: {} problem(s). Nothing was started.".format(len(problems)), flush=True)
        return 1
    print("PRECHECK OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
