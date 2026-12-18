#!/usr/bin/env python
"""K7 gates on validation (rules fixed before the run, see README Stage 6), read from files only.

  --step g1  : reads the ce_view_eval.py report (k5 views vs k7 views, --how
               scaled) and prints the decision ADD / REPLACE / STOP with the
               cross-encoder run Stage 8 should read. Exit code 0 = go on,
               10 = STOP.
  --step g2  : reads the validation-only Stage 8 run of K7 and the reference
               run A (the current final system, same folder):
                 rule 1  best mean-of-repeats R@10 of the final feature set
                         >= A's value + 0.005
                 rule 2  compare_val_grids (averaged scores): gained > lost
               Exit code 0 = PASS (test scoring may start), 10 = STOP.
Writes outputs/k7_gate_<step>.json.

Usage (from the repository root):
    python scripts/k7_gate.py --step g1
    python scripts/k7_gate.py --step g2 --b_tag memory_k7_val
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config  # noqa: E402

MIN_GAIN = 0.005
K6_FALLBACK_R10 = 0.8072  # K6 Stage 8 best mean R@10, used only if A's metrics.json is missing
BASE_RUNS = ["k5r2n100", "k5r2n100_tail"]
NEW_RUNS = ["k7r2n100", "k7r2n100_tail"]


def log(message: str = "") -> None:
    print(message, flush=True)


def final_r10(metrics_path: Path):
    """(best mean-of-repeats R@10 of the final feature set, model name, averaged-scores R@10)."""
    with metrics_path.open("r", encoding="utf-8") as f:
        m = json.load(f)
    final_set = m["final_feature_set"]
    name = m["best"][final_set]["name"]
    entry = m["reranker_cv"]["{} / {}".format(final_set, name)]
    return float(entry["all"]["recall@10"]), name, float(entry["recall@10_averaged_scores"])


def step_g1(out_root: Path) -> int:
    path = out_root / "crossencoder" / "eval_{}__plus__{}.json".format(
        "+".join(BASE_RUNS), "+".join(NEW_RUNS))
    with path.open("r", encoding="utf-8") as f:
        rep = json.load(f)
    decision = rep["decision"]
    best = rep["best"]
    log("G1 (ce_view_eval, base+ce reranker, no memory): base {} {:.4f} | new {} {:.4f} | "
        "base+new {} {:.4f}".format(best["base"]["config"], best["base"]["r10_mean"],
                                    best["new"]["config"], best["new"]["r10_mean"],
                                    best["base+new"]["config"], best["base+new"]["r10_mean"]))
    log("   base+new vs base {:+.4f}, +{} / -{} | new vs base {:+.4f} | CE-only R@10 base {:.4f}, "
        "new {:.4f}".format(rep["gain"], rep["paired_gained"], rep["paired_lost"],
                            rep["replace_gain"], rep["ce_only"]["base"]["r10"],
                            rep["ce_only"]["new"]["r10"]))
    if decision == "ADD":
        ce_run, runs, how = "k5k7r2n100", BASE_RUNS + NEW_RUNS, "scaled"
    elif decision == "REPLACE":
        ce_run, runs, how = "k7r2n100_tta", NEW_RUNS, "raw"
    else:
        ce_run, runs, how = None, [], None
    result = {"step": "g1", "decision": decision, "ce_run": ce_run, "runs": runs, "how": how,
              "report": str(path)}
    with (out_root / "k7_gate_g1.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if ce_run is None:
        log("G1: STOP -> K7 does not help the base+ce reranker; no Stage 8, no test scoring.")
        return 10
    log("G1: {} -> Stage 8 reads --ce_run {} (= {} of {})".format(
        decision, ce_run, how, ",".join(runs)))
    # machine-readable line for the shell script
    log("CE_SPEC {} {} {}".format(ce_run, ",".join(runs), how))
    return 0


def step_g2(out_root: Path, a_tag: str, b_tag: str) -> int:
    a_metrics = out_root / a_tag / "metrics.json"
    if a_metrics.exists():
        a_r10, a_name, a_avg = final_r10(a_metrics)
    else:
        a_r10, a_name, a_avg = K6_FALLBACK_R10, "mlp16", float("nan")
        log("WARNING: {} not found; using the K6 value {:.4f} for rule 1.".format(
            a_metrics, K6_FALLBACK_R10))
    b_r10, b_name, b_avg = final_r10(out_root / b_tag / "metrics.json")
    with (out_root / b_tag / "compare_vs_{}.json".format(a_tag)).open("r", encoding="utf-8") as f:
        cmp = json.load(f)
    threshold = a_r10 + MIN_GAIN
    rule1 = b_r10 >= threshold - 1e-9
    rule2 = cmp["all"]["gained"] > cmp["all"]["lost"]
    log("G2 rule 1: K7 best mean R@10 {:.4f} ({}) vs A {:.4f} ({}) + {:.3f} = {:.4f} -> {}".format(
        b_r10, b_name, a_r10, a_name, MIN_GAIN, threshold, "met" if rule1 else "NOT met"))
    log("G2 rule 2: averaged scores A {:.4f} -> K7 {:.4f}, +{} / -{} (paired se {:.4f}); seen "
        "+{}/-{}, unseen +{}/-{} -> {}".format(
            cmp["all"]["a"]["r10"], cmp["all"]["b"]["r10"], cmp["all"]["gained"],
            cmp["all"]["lost"], cmp["all"]["paired_se"], cmp["seen"]["gained"],
            cmp["seen"]["lost"], cmp["unseen"]["gained"], cmp["unseen"]["lost"],
            "met" if rule2 else "NOT met"))
    passed = bool(rule1 and rule2)
    result = {"step": "g2", "a_tag": a_tag, "b_tag": b_tag, "a_r10_mean": a_r10,
              "b_r10_mean": b_r10, "threshold": threshold, "a_r10_averaged": a_avg,
              "b_r10_averaged": b_avg, "rule1": bool(rule1), "rule2": bool(rule2),
              "pass": passed, "compare": cmp}
    with (out_root / "k7_gate_g2.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log("G2: {}".format("PASS -> test scoring may start (scripts/run_k7_phase2.sh)" if passed
                        else "STOP -> no test scoring; final_k6 stays"))
    return 0 if passed else 10


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--step", required=True, choices=["g1", "g2"])
    p.add_argument("--a_tag", default="memory_s1k5r2n100_m5")
    p.add_argument("--b_tag", default="memory_k7_val")
    args = p.parse_args()
    out_root = config.OUTPUT_DIR
    code = step_g1(out_root) if args.step == "g1" else step_g2(out_root, args.a_tag, args.b_tag)
    sys.exit(code)


if __name__ == "__main__":
    main()
