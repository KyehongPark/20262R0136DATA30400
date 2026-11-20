#!/usr/bin/env python
"""Stage 10c - audit of every GPT-4o mini call (no API call).

Run it after the generation step and before submitting the LLM logs:

  1. Call count. The ledger holds at most 1,000 lines numbered 1..N without
     gaps, every line has its prompt file and no prompt file is missing from
     the ledger. Calls whose output file is missing (the process stopped
     while waiting for the answer) are listed; they stay counted.
  2. Model. Every request asks for gpt-4o-mini and every answer reports a
     gpt-4o-mini model.
  3. Request fields. Only model, messages and the allowed parameters.
  4. Content. Every prompt of the syn_memory_v1 task is rebuilt from
     data/catalog.json with src.llm_syn.build_messages (catalog item ids
     stored next to the prompt) and must be identical to what was sent. The
     prompts therefore hold the fixed instructions and catalog metadata only.
     The prompt version stored with each call selects the template.
  5. (--scan_reviews, informational) Number of training / test reviews that
     share a 10-word sequence with any prompt. Check 4 already shows the
     prompts are metadata; a hit here means a review repeats catalog text
     (for example a product name), not that a review was sent.

Writes llm_logs/audit_report.json and exits with code 1 if a check fails.

Usage (from the repository root):
    python scripts/stage10_audit_llm.py
    python scripts/stage10_audit_llm.py --scan_reviews
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config  # noqa: E402
from src.data import build_item_index, load_catalog, load_test, load_train  # noqa: E402
from src.llm_client import (  # noqa: E402
    ALLOWED_PARAMS,
    HARD_LIMIT,
    LLM_LOG_DIR,
    MODEL,
    read_ledger,
)
from src.llm_syn import TASK, build_messages, gen_params, meta_text  # noqa: E402

WORD = re.compile(r"[a-z0-9]+")
SHINGLE = 10


def log(message: str = "") -> None:
    print(message, flush=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def shingles(text: str, n: int = SHINGLE) -> set:
    words = WORD.findall(text.lower())
    return {hash(tuple(words[i:i + n])) for i in range(len(words) - n + 1)}


def review_strings(instance: dict):
    for review in instance["reviews"]:
        if isinstance(review, dict):
            yield " ".join(meta_text(review.get(k)) for k in ("title", "text"))
        else:
            yield meta_text(review)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan_reviews", action="store_true")
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR

    problems, notes = [], []
    ledger = read_ledger()
    n_calls = len(ledger)
    log("Ledger: {:,} calls (limit {:,})".format(n_calls, HARD_LIMIT))

    # 1. Count and file coverage
    if n_calls > HARD_LIMIT:
        problems.append("ledger holds {} calls, above {}".format(n_calls, HARD_LIMIT))
    if [e["call"] for e in ledger] != list(range(1, n_calls + 1)):
        problems.append("ledger numbers are not 1..N without gaps")
    logged = {}
    for path in sorted(LLM_LOG_DIR.glob("*/calls/*_prompt.json")):
        logged[path.name.split("_")[0]] = path
    in_ledger = {e["call_id"]: e for e in ledger}
    for call_id in sorted(set(logged) - set(in_ledger)):
        problems.append("prompt file {} has no ledger line".format(logged[call_id]))
    no_prompt = sorted(set(in_ledger) - set(logged))
    for call_id in no_prompt:
        problems.append("ledger call {} has no prompt file".format(call_id))
    no_output = [c for c in sorted(logged)
                 if not logged[c].with_name("{}_output.json".format(c)).exists()]
    if no_output:
        notes.append("{} calls have no output file (stopped while waiting; still counted): {}".format(
            len(no_output), ", ".join(no_output[:20])))

    # 2-4. Model, fields, content
    catalog = load_catalog(data_dir)
    _, id2idx = build_item_index(catalog)
    by_task, rebuilt_ok, ok_answers, other_params, versions = {}, 0, 0, 0, {}
    prompt_texts = []
    for call_id, path in sorted(logged.items()):
        prompt = load_json(path)
        task = prompt.get("task")
        by_task[task] = by_task.get(task, 0) + 1
        request = prompt["request"]
        if request.get("model") != MODEL:
            problems.append("call {} asked for model {!r}".format(call_id, request.get("model")))
        extra = set(request) - {"model", "messages"} - ALLOWED_PARAMS
        if extra:
            problems.append("call {} has request fields {}".format(call_id, sorted(extra)))
        out_path = path.with_name("{}_output.json".format(call_id))
        if out_path.exists():
            output = load_json(out_path)
            if output.get("status") == "ok":
                ok_answers += 1
            if output.get("model") and not str(output["model"]).startswith(MODEL):
                problems.append("call {} was answered by {!r}".format(call_id, output["model"]))
        if task == TASK:
            item_ids = prompt["local"]["item_ids"]
            unknown = [i for i in item_ids if i not in id2idx]
            if unknown:
                problems.append("call {}: {} item ids not in the catalog".format(call_id, len(unknown)))
                continue
            version = int(prompt["local"].get("prompt_version", 1))
            versions[version] = versions.get(version, 0) + 1
            expected = build_messages([catalog[id2idx[i]] for i in item_ids], version)
            if request["messages"] == expected:
                rebuilt_ok += 1
            else:
                problems.append("call {}: prompt differs from the catalog rebuild".format(call_id))
            params = {k: v for k, v in request.items() if k not in ("model", "messages")}
            if params != gen_params(len(item_ids), version):
                other_params += 1
        else:
            problems.append("call {}: task {!r} has no content check".format(call_id, task))
        prompt_texts.append(" ".join(m["content"] for m in request["messages"]))
    log("Calls per task: {}".format(by_task))
    log("Answers with status ok: {:,}; {} prompts per prompt version: {}".format(
        ok_answers, TASK, versions))
    log("{} prompts rebuilt from the catalog and identical: {:,} of {:,}".format(
        TASK, rebuilt_ok, by_task.get(TASK, 0)))
    if other_params:
        notes.append("{} calls used parameters other than gen_params()".format(other_params))

    # 5. Optional review scan
    scan = None
    if args.scan_reviews:
        log("Scanning reviews for {}-word sequences that also occur in a prompt ...".format(SHINGLE))
        prompt_sh = set()
        for text in prompt_texts:
            prompt_sh |= shingles(text)
        scan = {}
        for name, loader in (("train", load_train), ("test", load_test)):
            instances = loader(data_dir)
            total = hits = 0
            for inst in instances:
                for text in review_strings(inst):
                    total += 1
                    if shingles(text) & prompt_sh:
                        hits += 1
            del instances
            scan[name] = {"reviews": total, "sharing_a_sequence": hits}
            log("  {:<5} reviews: {:,}, sharing a {}-word sequence with a prompt: {:,} ({:.3%})".format(
                name, total, SHINGLE, hits, hits / max(total, 1)))

    verdict = "PASS" if not problems else "FAIL"
    report = {"verdict": verdict, "calls": n_calls, "limit": HARD_LIMIT, "calls_per_task": by_task,
              "ok_answers": ok_answers, "prompts_rebuilt_identical": rebuilt_ok,
              "prompt_versions": versions,
              "calls_without_output": no_output, "problems": problems, "notes": notes,
              "review_scan": scan}
    with (LLM_LOG_DIR / "audit_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    for note in notes:
        log("note: " + note)
    for problem in problems[:50]:
        log("PROBLEM: " + problem)
    log("Audit: {} -> {}".format(verdict, LLM_LOG_DIR / "audit_report.json"))
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
