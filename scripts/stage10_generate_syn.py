#!/usr/bin/env python
"""Stage 10b - GPT-4o mini writes shopper-style texts for the selected products.

Course rules and how this script keeps them (details in src/llm_client.py):
  * Only gpt-4o-mini is called.
  * At most 1,000 calls for the whole project. Every request is counted in
    llm_logs/ledger.jsonl before it is sent, failed ones included, and the
    SDK's automatic retries are off. --max_calls (default 950) is the ceiling
    for the ledger total, never above 1,000.
  * No review text. This script reads only data/catalog.json and
    llm_logs/syn_memory_v1/targets.json (item ids); it never opens
    train_gold.json or test_queries.json. A prompt holds the instructions
    and the title / store / features / description of the batch's products
    (src/llm_syn.py, build_messages).
  * Every prompt and every output is saved as a separate file under
    llm_logs/syn_memory_v1/calls/ (<call>_prompt.json, <call>_output.json).

The products are split once into fixed batches (plan.json). A batch is done as
soon as one call returned a complete JSON answer for it; running the script
again sends only the batches that are not done, so an interrupted run is
simply started again. Products missing from otherwise good answers are sent
again only with --repair. Stage 8 reads the saved answers and needs no key.

Usage (from the repository root):
    python scripts/stage10_generate_syn.py --dry_run                        # no API call
    python scripts/stage10_generate_syn.py --max_batches 2 --max_attempts 1   # pilot, <= 2 calls
    python scripts/stage10_generate_syn.py                                   # remaining batches
    python scripts/stage10_generate_syn.py --repair                          # missing products
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import config  # noqa: E402
from src.data import build_item_index, load_catalog  # noqa: E402
from src.llm_client import (  # noqa: E402
    FATAL_ERRORS,
    HARD_LIMIT,
    BudgetExceeded,
    CallLedger,
    GPT4oMini,
    count_calls,
    write_json,
)
from src.llm_syn import (  # noqa: E402
    MAX_BATCH,
    PROMPT_VERSION,
    TASK,
    TASK_DIR,
    answer_is_json,
    build_messages,
    collect_syn_texts,
    gen_params,
    parse_answer,
    scan_calls,
)

# List prices per 1M tokens used only for a rough cost line; check the billing page.
PRICE_IN, PRICE_OUT = 0.15, 0.60


def log(message: str = "") -> None:
    print(message, flush=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_plan(item_ids, batch_size: int) -> dict:
    batches = [{"batch_id": "b{:04d}".format(k + 1), "item_ids": item_ids[s:s + batch_size]}
               for k, s in enumerate(range(0, len(item_ids), batch_size))]
    return {"task": TASK, "batch_size": batch_size, "batches": batches}


def token_totals(records) -> tuple:
    p = sum((r["usage"] or {}).get("prompt_tokens", 0) for r in records if r["usage"])
    c = sum((r["usage"] or {}).get("completion_tokens", 0) for r in records if r["usage"])
    return p, c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch_size", type=int, default=40,
                        help="products per call; used only when plan.json is created")
    parser.add_argument("--max_batches", type=int, default=0, help="0 = all pending batches")
    parser.add_argument("--max_attempts", type=int, default=2, help="calls per batch in this run")
    parser.add_argument("--max_calls", type=int, default=950,
                        help="ceiling for the ledger total of the whole project (<= 1000)")
    parser.add_argument("--max_failures", type=int, default=6,
                        help="stop after this many failed calls in a row")
    parser.add_argument("--workers", type=int, default=4, help="requests in flight at once")
    parser.add_argument("--dry_run", action="store_true", help="print the first prompt; no call")
    parser.add_argument("--repair", action="store_true",
                        help="new batches for products missing from good answers")
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    if args.max_calls > HARD_LIMIT:
        raise SystemExit("--max_calls must not exceed {}".format(HARD_LIMIT))
    if args.batch_size > MAX_BATCH:
        raise SystemExit("--batch_size must not exceed {}".format(MAX_BATCH))

    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    targets_path, plan_path = TASK_DIR / "targets.json", TASK_DIR / "plan.json"
    if not targets_path.exists():
        raise SystemExit("{} not found. Run scripts/stage10_select_items.py first.".format(
            targets_path))
    targets = load_json(targets_path)["item_ids"]
    catalog = load_catalog(data_dir)          # the only data file this script reads
    _, id2idx = build_item_index(catalog)
    missing_ids = [i for i in targets if i not in id2idx]
    if missing_ids:
        raise SystemExit("{} target ids are not in the catalog".format(len(missing_ids)))

    if plan_path.exists():
        plan = load_json(plan_path)
        if plan["batch_size"] != args.batch_size:
            log("Note: plan.json uses {} products per batch; --batch_size {} is ignored.".format(
                plan["batch_size"], args.batch_size))
    else:
        plan = make_plan(targets, args.batch_size)
        if not args.dry_run:
            write_json(plan_path, plan)

    records = scan_calls(TASK_DIR)
    done = {r["batch_id"] for r in records if r["ok"]}
    texts, _ = collect_syn_texts(TASK_DIR)

    if args.repair:
        in_done = [i for b in plan["batches"] if b["batch_id"] in done for i in b["item_ids"]]
        queued = {i for b in plan["batches"] if b["batch_id"] not in done for i in b["item_ids"]}
        lost = list(dict.fromkeys(i for i in in_done if i not in texts and i not in queued))
        rounds = {b["batch_id"].split("-")[0] for b in plan["batches"]
                  if b["batch_id"].startswith("r")}
        tag = "r{}".format(len(rounds) + 1)
        size = plan["batch_size"]
        new = [{"batch_id": "{}-{:03d}".format(tag, k + 1), "item_ids": lost[s:s + size]}
               for k, s in enumerate(range(0, len(lost), size))]
        log("Repair: {:,} products missing from good answers -> {} new batches ({})".format(
            len(lost), len(new), tag))
        if new and not args.dry_run:
            plan["batches"].extend(new)
            write_json(plan_path, plan)
        elif new:
            plan["batches"] = plan["batches"] + new

    pending = [b for b in plan["batches"] if b["batch_id"] not in done]
    if args.max_batches > 0:
        pending = pending[:args.max_batches]
    used = count_calls()
    log("Plan: {:,} batches of up to {} products, {:,} done, {:,} to send now".format(
        len(plan["batches"]), plan["batch_size"], len(done & {b["batch_id"] for b in plan["batches"]}),
        len(pending)))
    log("Products with texts so far: {:,} of {:,}".format(
        sum(1 for i in targets if i in texts), len(targets)))
    log("Calls used so far (ledger): {:,} | ceiling for this run: {:,} | course limit: {:,}".format(
        used, args.max_calls, HARD_LIMIT))

    if args.dry_run:
        if not pending:
            log("Nothing to send.")
            return
        sizes = [sum(len(m["content"]) for m in build_messages(
            [catalog[id2idx[i]] for i in b["item_ids"]])) for b in pending]
        log("Prompt size of the pending batches: mean {:,.0f} chars (~{:,.0f} tokens), "
            "max {:,} chars".format(sum(sizes) / len(sizes), sum(sizes) / len(sizes) / 4,
                                    max(sizes)))
        log("Calls needed: {:,} (one attempt each); budget left: {:,}".format(
            len(pending), max(0, args.max_calls - used)))
        first = pending[0]
        log("")
        log("=" * 78)
        log("First prompt ({}, {} products), exactly as it would be sent:".format(
            first["batch_id"], len(first["item_ids"])))
        log("=" * 78)
        for message in build_messages([catalog[id2idx[i]] for i in first["item_ids"]]):
            log("--- {} ---".format(message["role"]))
            log(message["content"])
        params = gen_params(len(first["item_ids"]))
        schema = params["response_format"]["json_schema"]
        shown = dict(params, response_format={
            "type": "json_schema", "name": schema["name"], "strict": schema["strict"],
            "required_fields": "{} ({} ... {})".format(len(schema["schema"]["required"]),
                                                         schema["schema"]["required"][0],
                                                         schema["schema"]["required"][-1])})
        log("--- request parameters (prompt version {}) --- model=gpt-4o-mini {}".format(
            PROMPT_VERSION, json.dumps(shown)))
        return
    if not pending:
        log("Nothing to send.")
        return

    ledger = CallLedger(cap=args.max_calls)
    try:
        client = GPT4oMini(ledger, TASK, TASK_DIR)
        if ledger.remaining < len(pending):
            log("Only {} calls left under the ceiling: sending the first {} batches.".format(
                ledger.remaining, ledger.remaining))
            pending = pending[:ledger.remaining]

        stop = threading.Event()
        mutex = threading.Lock()
        state = {"calls": 0, "failures": 0, "in_a_row": 0, "finished": 0, "ok": 0,
                 "products": 0, "sent": 0, "tok_in": 0, "tok_out": 0, "first_ok": None}
        t0 = time.time()

        def process(batch: dict) -> str:
            items = [catalog[id2idx[i]] for i in batch["item_ids"]]
            messages = build_messages(items)
            params = gen_params(len(items))
            for attempt in range(1, args.max_attempts + 1):
                if stop.is_set():
                    return "stopped"
                try:
                    rec = client.chat(messages, {"batch_id": batch["batch_id"],
                                                 "item_ids": batch["item_ids"],
                                                 "prompt_version": PROMPT_VERSION,
                                                 "attempt": attempt}, **params)
                except BudgetExceeded as exc:
                    stop.set()
                    log("STOP: {}".format(exc))
                    return "budget"
                ok = (rec["status"] == "ok" and rec.get("finish_reason") == "stop"
                      and answer_is_json(rec.get("content"), PROMPT_VERSION))
                usage = rec.get("usage") or {}
                with mutex:
                    state["calls"] += 1
                    state["tok_in"] += usage.get("prompt_tokens", 0)
                    state["tok_out"] += usage.get("completion_tokens", 0)
                    if ok:
                        state["in_a_row"] = 0
                        parsed = parse_answer(rec["content"], len(items), PROMPT_VERSION)
                        state["ok"] += 1
                        state["products"] += len(parsed)
                        state["sent"] += len(items)
                        if len(parsed) < len(items):
                            log("  call {} for {}: {} of {} products usable".format(
                                rec["call_id"], batch["batch_id"], len(parsed), len(items)))
                        if state["first_ok"] is None:
                            state["first_ok"] = (batch, parsed)
                    else:
                        state["failures"] += 1
                        state["in_a_row"] += 1
                        log("  call {} for {} failed: {} {} {}".format(
                            rec["call_id"], batch["batch_id"], rec["status"],
                            rec.get("error_type") or rec.get("finish_reason"),
                            (rec.get("error") or "")[:200]))
                        if rec.get("error_type") in FATAL_ERRORS:
                            stop.set()
                            log("STOP: {} cannot be fixed by retrying.".format(rec["error_type"]))
                        elif state["in_a_row"] >= args.max_failures:
                            stop.set()
                            log("STOP: {} failed calls in a row.".format(state["in_a_row"]))
                if ok:
                    return "ok"
                if not stop.is_set() and attempt < args.max_attempts:
                    time.sleep((30.0 if rec.get("error_type") == "RateLimitError" else 5.0) * attempt)
            return "failed"

        log("Sending {} batches with {} workers ...".format(len(pending), args.workers))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, b) for b in pending]
            try:
                for fut in as_completed(futures):
                    fut.result()
                    with mutex:
                        state["finished"] += 1
                        k = state["finished"]
                    if k % 10 == 0 or k == len(pending):
                        elapsed = time.time() - t0
                        log("  {:>4}/{} batches | ok {} | calls this run {} | ledger {} | "
                            "tokens in {:,} out {:,} | {:.1f} min (ETA {:.1f} min)".format(
                                k, len(pending), state["ok"], state["calls"], ledger.used,
                                state["tok_in"], state["tok_out"], elapsed / 60.0,
                                elapsed / k * (len(pending) - k) / 60.0))
            except KeyboardInterrupt:
                stop.set()
                log("Interrupted: no new request is sent; waiting for the ones in flight "
                    "(they are logged).")
    finally:
        ledger.close()

    records = scan_calls(TASK_DIR)
    texts, stats = collect_syn_texts(TASK_DIR)
    done = {r["batch_id"] for r in records if r["ok"]}
    tok_in, tok_out = token_totals(records)
    log("")
    log("=" * 78)
    log("Run summary")
    log("=" * 78)
    log("calls this run {} (ok {}, failed {}), ledger total {:,} of {:,}".format(
        state["calls"], state["ok"], state["failures"], count_calls(), HARD_LIMIT))
    log("batches done {:,} of {:,}; products with texts {:,} of {:,} ({:,} missing)".format(
        len(done & {b["batch_id"] for b in plan["batches"]}), len(plan["batches"]),
        sum(1 for i in targets if i in texts), len(targets),
        sum(1 for i in targets if i not in texts)))
    if state["ok"]:
        log("this run: {:,} of {:,} products in good answers usable ({:.1%})".format(
            state["products"], state["sent"], state["products"] / max(state["sent"], 1)))
        log("this run: {:,} input / {:,} output tokens, {:.0f} / {:.0f} per good call, "
            "{:.1f} s per call".format(state["tok_in"], state["tok_out"],
                                       state["tok_in"] / max(state["calls"], 1),
                                       state["tok_out"] / max(state["calls"], 1),
                                       (time.time() - t0) * min(args.workers, len(pending))
                                       / max(state["calls"], 1)))
    log("all calls so far: {:,} input / {:,} output tokens, about ${:.2f} at ${}/${} per 1M "
        "tokens".format(tok_in, tok_out, tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT,
                        PRICE_IN, PRICE_OUT))
    remaining = [b for b in plan["batches"] if b["batch_id"] not in done]
    if remaining:
        line = "remaining: {:,} batches = {:,} calls if each succeeds at once".format(
            len(remaining), len(remaining))
        if state["calls"]:
            per_call = (state["tok_in"] * PRICE_IN + state["tok_out"] * PRICE_OUT) / 1e6 \
                / state["calls"]
            line += ", about ${:.2f} at this run's tokens per call".format(per_call * len(remaining))
        log(line + "; ledger after that: {:,} of {:,}".format(
            count_calls() + len(remaining), HARD_LIMIT))
    if state["first_ok"] is not None:
        batch, parsed = state["first_ok"]
        log("")
        log("Example answers ({}):".format(batch["batch_id"]))
        for number in sorted(parsed)[:3]:
            item = catalog[id2idx[batch["item_ids"][number - 1]]]
            log("  [{}] title: {}".format(number, str(item.get("title"))[:120]))
            for review in parsed[number]["reviews"]:
                log("      review: {}".format(review))
            log("      terms : {}".format("; ".join(parsed[number]["terms"])))
    log("Logs: {}".format(TASK_DIR / "calls"))


if __name__ == "__main__":
    main()
