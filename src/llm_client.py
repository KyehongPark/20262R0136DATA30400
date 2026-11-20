"""GPT-4o mini client with a hard call budget and complete input / output logs.

Course rules this module enforces:

  * GPT-4o mini is the only model. ``MODEL`` is a constant and callers cannot
    pass another one.
  * At most 1,000 calls for the whole project. Every request is written to
    ``llm_logs/ledger.jsonl`` *before* it is sent, and a request is refused once
    the ledger holds ``HARD_LIMIT`` lines. Requests that fail, time out or are
    rejected by the server stay in the ledger, so it can only over-count. The
    SDK's own automatic retries are switched off (``max_retries=0``), which
    makes one ledger line exactly one HTTP request.
  * The input and the output of every call are kept as separate files:
    ``<call>_prompt.json`` is written before the request leaves the machine,
    ``<call>_output.json`` right after the answer (or the error) arrives.

What goes into a prompt is decided by the caller. In this repository prompts
are built only from catalog metadata (``src/llm_syn.py``), and
``scripts/stage10_audit_llm.py`` rebuilds every logged prompt from the catalog
to show that nothing else was sent.

The API key is read from the environment or from ``.env`` in the repository
root (python-dotenv). It is never written to a log. A ``.env`` file that git
would commit is refused.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import config

MODEL = "gpt-4o-mini"
HARD_LIMIT = 1000
LLM_LOG_DIR = config.REPO_ROOT / "llm_logs"
LEDGER_PATH = LLM_LOG_DIR / "ledger.jsonl"
LOCK_PATH = LLM_LOG_DIR / ".lock"
# Request fields a caller may set besides model and messages.
ALLOWED_PARAMS = {"temperature", "max_tokens", "response_format", "seed", "top_p"}
# Errors after which more requests would only burn the budget.
FATAL_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError",
                "BadRequestError", "UnprocessableEntityError"}


class BudgetExceeded(RuntimeError):
    """Raised instead of sending a request that would pass the call limit."""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_ledger(path: Path = LEDGER_PATH) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def count_calls(path: Path = LEDGER_PATH) -> int:
    """Number of ledger lines. Lines are counted, not parsed, so even a line
    cut short by a crash still counts as a call."""
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


# --------------------------------------------------------------------------- #
# API key
# --------------------------------------------------------------------------- #
def _git(*args: str) -> Optional[int]:
    try:
        return subprocess.run(["git", *args], cwd=config.REPO_ROOT,
                              capture_output=True).returncode
    except FileNotFoundError:
        return None


def check_env_file(env_path: Path) -> None:
    """Refuse a .env file that git tracks or would pick up with `git add .`."""
    if _git("ls-files", "--error-unmatch", str(env_path)) == 0:
        raise RuntimeError(
            "{} is tracked by git. Remove it from the index (git rm --cached .env) "
            "and add '.env' to .gitignore before using the API.".format(env_path))
    code = _git("check-ignore", "-q", str(env_path))
    if code == 1:
        raise RuntimeError(
            "{} is not ignored by git. Add the line '.env' to .gitignore first, "
            "so the API key can never be committed.".format(env_path))
    if code is None or code == 128:
        print("WARNING: could not ask git whether .env is ignored; make sure it is "
              "never committed.", flush=True)


def load_api_key() -> str:
    env_path = config.REPO_ROOT / ".env"
    if env_path.exists():
        check_env_file(env_path)
        try:
            from dotenv import load_dotenv
        except ImportError as exc:
            raise ImportError("python-dotenv is needed to read .env: "
                              "pip install python-dotenv") from exc
        load_dotenv(env_path, override=False)
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set (put it in .env in the repository "
                           "root or export it).")
    return key


# --------------------------------------------------------------------------- #
# Call ledger
# --------------------------------------------------------------------------- #
class CallLedger:
    """Counts API requests across all runs; one process at a time.

    ``cap`` is the limit for this run (at most HARD_LIMIT); the count always
    includes the calls of earlier runs, read from the ledger file.
    """

    def __init__(self, cap: int = HARD_LIMIT, path: Path = LEDGER_PATH):
        if cap > HARD_LIMIT:
            raise ValueError("cap {} is above the course limit of {} calls".format(cap, HARD_LIMIT))
        self.cap = int(cap)
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_file = open(LOCK_PATH, "w")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock_file.close()
            raise RuntimeError("Another process is already using the LLM ledger ({}).".format(path))
        self._mutex = threading.Lock()
        self.used_before = count_calls(path)
        self.used = self.used_before

    @property
    def remaining(self) -> int:
        return max(0, min(self.cap, HARD_LIMIT) - self.used)

    def reserve(self, task: str, note: Dict) -> str:
        """Record one request before it is sent and return its call id."""
        with self._mutex:
            on_disk = count_calls(self.path)
            self.used = max(self.used, on_disk)
            limit = min(self.cap, HARD_LIMIT)
            if self.used >= limit:
                raise BudgetExceeded("call limit reached: {} of {} calls used".format(
                    self.used, limit))
            self.used += 1
            call_id = "{:05d}".format(self.used)
            entry = {"call": self.used, "call_id": call_id, "task": task, "time": now()}
            entry.update(note)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            return call_id

    def close(self) -> None:
        if self._lock_file is not None:
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
class GPT4oMini:
    """Thin wrapper around the OpenAI chat API that logs every call.

    ``chat`` never raises for an API error; the error is returned (and logged)
    as ``status == "error"``. It raises BudgetExceeded when the ledger is full.
    """

    def __init__(self, ledger: CallLedger, task: str, task_dir: Path, timeout: float = 300.0):
        from openai import OpenAI  # imported here: only the generation step needs the SDK

        self.client = OpenAI(api_key=load_api_key(), max_retries=0, timeout=timeout)
        self.ledger = ledger
        self.task = task
        self.calls_dir = task_dir / "calls"
        self.calls_dir.mkdir(parents=True, exist_ok=True)

    def chat(self, messages: List[dict], local: Dict, **params) -> dict:
        unknown = set(params) - ALLOWED_PARAMS
        if unknown:
            raise ValueError("request fields not allowed: {}".format(sorted(unknown)))
        body = {"model": MODEL, "messages": messages}
        body.update(params)
        assert body["model"] == MODEL

        call_id = self.ledger.reserve(self.task, {"batch_id": local.get("batch_id")})
        # "local" never leaves the machine; it maps the answer back to catalog items.
        write_json(self.calls_dir / "{}_prompt.json".format(call_id),
                   {"call_id": call_id, "task": self.task, "time": now(),
                    "local": local, "request": body})
        record = {"call_id": call_id, "task": self.task, "batch_id": local.get("batch_id")}
        t0 = time.time()
        try:
            resp = self.client.chat.completions.create(**body)
            choice = resp.choices[0]
            record.update({
                "status": "ok",
                "response_id": resp.id,
                "model": resp.model,
                "finish_reason": choice.finish_reason,
                "content": choice.message.content,
                "refusal": getattr(choice.message, "refusal", None),
                "usage": resp.usage.model_dump() if resp.usage is not None else None,
            })
            if not str(resp.model).startswith(MODEL):
                record["status"] = "error"
                record["error_type"] = "UnexpectedModel"
                record["error"] = "response came from {}".format(resp.model)
        except Exception as exc:  # noqa: BLE001 - every failure is logged, none is retried here
            record.update({"status": "error", "error_type": type(exc).__name__,
                           "error": str(exc)[:2000]})
        record["seconds"] = round(time.time() - t0, 2)
        record["time"] = now()
        write_json(self.calls_dir / "{}_output.json".format(call_id), record)
        return record
