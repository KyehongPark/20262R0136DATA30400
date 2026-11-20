"""Strategy S1: review-style texts written by GPT-4o mini from product metadata.

Products without training reviews have no "stored reviews" in the Stage 8
memory. This module asks GPT-4o mini for a few short shopper-style sentences
and search phrases per product, written from the product's catalog entry
alone, so that such products also get a description in the language of the
reviews (a synthetic memory, see src/synmem.py).

What a prompt may contain: the instructions below and, for every product of
the batch, the four metadata fields title, store, features and description of
data/catalog.json, cut to a word budget. Nothing from train_gold.json or
test_queries.json is read by this module or by the generation script, and the
audit script (scripts/stage10_audit_llm.py) rebuilds every logged prompt with
``build_messages`` from the catalog to check it.

Prompt versions (the version is stored next to every logged prompt):
  1  JSON mode, one "items" list. Used for the two pilot calls only: the model
     stopped after about half of the 40 products and closed the list.
  2  Structured Outputs with a strict schema that has one required
     "p<k>_reviews" and "p<k>_terms" field per product, so the answer cannot
     end before every product of the batch is written. Used from then on.

This module does not import the OpenAI SDK; Stage 8 reads the saved answers
with ``collect_syn_texts`` and needs no API key.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .llm_client import LLM_LOG_DIR

TASK = "syn_memory_v1"
TASK_DIR = LLM_LOG_DIR / TASK
PROMPT_VERSION = 2          # version used for new calls
MAX_BATCH = 50              # version 2: 2 schema fields per product, at most 100 fields

# Metadata sent per product, in this order, with a word budget per field.
FIELD_WORDS = (("title", 40), ("store", 10), ("features", 60), ("description", 60))
N_REVIEWS_ASKED, N_TERMS_ASKED, REVIEW_WORDS = 3, 5, 20
# Generous limits when reading answers back (a longer answer is cut, not dropped).
MAX_REVIEWS, MAX_TERMS, MAX_REVIEW_WORDS, MAX_TERM_WORDS = 5, 10, 40, 8

SYSTEM_PROMPT = ("You write short texts in the voice of online shoppers. "
                 "Use only the product information you are given.")

_WHAT_TO_WRITE = (
    "{reviews_key}: {n_reviews} short customer reviews, one sentence each, at most "
    "{review_words} words. Use different voices. Name the product the way a buyer would (for "
    "example \"this phone case\", \"these socks\"), say how it is used, and mention one or two "
    "concrete details from the information (brand, size, color, material, quantity, compatible "
    "device).\n"
    "- {terms_key}: {n_terms} short phrases a shopper might use to search for or describe the "
    "product (everyday names, synonyms, typical uses).\n\n"
    "Use only what the information states or clearly implies. Do not mention prices, ratings, "
    "shipping or customer service. No emojis.")

USER_TEMPLATES = {
    1: ("Below are {n} products from an online store, numbered [1] to [{n}].\n\n"
        "For every product write:\n- " + _WHAT_TO_WRITE.format(
            reviews_key='"reviews"', terms_key='"terms"', n_reviews="{n_reviews}",
            review_words="{review_words}", n_terms="{n_terms}") + "\n\n"
        "Return one JSON object: {{\"items\": [{{\"id\": 1, \"reviews\": [\"...\", \"...\", "
        "\"...\"], \"terms\": [\"...\", \"...\", \"...\", \"...\", \"...\"]}}, ...]}} with exactly "
        "one entry per product, in the same order.\n\nProducts:\n\n{products}"),
    2: ("Below are {n} products from an online store, numbered [1] to [{n}].\n\n"
        "For every product [k] fill in:\n- " + _WHAT_TO_WRITE.format(
            reviews_key='"p<k>_reviews"', terms_key='"p<k>_terms"', n_reviews="{n_reviews}",
            review_words="{review_words}", n_terms="{n_terms}") + "\n\n"
        "Write the fields of all {n} products, from p1 to p{n}, with the same care for the last "
        "product as for the first.\n\nProducts:\n\n{products}"),
}

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Prompt and request parameters
# --------------------------------------------------------------------------- #
def meta_text(value) -> str:
    """Plain text of one metadata value (str / list / dict / None)."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(p for p in (meta_text(v) for v in value) if p)
    if isinstance(value, dict):
        return " ".join(p for p in (meta_text(v) for v in value.values()) if p)
    text = html.unescape(str(value))
    text = _TAG.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def clip_words(text: str, n_words: int) -> str:
    words = text.split()
    if len(words) <= n_words:
        return " ".join(words)
    return " ".join(words[:n_words]) + " ..."


def product_block(number: int, item: dict) -> str:
    lines = ["[{}]".format(number)]
    for field, n_words in FIELD_WORDS:
        text = clip_words(meta_text(item.get(field)), n_words)
        if text:
            lines.append("{}: {}".format(field.capitalize(), text))
    return "\n".join(lines)


def build_messages(items: Sequence[dict], version: int = PROMPT_VERSION) -> List[dict]:
    """Chat messages for one batch of catalog entries (metadata only)."""
    products = "\n\n".join(product_block(i + 1, item) for i, item in enumerate(items))
    user = USER_TEMPLATES[version].format(n=len(items), n_reviews=N_REVIEWS_ASKED,
                                          review_words=REVIEW_WORDS, n_terms=N_TERMS_ASKED,
                                          products=products)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def field_names(n_items: int) -> List[str]:
    names = []
    for k in range(1, n_items + 1):
        names += ["p{}_reviews".format(k), "p{}_terms".format(k)]
    return names


def gen_params(n_items: int, version: int = PROMPT_VERSION) -> dict:
    """Request parameters besides model and messages."""
    params = {"temperature": 0.7, "max_tokens": 12000, "seed": 42}
    if version == 1:
        params["response_format"] = {"type": "json_object"}
        return params
    if n_items > MAX_BATCH:
        raise ValueError("at most {} products per call with prompt version 2".format(MAX_BATCH))
    string_list = {"type": "array", "items": {"type": "string"}}
    names = field_names(n_items)
    params["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "product_texts",
            "strict": True,
            "schema": {"type": "object", "properties": {name: string_list for name in names},
                       "required": names, "additionalProperties": False},
        },
    }
    return params


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
def _json_object(content: Optional[str]) -> Optional[dict]:
    if not content:
        return None
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def answer_is_json(content: Optional[str], version: int = PROMPT_VERSION) -> bool:
    """True if the answer has the expected JSON shape (the batch counts as done)."""
    obj = _json_object(content)
    if obj is None:
        return False
    return isinstance(obj.get("items"), list) if version == 1 else True


def _clean_list(values, max_items: int, max_words: int) -> List[str]:
    if not isinstance(values, list):
        return []
    out = []
    for value in values:
        if not isinstance(value, str):
            continue
        text = " ".join(meta_text(value).split()[:max_words])
        if text:
            out.append(text)
        if len(out) == max_items:
            break
    return out


def _entry(reviews, terms) -> Optional[dict]:
    reviews = _clean_list(reviews, MAX_REVIEWS, MAX_REVIEW_WORDS)
    terms = _clean_list(terms, MAX_TERMS, MAX_TERM_WORDS)
    return {"reviews": reviews, "terms": terms} if (reviews or terms) else None


def parse_answer(content: Optional[str], n_items: int,
                 version: int = PROMPT_VERSION) -> Dict[int, dict]:
    """{product number (1-based): {"reviews": [...], "terms": [...]}} of one answer."""
    if not answer_is_json(content, version):
        return {}
    obj = _json_object(content)
    out: Dict[int, dict] = {}
    if version == 1:
        for pos, raw in enumerate(obj["items"]):
            if not isinstance(raw, dict):
                continue
            try:
                number = int(raw.get("id", pos + 1))
            except (TypeError, ValueError):
                continue
            if 1 <= number <= n_items and number not in out:
                entry = _entry(raw.get("reviews"), raw.get("terms"))
                if entry:
                    out[number] = entry
        return out
    for number in range(1, n_items + 1):
        entry = _entry(obj.get("p{}_reviews".format(number)), obj.get("p{}_terms".format(number)))
        if entry:
            out[number] = entry
    return out


def doc_texts(entry: dict) -> List[str]:
    """Texts of one product's synthetic memory: each review, then all terms as one text."""
    texts = list(entry.get("reviews", []))
    if entry.get("terms"):
        texts.append(" ; ".join(entry["terms"]))
    return texts


# --------------------------------------------------------------------------- #
# Logs
# --------------------------------------------------------------------------- #
def _load(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def scan_calls(task_dir: Path = TASK_DIR) -> List[dict]:
    """Every logged call of the task, oldest first.

    A call is "ok" when the API answered normally (finish_reason "stop") with
    JSON of the expected shape; only then is a batch considered done. Products
    missing inside an ok answer are handled by the --repair pass of the
    generation script, never by a silent retry.
    """
    calls_dir = task_dir / "calls"
    records = []
    if not calls_dir.exists():
        return records
    for prompt_path in sorted(calls_dir.glob("*_prompt.json")):
        call_id = prompt_path.name.split("_")[0]
        prompt = _load(prompt_path)
        version = int(prompt["local"].get("prompt_version", 1))
        out_path = calls_dir / "{}_output.json".format(call_id)
        output = _load(out_path) if out_path.exists() else None
        item_ids = list(prompt["local"]["item_ids"])
        content = output.get("content") if output else None
        ok = (output is not None and output.get("status") == "ok"
              and output.get("finish_reason") == "stop" and answer_is_json(content, version))
        records.append({
            "call_id": call_id,
            "batch_id": prompt["local"].get("batch_id"),
            "prompt_version": version,
            "item_ids": item_ids,
            "ok": ok,
            "status": output.get("status") if output else "no_output",
            "error_type": output.get("error_type") if output else None,
            "finish_reason": output.get("finish_reason") if output else None,
            "usage": output.get("usage") if output else None,
            "parsed": parse_answer(content, len(item_ids), version) if ok else {},
        })
    return records


def collect_syn_texts(task_dir: Path = TASK_DIR) -> Tuple[Dict[str, dict], dict]:
    """{item_id: {"reviews", "terms"}} from the saved answers (first good answer wins)."""
    records = scan_calls(task_dir)
    texts: Dict[str, dict] = {}
    for rec in records:
        for number in sorted(rec["parsed"]):
            texts.setdefault(rec["item_ids"][number - 1], rec["parsed"][number])
    stats = {"calls": len(records), "ok_calls": sum(r["ok"] for r in records),
             "products": len(texts)}
    return texts, stats
