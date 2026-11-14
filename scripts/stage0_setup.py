#!/usr/bin/env python
"""Stage 0 - data checks, quick EDA, validation split and random baseline.

Usage (from the repository root):
    python scripts/stage0_setup.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.data import (  # noqa: E402
    ITEM_FIELDS,
    as_text,
    build_item_index,
    gold_indices,
    load_catalog,
    load_taxonomy,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.evalu import recall_at_k  # noqa: E402
from src.submit import validate_submission, write_submission  # noqa: E402
from src.text import TokenTransform, tokenize  # noqa: E402

CHECKS = []


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78, flush=True)


def check(name: str, ok, detail: str = "") -> None:
    CHECKS.append((name, bool(ok)))
    line = "  [{}] {}".format("OK" if ok else "FAIL", name)
    if detail:
        line += " - " + detail
    print(line, flush=True)


def preview(value, max_chars: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else text[:max_chars] + " ..."


def show_record(name: str, record: dict, hide=()) -> None:
    """Print keys, value types and a short preview of one record.

    Keys listed in ``hide`` (review content) are never printed: only their type
    and size are shown, so the console log contains no review text.
    """
    print("[{}] keys: {}".format(name, list(record.keys())))
    for key, value in record.items():
        if key in hide:
            size = len(value) if hasattr(value, "__len__") else "-"
            shown = "<hidden, len={}>".format(size)
        else:
            shown = preview(value)
        print("    {} ({}): {}".format(key, type(value).__name__, shown))


def describe(values) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(arr.max()),
    }


def show_stats(name: str, stats: dict) -> None:
    if stats.get("n", 0) == 0:
        print("  {:<34} (no values)".format(name))
        return
    print(
        "  {:<34} mean={:8.1f}  p50={:6.0f}  p90={:6.0f}  p95={:6.0f}  p99={:6.0f}  max={:7.0f}".format(
            name, stats["mean"], stats["p50"], stats["p90"], stats["p95"], stats["p99"], stats["max"]
        )
    )


def catalog_stats(catalog) -> dict:
    """Empty-field rates, value types and token lengths of catalog fields."""
    n = len(catalog)
    types = {f: Counter() for f in ITEM_FIELDS}
    empty = {f: 0 for f in ITEM_FIELDS}
    lengths = {f: [] for f in ITEM_FIELDS}
    total_len = []
    for item in catalog:
        total = 0
        for f in ITEM_FIELDS:
            value = item.get(f)
            types[f][type(value).__name__] += 1
            text = as_text(value)
            n_tok = len(tokenize(text))
            if not text:
                empty[f] += 1
            lengths[f].append(n_tok)
            total += n_tok
        total_len.append(total)

    out = {"empty_rate": {}, "value_types": {}, "token_len": {}}
    print("Empty-field rate and raw value types:")
    for f in ITEM_FIELDS:
        rate = empty[f] / max(n, 1)
        out["empty_rate"][f] = rate
        out["value_types"][f] = dict(types[f])
        print("  {:<12} empty={:6.2%}   types={}".format(f, rate, dict(types[f])))
    print("Token length (lowercase alphanumeric tokens; BERT wordpieces are ~1.2-1.4x):")
    for f in ITEM_FIELDS:
        out["token_len"][f] = describe(lengths[f])
        show_stats("catalog." + f, out["token_len"][f])
    out["token_len"]["all_fields"] = describe(total_len)
    show_stats("catalog.all_fields", out["token_len"]["all_fields"])
    return out


def review_stats(instances, name: str) -> dict:
    """Review length, noise markers and review-level metadata of one split."""
    per_review, per_instance = [], []
    reviews_per_instance = Counter()
    n_reviews = n_br = n_video = n_empty = 0
    n_meta = n_verified = n_helpful = 0
    ratings = Counter()
    for inst in instances:
        reviews = inst["reviews"]
        reviews_per_instance[len(reviews)] += 1
        total = 0
        for raw, cleaned in zip(reviews, review_texts(inst)):
            n_reviews += 1
            raw_text = raw.get("text") if isinstance(raw, dict) else raw
            lowered = raw_text.lower() if isinstance(raw_text, str) else ""
            n_br += int("<br" in lowered)
            n_video += int("[[videoid" in lowered)
            n_tok = len(tokenize(cleaned))
            n_empty += int(n_tok == 0)
            per_review.append(n_tok)
            total += n_tok
            if isinstance(raw, dict):
                n_meta += 1
                ratings[str(raw.get("rating"))] += 1
                n_verified += int(bool(raw.get("verified_purchase")))
                votes = raw.get("helpful_vote")
                n_helpful += int(isinstance(votes, (int, float)) and votes > 0)
        per_instance.append(total)

    denom = max(n_reviews, 1)
    out = {
        "reviews_per_instance": dict(reviews_per_instance),
        "tokens_per_review": describe(per_review),
        "tokens_per_instance": describe(per_instance),
        "rate_br_tag": n_br / denom,
        "rate_videoid": n_video / denom,
        "rate_empty_after_cleaning": n_empty / denom,
        "rating_distribution": dict(sorted(ratings.items())),
        "rate_verified": n_verified / max(n_meta, 1),
        "rate_helpful_vote_positive": n_helpful / max(n_meta, 1),
    }
    print("[{}] reviews per instance: {}".format(name, dict(reviews_per_instance)))
    show_stats(name + ".tokens_per_review", out["tokens_per_review"])
    show_stats(name + ".tokens_per_instance", out["tokens_per_instance"])
    print(
        "  noise: <br>={:.2%}  [[VIDEOID]]={:.2%}  empty_after_cleaning={:.2%}".format(
            out["rate_br_tag"], out["rate_videoid"], out["rate_empty_after_cleaning"]
        )
    )
    print(
        "  ratings={}  verified={:.2%}  helpful_vote>0={:.2%}".format(
            out["rating_distribution"], out["rate_verified"], out["rate_helpful_vote_positive"]
        )
    )
    return out


def lexical_overlap(train, catalog, id2idx) -> dict:
    """How often do the gold item's title / store words appear in its reviews?"""
    transform = TokenTransform(remove_stop=True, stem=False, bigram=False)
    title_cover, store_hit, store_n = [], 0, 0
    for inst in train:
        item = catalog[id2idx[inst["item_id"]]]
        review_vocab = set()
        for text in review_texts(inst):
            review_vocab.update(transform(tokenize(text)))
        title_terms = set(transform(tokenize(as_text(item.get("title")))))
        if title_terms:
            title_cover.append(len(title_terms & review_vocab) / len(title_terms))
        store_terms = set(transform(tokenize(as_text(item.get("store")))))
        if store_terms:
            store_n += 1
            store_hit += int(store_terms <= review_vocab)
    out = {
        "mean_title_term_coverage": float(np.mean(title_cover)) if title_cover else 0.0,
        "rate_zero_title_overlap": float(np.mean([c == 0.0 for c in title_cover])) if title_cover else 0.0,
        "rate_store_name_in_reviews": store_hit / max(store_n, 1),
    }
    print(
        "  mean share of gold-title terms found in the 5 reviews: {:.3f}".format(
            out["mean_title_term_coverage"]
        )
    )
    print(
        "  instances with zero title-term overlap: {:.2%}".format(out["rate_zero_title_overlap"])
    )
    print(
        "  instances whose reviews contain the full store name: {:.2%}".format(
            out["rate_store_name_in_reviews"]
        )
    )
    return out


def category_stats(train, taxonomy) -> dict:
    taxonomy_set = set(taxonomy)
    paths = [str(inst.get("category_path", "")).strip() for inst in train]
    counts = Counter(paths)
    per_cat = np.asarray(list(counts.values()), dtype=np.float64)
    in_taxonomy = sum(1 for p in paths if p in taxonomy_set)
    print("  taxonomy examples: {}".format(taxonomy[:3]))
    print("  train category_path examples: {}".format(paths[:3]))
    print(
        "  distinct categories in train: {} / {}   instances per category: "
        "min={:.0f} median={:.0f} max={:.0f}".format(
            len(counts), len(taxonomy_set), per_cat.min(), np.median(per_cat), per_cat.max()
        )
    )
    print("  5 most frequent: {}".format(counts.most_common(5)))
    check("every train category_path is in the taxonomy", in_taxonomy == len(paths),
          "{} / {}".format(in_taxonomy, len(paths)))
    return {
        "n_taxonomy": len(taxonomy_set),
        "n_distinct_in_train": len(counts),
        "instances_per_category": describe(per_cat),
        "rate_in_taxonomy": in_taxonomy / max(len(paths), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    parser.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    args = parser.parse_args()

    config.set_seed()
    t0 = time.time()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    out_dir = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    eda_dir = out_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    section("0. Loading data from {}".format(data_dir))
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    taxonomy = load_taxonomy(data_dir)
    print("catalog={:,}  train={:,}  test={:,}  taxonomy={:,}  ({:.1f}s)".format(
        len(catalog), len(train), len(test), len(taxonomy), time.time() - t0))

    section("1. Schema preview")
    review_content_keys = ("reviews", "text", "title")
    show_record("catalog[0]", catalog[0])
    show_record("train[0]", train[0], hide=review_content_keys)
    first_review = train[0]["reviews"][0]
    print("    reviews[0] type: {}".format(type(first_review).__name__))
    if isinstance(first_review, dict):
        show_record("train[0].reviews[0]", first_review, hide=review_content_keys)
    show_record("test[0]", test[0], hide=review_content_keys)

    section("2. Integrity checks")
    item_ids, id2idx = build_item_index(catalog)
    test_query_ids = [inst["query_id"] for inst in test]
    train_query_ids = [inst["query_id"] for inst in train]
    # Hard asserts copied from dummy_baseline.ipynb
    assert len(item_ids) == config.N_CATALOG
    assert len(set(item_ids)) == len(item_ids)
    assert len(test) == config.N_TEST
    assert len(set(test_query_ids)) == len(test_query_ids)
    assert all(len(inst["reviews"]) == config.N_REVIEWS for inst in test)
    print("  [OK] dummy-baseline asserts on catalog and test queries")

    train_items = [inst["item_id"] for inst in train]
    check("train has 20,000 instances", len(train) == config.N_TRAIN, str(len(train)))
    check("every train instance has 5 reviews",
          all(len(inst["reviews"]) == config.N_REVIEWS for inst in train))
    check("every train item_id exists in the catalog", all(i in id2idx for i in train_items))
    check("every train item_id appears in exactly one instance",
          len(set(train_items)) == len(train_items),
          "{} distinct".format(len(set(train_items))))
    check("train query_ids are unique", len(set(train_query_ids)) == len(train_query_ids))
    check("train and test query_ids are disjoint",
          not (set(train_query_ids) & set(test_query_ids)))
    check("query_id and item_id are strings",
          isinstance(test_query_ids[0], str) and isinstance(item_ids[0], str),
          "{} / {}".format(type(test_query_ids[0]).__name__, type(item_ids[0]).__name__))
    check("taxonomy has 500 paths", len(set(taxonomy)) == 500, str(len(set(taxonomy))))

    stats = {}

    section("3. Catalog fields")
    stats["catalog"] = catalog_stats(catalog)

    section("4. Reviews")
    stats["train_reviews"] = review_stats(train, "train")
    stats["test_reviews"] = review_stats(test, "test")

    section("5. Lexical overlap between reviews and the gold item (train)")
    stats["lexical_overlap"] = lexical_overlap(train, catalog, id2idx)

    section("6. Categories")
    stats["categories"] = category_stats(train, taxonomy)

    section("7. Validation split (seed={})".format(config.SEED))
    train_idx, val_idx = make_split(len(train))
    split = {
        "seed": config.SEED,
        "val_positions": val_idx.tolist(),
        "val_query_ids": [train[i]["query_id"] for i in val_idx],
    }
    with (out_dir / "split.json").open("w", encoding="utf-8") as f:
        json.dump(split, f)
    print("  train part={:,}  validation={:,}".format(len(train_idx), len(val_idx)))
    print("  first validation positions: {}".format(val_idx[:8].tolist()))
    print("  first validation query_ids: {}".format(split["val_query_ids"][:3]))

    section("8. Random baseline (search space = full catalog)")
    rng = random.Random(config.SEED)
    n_items = len(item_ids)
    gold = gold_indices(train, id2idx)
    random_top = np.asarray(
        [rng.sample(range(n_items), 100) for _ in range(len(train))], dtype=np.int64
    )
    all_metrics = recall_at_k(random_top, gold, ks=(10, 100))
    val_metrics = recall_at_k(random_top[val_idx], gold[val_idx], ks=(10, 100))
    print("  expected:           R@10={:.5f}  R@100={:.5f}".format(10 / n_items, 100 / n_items))
    print("  all 20,000 train:   R@10={:.5f}  R@100={:.5f}".format(
        all_metrics["recall@10"], all_metrics["recall@100"]))
    print("  validation (2,000): R@10={:.5f}  R@100={:.5f}".format(
        val_metrics["recall@10"], val_metrics["recall@100"]))
    print("  note: with 2,000 queries the expected number of random hits@10 is 0.4,")
    print("        so 0.0000 or 0.0005 on validation are both normal.")
    stats["random_baseline"] = {"all_train": all_metrics, "validation": val_metrics}

    section("9. Submission writer check (random predictions)")
    rng = random.Random(config.SEED)
    random_rows = [rng.sample(item_ids, config.TOP_K) for _ in test]
    sub_path = out_dir / "submissions" / "random" / "{}_final.csv".format(config.STUDENT_ID)
    write_submission(sub_path, test_query_ids, random_rows)
    n_rows = validate_submission(sub_path, item_ids, test_query_ids)
    print("  wrote and validated {:,} rows -> {}".format(n_rows, sub_path))

    with (eda_dir / "eda_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    section("Summary")
    failed = [name for name, ok in CHECKS if not ok]
    print("  checks passed: {} / {}".format(len(CHECKS) - len(failed), len(CHECKS)))
    for name in failed:
        print("  FAILED: {}".format(name))
    print("  EDA stats  -> {}".format(eda_dir / "eda_stats.json"))
    print("  split      -> {}".format(out_dir / "split.json"))
    print("  total time: {:.1f}s".format(time.time() - t0))


if __name__ == "__main__":
    main()
