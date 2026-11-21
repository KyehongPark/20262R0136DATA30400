#!/usr/bin/env python
"""R2, step 1: does a second view of the reviews help the bi-encoders? (validation only)

The bi-encoder query text is built like the cross-encoder's, with a smaller
budget: of every review the first words within int(256 x 0.74) = 189 words in
total, so about half of the review text never reaches the retrievers. K2
showed that the unread part helps the cross-encoder. This script encodes the
2,000 validation queries once more with the "tail" view (reverse review order,
last words of each review; scripts/stage6_crossencoder.py tail_query_text)
with both fine-tuned bi-encoders, and uses as query embedding the normalized
mean of the stored head embedding and the new tail embedding.

It then rebuilds the validation candidates exactly like Stage 4 (BM25 top-100
+ BERT bi-encoder top-100 + contriever top-100, same BM25 settings, same
features) and compares, against the current embeddings:
  * each bi-encoder alone over the full catalog (R@1/10/50/100, MRR),
  * candidate recall of the union,
  * the stored three-way fusion (configs/hybrid3_best.json, weights unchanged),
  * the Stage 4 listwise reranker on retrieval features only (5-fold CV x 3
    repeats, out-of-fold): the cleanest signal before any cross-encoder
    re-scoring.

Variants: "base" (stored embeddings), "both" (two views for both
bi-encoders; the pre-registered candidate), and for information "bert" and
"contriever" (two views for one of them).

Decision rule for "both", fixed before the run: go to step 2 (test
embeddings, Stage 4 rebuild, cross-encoder re-scoring of the changed top-50)
only if the best retrieval-only reranker R@10 (mean of the repeats) rises by
at least 0.005, the scores averaged over the repeats gain more validation
queries than they lose, and the candidate recall does not drop.

Sanity checks printed first: re-encoding the head view reproduces the stored
embeddings (cosine ~1), and the rebuilt "base" candidates equal the stored
outputs/hybrid3/raw_val.npz.

The tail embeddings of the validation queries are saved for step 2 under
outputs/biencoder/<run>/embeddings_tail/.

Usage (from the repository root; runs next to a training job on the same GPU,
or with --cpu):
    python scripts/r2_query_views_probe.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.ce_input_stats import word_coverage  # noqa: E402
from scripts.stage1_bm25 import (  # noqa: E402
    analyzer_key,
    limit_reviews,
    load_best_config,
    tokenize_catalog,
    tokenize_reviews,
)
from scripts.stage3_biencoder import WORDS_PER_TOKEN, build_query_text  # noqa: E402
from scripts.stage4_hybrid import (  # noqa: E402
    FIELD_VARIANTS,
    evaluate_scores,
    fused_scores,
    fusion_config_path,
    load_raw,
)
from scripts.stage5_category import load_fusion_config  # noqa: E402
from scripts.stage6_crossencoder import tail_query_text  # noqa: E402
from src import config  # noqa: E402
from src.biencoder import QUERY_SIDE, embed_texts, load_biencoder  # noqa: E402
from src.bm25 import BM25Index, build_field_matrices, build_query_counts, query_matrix  # noqa: E402
from src.data import (  # noqa: E402
    build_item_index,
    gold_indices,
    load_catalog,
    load_train,
    make_split,
    review_texts,
)
from src.dense import dense_search, get_device, l2_normalize  # noqa: E402
from src.evalu import format_metrics, rank_metrics, recall_at_k  # noqa: E402
from src.fuse import collect_candidates, gather_sparse_scores, rank_candidates  # noqa: E402
from src.rerank import (  # noqa: E402
    build_features,
    cross_val_predict,
    gold_columns,
    retrieval_feature_names,
    stack_features,
)
from src.text import TokenTransform  # noqa: E402

MIN_GAIN = 0.005
RERANKERS = [("linear", 0), ("mlp16", 16)]


def log(message: str = "") -> None:
    print(message, flush=True)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def view_texts(instances, q_max_len: int, view: str):
    budget = int(q_max_len * WORDS_PER_TOKEN)
    if view == "tail":
        return [tail_query_text(review_texts(inst), budget) for inst in instances]
    return [build_query_text(review_texts(inst), budget) for inst in instances]


def encode_tail(run: str, val, val_pos, base_out: Path, device, batch_tokens: int) -> dict:
    """Stored head embeddings + new tail embeddings of one bi-encoder (validation)."""
    run_dir = base_out / "biencoder" / run
    model, tokenizer, meta = load_biencoder(run_dir / "model", device)
    q_max = int(meta.get("q_max_len", 256))
    emb_dir = run_dir / "embeddings"
    items = np.load(emb_dir / "items.f16.npy").astype(np.float32)
    head = np.load(emb_dir / "train_queries.f16.npy").astype(np.float32)[val_pos]
    batch = max(1, batch_tokens // q_max)
    fp16 = device.type == "cuda"

    n_check = min(256, len(val))
    check = embed_texts(model, tokenizer, view_texts(val[:n_check], q_max, "head"), q_max,
                        batch, QUERY_SIDE, device, fp16=fp16, desc=run + " head")
    cos = (l2_normalize(check) * l2_normalize(head[:n_check])).sum(axis=1)
    tail = embed_texts(model, tokenizer, view_texts(val, q_max, "tail"), q_max, batch,
                       QUERY_SIDE, device, fp16=fp16, desc=run + " tail")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    out_dir = run_dir / "embeddings_tail"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_queries.f16.npy", tail.astype(np.float16))
    np.save(out_dir / "val_positions.npy", np.asarray(val_pos, dtype=np.int64))
    both = l2_normalize(l2_normalize(head) + l2_normalize(tail.astype(np.float16).astype(np.float32)))
    log("  {:<10} q_max_len {} | head re-encoding vs stored: cosine min {:.5f} mean {:.5f} | "
        "head vs tail cosine mean {:.3f}".format(
            run, q_max, float(cos.min()), float(cos.mean()),
            float((l2_normalize(head) * l2_normalize(tail)).sum(axis=1).mean())))
    return {"items": items, "head": head, "both": both, "q_max": q_max,
            "check_cos_min": float(cos.min())}


def build_val_raw(cfg, index, q_sparse, dense, items, dense2, items2, k: int, device,
                  chunk: int) -> dict:
    """Validation candidates and raw features, as scripts/stage4_hybrid.build_raw."""
    index.set_params(cfg["weights"], cfg["k1"], cfg["b"])
    raw = collect_candidates(q_sparse, index.Wt, dense, items, k, device, chunk=chunk,
                             q_dense2=dense2, item_emb2=items2)
    for feature, weights in FIELD_VARIANTS.items():
        index.set_params(weights, cfg["k1"], cfg["b"])
        scores, row_max = gather_sparse_scores(q_sparse, index.Wt, raw["cand"], chunk=chunk)
        raw[feature] = scores
        raw[feature + "_max"] = row_max
    index.set_params(cfg["weights"], cfg["k1"], cfg["b"])
    return raw


def top10_hits(scores, raw, gold) -> np.ndarray:
    rows, _, _ = rank_candidates(scores, raw["valid"], raw["cand"], topk=config.TOP_K)
    return (np.asarray(rows) == gold[:, None]).any(axis=1)


def paired(a: np.ndarray, b: np.ndarray) -> tuple:
    gained, lost = int((~a & b).sum()), int((a & ~b).sum())
    return gained, lost, float(np.sqrt(gained + lost) / len(a))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dense_run", default="main")
    parser.add_argument("--dense_run2", default="contriever")
    parser.add_argument("--hybrid_tag", default="hybrid3")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv_repeats", type=int, default=3)
    parser.add_argument("--rr_epochs", type=int, default=300)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--batch_tokens", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--cpu", action="store_true", help="leave the GPU to a training job")
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    config.set_seed(args.seed)
    t_start = time.time()
    device = torch.device("cpu") if args.cpu else get_device()
    base_out = config.OUTPUT_DIR
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR

    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    _, id2idx = build_item_index(catalog)
    n_items = len(catalog)
    gold_all = gold_indices(train, id2idx)
    _, val_pos = make_split(len(train))
    val = [train[int(p)] for p in val_pos]
    gold = gold_all[val_pos]
    report = {}

    # ------------------------------------------------------------------ #
    section("0. How much review text the bi-encoders read, and sanity checks")
    emb = {run: encode_tail(run, val, val_pos, base_out, device, args.batch_tokens)
           for run in (args.dense_run, args.dense_run2)}
    r1, r2 = args.dense_run, args.dense_run2
    report["coverage"] = {}
    for q_max in sorted({emb[r1]["q_max"], emb[r2]["q_max"]}):
        budget = int(q_max * WORDS_PER_TOKEN)
        cov = word_coverage(val, budget)
        log("  query budget {} tokens = {} words: head view reads {:.1%} of the review words, "
            "head + tail {:.1%} ({:.1%} of queries over the budget)".format(
                q_max, budget, cov["head_share"], cov["union_share"], cov["over_budget"]))
        report["coverage"][str(q_max)] = cov

    cfg, found = load_best_config(config.CONFIG_DIR / "bm25_best.json")
    if not found:
        raise FileNotFoundError("configs/bm25_best.json not found")
    t0 = time.time()
    transform = TokenTransform(*analyzer_key(cfg))
    mats, vocab = build_field_matrices(tokenize_catalog(catalog), transform)
    index = BM25Index(mats)
    tokens = limit_reviews(tokenize_reviews(val), int(cfg["n_reviews"]))
    q_sparse = query_matrix(build_query_counts(tokens, vocab, transform), cfg["query_mode"],
                            cfg["k3"])
    log("  BM25 index and validation queries ready ({:.1f}s)".format(time.time() - t0))

    variants = {
        "base": (emb[r1]["head"], emb[r2]["head"]),
        "both": (emb[r1]["both"], emb[r2]["both"]),
        r1: (emb[r1]["both"], emb[r2]["head"]),
        r2: (emb[r1]["head"], emb[r2]["both"]),
    }
    raws = {}
    for name, (d1, d2) in variants.items():
        raws[name] = build_val_raw(cfg, index, q_sparse, d1, emb[r1]["items"], d2,
                                   emb[r2]["items"], args.k, device, args.chunk)
    stored = load_raw(base_out / args.hybrid_tag / "raw_val.npz", config.VAL_SIZE, args.k,
                      r1, r2)
    if stored is None:
        log("  WARNING: stored {}/raw_val.npz not found or of another setting".format(
            args.hybrid_tag))
    else:
        same = float((stored["cand"] == raws["base"]["cand"]).all(axis=1).mean())
        diff = max(float(np.abs(stored[key] - raws["base"][key]).max())
                   for key in ("bm25", "dense", "dense2"))
        log("  rebuilt base vs stored raw_val: identical candidate rows {:.2%}, max score "
            "difference {:.2e} (should be 100% / ~0)".format(same, diff))
        report["sanity_base_vs_stored"] = {"identical_rows": same, "max_score_diff": diff}

    # ------------------------------------------------------------------ #
    section("1. Each bi-encoder alone over the full catalog (validation)")
    single = {}
    for run in (r1, r2):
        for view in ("head", "both"):
            res = dense_search(emb[run][view], emb[run]["items"], topk=100, gold=gold,
                               device=device)
            m = recall_at_k(res.indices, gold, ks=(1, 10, 50, 100))
            m.update(rank_metrics(res.gold_rank))
            single["{}/{}".format(run, view)] = m
            log("  {:<22} {}".format("{} {}".format(run, "head view" if view == "head"
                                                     else "head + tail"), format_metrics(m)))
    report["single"] = single

    # ------------------------------------------------------------------ #
    section("2. Candidates and the stored three-way fusion (weights unchanged)")
    fusion_cfg = load_fusion_config(fusion_config_path(args.hybrid_tag))
    log("  fusion: {}".format(fusion_cfg))
    fusion, fusion_hits = {}, {}
    for name, raw in raws.items():
        target = gold_columns(raw["cand"], raw["valid"], gold)
        scores = fused_scores(fusion_cfg, raw)
        m, _, _, _ = evaluate_scores(scores, raw, gold, n_items, 100)
        m["candidate_recall"] = float((target >= 0).mean())
        fusion[name] = m
        fusion_hits[name] = top10_hits(scores, raw, gold)
        g, l, se = paired(fusion_hits["base"], fusion_hits[name])
        log("  {:<12} candidate recall {:.4f} | fusion {} | vs base +{} / -{} (se {:.4f})".format(
            name, m["candidate_recall"], format_metrics(m), g, l, se))
    report["fusion"] = fusion

    # ------------------------------------------------------------------ #
    section("3. Listwise reranker on retrieval features ({}-fold CV x {} repeats, "
            "out-of-fold)".format(args.folds, args.cv_repeats))
    best, best_hits, rr = {}, {}, {}
    for name, raw in raws.items():
        target = gold_columns(raw["cand"], raw["valid"], gold)
        names = retrieval_feature_names(raw)
        x = stack_features(build_features(raw, args.k), names)
        assert np.isfinite(x).all(), "non-finite features"
        for cfg_name, hidden in RERANKERS:
            oofs, r10s = [], []
            for r in range(args.cv_repeats):
                oof = cross_val_predict(x, raw["valid"], target, n_folds=args.folds,
                                        seed=args.seed + 1000 * r, hidden=hidden,
                                        epochs=args.rr_epochs, device=device)
                oofs.append(oof)
                r10s.append(float(top10_hits(oof, raw, gold).mean()))
            averaged = np.mean(oofs, axis=0)
            hits = top10_hits(averaged, raw, gold)
            key = "{}/{}".format(name, cfg_name)
            rr[key] = {"r10_per_repeat": r10s, "r10_mean": float(np.mean(r10s)),
                       "r10_averaged_scores": float(hits.mean())}
            log("  {:<18} R@10 per repeat {} | mean {:.4f} | averaged scores {:.4f}".format(
                key, " ".join("{:.4f}".format(v) for v in r10s), np.mean(r10s), hits.mean()))
            if name not in best or np.mean(r10s) > best[name]["r10_mean"]:
                best[name] = {"config": cfg_name, "r10_mean": float(np.mean(r10s))}
                best_hits[name] = hits
    report["reranker"] = rr

    # ------------------------------------------------------------------ #
    section("Decision (variant 'both')")
    for name in raws:
        g, l, se = paired(best_hits["base"], best_hits[name])
        log("  {:<12} best reranker {} R@10 {:.4f} ({:+.4f}) | averaged scores +{} / -{} "
            "(se {:.4f}) | candidate recall {:.4f}".format(
                name, best[name]["config"], best[name]["r10_mean"],
                best[name]["r10_mean"] - best["base"]["r10_mean"], g, l, se,
                fusion[name]["candidate_recall"]))
    gain = best["both"]["r10_mean"] - best["base"]["r10_mean"]
    g, l, _ = paired(best_hits["base"], best_hits["both"])
    recall_ok = fusion["both"]["candidate_recall"] >= fusion["base"]["candidate_recall"]
    passed = gain >= MIN_GAIN and g > l and recall_ok
    log("DECISION: {}".format(
        "PASS - go to step 2 (test embeddings, Stage 4 rebuild, CE re-scoring)" if passed
        else "STOP - two query views do not help the retrievers enough"))
    report.update({"best": best, "gain": gain, "gained": g, "lost": l,
                   "candidate_recall_ok": recall_ok, "pass": passed,
                   "minutes": round((time.time() - t_start) / 60.0, 2)})
    out = base_out / "biencoder" / "r2_probe.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log("Report written to {} ({:.1f} min)".format(out, (time.time() - t_start) / 60.0))


if __name__ == "__main__":
    main()
