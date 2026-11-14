#!/usr/bin/env python
"""Stage 5 - category signal.

(a) Query side: P(category | reviews). A 500-way classifier is trained on the
    18,000 non-validation training instances and applied to the validation and
    test queries.
(b) Item side: P(category | metadata). The 20,000 items of train_gold.json
    have a known category. K-fold cross-fitting gives every labeled item a
    prediction from a model that never saw its label, and every unlabeled item
    is predicted by one of the same K fold models. All 50,000 items therefore
    receive predictions of the same kind; the known label of an item is never
    used directly (a validation gold item is always labeled, a test gold item
    may not be, so using true labels would make validation unrepresentative).
(c) Agreement features, sum_c P_q(c) * P_i(c) at the leaf level and at the
    three coarser taxonomy levels, are added to the Stage 4 listwise reranker
    and are also tested as an additive re-scoring of the Stage 4 fusion.

Two classifier inputs are compared: TF-IDF (unigrams + bigrams) and the
Stage 3 bi-encoder embeddings. No LLM is used.

Requires: outputs/hybrid/raw_{val,test}.npz (Stage 4) and
          outputs/biencoder/<dense_run>/embeddings/ (Stage 3).

Usage (from the repository root):
    python scripts/stage5_category.py --smoke
    python scripts/stage5_category.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from scripts.stage4_hybrid import (  # noqa: E402
    better,
    evaluate_scores,
    fusion_inputs,
    fusion_scores,
    load_raw,
)
from src import config  # noqa: E402
from src.category import (  # noqa: E402
    CAT_SUFFIXES,
    FeatureSet,
    category_features,
    category_ids,
    classification_metrics,
    fit_softmax,
    level_matrices,
    predict_proba,
    standardize,
)
from src.data import (  # noqa: E402
    as_text,
    build_item_index,
    gold_indices,
    item_text,
    load_catalog,
    load_taxonomy,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.dense import get_device  # noqa: E402
from src.evalu import format_metrics, per_instance_records, write_jsonl  # noqa: E402
from src.fuse import rank_candidates  # noqa: E402
from src.rerank import (  # noqa: E402
    FEATURE_GROUPS,
    build_features,
    cross_val_predict,
    fit_reranker,
    gold_columns,
    predict_reranker,
    stack_features,
)
from src.submit import validate_submission, write_submission  # noqa: E402

SOURCES = ("tfidf", "emb")
CLASSIFIER_PARAMS = {
    "tfidf": {"lr": 0.01, "max_epochs": 30, "patience": 2},
    "emb": {"lr": 0.0005, "max_epochs": 60, "patience": 3},
}
RERANKER_CONFIGS = [("linear", 0), ("mlp16", 16), ("mlp32", 32), ("mlp64", 64)]
LAMBDAS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
DEFAULT_FUSION = {"method": "zscore", "bm25_weight": 0.4, "param": ""}


def log(message: str) -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dense_run", default="main", help="run name under outputs/biencoder/")
    p.add_argument("--hybrid_tag", default="hybrid", help="Stage 4 output folder to read")
    p.add_argument("--tag", default="category", help="output folder of this stage")
    p.add_argument("--k", type=int, default=100, help="must match the Stage 4 run")
    p.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    p.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    p.add_argument("--folds", type=int, default=5,
                   help="folds for item cross-fitting and for reranker cross-validation")
    p.add_argument("--cv_repeats", type=int, default=3,
                   help="reranker CV repetitions with different fold splits (metrics averaged)")
    p.add_argument("--epochs", type=int, default=300, help="full-batch reranker epochs")
    p.add_argument("--max_features", type=int, default=200_000, help="TF-IDF vocabulary size")
    p.add_argument("--batch_size", type=int, default=512, help="classifier mini-batch size")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--force", action="store_true", help="recompute cached category probabilities")
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Classifiers
# --------------------------------------------------------------------------- #
def select_epochs(feats: FeatureSet, rows, labels, n_classes: int, device, params: dict,
                  batch_size: int, seed: int):
    """Number of epochs chosen by early stopping on a 10% split of the training rows."""
    perm = np.random.RandomState(seed).permutation(len(rows))
    n_dev = max(1, len(rows) // 10)
    dev, fit = perm[:n_dev], perm[n_dev:]
    model = fit_softmax(feats, rows[fit], labels[fit], n_classes, device,
                        epochs=params["max_epochs"], lr=params["lr"], batch_size=batch_size,
                        seed=seed, dev_rows=rows[dev], dev_labels=labels[dev],
                        patience=params["patience"])
    return int(model["best_epoch"]), model["dev"]


def compute_probabilities(args, catalog, train, test, fit_pos, val_pos, y_all, gold_all,
                          emb: Dict[str, np.ndarray], n_classes: int, device,
                          clf_params: dict, tfidf_kwargs: dict):
    """Return ({name: probabilities}, classifier metrics)."""
    probs: Dict[str, np.ndarray] = {}
    info: Dict[str, dict] = {}

    # ---------------- query side: P(category | reviews) ------------------- #
    def query_doc(inst: dict) -> str:
        return " ".join(review_texts(inst))

    q_docs = ([query_doc(train[i]) for i in fit_pos]
              + [query_doc(train[i]) for i in val_pos]
              + [query_doc(inst) for inst in test])
    n_fit, n_val, n_test = len(fit_pos), len(val_pos), len(test)
    rows_fit = np.arange(n_fit)
    rows_val = n_fit + np.arange(n_val)
    rows_test = n_fit + n_val + np.arange(n_test)
    y_fit, y_val = y_all[fit_pos], y_all[val_pos]

    t0 = time.time()
    xq = TfidfVectorizer(**tfidf_kwargs).fit_transform(q_docs)  # (n_fit + n_val + n_test, V)
    log("Query TF-IDF: {} ({:.1f}s)".format(xq.shape, time.time() - t0))
    q_emb = np.concatenate([emb["train"][fit_pos], emb["train"][val_pos], emb["test"]], axis=0)
    assert q_emb.shape[0] == xq.shape[0] == len(q_docs), (q_emb.shape, xq.shape)
    q_feats = {"tfidf": FeatureSet(xq), "emb": FeatureSet(standardize(q_emb))}

    for source in SOURCES:
        params = clf_params[source]
        t0 = time.time()
        epochs, dev = select_epochs(q_feats[source], rows_fit, y_fit, n_classes, device,
                                    params, args.batch_size, args.seed)
        model = fit_softmax(q_feats[source], rows_fit, y_fit, n_classes, device, epochs=epochs,
                            lr=params["lr"], batch_size=args.batch_size, seed=args.seed)
        p_val = predict_proba(model, q_feats[source], rows_val)  # (n_val, C)
        p_test = predict_proba(model, q_feats[source], rows_test)  # (n_test, C)
        del model
        val_metrics = classification_metrics(p_val, y_val)
        info["query_" + source] = {"epochs": epochs, "dev": dev, "val": val_metrics}
        probs["q_val_" + source] = p_val
        probs["q_test_" + source] = p_test
        log("  query / {:<5} epochs={:>3}  VAL acc@1={:.4f} acc@5={:.4f} nll={:.3f}  ({:.1f}s)".format(
            source, epochs, val_metrics["acc@1"], val_metrics["acc@5"], val_metrics["nll"],
            time.time() - t0))
    del q_feats, xq, q_docs

    # ---------------- item side: P(category | metadata) ------------------- #
    t0 = time.time()
    xi = TfidfVectorizer(**tfidf_kwargs).fit_transform([item_text(item) for item in catalog])
    log("Item TF-IDF: {} ({:.1f}s)".format(xi.shape, time.time() - t0))
    n_items = len(catalog)
    assert xi.shape[0] == emb["items"].shape[0] == n_items
    i_feats = {"tfidf": FeatureSet(xi), "emb": FeatureSet(standardize(emb["items"]))}

    labeled_rows = np.asarray(gold_all, dtype=np.int64)  # (20000,) distinct catalog rows
    y_items = y_all  # category of each labeled item
    fold_rng = np.random.RandomState(args.seed)
    fold_of_labeled = np.empty(len(labeled_rows), dtype=np.int64)
    for f, part in enumerate(np.array_split(fold_rng.permutation(len(labeled_rows)), args.folds)):
        fold_of_labeled[part] = f
    is_labeled = np.zeros(n_items, dtype=bool)
    is_labeled[labeled_rows] = True
    unlabeled_rows = np.flatnonzero(~is_labeled)
    fold_of_unlabeled = fold_rng.randint(0, args.folds, size=len(unlabeled_rows))

    for source in SOURCES:
        params = clf_params[source]
        t0 = time.time()
        epochs, dev = select_epochs(i_feats[source], labeled_rows, y_items, n_classes, device,
                                    params, args.batch_size, args.seed)
        p_items = np.zeros((n_items, n_classes), dtype=np.float32)
        for f in range(args.folds):
            fit_mask = fold_of_labeled != f
            model = fit_softmax(i_feats[source], labeled_rows[fit_mask], y_items[fit_mask],
                                n_classes, device, epochs=epochs, lr=params["lr"],
                                batch_size=args.batch_size, seed=args.seed + f)
            held = labeled_rows[~fit_mask]
            p_items[held] = predict_proba(model, i_feats[source], held)
            unlabeled = unlabeled_rows[fold_of_unlabeled == f]
            p_items[unlabeled] = predict_proba(model, i_feats[source], unlabeled)
            del model
        assert np.allclose(p_items.sum(axis=1), 1.0, atol=1e-3), "some items were not predicted"
        oof = classification_metrics(p_items[labeled_rows], y_items)
        info["item_" + source] = {"epochs": epochs, "dev": dev, "oof": oof}
        probs["items_" + source] = p_items
        log("  item  / {:<5} epochs={:>3}  OOF acc@1={:.4f} acc@5={:.4f} nll={:.3f}  ({:.1f}s)".format(
            source, epochs, oof["acc@1"], oof["acc@5"], oof["nll"], time.time() - t0))
    return probs, info


def load_probs(path: Path, n_val: int, n_test: int, n_items: int):
    if not path.exists():
        return None
    data = np.load(path)
    expected = {}
    for source in SOURCES:
        expected["q_val_" + source] = n_val
        expected["q_test_" + source] = n_test
        expected["items_" + source] = n_items
    if any(name not in data.files or data[name].shape[0] != rows
           for name, rows in expected.items()):
        return None
    return {name: data[name].astype(np.float32) for name in expected}


# --------------------------------------------------------------------------- #
# Reranker helpers
# --------------------------------------------------------------------------- #
def cv_metrics(x, raw, target, gold, hidden: int, args, device, n_items: int, topk: int):
    """Out-of-fold metrics averaged over CV repetitions; also the first OOF scores."""
    collected, first_oof = [], None
    for r in range(args.cv_repeats):
        oof = cross_val_predict(x, raw["valid"], target, n_folds=args.folds,
                                seed=args.seed + 1000 * r, hidden=hidden, epochs=args.epochs,
                                device=device)
        metrics, _, _, _ = evaluate_scores(oof, raw, gold, n_items, topk)
        collected.append(metrics)
        if first_oof is None:
            first_oof = oof
    mean = {name: float(np.mean([m[name] for m in collected])) for name in collected[0]}
    return mean, first_oof


def load_fusion_config(path: Path) -> dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if "fusion" in payload:
            return payload["fusion"]
    log("WARNING: configs/hybrid_best.json not found -> default fusion {}".format(DEFAULT_FUSION))
    return dict(DEFAULT_FUSION)


def main() -> None:
    args = parse_args()
    config.set_seed(args.seed)
    t_start = time.time()
    device = get_device()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    out_dir = base_out / (args.tag + "_smoke" if args.smoke else args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    taxonomy = load_taxonomy(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    titles = [as_text(item.get("title")) for item in catalog]
    n_items = len(item_ids)
    gold_all = gold_indices(train, id2idx)
    fit_pos, val_pos = make_split(len(train))
    cat2id = category_ids(taxonomy)
    n_classes = len(taxonomy)
    y_all = np.asarray([cat2id[str(inst["category_path"]).strip()] for inst in train],
                       dtype=np.int64)
    levels = level_matrices(taxonomy)

    emb_dir = base_out / "biencoder" / args.dense_run / "embeddings"
    hybrid_dir = base_out / args.hybrid_tag
    raw_val = load_raw(hybrid_dir / "raw_val.npz", config.VAL_SIZE, args.k, args.dense_run)
    raw_test = load_raw(hybrid_dir / "raw_test.npz", config.N_TEST, args.k, args.dense_run)
    if raw_val is None or raw_test is None or not emb_dir.exists():
        raise FileNotFoundError(
            "Stage 4 candidates ({}) or Stage 3 embeddings ({}) are missing. Run "
            "scripts/stage4_hybrid.py --dense_run {} first.".format(
                hybrid_dir, emb_dir, args.dense_run))
    emb = {
        "items": np.load(emb_dir / "items.f16.npy").astype(np.float32),  # (50000, H)
        "train": np.load(emb_dir / "train_queries.f16.npy").astype(np.float32),  # (20000, H)
        "test": np.load(emb_dir / "test_queries.f16.npy").astype(np.float32),  # (19858, H)
    }
    assert emb["items"].shape[0] == n_items and emb["train"].shape[0] == len(train)
    assert emb["test"].shape[0] == len(test)

    clf_params = {source: dict(params) for source, params in CLASSIFIER_PARAMS.items()}
    tfidf_kwargs = dict(ngram_range=(1, 2), min_df=2, max_features=args.max_features,
                        sublinear_tf=True, stop_words="english", dtype=np.float32)
    if args.smoke:
        fit_pos, val_pos, test = fit_pos[:2000], val_pos[:200], test[:300]
        emb["test"] = emb["test"][:300]
        raw_val = {name: value[:200] for name, value in raw_val.items()}
        raw_test = {name: value[:300] for name, value in raw_test.items()}
        args.folds, args.cv_repeats, args.epochs = 2, 1, 30
        tfidf_kwargs.update(ngram_range=(1, 1), max_features=20_000)
        for params in clf_params.values():
            params["max_epochs"] = 3
    val = [train[i] for i in val_pos]
    val_gold = gold_all[val_pos]
    test_query_ids = [inst["query_id"] for inst in test]
    topk = min(100, args.k)
    assert raw_val["cand"].shape[0] == len(val) and raw_test["cand"].shape[0] == len(test)
    log("Category stage: {} classes, fit={:,} val={:,} test={:,} items={:,}".format(
        n_classes, len(fit_pos), len(val), len(test), n_items))

    # ------------------------------------------------------------------ #
    # 1. Category probabilities (cached)
    # ------------------------------------------------------------------ #
    probs_path = out_dir / "probs.npz"
    info_path = out_dir / "classifier_metrics.json"
    probs = None if args.force else load_probs(probs_path, len(val), len(test), n_items)
    if probs is not None and info_path.exists():
        with info_path.open("r", encoding="utf-8") as f:
            clf_info = json.load(f)
        log("Category probabilities loaded from cache ({})".format(probs_path))
    else:
        probs, clf_info = compute_probabilities(
            args, catalog, train, test, fit_pos, val_pos, y_all, gold_all, emb, n_classes,
            device, clf_params, tfidf_kwargs)
        # float16 on disk; use the rounded values so cached and fresh runs agree
        np.savez(probs_path, **{name: value.astype(np.float16) for name, value in probs.items()})
        probs = {name: value.astype(np.float16).astype(np.float32)
                 for name, value in probs.items()}
        with info_path.open("w", encoding="utf-8") as f:
            json.dump(clf_info, f, indent=2)
    del emb

    # ------------------------------------------------------------------ #
    # 2. Agreement features for every candidate
    # ------------------------------------------------------------------ #
    cat_val: Dict[str, np.ndarray] = {}
    cat_test: Dict[str, np.ndarray] = {}
    for source in SOURCES:
        prefix = "cat_" + source
        cat_val.update(category_features(probs["q_val_" + source], probs["items_" + source],
                                         raw_val["cand"], levels, device, prefix=prefix))
        cat_test.update(category_features(probs["q_test_" + source], probs["items_" + source],
                                          raw_test["cand"], levels, device, prefix=prefix))

    target = gold_columns(raw_val["cand"], raw_val["valid"], val_gold)  # (n_val,)
    has_gold = np.flatnonzero(target >= 0)
    others = raw_val["valid"][has_gold].copy()
    others[np.arange(len(has_gold)), target[has_gold]] = False
    log("")
    log("Agreement sum_c P_q(c) P_i(c) on validation candidates:")
    diagnostics = {}
    for source in SOURCES:
        agree = cat_val["cat_{}_agree".format(source)][has_gold]
        gold_mean = float(agree[np.arange(len(has_gold)), target[has_gold]].mean())
        other_mean = float(agree[others].mean())
        same_top = float((probs["q_val_" + source].argmax(axis=1)
                          == probs["items_" + source][val_gold].argmax(axis=1)).mean())
        diagnostics[source] = {"gold_agree": gold_mean, "other_agree": other_mean,
                               "same_top_category": same_top}
        log("  {:<5} gold item={:.3f}  other candidates={:.3f}  "
            "query and gold item share the top category: {:.3f}".format(
                source, gold_mean, other_mean, same_top))

    # ------------------------------------------------------------------ #
    # 3. Re-scoring the Stage 4 fusion with the category signal
    # ------------------------------------------------------------------ #
    fusion_cfg = load_fusion_config(config.CONFIG_DIR / "hybrid_best.json")
    fuse_val, fuse_test = fusion_inputs(raw_val), fusion_inputs(raw_test)
    base_val = fusion_scores(fusion_cfg["method"], fusion_cfg["bm25_weight"],
                             fusion_cfg["param"], fuse_val, raw_val)
    base_test = fusion_scores(fusion_cfg["method"], fusion_cfg["bm25_weight"],
                              fusion_cfg["param"], fuse_test, raw_test)
    base_metrics, _, _, _ = evaluate_scores(base_val, raw_val, val_gold, n_items, topk)

    def signal(cat: Dict[str, np.ndarray], name: str) -> np.ndarray:
        if name == "both":
            return 0.5 * (cat["cat_tfidf_logagree"] + cat["cat_emb_logagree"])
        return cat["cat_{}_logagree".format(name)]

    log("")
    log("Fusion re-scoring: fused score + lambda * log agreement")
    log("  {:<26} {}".format("fusion (Stage 4)", format_metrics(base_metrics)))
    best_rescore = {"signal": None, "lambda": 0.0}
    best_rescore_metrics = base_metrics
    rescore_results = {}
    for name in ("tfidf", "emb", "both"):
        for lam in LAMBDAS:
            metrics, _, _, _ = evaluate_scores(base_val + lam * signal(cat_val, name),
                                               raw_val, val_gold, n_items, topk)
            label = "{} lambda={:g}".format(name, lam)
            rescore_results[label] = metrics
            log("  {:<26} {}".format(label, format_metrics(metrics)))
            if better(metrics, best_rescore_metrics):
                best_rescore = {"signal": name, "lambda": lam}
                best_rescore_metrics = metrics
    log("  -> best re-scoring: {}  {}".format(best_rescore, format_metrics(best_rescore_metrics)))
    if best_rescore["signal"] is None:
        rescore_val, rescore_test = base_val, base_test
    else:
        lam = best_rescore["lambda"]
        rescore_val = base_val + lam * signal(cat_val, best_rescore["signal"])
        rescore_test = base_test + lam * signal(cat_test, best_rescore["signal"])

    # ------------------------------------------------------------------ #
    # 4. Listwise reranker with category features (cross-validated)
    # ------------------------------------------------------------------ #
    feats_val = build_features(raw_val, args.k)
    feats_test = build_features(raw_test, args.k)
    feats_val.update(cat_val)
    feats_test.update(cat_test)
    base_names = FEATURE_GROUPS["scores"] + FEATURE_GROUPS["ranks"] + FEATURE_GROUPS["fields"]
    cat_names = {source: ["cat_{}_{}".format(source, suffix) for suffix in CAT_SUFFIXES]
                 for source in SOURCES}
    feature_sets = {
        "base": base_names,
        "base+cat_tfidf": base_names + cat_names["tfidf"],
        "base+cat_emb": base_names + cat_names["emb"],
        "base+cat_all": base_names + cat_names["tfidf"] + cat_names["emb"],
    }

    log("")
    log("Listwise reranker ({}-fold CV x {} repeats, out-of-fold, device={}):".format(
        args.folds, args.cv_repeats, device))
    reranker_results = {}
    best_rr, best_rr_metrics, best_oof = None, None, None
    for set_name, names in feature_sets.items():
        x = stack_features(feats_val, names)  # (n_val, C, F)
        assert x.shape == (len(val), 2 * args.k, len(names)), x.shape
        assert np.isfinite(x).all(), "non-finite reranker features"
        for cfg_name, hidden in RERANKER_CONFIGS:
            t0 = time.time()
            metrics, oof = cv_metrics(x, raw_val, target, val_gold, hidden, args, device,
                                      n_items, topk)
            label = "{} / {}".format(set_name, cfg_name)
            reranker_results[label] = metrics
            log("  {:<26} {}  ({:.1f}s)".format(label, format_metrics(metrics), time.time() - t0))
            if better(metrics, best_rr_metrics):
                best_rr = {"features": set_name, "name": cfg_name, "hidden": hidden}
                best_rr_metrics, best_oof = metrics, oof
    log("  -> best reranker: {}  {}".format(best_rr, format_metrics(best_rr_metrics)))

    # final model(s) on all validation queries -> test scores (seed ensemble)
    best_names = feature_sets[best_rr["features"]]
    x_val = stack_features(feats_val, best_names)
    x_test = stack_features(feats_test, best_names)  # (n_test, C, F)
    assert np.isfinite(x_test).all(), "non-finite reranker features (test)"
    rerank_test = np.zeros(x_test.shape[:2], dtype=np.float32)
    for r in range(args.cv_repeats):
        fitted = fit_reranker(x_val, raw_val["valid"], target, hidden=best_rr["hidden"],
                              epochs=args.epochs, seed=args.seed + 1000 * r, device=device)
        rerank_test += predict_reranker(fitted, x_test) / float(args.cv_repeats)

    # ------------------------------------------------------------------ #
    # 5. Outputs
    # ------------------------------------------------------------------ #
    def annotate(records: List[dict]) -> List[dict]:
        """Add predicted categories (TF-IDF classifiers) for the case study."""
        pq, pi = probs["q_val_tfidf"], probs["items_tfidf"]
        for j, rec in enumerate(records):
            top = np.argsort(-pq[j])[:3]
            rec["query_top_categories"] = [[taxonomy[int(c)], round(float(pq[j, c]), 4)]
                                           for c in top]
            g = int(val_gold[j])
            c = int(pi[g].argmax())
            rec["gold_item_top_category"] = [taxonomy[c], round(float(pi[g, c]), 4)]
        return records

    summary = {"dense_run": args.dense_run, "k": args.k, "n_val": len(val), "submissions": {}}
    outputs = {
        "cat_fusion": (rescore_val, rescore_test),
        "cat_rerank": (best_oof, rerank_test),
    }
    for name, (val_scores, test_scores) in outputs.items():
        _, val_rows, val_sorted, val_rank = evaluate_scores(val_scores, raw_val, val_gold,
                                                           n_items, topk)
        records = annotate(per_instance_records(val, val_gold, val_rows, val_sorted, val_rank,
                                                item_ids, titles, top_k=config.TOP_K))
        write_jsonl(out_dir / "val_top10_{}.jsonl".format(name), records)
        test_rows, test_sorted, _ = rank_candidates(test_scores, raw_test["valid"],
                                                    raw_test["cand"], topk=topk)
        np.savez_compressed(
            out_dir / "ranked_{}.npz".format(name),
            val_indices=val_rows, val_scores=val_sorted, val_gold=val_gold, val_gold_rank=val_rank,
            test_indices=test_rows, test_scores=test_sorted,
            test_query_ids=np.asarray(test_query_ids),
        )
        if not args.smoke:
            ranked = [[item_ids[int(d)] for d in row[:config.TOP_K]] for row in test_rows]
            sub_path = base_out / "submissions" / "{}_{}".format(args.hybrid_tag, name) \
                / "{}_final.csv".format(config.STUDENT_ID)
            write_submission(sub_path, test_query_ids, ranked)
            n_rows = validate_submission(sub_path, item_ids, test_query_ids)
            log("Submission [{}] validated ({:,} rows) -> {}".format(name, n_rows, sub_path))
            summary["submissions"][name] = str(sub_path)

    base_rr = max((m for label, m in reranker_results.items() if label.startswith("base / ")),
                  key=lambda m: (round(m["recall@10"], 6), m["mrr"]))
    summary.update({
        "classifiers": clf_info,
        "agreement_diagnostics": diagnostics,
        "fusion": fusion_cfg,
        "fusion_metrics": base_metrics,
        "rescore_results": rescore_results,
        "best_rescore": best_rescore,
        "best_rescore_metrics": best_rescore_metrics,
        "reranker_cv": reranker_results,
        "best_reranker": best_rr,
        "best_reranker_metrics": best_rr_metrics,
        "best_base_reranker_metrics": base_rr,
        "minutes": round((time.time() - t_start) / 60.0, 2),
    })
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not args.smoke:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with (config.CONFIG_DIR / "category_best.json").open("w", encoding="utf-8") as f:
            json.dump({"rescore": best_rescore, "reranker": best_rr,
                       "features": best_names, "k": args.k, "dense_run": args.dense_run},
                      f, indent=2)

    log("")
    log("=" * 78)
    log("Stage 5 summary (validation, {:,} queries, {:.1f} min)".format(
        len(val), (time.time() - t_start) / 60.0))
    log("=" * 78)
    for key, entry in clf_info.items():
        held = entry.get("val") or entry.get("oof")
        log("classifier {:<12}: acc@1={:.4f}  acc@5={:.4f}  ({})".format(
            key, held["acc@1"], held["acc@5"], "validation" if "val" in entry else "out-of-fold"))
    log("Fusion (Stage 4)        : {}".format(format_metrics(base_metrics)))
    log("Fusion + category score : {}  {}".format(format_metrics(best_rescore_metrics), best_rescore))
    log("Reranker, base features : {}".format(format_metrics(base_rr)))
    log("Reranker, best          : {}  {}".format(format_metrics(best_rr_metrics), best_rr))
    log("Outputs -> {}".format(out_dir))


if __name__ == "__main__":
    main()
