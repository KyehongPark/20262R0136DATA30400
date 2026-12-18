#!/usr/bin/env python
"""Stage 6 - BERT cross-encoder reranker (learning-to-rank over candidates).

train   : fine-tune bert-base-uncased as a cross-encoder on the 18,000
          non-validation training queries. Each query forms one list with its
          gold item and hard negatives sampled from the BM25 top-N and the
          bi-encoder top-N; the loss is a listwise softmax cross-entropy.
          Gradient accumulation keeps the memory low (the listwise loss is
          per query, so accumulation is exact).
predict : score the top --rerank_n fused candidates (Stage 4 fusion) of every
          validation and test query.
fuse    : combine the cross-encoder score with the Stage 4 signals:
          (1) interpolation of normalized fusion and cross-encoder scores,
          (2) the listwise feature reranker with cross-encoder features,
          both tuned / cross-validated on validation queries only.

The cross-encoder never sees validation queries during training, so its
validation scores are distributed like its test scores.

Requires: outputs/hybrid/raw_{val,test}.npz (Stage 4),
          outputs/bm25/train_top100.npz (Stage 1),
          outputs/biencoder/<dense_run>/train_top100.npz (Stage 3).

Usage (from the repository root):
    python scripts/stage6_crossencoder.py --smoke
    python scripts/stage6_crossencoder.py --mode all
    python scripts/stage6_crossencoder.py --mode predict   # reuse the saved model
    python scripts/stage6_crossencoder.py --mode fuse      # reuse the saved scores

Deeper reranking without retraining (only the new candidates are scored):
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50
    python scripts/stage6_crossencoder.py --mode fuse --rerank_n 50 --out_suffix _n50

Scoring another candidate set with an already trained model (the scores go to
outputs/crossencoder/<run_name>/, the model is read from <model_run>):
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 \
        --run_name r1 --model_run main --hybrid_tag hybrid3 --dense_run2 contriever

A second view of the reviews (K2, test-time ensemble). The query text keeps,
of every review, its first words within a shared word budget, in the given
review order, and the tokenizer cuts the end at --q_max_len tokens. With
--review_view tail the same model reads the reviews in reverse order and keeps
the *last* words of each review instead, i.e. mostly text the default view
never shows; scripts/ce_average_runs.py then averages the two score files:
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 \
        --run_name k1_tail --model_run k1 --review_view tail --splits val \
        --hybrid_tag hybrid3 --dense_run2 contriever

A second view of the metadata (M1). The metadata text is title | store |
features | description cut at --i_max_len tokens, so for most products the
description is never read. With --item_view desc the same model reads
title | store | description | features instead (products without a
description get the same text as before):
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 \
        --run_name k1_desc --model_run k1 --item_view desc --splits val \
        --hybrid_tag hybrid3 --dense_run2 contriever

Scoring a new candidate set (R2) without re-scoring pairs that the same model
and view already scored on the old candidates: --reuse_run copies those
scores from another run folder and only the new (query, item) pairs go to the
model. The source run must have used the same model and the same views:
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 \
        --run_name k1r2 --model_run k1 --reuse_run k1 \
        --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2

A second, independently trained cross-encoder (K3) for the ensemble: another
seed (other negatives, data order and head initialization) and, with
--tail_prob, training queries that keep the last words of their reviews
instead of the first, so the model also learns the tail view it is scored
with. --tail_prob 0 (default) leaves training exactly as before:
    python scripts/stage6_crossencoder.py --mode train --run_name k3 --hybrid_tag hybrid3 \
        --dense_run2 contriever --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8 \
        --seed 43 --tail_prob 0.5

A cross-encoder from another pretrained checkpoint (K7, microsoft/deberta-v3-base).
DeBERTa-v3 overflows in fp16, so --bf16 autocasts in bfloat16 (no loss scaling);
the scoring runs of a bf16 model must pass --bf16 too. --min_monitor_r10 stops
the training after the epoch-1 monitor when its CE-only R@10 is below the
pre-registered value (claude/k7_preregistration.md), with exit code 3:
    python scripts/stage6_crossencoder.py --mode train --run_name k7 \
        --model_name microsoft/deberta-v3-base --hybrid_tag hybrid3 --dense_run2 contriever \
        --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8 --bf16 --min_monitor_r10 0.70
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.stage3_biencoder import WORDS_PER_TOKEN, build_query_text  # noqa: E402
from scripts.stage4_hybrid import (  # noqa: E402
    better,
    evaluate_scores,
    fused_scores,
    fusion_config_path,
    load_raw,
)
from scripts.stage5_category import load_fusion_config  # noqa: E402
from src import config  # noqa: E402
from src.biencoder import amp_context  # noqa: E402
from src.crossencoder import (  # noqa: E402
    build_pair_batch,
    encode_side,
    listwise_loss,
    load_cross_encoder,
    pair_logits,
    score_candidates,
    score_pairs,
)
from src.data import (  # noqa: E402
    ITEM_FIELDS,
    allocate_budget,
    as_text,
    build_item_index,
    gold_indices,
    item_text,
    load_catalog,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.dense import get_device  # noqa: E402
from src.evalu import format_metrics, per_instance_records, write_jsonl  # noqa: E402
from src.fuse import rank_candidates, zscore_norm  # noqa: E402
from src.rerank import (  # noqa: E402
    build_features,
    cross_val_predict,
    fit_reranker,
    gold_columns,
    predict_reranker,
    retrieval_feature_names,
    stack_features,
)
from src.submit import validate_submission, write_submission  # noqa: E402

META_FILE = "crossencoder_meta.json"
# Field order of the metadata text per item view (empty fields are skipped).
ITEM_VIEWS = {"default": tuple(ITEM_FIELDS),
              "desc": ("title", "store", "description", "features")}
CE_FEATURES = ["ce_z", "ce_prob", "ce_logrank", "ce_scored"]
RERANKER_CONFIGS = [("linear", 0), ("mlp16", 16)]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def log(message: str) -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="all", choices=["all", "train", "predict", "fuse"])
    p.add_argument("--run_name", default="main")
    p.add_argument("--model_run", default="",
                   help="--mode predict only: read the trained model from this run instead "
                        "of --run_name")
    p.add_argument("--model_name", default="bert-base-uncased")
    p.add_argument("--dense_run", default="main", help="run name under outputs/biencoder/")
    p.add_argument("--dense_run2", default="",
                   help="second bi-encoder run of the Stage 4 candidates (if any)")
    p.add_argument("--hybrid_tag", default="hybrid", help="Stage 4 output folder to read")
    p.add_argument("--k", type=int, default=100, help="must match the Stage 4 run")
    p.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    p.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    p.add_argument("--seed", type=int, default=config.SEED)
    # text
    p.add_argument("--q_max_len", type=int, default=224, help="review tokens per pair")
    p.add_argument("--i_max_len", type=int, default=160, help="metadata tokens per pair")
    p.add_argument("--min_reviews", type=int, default=3)
    p.add_argument("--no_augment", action="store_true")
    p.add_argument("--tail_prob", type=float, default=0.0,
                   help="training: probability that a query keeps the last words of its "
                        "reviews instead of the first (0 = training as before)")
    # training
    p.add_argument("--group_size", type=int, default=8, help="1 positive + (group_size-1) negatives")
    p.add_argument("--neg_depth", type=int, default=30,
                   help="negatives are sampled from BM25 top-N and bi-encoder top-N")
    p.add_argument("--micro_batch", type=int, default=4, help="queries per forward pass")
    p.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--bf16", action="store_true",
                   help="autocast in bfloat16 instead of float16, without loss scaling "
                        "(needed for DeBERTa-v3; scoring a bf16 model needs it too)")
    p.add_argument("--min_monitor_r10", type=float, default=0.0,
                   help="stop rule: after the monitor of --min_monitor_epoch, stop training "
                        "(exit code 3) if the CE-only R@10 is below this value; 0 = off")
    p.add_argument("--min_monitor_epoch", type=int, default=1,
                   help="epoch whose monitor --min_monitor_r10 checks")
    p.add_argument("--grad_checkpointing", action="store_true",
                   help="lower memory, slower; normally not needed with small micro-batches")
    p.add_argument("--monitor_queries", type=int, default=500,
                   help="validation queries scored after each epoch (monitoring only)")
    p.add_argument("--log_every", type=int, default=50)
    # inference / fusion
    p.add_argument("--rerank_n", type=int, default=30, help="fused candidates scored per query")
    p.add_argument("--eval_batch", type=int, default=256, help="pairs per inference batch")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cv_repeats", type=int, default=3)
    p.add_argument("--rr_epochs", type=int, default=300, help="feature-reranker epochs")
    p.add_argument("--force", action="store_true", help="recompute cached cross-encoder scores")
    p.add_argument("--out_suffix", default="",
                   help="suffix for the fuse outputs and submissions (e.g. _n50), so that "
                        "results of an earlier setting are not overwritten")
    p.add_argument("--smoke", action="store_true", help="6 real-size training steps, tiny eval")
    p.add_argument("--review_view", default="head", choices=["head", "tail"],
                   help="--mode predict only: which words of the reviews the query text keeps "
                        "(head = training view; tail = reverse order, last words of each review)")
    p.add_argument("--item_view", default="default", choices=sorted(ITEM_VIEWS),
                   help="--mode predict only: field order of the metadata text "
                        "(desc = description before features)")
    p.add_argument("--reuse_run", default="",
                   help="--mode predict only: copy the scores of pairs already scored by the "
                        "same model and views in this run folder; score only new pairs")
    p.add_argument("--splits", default="val,test",
                   help="--mode predict only: which splits to score, e.g. 'val' for a quick check")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Shared context
# --------------------------------------------------------------------------- #
def load_context(args, base_out: Path) -> SimpleNamespace:
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    gold_all = gold_indices(train, id2idx)
    fit_pos, val_pos = make_split(len(train))

    hybrid_dir = base_out / args.hybrid_tag
    raw_val = load_raw(hybrid_dir / "raw_val.npz", config.VAL_SIZE, args.k, args.dense_run,
                       args.dense_run2)
    raw_test = load_raw(hybrid_dir / "raw_test.npz", config.N_TEST, args.k, args.dense_run,
                        args.dense_run2)
    if raw_val is None or raw_test is None:
        raise FileNotFoundError(
            "Stage 4 candidates for dense_run={!r}, dense_run2={!r} not found under {}. Run "
            "scripts/stage4_hybrid.py with the same --dense_run / --dense_run2 / --tag "
            "first.".format(args.dense_run, args.dense_run2, hybrid_dir))

    if args.smoke:
        fit_pos = fit_pos[:args.micro_batch * args.accum * 6]
        val_pos, test = val_pos[:100], test[:100]
        raw_val = {name: value[:100] for name, value in raw_val.items()}
        raw_test = {name: value[:100] for name, value in raw_test.items()}
        args.epochs, args.rerank_n, args.monitor_queries = 1, min(args.rerank_n, 10), 50
        args.folds, args.cv_repeats, args.rr_epochs = 2, 1, 30

    fusion_cfg = load_fusion_config(fusion_config_path(args.hybrid_tag))
    base_val = fused_scores(fusion_cfg, raw_val)
    base_test = fused_scores(fusion_cfg, raw_test)
    # the candidates the cross-encoder scores: fused top-N of every query
    top_val, _, _ = rank_candidates(base_val, raw_val["valid"], raw_val["cand"],
                                    topk=args.rerank_n)
    top_test, _, _ = rank_candidates(base_test, raw_test["valid"], raw_test["cand"],
                                     topk=args.rerank_n)
    val = [train[i] for i in val_pos]
    assert top_val.shape == (len(val), args.rerank_n), top_val.shape
    assert top_test.shape == (len(test), args.rerank_n), top_test.shape

    return SimpleNamespace(
        base_out=base_out, catalog=catalog, train=train, test=test, val=val,
        item_ids=item_ids, n_items=len(item_ids),
        titles=[as_text(item.get("title")) for item in catalog],
        item_texts=[item_text(item) for item in catalog],
        gold_all=gold_all, fit_pos=fit_pos, val_pos=val_pos, val_gold=gold_all[val_pos],
        raw_val=raw_val, raw_test=raw_test, base_val=base_val, base_test=base_test,
        top_val=top_val, top_test=top_test, fusion_cfg=fusion_cfg,
    )


def window_text(reviews, budget_words: int, tail: bool, sep: str = " | ") -> str:
    """Reviews joined in the given order under the shared word budget.

    Every review gets its share of the budget (allocate_budget); tail=False
    keeps its first words, exactly like src.data.concat_reviews, tail=True
    keeps its last words.
    """
    words = [str(t).split() for t in reviews]
    alloc = allocate_budget([len(w) for w in words], budget_words)
    if tail:
        parts = [" ".join(w[len(w) - a:]) for w, a in zip(words, alloc) if a > 0]
    else:
        parts = [" ".join(w[:a]) for w, a in zip(words, alloc) if a > 0]
    return sep.join(parts)


def tail_query_text(reviews, budget_words: int) -> str:
    """Second view of a review set: reverse order, last words of every review.

    Each review gets the same share of the word budget as in the default view
    (allocate_budget), but keeps its *last* words. Reversing the order moves the
    review that the tokenizer cuts at the end of the default view to the front.
    The cross-encoder was trained on random review subsets in random order, so
    only the choice of words inside a long review is new to it.
    """
    return window_text(list(reversed(list(reviews))), budget_words, tail=True)


def train_query_text(reviews, budget_words: int, rng, min_reviews: int,
                     tail_prob: float) -> str:
    """Training query text: random review subset in random order (as before) and,
    with probability tail_prob, the last words of each review instead of the first.

    With tail_prob == 0 this is build_query_text itself, so the random draws and
    hence a K1 retraining stay exactly as they were.
    """
    if rng is None or tail_prob <= 0.0:
        return build_query_text(reviews, budget_words, rng, min_reviews)
    reviews = list(reviews)
    k = rng.randint(min(min_reviews, len(reviews)), len(reviews))
    reviews = rng.sample(reviews, k)
    return window_text(reviews, budget_words, tail=rng.random() < tail_prob)


def query_texts(instances, q_max_len: int, view: str = "head"):
    """Deterministic (no augmentation) query text of each instance."""
    budget = int(q_max_len * WORDS_PER_TOKEN)
    if view == "tail":
        return [tail_query_text(review_texts(inst), budget) for inst in instances]
    return [build_query_text(review_texts(inst), budget) for inst in instances]


def ce_only_metrics(scores: np.ndarray, rows: np.ndarray, gold: np.ndarray) -> Dict[str, float]:
    """Recall inside the scored top-N when candidates are ordered by the cross-encoder."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(rows, order, axis=1)
    hit = ranked == np.asarray(gold)[:, None]
    return {
        "ce_r@1": float(hit[:, :1].any(axis=1).mean()),
        "ce_r@10": float(hit[:, :10].any(axis=1).mean()),
        "fusion_r@10": float((rows[:, :10] == np.asarray(gold)[:, None]).any(axis=1).mean()),
        "ceiling": float(hit.any(axis=1).mean()),
    }


def save_model(model, tokenizer, run_dir: Path, meta: dict) -> None:
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    with (model_dir / META_FILE).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def write_train_log(run_dir: Path, history) -> None:
    with (run_dir / "train_log.jsonl").open("w", encoding="utf-8") as f:
        for record in history:
            f.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------- #
# Mode: train
# --------------------------------------------------------------------------- #
def run_train(args, ctx, device, run_dir: Path):
    t_start = time.time()
    use_amp = (not args.no_fp16) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.bf16 else None
    for stale in ("ce_val.npz", "ce_test.npz"):  # scores of a previous model
        if (run_dir / stale).exists():
            (run_dir / stale).unlink()

    model, tokenizer = load_cross_encoder(args.model_name, device, dropout=args.dropout)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    t0 = time.time()
    item_tok = encode_side(tokenizer, ctx.item_texts, args.i_max_len)  # 50,000 token lists
    log("Tokenized {:,} items ({:.1f}s)".format(len(item_tok), time.time() - t0))

    tops = [np.load(ctx.base_out / "bm25" / "train_top100.npz")["indices"]]
    for run in (args.dense_run, args.dense_run2):
        if run:
            tops.append(np.load(ctx.base_out / "biencoder" / run / "train_top100.npz")["indices"])
    assert all(top.shape[0] == len(ctx.train) for top in tops), "candidate caches misaligned"
    assert args.neg_depth <= min(top.shape[1] for top in tops)
    pool = np.concatenate([top[:, :args.neg_depth] for top in tops],
                          axis=1).astype(np.int64)  # (20000, n_retrievers * neg_depth)
    train_reviews = [review_texts(inst) for inst in ctx.train]
    budget = int(args.q_max_len * WORDS_PER_TOKEN)

    queries_per_step = args.micro_batch * args.accum
    steps_per_epoch = len(ctx.fit_pos) // queries_per_step
    if steps_per_epoch == 0:
        raise ValueError("Not enough training queries for one optimizer step.")
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    pairs_per_forward = args.micro_batch * args.group_size
    log("Cross-encoder training: queries={:,}  group_size={}  micro_batch={} x accum={}  "
        "steps/epoch={}  epochs={}  max_len={}+{}+3  lr={}  seed={}  tail_prob={}".format(
            len(ctx.fit_pos), args.group_size, args.micro_batch, args.accum, steps_per_epoch,
            args.epochs, args.q_max_len, args.i_max_len, args.lr, args.seed, args.tail_prob))

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    decay_params, plain_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (plain_params if any(nd in name for nd in no_decay) else decay_params).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay},
         {"params": plain_params, "weight_decay": 0.0}], lr=args.lr)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # bf16 has the fp32 exponent range, so it needs no loss scaling
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not args.bf16)

    n_monitor = min(args.monitor_queries, len(ctx.val))
    monitor_tok = encode_side(tokenizer, query_texts(ctx.val[:n_monitor], args.q_max_len),
                              args.q_max_len)
    meta = {"base_model": args.model_name, "q_max_len": args.q_max_len,
            "i_max_len": args.i_max_len, "group_size": args.group_size,
            "seed": args.seed, "augment": not args.no_augment, "min_reviews": args.min_reviews,
            "tail_prob": args.tail_prob, "bf16": bool(args.bf16)}
    history = []
    global_step = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            t_epoch = time.time()
            order = np.random.RandomState(args.seed + epoch).permutation(ctx.fit_pos)
            neg_rng = np.random.RandomState(args.seed * 1000 + epoch)
            aug_rng = None if args.no_augment else random.Random(args.seed * 100 + epoch)
            run_loss, run_acc, run_n = 0.0, 0.0, 0

            for step in range(steps_per_epoch):
                optimizer.zero_grad(set_to_none=True)
                for a in range(args.accum):
                    begin = (step * args.accum + a) * args.micro_batch
                    positions = order[begin:begin + args.micro_batch]
                    q_tok = encode_side(
                        tokenizer,
                        [train_query_text(train_reviews[int(p)], budget, aug_rng,
                                          args.min_reviews, args.tail_prob)
                         for p in positions],
                        args.q_max_len)
                    pair_q, pair_i = [], []
                    for j, p in enumerate(positions):
                        gold = int(ctx.gold_all[p])
                        cands = np.unique(pool[p])
                        cands = cands[cands != gold]
                        negs = neg_rng.choice(cands, size=args.group_size - 1, replace=False)
                        for row in [gold] + [int(x) for x in negs]:  # positive first
                            pair_q.append(q_tok[j])
                            pair_i.append(item_tok[row])
                    batch = build_pair_batch(pair_q, pair_i, tokenizer, device)
                    try:
                        with amp_context(use_amp, amp_dtype):
                            logits = pair_logits(model, *batch)  # (micro_batch * group_size,)
                        if global_step == 0 and a == 0:
                            assert logits.shape == (pairs_per_forward,), logits.shape
                            assert batch[0].shape[1] <= args.q_max_len + args.i_max_len + 3
                        loss, acc = listwise_loss(logits, args.group_size)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite loss at step {}".format(global_step))
                        scaler.scale(loss / args.accum).backward()
                    except torch.cuda.OutOfMemoryError:
                        log("CUDA out of memory. Use a smaller --micro_batch with a larger "
                            "--accum (e.g. --micro_batch 2 --accum 8), or --grad_checkpointing.")
                        raise
                    run_loss += float(loss.detach())
                    run_acc += acc
                    run_n += 1
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1

                if (step + 1) % args.log_every == 0 or step + 1 == steps_per_epoch:
                    sec_per_step = (time.time() - t_epoch) / (step + 1)
                    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 \
                        if device.type == "cuda" else 0.0
                    log("  ep {} step {:>4}/{}  loss={:.4f}  acc={:.3f}  lr={:.2e}  {:.2f}s/step  "
                        "peak_mem={:.1f}GB  (epoch ETA {:.1f} min)".format(
                            epoch, step + 1, steps_per_epoch, run_loss / run_n, run_acc / run_n,
                            scheduler.get_last_lr()[0], sec_per_step, peak,
                            sec_per_step * steps_per_epoch / 60.0))

            train_minutes = (time.time() - t_epoch) / 60.0
            meta["epoch"] = epoch
            save_model(model, tokenizer, run_dir, meta)
            scores = score_candidates(model, tokenizer, monitor_tok, item_tok,
                                      ctx.top_val[:n_monitor], device,
                                      batch_size=args.eval_batch, fp16=use_amp, bf16=args.bf16)
            monitor = ce_only_metrics(scores, ctx.top_val[:n_monitor], ctx.val_gold[:n_monitor])
            record = {"epoch": epoch, "train_loss": run_loss / max(run_n, 1),
                      "train_acc": run_acc / max(run_n, 1),
                      "train_minutes": round(train_minutes, 2)}
            record.update(monitor)
            history.append(record)
            log("EPOCH {}: loss={:.4f} acc={:.3f} ({:.1f} min)  monitor on {} val queries, "
                "top-{}: CE-only R@1={:.4f} R@10={:.4f} | fusion R@10={:.4f} | ceiling={:.4f}".format(
                    epoch, record["train_loss"], record["train_acc"], train_minutes, n_monitor,
                    args.rerank_n, monitor["ce_r@1"], monitor["ce_r@10"],
                    monitor["fusion_r@10"], monitor["ceiling"]))
            if args.min_monitor_r10 > 0 and epoch == args.min_monitor_epoch \
                    and epoch < args.epochs:
                if args.smoke:
                    log("Stop rule (monitor R@10 >= {:.3f} after epoch {}) not applied in a smoke "
                        "run.".format(args.min_monitor_r10, epoch))
                elif monitor["ce_r@10"] < args.min_monitor_r10:
                    write_train_log(run_dir, history)
                    log("STOP RULE: epoch {} monitor CE-only R@10 {:.4f} < {:.3f} -> training "
                        "stopped, no further epoch and no scoring. Model of epoch {} kept in "
                        "{}.".format(epoch, monitor["ce_r@10"], args.min_monitor_r10, epoch,
                                     run_dir / "model"))
                    raise SystemExit(3)
                else:
                    log("Stop rule passed: epoch {} monitor CE-only R@10 {:.4f} >= {:.3f}".format(
                        epoch, monitor["ce_r@10"], args.min_monitor_r10))
    except KeyboardInterrupt:
        meta["interrupted_at_step"] = global_step
        save_model(model, tokenizer, run_dir, meta)
        log("Interrupted: partially trained model saved to {}. Run --mode predict to use it.".format(
            run_dir / "model"))
        raise

    write_train_log(run_dir, history)
    log("Training done in {:.1f} min. Model -> {}".format(
        (time.time() - t_start) / 60.0, run_dir / "model"))
    model.eval()
    return model, tokenizer, item_tok


def load_ce_scores(path: Path, rows: np.ndarray):
    """Cached cross-encoder scores for the leading columns of ``rows``.

    Candidates are sorted by the fusion score, so the top-30 list is a prefix of
    the top-50 list. Returns scores (n, w) for rows[:, :w], where w is the number
    of leading columns shared with the cache, or None when nothing can be reused.
    """
    if not path.exists():
        return None
    data = np.load(path)
    cached_rows, cached_scores = data["rows"], data["scores"]
    if cached_rows.shape[0] != rows.shape[0]:
        return None
    width = min(cached_rows.shape[1], rows.shape[1])
    if width == 0 or not np.array_equal(cached_rows[:, :width], rows[:, :width]):
        return None
    return np.ascontiguousarray(cached_scores[:, :width])


def reuse_source(args, run_dir: Path) -> Path:
    """Folder of --reuse_run after checking it used the same model and views."""
    src = run_dir.parent / args.reuse_run
    src_args_path = src / "args.json"
    if not src_args_path.exists():
        raise FileNotFoundError("{} not found; cannot check the source run.".format(src_args_path))
    with src_args_path.open("r", encoding="utf-8") as f:
        src_args = json.load(f)
    src_model = src_args.get("model_run") or src_args["run_name"]
    own_model = args.model_run or args.run_name
    src_views = (src_args.get("review_view", "head"), src_args.get("item_view", "default"))
    own_views = (args.review_view, args.item_view)
    if src_model != own_model or src_views != own_views:
        raise ValueError("--reuse_run {}: model {} / views {} differ from this run's model {} / "
                         "views {}".format(args.reuse_run, src_model, src_views, own_model,
                                           own_views))
    return src


def reuse_scores(rows: np.ndarray, src_rows: np.ndarray, src_scores: np.ndarray,
                 chunk: int = 2048) -> np.ndarray:
    """Scores of (query, item) pairs found in the source grid; NaN for new pairs.

    Query i of both grids is the same query (same split, same order).
    """
    n, width = rows.shape
    assert src_rows.shape[0] == n, (src_rows.shape, rows.shape)
    out = np.full((n, width), np.nan, dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        match = rows[start:end, :, None] == src_rows[start:end, None, :]  # (c, W, W_src)
        has = match.any(axis=2)
        picked = np.take_along_axis(src_scores[start:end], match.argmax(axis=2), axis=1)
        out[start:end] = np.where(has, picked, np.nan)
    return out


# --------------------------------------------------------------------------- #
# Mode: predict
# --------------------------------------------------------------------------- #
def run_predict(args, ctx, device, run_dir: Path, loaded=None) -> None:
    t_start = time.time()
    use_amp = (not args.no_fp16) and device.type == "cuda"
    model_dir = run_dir / "model"
    if args.model_run:  # a model trained in another run scores this candidate set
        model_dir = run_dir.parent / args.model_run / "model"
    meta_path = model_dir / META_FILE
    if not meta_path.exists():
        raise FileNotFoundError("{} not found. Run --mode train first.".format(meta_path))
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    q_max_len, i_max_len = int(meta["q_max_len"]), int(meta["i_max_len"])
    if meta.get("bf16") and use_amp and not args.bf16:
        raise ValueError("{} was trained with --bf16; score it with --bf16 too (fp16 can "
                         "overflow for this model).".format(model_dir))

    model, tokenizer, item_tok = loaded if loaded is not None else (None, None, None)
    wanted = {s.strip() for s in args.splits.split(",") if s.strip()}
    splits = [s for s in (("val", ctx.val, ctx.top_val, ctx.val_gold),
                          ("test", ctx.test, ctx.top_test, None)) if s[0] in wanted]
    if not splits:
        raise ValueError("--splits must name val and/or test")
    log("Query view: {} | item view: {} ({})".format(
        args.review_view, args.item_view, " | ".join(ITEM_VIEWS[args.item_view])))
    for name, instances, rows, gold in splits:
        path = run_dir / "ce_{}.npz".format(name)
        cached_scores = None if args.force else load_ce_scores(path, rows)
        done = 0 if cached_scores is None else cached_scores.shape[1]
        if done >= rows.shape[1]:
            log("[{}] cross-encoder scores already cached -> {}".format(name, path))
            continue
        if model is None:
            model, tokenizer = load_cross_encoder(model_dir, device)
            texts = ctx.item_texts if args.item_view == "default" else \
                [item_text(item, ITEM_VIEWS[args.item_view]) for item in ctx.catalog]
            item_tok = encode_side(tokenizer, texts, i_max_len)
        q_tok = encode_side(tokenizer, query_texts(instances, q_max_len, args.review_view),
                            q_max_len)
        if args.reuse_run and done == 0:
            src_path = reuse_source(args, run_dir) / "ce_{}.npz".format(name)
            if not src_path.exists():
                raise FileNotFoundError(src_path)
            src = np.load(src_path)
            scores = reuse_scores(rows, src["rows"], src["scores"])
            pair_q, pair_c = np.nonzero(np.isnan(scores))
            log("[{}] reusing {:.1%} of the {:,} pairs from {}; scoring {:,} new pairs".format(
                name, 1.0 - len(pair_q) / scores.size, scores.size, args.reuse_run, len(pair_q)))
            scores[pair_q, pair_c] = score_pairs(model, tokenizer, q_tok, item_tok, pair_q,
                                                 rows[pair_q, pair_c], device,
                                                 batch_size=args.eval_batch, fp16=use_amp,
                                                 desc=name, bf16=args.bf16)
            assert np.isfinite(scores).all()
            np.savez_compressed(path, rows=rows, scores=scores)
            if gold is not None:
                m = ce_only_metrics(scores, rows, gold)
                log("[{}] top-{}: CE-only R@1={:.4f} R@10={:.4f} | fusion R@10={:.4f} | "
                    "ceiling={:.4f}".format(name, rows.shape[1], m["ce_r@1"], m["ce_r@10"],
                                            m["fusion_r@10"], m["ceiling"]))
            continue
        # Only the columns that were not scored before are sent to the model.
        todo = np.ascontiguousarray(rows[:, done:])
        log("[{}] scoring {:,} queries x {} candidates (columns {}..{}, {} reused)".format(
            name, len(instances), todo.shape[1], done + 1, rows.shape[1], done))
        new_scores = score_candidates(model, tokenizer, q_tok, item_tok, todo, device,
                                      batch_size=args.eval_batch, fp16=use_amp, desc=name,
                                      bf16=args.bf16)
        assert new_scores.shape == todo.shape, (new_scores.shape, todo.shape)
        scores = new_scores if done == 0 else np.concatenate([cached_scores, new_scores], axis=1)
        assert scores.shape == rows.shape, (scores.shape, rows.shape)
        np.savez_compressed(path, rows=rows, scores=scores)
        if gold is not None:
            m = ce_only_metrics(scores, rows, gold)
            log("[{}] top-{}: CE-only R@1={:.4f} R@10={:.4f} | fusion R@10={:.4f} | ceiling={:.4f}".format(
                name, rows.shape[1], m["ce_r@1"], m["ce_r@10"], m["fusion_r@10"], m["ceiling"]))
    log("Prediction done in {:.1f} min.".format((time.time() - t_start) / 60.0))


# --------------------------------------------------------------------------- #
# Mode: fuse
# --------------------------------------------------------------------------- #
def to_grid(cand: np.ndarray, valid: np.ndarray, rows: np.ndarray, scores: np.ndarray,
            chunk: int = 2048):
    """Place cross-encoder scores on the (n, C) candidate grid of Stage 4.

    Returns (grid (n, C) float32 with 0 for unscored slots, scored (n, C) bool).
    """
    n, width = cand.shape
    grid = np.zeros((n, width), dtype=np.float32)
    scored = np.zeros((n, width), dtype=bool)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        match = (cand[start:end, :, None] == rows[start:end, None, :]) \
            & valid[start:end, :, None]  # (c, C, N)
        has = match.any(axis=2)  # (c, C)
        column = match.argmax(axis=2)  # (c, C)
        picked = np.take_along_axis(scores[start:end], column, axis=1)  # (c, C)
        grid[start:end] = np.where(has, picked, 0.0)
        scored[start:end] = has
    assert (scored.sum(axis=1) == rows.shape[1]).all(), "scored candidates not found on the grid"
    return grid, scored


def ce_feature_pack(grid: np.ndarray, scored: np.ndarray, base: np.ndarray) -> Dict[str, np.ndarray]:
    """Cross-encoder features on the candidate grid (unscored slots get neutral values)."""
    n, width = grid.shape
    n_scored = int(scored[0].sum())
    ce_z = np.where(scored, zscore_norm(grid, scored), 0.0).astype(np.float32)
    fused_z = np.where(scored, zscore_norm(base, scored), 0.0).astype(np.float32)
    masked = np.where(scored, grid, -np.inf)
    expo = np.where(scored, np.exp(masked - masked.max(axis=1, keepdims=True)), 0.0)
    ce_prob = (expo / expo.sum(axis=1, keepdims=True)).astype(np.float32)
    order = np.argsort(-masked, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(width), (n, width)), axis=1)
    ce_logrank = np.where(scored, np.log1p(rank), np.log1p(n_scored)).astype(np.float32)
    return {"ce_z": ce_z, "ce_prob": ce_prob, "ce_logrank": ce_logrank,
            "ce_scored": scored.astype(np.float32), "fused_z": fused_z, "scored": scored}


def interpolate(pack: Dict[str, np.ndarray], base: np.ndarray, alpha: float) -> np.ndarray:
    """Scored candidates: alpha * fusion + (1 - alpha) * cross-encoder (both z-scored
    inside the scored set) and always above the unscored ones, which keep the
    fusion order."""
    mixed = 1000.0 + alpha * pack["fused_z"] + (1.0 - alpha) * pack["ce_z"]
    return np.where(pack["scored"], mixed, base).astype(np.float32)


def run_fuse(args, ctx, device, run_dir: Path) -> None:
    t_start = time.time()
    n_items = ctx.n_items
    topk = min(100, args.k)
    packs = {}
    for name, raw, rows, base in (("val", ctx.raw_val, ctx.top_val, ctx.base_val),
                                  ("test", ctx.raw_test, ctx.top_test, ctx.base_test)):
        path = run_dir / "ce_{}.npz".format(name)
        if not path.exists():
            raise FileNotFoundError("{} not found. Run --mode predict first.".format(path))
        ce_scores = load_ce_scores(path, rows)
        if ce_scores is None or ce_scores.shape[1] < rows.shape[1]:
            raise RuntimeError("{} does not cover the top-{} candidates; run "
                               "--mode predict --rerank_n {} first.".format(
                                   path, rows.shape[1], rows.shape[1]))
        grid, scored = to_grid(raw["cand"], raw["valid"], rows, ce_scores)
        packs[name] = ce_feature_pack(grid, scored, base)
    raw_val, raw_test, val_gold = ctx.raw_val, ctx.raw_test, ctx.val_gold
    target = gold_columns(raw_val["cand"], raw_val["valid"], val_gold)

    # ---- 1. interpolation of fusion and cross-encoder scores -------------- #
    base_metrics, _, _, _ = evaluate_scores(ctx.base_val, raw_val, val_gold, n_items, topk)
    log("")
    log("Top-{} reranking: alpha * fusion + (1 - alpha) * cross-encoder".format(args.rerank_n))
    log("  {:<26} {}".format("fusion (Stage 4)", format_metrics(base_metrics)))
    interp_results = {}
    best_alpha, best_interp = None, None
    for alpha in ALPHAS:
        metrics, _, _, _ = evaluate_scores(interpolate(packs["val"], ctx.base_val, alpha),
                                           raw_val, val_gold, n_items, topk)
        label = "alpha={:.1f}".format(alpha)
        if alpha == 0.0:
            label += " (CE only)"
        interp_results[label] = metrics
        log("  {:<26} {}".format(label, format_metrics(metrics)))
        if better(metrics, best_interp):
            best_alpha, best_interp = alpha, metrics
    log("  -> best alpha: {:.1f}  {}".format(best_alpha, format_metrics(best_interp)))
    interp_val = interpolate(packs["val"], ctx.base_val, best_alpha)
    interp_test = interpolate(packs["test"], ctx.base_test, best_alpha)

    # ---- 2. listwise feature reranker with cross-encoder features --------- #
    feats_val = build_features(raw_val, args.k)
    feats_test = build_features(raw_test, args.k)
    for name in CE_FEATURES:
        feats_val[name] = packs["val"][name]
        feats_test[name] = packs["test"][name]
    names = retrieval_feature_names(raw_val) + CE_FEATURES
    x_val = stack_features(feats_val, names)  # (n_val, C, F)
    x_test = stack_features(feats_test, names)  # (n_test, C, F)
    assert x_val.shape == (len(ctx.val), raw_val["cand"].shape[1], len(names)), x_val.shape
    assert np.isfinite(x_val).all() and np.isfinite(x_test).all(), "non-finite features"

    log("")
    log("Listwise reranker with cross-encoder features ({}-fold CV x {} repeats, out-of-fold):".format(
        args.folds, args.cv_repeats))
    reranker_results = {}
    best_rr, best_rr_metrics, best_oof = None, None, None
    for cfg_name, hidden in RERANKER_CONFIGS:
        collected, first_oof = [], None
        for r in range(args.cv_repeats):
            oof = cross_val_predict(x_val, raw_val["valid"], target, n_folds=args.folds,
                                    seed=args.seed + 1000 * r, hidden=hidden,
                                    epochs=args.rr_epochs, device=device)
            metrics, _, _, _ = evaluate_scores(oof, raw_val, val_gold, n_items, topk)
            collected.append(metrics)
            if first_oof is None:
                first_oof = oof
        mean = {key: float(np.mean([m[key] for m in collected])) for key in collected[0]}
        reranker_results[cfg_name] = mean
        log("  {:<26} {}".format("base+ce / " + cfg_name, format_metrics(mean)))
        if better(mean, best_rr_metrics):
            best_rr, best_rr_metrics, best_oof = {"name": cfg_name, "hidden": hidden}, mean, first_oof

    rerank_test = np.zeros(x_test.shape[:2], dtype=np.float32)
    for r in range(args.cv_repeats):
        fitted = fit_reranker(x_val, raw_val["valid"], target, hidden=best_rr["hidden"],
                              epochs=args.rr_epochs, seed=args.seed + 1000 * r, device=device)
        rerank_test += predict_reranker(fitted, x_test) / float(args.cv_repeats)

    # ---- 3. outputs ------------------------------------------------------- #
    test_query_ids = [inst["query_id"] for inst in ctx.test]
    summary = {"rerank_n": args.rerank_n, "n_val": len(ctx.val), "submissions": {}}
    suffix = args.out_suffix
    outputs = {
        # cross-encoder order inside the scored top-N (alpha = 0): the plain
        # "BERT fine-tuned with a listwise ranking loss" result
        "ce_only": (interpolate(packs["val"], ctx.base_val, 0.0),
                    interpolate(packs["test"], ctx.base_test, 0.0)),
        "ce_fusion": (interp_val, interp_test),
        "ce_rerank": (best_oof, rerank_test),
    }
    for name, (val_scores, test_scores) in outputs.items():
        _, val_rows, val_sorted, val_rank = evaluate_scores(val_scores, raw_val, val_gold,
                                                           n_items, topk)
        records = per_instance_records(ctx.val, val_gold, val_rows, val_sorted, val_rank,
                                       ctx.item_ids, ctx.titles, top_k=config.TOP_K)
        write_jsonl(run_dir / "val_top10_{}{}.jsonl".format(name, suffix), records)
        test_rows, test_sorted, _ = rank_candidates(test_scores, raw_test["valid"],
                                                    raw_test["cand"], topk=topk)
        np.savez_compressed(
            run_dir / "ranked_{}{}.npz".format(name, suffix),
            val_indices=val_rows, val_scores=val_sorted, val_gold=val_gold, val_gold_rank=val_rank,
            test_indices=test_rows, test_scores=test_sorted,
            test_query_ids=np.asarray(test_query_ids),
        )
        if not args.smoke:
            ranked = [[ctx.item_ids[int(d)] for d in row[:config.TOP_K]] for row in test_rows]
            sub_path = ctx.base_out / "submissions" \
                / "{}_{}{}".format(args.hybrid_tag, name, suffix) \
                / "{}_final.csv".format(config.STUDENT_ID)
            write_submission(sub_path, test_query_ids, ranked)
            n_rows = validate_submission(sub_path, ctx.item_ids, test_query_ids)
            log("Submission [{}] validated ({:,} rows) -> {}".format(name, n_rows, sub_path))
            summary["submissions"][name] = str(sub_path)

    summary.update({
        "fusion": ctx.fusion_cfg,
        "fusion_metrics": base_metrics,
        "interpolation": interp_results,
        "best_alpha": best_alpha,
        "best_interpolation_metrics": best_interp,
        "reranker_cv": reranker_results,
        "best_reranker": best_rr,
        "best_reranker_metrics": best_rr_metrics,
        "features": names,
    })
    with (run_dir / "metrics{}.json".format(suffix)).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not args.smoke:
        config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        # runs other than the default one keep their own file
        run_part = "" if args.run_name == "main" else "_" + args.run_name
        config_path = config.CONFIG_DIR / "crossencoder{}_best{}.json".format(run_part, suffix)
        with config_path.open("w", encoding="utf-8") as f:
            json.dump({"alpha": best_alpha, "reranker": best_rr, "rerank_n": args.rerank_n,
                       "features": names, "run_name": args.run_name}, f, indent=2)

    log("")
    log("=" * 78)
    log("Stage 6 summary (validation, {:,} queries, fuse step {:.1f} min)".format(
        len(ctx.val), (time.time() - t_start) / 60.0))
    log("=" * 78)
    log("Fusion (Stage 4)             : {}".format(format_metrics(base_metrics)))
    log("Fusion + cross-encoder       : {}  (alpha={:.1f}, top-{})".format(
        format_metrics(best_interp), best_alpha, args.rerank_n))
    log("Reranker + cross-encoder     : {}  ({}, out-of-fold)".format(
        format_metrics(best_rr_metrics), best_rr["name"]))
    log("Outputs -> {}".format(run_dir))


def main() -> None:
    args = parse_args()
    config.set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = get_device()
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        log("Device: {} ({:.1f} GB)".format(props.name, props.total_memory / 1024 ** 3))
    else:
        log("WARNING: CUDA is not available; the cross-encoder is not practical on CPU.")
    if args.q_max_len + args.i_max_len + 3 > 512:
        raise ValueError("q_max_len + i_max_len + 3 must not exceed 512.")
    if args.bf16 and args.no_fp16:
        raise ValueError("--bf16 and --no_fp16 exclude each other.")
    if args.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("--bf16: this GPU does not support bfloat16.")
    if args.min_monitor_r10 > 0 and args.mode not in ("train", "all"):
        raise ValueError("--min_monitor_r10 is a training stop rule.")
    if args.group_size < 2:
        raise ValueError("group_size must be at least 2.")
    if args.model_run and args.mode != "predict":
        raise ValueError("--model_run only makes sense with --mode predict.")
    if args.reuse_run and args.mode != "predict":
        raise ValueError("--reuse_run only applies to --mode predict.")
    other_view = args.review_view != "head" or args.item_view != "default"
    if args.mode != "predict" and (other_view or args.splits != "val,test"):
        raise ValueError("--review_view, --item_view and --splits only apply to --mode predict.")
    if not 0.0 <= args.tail_prob <= 1.0:
        raise ValueError("--tail_prob must be in [0, 1].")
    if args.tail_prob > 0 and (args.mode == "predict" or args.no_augment):
        raise ValueError("--tail_prob is a training augmentation (needs --mode train / all and "
                         "augmentation on).")
    if other_view and not args.model_run:
        raise ValueError("--review_view / --item_view need their own --run_name and the trained "
                         "model given by --model_run, so the default scores are not overwritten.")

    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    run_dir = base_out / "crossencoder" / (args.run_name + "_smoke" if args.smoke else args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = load_context(args, base_out)
    with (run_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    log("Stage 6: mode={}  fit={:,}  val={:,}  test={:,}  rerank_n={}".format(
        args.mode, len(ctx.fit_pos), len(ctx.val), len(ctx.test), args.rerank_n))

    loaded = None
    if args.mode in ("all", "train"):
        loaded = run_train(args, ctx, device, run_dir)
    if args.mode in ("all", "predict"):
        run_predict(args, ctx, device, run_dir, loaded)
    if loaded is not None:
        del loaded
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.mode in ("all", "fuse"):
        run_fuse(args, ctx, device, run_dir)


if __name__ == "__main__":
    main()
