#!/usr/bin/env python
"""Stage 3 - fine-tune a shared-BERT bi-encoder with a contrastive ranking loss.

Training data : (5 reviews, gold item) pairs from train_gold.json. By default
                the 18,000 non-validation pairs; --train_on_all uses all 20,000.
Loss          : symmetric InfoNCE over in-batch positives plus BM25 hard
                negatives (sampled from the Stage 1 top-K, gold removed).
Augmentation  : random subset of the 5 reviews in random order, re-truncated
                under a shared word budget.
Optimization  : AdamW, linear warmup + linear decay, weight decay, dropout,
                fp16 autocast, gradient clipping. Gradient checkpointing keeps
                a large in-batch-negative batch inside 24 GB.
Model choice  : early stopping on validation Recall@10, always measured
                against the full 50,000-item catalog.

Outputs (outputs/biencoder/<run_name>/): training log, metrics, embeddings,
top-K candidates for train / val / test, per-instance validation top-10 and a
submission CSV under outputs/submissions/biencoder_<run_name>/.

Usage (from the repository root):
    python scripts/stage3_biencoder.py --run_name smoke --smoke
    python scripts/stage3_biencoder.py --run_name main
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import config  # noqa: E402
from src.biencoder import (  # noqa: E402
    ITEM_SIDE,
    QUERY_SIDE,
    BiEncoder,
    amp_context,
    embed_texts,
    info_nce_loss,
    save_biencoder,
    tokenize,
)
from src.data import (  # noqa: E402
    as_text,
    build_item_index,
    concat_reviews,
    gold_indices,
    item_text,
    load_catalog,
    load_test,
    load_train,
    make_split,
    review_texts,
)
from src.dense import dense_search, get_device  # noqa: E402
from src.evalu import (  # noqa: E402
    format_metrics,
    per_instance_records,
    rank_metrics,
    recall_at_k,
    write_jsonl,
)
from src.submit import validate_submission, write_submission  # noqa: E402

WORDS_PER_TOKEN = 0.74  # word budget of the concatenated query = max_len * 0.74


def log(message: str) -> None:
    print(message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="main")
    p.add_argument("--model_name", default="bert-base-uncased")
    p.add_argument("--data_dir", default=None, help="defaults to ./data or $DATA_DIR")
    p.add_argument("--out_dir", default=None, help="defaults to ./outputs or $OUTPUT_DIR")
    p.add_argument("--bm25_candidates", default=None,
                   help="defaults to <out_dir>/bm25/train_top100.npz (from Stage 1)")
    p.add_argument("--seed", type=int, default=config.SEED)
    # text
    p.add_argument("--q_max_len", type=int, default=256)
    p.add_argument("--i_max_len", type=int, default=192)
    p.add_argument("--min_reviews", type=int, default=3,
                   help="augmentation: use a random subset of k reviews, k in [min_reviews, 5]")
    p.add_argument("--no_augment", action="store_true")
    # loss
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--num_hard_negs", type=int, default=1, help="BM25 hard negatives per query")
    p.add_argument("--neg_depth", type=int, default=30, help="sample negatives from BM25 top-N")
    p.add_argument("--no_symmetric", action="store_true", help="query->item loss only")
    p.add_argument("--no_side_token_type", action="store_true")
    # optimization
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=3,
                   help="stop after this many epochs without a better validation Recall@10")
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--no_grad_checkpointing", action="store_true")
    # run control
    p.add_argument("--train_on_all", action="store_true",
                   help="train on all 20,000 pairs for exactly --epochs epochs (no early stopping)")
    p.add_argument("--save_model", action="store_true", help="save the final model (~440 MB)")
    p.add_argument("--smoke", action="store_true",
                   help="4 real-size training steps + full evaluation path")
    p.add_argument("--topk", type=int, default=100)
    p.add_argument("--eval_tokens_per_batch", type=int, default=65536)
    p.add_argument("--log_every", type=int, default=20)
    return p.parse_args()


def build_query_text(reviews: List[str], budget_words: int, rng: random.Random = None,
                     min_reviews: int = config.N_REVIEWS) -> str:
    """Concatenate reviews; with rng, use a random subset in random order."""
    if rng is not None:
        k = rng.randint(min(min_reviews, len(reviews)), len(reviews))
        reviews = rng.sample(reviews, k)
    return concat_reviews(reviews, budget_words)


def sample_negatives(positions: np.ndarray, neg_pool: np.ndarray, gold_all: np.ndarray,
                     n_neg: int, rng: np.random.RandomState) -> np.ndarray:
    """Hard negatives in column-major order: (n_neg * B,), each block aligned with positions."""
    columns = [[] for _ in range(n_neg)]
    for pos in positions:
        cands = neg_pool[pos]
        cands = cands[cands != gold_all[pos]]
        picked = rng.choice(cands, size=n_neg, replace=False)
        for j in range(n_neg):
            columns[j].append(int(picked[j]))
    return np.asarray([c for column in columns for c in column], dtype=np.int64)


def main() -> None:
    args = parse_args()
    config.set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    t_start = time.time()

    device = get_device()
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        log("Device: {} ({:.1f} GB)".format(props.name, props.total_memory / 1024 ** 3))
    else:
        log("WARNING: CUDA is not available; training on CPU is not practical.")
    use_amp = (not args.no_fp16) and device.type == "cuda"

    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    base_out = Path(args.out_dir) if args.out_dir else config.OUTPUT_DIR
    run_dir = base_out / "biencoder" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    catalog = load_catalog(data_dir)
    train = load_train(data_dir)
    test = load_test(data_dir)
    item_ids, id2idx = build_item_index(catalog)
    item_texts = [item_text(item) for item in catalog]
    titles = [as_text(item.get("title")) for item in catalog]
    gold_all = gold_indices(train, id2idx)
    train_reviews = [review_texts(inst) for inst in train]
    train_idx, val_idx = make_split(len(train))

    fit_pos = np.arange(len(train)) if args.train_on_all else train_idx
    val_pos = val_idx
    if args.smoke:
        fit_pos = fit_pos[:4 * args.batch_size]
        val_pos = val_pos[:200]
        test = test[:200]
        args.epochs = 1

    budget = int(args.q_max_len * WORDS_PER_TOKEN)
    all_query_texts = [build_query_text(r, budget) for r in train_reviews]  # 20,000, no aug
    val_texts = [all_query_texts[i] for i in val_pos]
    test_texts = [build_query_text(review_texts(inst), budget) for inst in test]
    val_gold = gold_all[val_pos]
    val_instances = [train[i] for i in val_pos]
    test_query_ids = [inst["query_id"] for inst in test]

    neg_pool = None
    if args.num_hard_negs > 0:
        cand_path = Path(args.bm25_candidates) if args.bm25_candidates \
            else base_out / "bm25" / "train_top100.npz"
        if not cand_path.exists():
            raise FileNotFoundError(
                "{} not found. Run `python scripts/stage1_bm25.py --mode run` first "
                "or pass --num_hard_negs 0.".format(cand_path))
        cached = np.load(cand_path)
        assert cached["indices"].shape[0] == len(train), "BM25 cache is not aligned with train"
        assert np.array_equal(cached["gold"], gold_all), "BM25 cache gold mismatch"
        assert args.neg_depth <= cached["indices"].shape[1]
        assert args.num_hard_negs < args.neg_depth
        neg_pool = cached["indices"][:, :args.neg_depth].astype(np.int64)

    steps_per_epoch = len(fit_pos) // args.batch_size  # incomplete last batch is dropped
    if steps_per_epoch == 0:
        raise ValueError("Not enough training pairs for one batch.")
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    log("Train pairs={:,}  val={:,}  test={:,}  items={:,}".format(
        len(fit_pos), len(val_pos), len(test), len(catalog)))
    log("batch={}  steps/epoch={}  epochs={}  total_steps={}  warmup={}  "
        "q_len={}  i_len={}  hard_negs={}  temp={}  lr={}".format(
            args.batch_size, steps_per_epoch, args.epochs, total_steps, warmup_steps,
            args.q_max_len, args.i_max_len, args.num_hard_negs, args.temperature, args.lr))

    # ------------------------------------------------------------------ #
    # Model and optimizer
    # ------------------------------------------------------------------ #
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = BiEncoder(args.model_name, dropout=args.dropout,
                      side_token_type=not args.no_side_token_type)
    if not args.no_grad_checkpointing:
        model.bert.gradient_checkpointing_enable()
    model.to(device)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    decay_params, plain_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            plain_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": plain_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def eval_batch_size(max_len: int) -> int:
        return max(1, args.eval_tokens_per_batch // max_len)

    def encode_items() -> np.ndarray:
        return embed_texts(model, tokenizer, item_texts, args.i_max_len,
                           eval_batch_size(args.i_max_len), ITEM_SIDE, device,
                           fp16=use_amp, desc="items")

    def encode_queries(texts, desc) -> np.ndarray:
        return embed_texts(model, tokenizer, texts, args.q_max_len,
                           eval_batch_size(args.q_max_len), QUERY_SIDE, device,
                           fp16=use_amp, desc=desc)

    def validate():
        item_emb = encode_items()  # (50000, H)
        val_emb = encode_queries(val_texts, "val")  # (n_val, H)
        result = dense_search(val_emb, item_emb, topk=args.topk, gold=val_gold, device=device)
        metrics = recall_at_k(result.indices, val_gold, ks=(1, 10, 50, 100))
        metrics.update(rank_metrics(result.gold_rank))
        return metrics

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    symmetric = not args.no_symmetric
    n_cand = args.batch_size * (1 + args.num_hard_negs)
    best_metrics, best_state, best_epoch = None, None, 0
    bad_epochs = 0
    history = []
    global_step = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            t_epoch = time.time()
            order = np.random.RandomState(args.seed + epoch).permutation(fit_pos)
            neg_rng = np.random.RandomState(args.seed * 1000 + epoch)
            aug_rng = None if args.no_augment else random.Random(args.seed * 100 + epoch)
            running = {"loss": 0.0, "acc": 0.0, "n": 0}

            for step in range(steps_per_epoch):
                positions = order[step * args.batch_size:(step + 1) * args.batch_size]
                q_texts = [
                    build_query_text(train_reviews[pos], budget, aug_rng, args.min_reviews)
                    for pos in positions
                ]
                gold_ids = gold_all[positions]  # (B,)
                cand_ids = gold_ids
                if neg_pool is not None:
                    negs = sample_negatives(positions, neg_pool, gold_all,
                                            args.num_hard_negs, neg_rng)
                    cand_ids = np.concatenate([gold_ids, negs])  # (B * (1 + n_neg),)
                i_texts = [item_texts[j] for j in cand_ids]

                q_ids, q_mask = tokenize(tokenizer, q_texts, args.q_max_len, device)
                i_ids, i_mask = tokenize(tokenizer, i_texts, args.i_max_len, device)
                try:
                    with amp_context(use_amp):
                        q_emb = model(q_ids, q_mask, QUERY_SIDE)  # (B, H)
                        i_emb = model(i_ids, i_mask, ITEM_SIDE)  # (B * (1 + n_neg), H)
                    if global_step == 0:
                        assert q_emb.shape == (args.batch_size, model.hidden_size), q_emb.shape
                        assert i_emb.shape == (n_cand, model.hidden_size), i_emb.shape
                    loss, stats = info_nce_loss(
                        q_emb.float(), i_emb.float(),
                        torch.from_numpy(gold_ids).to(device),
                        torch.from_numpy(cand_ids).to(device),
                        args.temperature, symmetric=symmetric,
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite loss at step {}".format(global_step))
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                except torch.cuda.OutOfMemoryError:
                    log("CUDA out of memory. Try a smaller --batch_size (e.g. 96 or 64), "
                        "shorter --q_max_len / --i_max_len, or fewer --num_hard_negs.")
                    raise

                global_step += 1
                running["loss"] += float(loss.detach())
                running["acc"] += stats["acc"]
                running["n"] += 1
                if (step + 1) % args.log_every == 0 or step + 1 == steps_per_epoch:
                    elapsed = time.time() - t_epoch
                    sec_per_step = elapsed / (step + 1)
                    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 \
                        if device.type == "cuda" else 0.0
                    log("  ep {:>2} step {:>4}/{}  loss={:.4f}  acc={:.3f}  lr={:.2e}  "
                        "{:.2f}s/step  peak_mem={:.1f}GB  (epoch ETA {:.1f} min)".format(
                            epoch, step + 1, steps_per_epoch,
                            running["loss"] / running["n"], running["acc"] / running["n"],
                            scheduler.get_last_lr()[0], sec_per_step, peak,
                            sec_per_step * steps_per_epoch / 60.0))

            train_minutes = (time.time() - t_epoch) / 60.0
            record = {
                "epoch": epoch,
                "train_loss": running["loss"] / max(running["n"], 1),
                "train_acc": running["acc"] / max(running["n"], 1),
                "train_minutes": round(train_minutes, 2),
            }

            if args.train_on_all and epoch < args.epochs:
                history.append(record)
                log("EPOCH {:>2}: loss={:.4f} ({:.1f} min, no validation in --train_on_all)".format(
                    epoch, record["train_loss"], train_minutes))
                continue

            t_eval = time.time()
            metrics = validate()
            record.update({k: round(float(v), 6) for k, v in metrics.items()})
            record["eval_minutes"] = round((time.time() - t_eval) / 60.0, 2)
            history.append(record)
            improved = best_metrics is None or metrics["recall@10"] > best_metrics["recall@10"]
            log("EPOCH {:>2}: loss={:.4f}  VAL {}  ({:.1f} min train, {:.1f} min eval){}".format(
                epoch, record["train_loss"], format_metrics(metrics), train_minutes,
                record["eval_minutes"], "  *best*" if improved else ""))
            if improved or args.train_on_all:
                best_metrics, best_epoch = metrics, epoch
                best_state = {k: v.detach().to("cpu", copy=True)
                              for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    log("Early stopping: no improvement for {} epochs.".format(args.patience))
                    break
    except KeyboardInterrupt:
        if best_state is None:
            raise
        log("Interrupted - finishing with the best checkpoint so far (epoch {}).".format(best_epoch))

    with (run_dir / "train_log.jsonl").open("w", encoding="utf-8") as f:
        for record in history:
            f.write(json.dumps(record) + "\n")
    train_total_minutes = (time.time() - t_start) / 60.0

    # ------------------------------------------------------------------ #
    # Final encoding with the best weights
    # ------------------------------------------------------------------ #
    model.load_state_dict(best_state)
    del best_state
    log("Best epoch: {}  ({})".format(best_epoch, format_metrics(best_metrics)))

    item_emb = encode_items()  # (50000, H)
    train_emb = encode_queries(all_query_texts, "train")  # (20000, H), train_gold.json order
    test_emb = encode_queries(test_texts, "test")  # (n_test, H)
    emb_dir = run_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    # float16 on disk; the float16-rounded values are also used below so that
    # cached and fresh results are identical.
    rounded = {}
    for name, emb in (("items", item_emb), ("train_queries", train_emb), ("test_queries", test_emb)):
        half = emb.astype(np.float16)
        np.save(emb_dir / "{}.f16.npy".format(name), half)
        rounded[name] = half.astype(np.float32)
    item_emb, train_emb, test_emb = rounded["items"], rounded["train_queries"], rounded["test_queries"]

    res_train = dense_search(train_emb, item_emb, topk=args.topk, gold=gold_all, device=device)
    res_test = dense_search(test_emb, item_emb, topk=args.topk, device=device)

    def metrics_for(positions) -> dict:
        m = recall_at_k(res_train.indices[positions], gold_all[positions], ks=(1, 10, 50, 100))
        m.update(rank_metrics(res_train.gold_rank[positions]))
        return m

    val_metrics = metrics_for(val_pos)
    fit_metrics = metrics_for(fit_pos)
    val_note = " (validation pairs were used for training)" if args.train_on_all else ""
    log("VALIDATION ({:,} queries){}: {}".format(len(val_pos), val_note, format_metrics(val_metrics)))
    log("TRAIN PAIRS ({:,} queries, seen in training): {}".format(
        len(fit_pos), format_metrics(fit_metrics)))

    np.savez_compressed(
        run_dir / "train_top{}.npz".format(args.topk),
        query_ids=np.asarray([inst["query_id"] for inst in train]),
        indices=res_train.indices, scores=res_train.scores,
        gold=gold_all, gold_rank=res_train.gold_rank,
        val_positions=val_pos, fit_positions=fit_pos,
    )
    np.savez_compressed(
        run_dir / "test_top{}.npz".format(args.topk),
        query_ids=np.asarray(test_query_ids),
        indices=res_test.indices, scores=res_test.scores,
    )
    records = per_instance_records(
        val_instances, val_gold, res_train.indices[val_pos], res_train.scores[val_pos],
        res_train.gold_rank[val_pos], item_ids, titles, top_k=config.TOP_K)
    write_jsonl(run_dir / "val_top10.jsonl", records)

    sub_path = None
    if not args.smoke:
        ranked = [[item_ids[int(d)] for d in row[:config.TOP_K]] for row in res_test.indices]
        sub_path = base_out / "submissions" / "biencoder_{}".format(args.run_name) \
            / "{}_final.csv".format(config.STUDENT_ID)
        write_submission(sub_path, test_query_ids, ranked)
        n_rows = validate_submission(sub_path, item_ids, test_query_ids)
        log("Submission validated ({:,} rows) -> {}".format(n_rows, sub_path))

    if args.save_model:
        save_biencoder(model, tokenizer, run_dir / "model", {
            "base_model": args.model_name, "q_max_len": args.q_max_len,
            "i_max_len": args.i_max_len, "best_epoch": best_epoch,
        })
        log("Model saved -> {}".format(run_dir / "model"))

    summary = {
        "args": vars(args),
        "best_epoch": best_epoch,
        "validation": val_metrics,
        "train_pairs": fit_metrics,
        "validation_seen_in_training": bool(args.train_on_all),
        "history": history,
        "train_minutes": round(train_total_minutes, 2),
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "submission": str(sub_path) if sub_path else None,
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("Done in {:.1f} min. Outputs -> {}".format((time.time() - t_start) / 60.0, run_dir))


if __name__ == "__main__":
    main()
