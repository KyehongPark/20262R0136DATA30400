#!/usr/bin/env python
"""B1 step 1: domain-adaptive masked-LM training of bert-base-uncased on this task's text.

The cross-encoder (and the BERT bi-encoder) start from bert-base-uncased, which was
pre-trained on Wikipedia and books. Reviews and product metadata read differently
(informal language, model codes, brand names), so we continue the masked-LM objective
on the provided text before fine-tuning (domain / task-adaptive pre-training,
Gururangan et al., ACL 2020).

Corpus (provided files only, no label is used):
  * every review of train_gold.json and test_queries.json, one document each
    (the project rules allow the test reviews for training);
  * every catalog item as "title | store | features | description".
Documents are tokenized, followed by [SEP], and packed into blocks of 256 tokens
([CLS] + 255). Groups (a review set or a catalog item) whose running index is a
multiple of 100 are held out; the masked-LM loss on them, with fixed masks, is
measured before and after the adaptation.

Output: outputs/dapt/bert_dapt/ - a BertModel checkpoint (adapted embeddings and
encoder; the pooler is copied from bert-base-uncased because the masked-LM model has
none) plus the tokenizer. Downstream scripts load it with
--model_name outputs/dapt/bert_dapt.

Rules fixed in claude/b1_d2_preregistration.md (4 epochs, or 2 if the smoke run
projects more than 3 hours; gate G0: held-out loss after <= 0.90 x before).

Usage (from the repository root):
    python scripts/b1_dapt_mlm.py --smoke 2>&1 | tee outputs/logs/b1_dapt_smoke.log
    python scripts/b1_dapt_mlm.py 2>&1 | tee outputs/logs/b1_dapt_mlm.log
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import (AutoModel, AutoModelForMaskedLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

SEED = 42
G0_RATIO = 0.90
SMOKE_STEPS = 30
SMOKE_EVAL_BLOCKS = 200
BUDGET_HOURS = 3.0

_BR = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)


def log(message=""):
    print(message, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def field_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(field_text(v) for v in value)
    if isinstance(value, dict):
        return " ".join(field_text(v) for v in value.values())
    return str(value)


def clean(text):
    return " ".join(_BR.sub(" ", text).split())


def review_text(review):
    if isinstance(review, dict):
        return clean(field_text(review.get("text")))
    return clean(field_text(review))


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------
def build_documents(data_dir, holdout_every):
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    catalog = load_json(data_dir / "catalog.json")
    train_docs, held_docs = [], []
    stats = {"review_sets": 0, "catalog_items": 0, "held_groups": 0}
    group = 0
    for inst in list(train) + list(test):
        target = held_docs if group % holdout_every == 0 else train_docs
        stats["held_groups"] += int(group % holdout_every == 0)
        target.extend(t for t in (review_text(r) for r in inst["reviews"]) if t)
        stats["review_sets"] += 1
        group += 1
    for item in catalog:
        parts = [clean(field_text(item.get(k))) for k in ("title", "store", "features", "description")]
        text = " | ".join(p for p in parts if p)
        if text:
            target = held_docs if group % holdout_every == 0 else train_docs
            stats["held_groups"] += int(group % holdout_every == 0)
            target.append(text)
        stats["catalog_items"] += 1
        group += 1
    stats["train_docs"], stats["held_docs"] = len(train_docs), len(held_docs)
    return train_docs, held_docs, stats


def pack(docs, tokenizer, block, batch=2000):
    """Token stream with [SEP] after every document, cut into [CLS] + (block - 1)."""
    sep = np.array([tokenizer.sep_token_id], dtype=np.int32)
    pieces = []
    for start in range(0, len(docs), batch):
        enc = tokenizer(docs[start:start + batch], add_special_tokens=False,
                        truncation=False)["input_ids"]
        for ids in enc:
            pieces.append(np.asarray(ids, dtype=np.int32))
            pieces.append(sep)
    stream = np.concatenate(pieces)
    body = block - 1
    n_blocks = len(stream) // body
    blocks = stream[:n_blocks * body].reshape(n_blocks, body)
    cls = np.full((n_blocks, 1), tokenizer.cls_token_id, dtype=np.int32)
    return np.concatenate([cls, blocks], axis=1), int(len(stream))


def mask_batch(ids, gen, tokenizer, prob):
    """BERT masking: prob of the non-special tokens; 80% [MASK], 10% random, 10% kept."""
    labels = ids.clone()
    special = ((ids == tokenizer.cls_token_id) | (ids == tokenizer.sep_token_id)
               | (ids == tokenizer.pad_token_id))
    p = torch.full(ids.shape, prob)
    p.masked_fill_(special, 0.0)
    chosen = torch.bernoulli(p, generator=gen).bool()
    labels[~chosen] = -100
    inputs = ids.clone()
    to_mask = torch.bernoulli(torch.full(ids.shape, 0.8), generator=gen).bool() & chosen
    inputs[to_mask] = tokenizer.mask_token_id
    to_rand = torch.bernoulli(torch.full(ids.shape, 0.5), generator=gen).bool() & chosen & ~to_mask
    rand_ids = torch.randint(len(tokenizer), ids.shape, generator=gen, dtype=ids.dtype)
    inputs[to_rand] = rand_ids[to_rand]
    return inputs, labels


@torch.no_grad()
def heldout_loss(model, inputs, labels, device, amp_dtype, micro=16):
    model.eval()
    total, count = 0.0, 0
    for s in range(0, len(inputs), micro):
        x = inputs[s:s + micro].to(device)
        y = labels[s:s + micro].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(input_ids=x).logits
        loss = torch.nn.functional.cross_entropy(
            logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
        total += float(loss.item())
        count += int((y != -100).sum().item())
    model.train()
    return total / max(count, 1)


def save_encoder(mlm_model, base_name, out_dir, tokenizer):
    """BertModel with the adapted embeddings / encoder and the original pooler."""
    encoder = getattr(mlm_model, mlm_model.base_model_prefix)
    target = AutoModel.from_pretrained(base_name)
    result = target.load_state_dict(encoder.state_dict(), strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("pooler.")]
    unexpected = [k for k in result.unexpected_keys if "position_ids" not in k]
    assert not missing and not unexpected, (missing, unexpected)
    ref = encoder.embeddings.word_embeddings.weight.detach().cpu()
    assert torch.equal(target.embeddings.word_embeddings.weight.detach(), ref)
    out_dir.mkdir(parents=True, exist_ok=True)
    target.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return sorted(result.missing_keys)


# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="B1 domain-adaptive MLM")
    ap.add_argument("--model_name", default="bert-base-uncased")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="outputs/dapt/bert_dapt")
    ap.add_argument("--smoke_out_dir", default="outputs/dapt/smoke")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--mlm_prob", type=float, default=0.15)
    ap.add_argument("--holdout_every", type=int, default=100)
    ap.add_argument("--eval_blocks", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true",
                    help=f"{SMOKE_STEPS} updates, small evaluation, projected run time")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)
    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        log("WARNING: no GPU found - this run is meant for the L4.")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    log(f"B1 DAPT | torch {torch.__version__} | transformers {transformers.__version__} | {gpu} | "
        f"{'bf16' if use_bf16 else 'fp16'} autocast | smoke={args.smoke}")
    out_dir = Path(args.smoke_out_dir if args.smoke else args.out_dir)

    # --- corpus -----------------------------------------------------------
    t = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_docs, held_docs, stats = build_documents(Path(args.data_dir), args.holdout_every)
    original_max = tokenizer.model_max_length
    tokenizer.model_max_length = int(1e9)  # silences the length warning while packing
    train_blocks, n_tok_train = pack(train_docs, tokenizer, args.block)
    held_blocks, n_tok_held = pack(held_docs, tokenizer, args.block)
    tokenizer.model_max_length = original_max
    del train_docs, held_docs
    stats.update({"train_tokens": n_tok_train, "held_tokens": n_tok_held,
                  "train_blocks": int(len(train_blocks)), "held_blocks": int(len(held_blocks))})
    log(f"Corpus: {stats['review_sets']:,} review sets + {stats['catalog_items']:,} catalog items | "
        f"documents train {stats['train_docs']:,} / held-out {stats['held_docs']:,} "
        f"({stats['held_groups']:,} groups)")
    log(f"  tokens train {n_tok_train:,} / held-out {n_tok_held:,} | blocks of {args.block}: "
        f"train {len(train_blocks):,} / held-out {len(held_blocks):,} ({time.time() - t:.0f} s)")

    # fixed evaluation masks
    n_eval = min(SMOKE_EVAL_BLOCKS if args.smoke else args.eval_blocks, len(held_blocks))
    gen_eval = torch.Generator().manual_seed(SEED + 1)
    eval_ids = torch.from_numpy(held_blocks[:n_eval].astype(np.int64))
    eval_inputs, eval_labels = mask_batch(eval_ids, gen_eval, tokenizer, args.mlm_prob)

    # --- model ------------------------------------------------------------
    model = AutoModelForMaskedLM.from_pretrained(args.model_name).to(device)
    model.train()
    loss_before = heldout_loss(model, eval_inputs, eval_labels, device, amp_dtype)
    log(f"Held-out masked-LM loss of {args.model_name}: {loss_before:.4f} "
        f"(perplexity {np.exp(loss_before):.2f}, {n_eval:,} blocks, fixed masks)")

    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    per_update = args.micro_batch * args.accum
    steps_per_epoch = len(train_blocks) // per_update
    total_steps = steps_per_epoch * args.epochs
    if args.smoke:
        total_steps = min(total_steps, SMOKE_STEPS)
    warmup_steps = max(1, int(args.warmup * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16 and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=not use_bf16 and device.type == "cuda")
    log(f"Updates: {steps_per_epoch:,} per epoch x {args.epochs} epochs = "
        f"{steps_per_epoch * args.epochs:,} ({per_update} sequences each; this run: {total_steps:,}), "
        f"warm-up {warmup_steps:,}, lr {args.lr:g}")

    # --- training ---------------------------------------------------------
    gen = torch.Generator().manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    step, seen, done = 0, 0, False
    t_mark, seen_mark = None, 0
    run_loss = torch.zeros((), device=device)
    run_n = 0
    epoch_losses = []
    t_train = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_blocks))
        for u in range(steps_per_epoch):
            base = u * per_update
            for a in range(args.accum):
                sl = order[base + a * args.micro_batch: base + (a + 1) * args.micro_batch]
                ids = torch.from_numpy(train_blocks[sl].astype(np.int64))
                x, y = mask_batch(ids, gen, tokenizer, args.mlm_prob)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=device.type == "cuda"):
                    loss = model(input_ids=x, labels=y).loss
                scaler.scale(loss / args.accum).backward()
                run_loss += loss.detach()
                run_n += 1
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            seen += per_update
            if step == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_mark, seen_mark = time.time(), seen
            if step % args.log_every == 0 or step == total_steps or (args.smoke and step % 10 == 0):
                rate = (seen - seen_mark) / max(time.time() - t_mark, 1e-9) if t_mark else float("nan")
                eta = (total_steps - step) * per_update / rate / 60 if rate == rate and rate > 0 else float("nan")
                log(f"  epoch {epoch + 1} update {step:,}/{total_steps:,} | train loss "
                    f"{(run_loss / max(run_n, 1)).item():.4f} | lr {scheduler.get_last_lr()[0]:.2e} | "
                    f"{rate:.0f} seq/s | ETA {eta:.0f} min")
                run_loss.zero_()
                run_n = 0
            if step >= total_steps:
                done = True
                break
        if not args.smoke:
            ep_loss = heldout_loss(model, eval_inputs, eval_labels, device, amp_dtype)
            epoch_losses.append(ep_loss)
            log(f"Held-out masked-LM loss after epoch {epoch + 1}: {ep_loss:.4f} "
                f"(perplexity {np.exp(ep_loss):.2f}) | {(time.time() - t_train) / 60:.1f} min")
        if done:
            break

    rate = (seen - seen_mark) / max(time.time() - t_mark, 1e-9) if t_mark else float("nan")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0
    loss_after = epoch_losses[-1] if epoch_losses else heldout_loss(
        model, eval_inputs, eval_labels, device, amp_dtype)
    ratio = loss_after / loss_before
    log(f"\nHeld-out loss {loss_before:.4f} -> {loss_after:.4f} (ratio {ratio:.3f}) | "
        f"throughput {rate:.0f} seq/s | peak GPU memory {peak:.1f} GB")

    info = {"model_name": args.model_name, "smoke": args.smoke, "corpus": stats,
            "config": {k: v for k, v in vars(args).items()},
            "loss_before": loss_before, "loss_epochs": epoch_losses, "loss_after": loss_after,
            "ratio": ratio, "seq_per_s": rate, "peak_gb": peak, "updates": step}
    if args.smoke:
        full_seq = steps_per_epoch * per_update
        hours4 = 4 * full_seq / rate / 3600 if rate == rate and rate > 0 else float("nan")
        use_epochs = 4 if hours4 <= BUDGET_HOURS else 2
        info["projected_hours_4_epochs"] = hours4
        log(f"Projected time for 4 epochs: {hours4:.2f} h (+ ~1 min per evaluation) -> "
            f"pre-registered choice: --epochs {use_epochs}")
    else:
        g0 = ratio <= G0_RATIO
        info["g0_pass"] = g0
        log(f"[G0] held-out loss ratio {ratio:.3f} (needs <= {G0_RATIO}) -> {'PASS' if g0 else 'FAIL'}")

    missing = save_encoder(model, args.model_name, out_dir, tokenizer)
    log(f"Saved BertModel + tokenizer to {out_dir} (kept from {args.model_name}: {missing})")
    info["minutes"] = (time.time() - t_start) / 60.0
    with open(out_dir / "dapt_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log(f"Total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
