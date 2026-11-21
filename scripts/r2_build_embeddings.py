#!/usr/bin/env python
"""R2, step 2a: query embeddings from two review views, as new Stage 3 runs.

For each fine-tuned bi-encoder and every query (the 20,000 queries of
train_gold.json and the 19,858 test queries), the stored embedding of the
default view (first words of each review) is averaged with an embedding of
the tail view (reverse review order, last words of each review) and
L2-normalized, exactly as in scripts/r2_query_views_probe.py. The result is
written as a new run folder that Stage 4 reads like any other:

    outputs/biencoder/<run>_r2/embeddings/items.f16.npy           (copied unchanged)
    outputs/biencoder/<run>_r2/embeddings/train_queries.f16.npy   (two views)
    outputs/biencoder/<run>_r2/embeddings/test_queries.f16.npy    (two views)

No model is trained. Only the validation rows of train_queries are used by
Stage 4; the other rows are written so the file means the same for every row.

Check printed per run: the new validation tail embeddings agree with those
saved by the probe (cosine ~1).

Usage (from the repository root):
    python scripts/r2_build_embeddings.py
    python scripts/stage4_hybrid.py --dense_run main_r2 --dense_run2 contriever_r2 --tag hybrid3r2
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.r2_query_views_probe import view_texts  # noqa: E402
from src import config  # noqa: E402
from src.biencoder import QUERY_SIDE, embed_texts, load_biencoder  # noqa: E402
from src.data import load_test, load_train, make_split  # noqa: E402
from src.dense import get_device, l2_normalize  # noqa: E402


def log(message: str = "") -> None:
    print(message, flush=True)


def two_views(head: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """Normalized mean of the (float16-stored) head and tail embeddings."""
    tail = tail.astype(np.float16).astype(np.float32)
    return l2_normalize(l2_normalize(head) + l2_normalize(tail))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="main,contriever")
    parser.add_argument("--suffix", default="_r2")
    parser.add_argument("--batch_tokens", type=int, default=65536)
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()
    config.set_seed()
    t_start = time.time()
    device = get_device()
    base_out = config.OUTPUT_DIR
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    train = load_train(data_dir)
    test = load_test(data_dir)
    _, val_pos = make_split(len(train))

    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        src_dir = base_out / "biencoder" / run
        out_dir = base_out / "biencoder" / (run + args.suffix) / "embeddings"
        out_dir.mkdir(parents=True, exist_ok=True)
        model, tokenizer, meta = load_biencoder(src_dir / "model", device)
        q_max = int(meta.get("q_max_len", 256))
        batch = max(1, args.batch_tokens // q_max)
        fp16 = device.type == "cuda"
        tails = {}
        for name, instances in (("train_queries", train), ("test_queries", test)):
            tails[name] = embed_texts(model, tokenizer, view_texts(instances, q_max, "tail"),
                                      q_max, batch, QUERY_SIDE, device, fp16=fp16,
                                      desc="{} {} tail".format(run, name.split("_")[0]))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        probe_path = src_dir / "embeddings_tail" / "val_queries.f16.npy"
        if probe_path.exists():
            probe = np.load(probe_path).astype(np.float32)
            cos = (l2_normalize(probe) * l2_normalize(tails["train_queries"][val_pos])).sum(axis=1)
            log("  {}: validation tail embeddings vs the probe: cosine min {:.5f} mean {:.5f}".format(
                run, float(cos.min()), float(cos.mean())))
        for name in ("train_queries", "test_queries"):
            head = np.load(src_dir / "embeddings" / "{}.f16.npy".format(name)).astype(np.float32)
            assert head.shape == tails[name].shape, (name, head.shape, tails[name].shape)
            np.save(out_dir / "{}.f16.npy".format(name),
                    two_views(head, tails[name]).astype(np.float16))
        shutil.copyfile(src_dir / "embeddings" / "items.f16.npy", out_dir / "items.f16.npy")
        with (out_dir.parent / "r2_source.json").open("w", encoding="utf-8") as f:
            json.dump({"source_run": run, "query_embedding": "L2-normalized mean of the head "
                       "and tail review views", "q_max_len": q_max,
                       "items": "copied from the source run"}, f, indent=2)
        log("  {} -> {}".format(run, out_dir))
    log("Done in {:.1f} min".format((time.time() - t_start) / 60.0))


if __name__ == "__main__":
    main()
