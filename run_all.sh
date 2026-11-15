#!/usr/bin/env bash
# Reproduces the whole pipeline from the raw data files to the submission CSV.
# Usage: bash run_all.sh        (data files are expected under ./data)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"

# Stage 0: data checks, EDA, validation split, random-baseline sanity check
python scripts/stage0_setup.py

# Stage 1: BM25 with the tuned config stored in configs/bm25_best.json
# (the config was produced by: python scripts/stage1_bm25.py --mode tune)
python scripts/stage1_bm25.py --mode run

# Stage 2: zero-shot dense retrieval (bert-base-uncased) with the config
# stored in configs/dense_zs_best.json
# (produced by: python scripts/stage2_dense_zeroshot.py --mode tune)
python scripts/stage2_dense_zeroshot.py --mode run

# Stage 3: fine-tune the bi-encoder (InfoNCE, in-batch + BM25 hard negatives).
# Needs outputs/bm25/train_top100.npz from Stage 1.
python scripts/stage3_biencoder.py --run_name main --save_model

# Stage 4: hybrid candidates (BM25 + bi-encoder), score fusion and the
# listwise feature reranker. Needs the Stage 1 config and Stage 3 embeddings.
python scripts/stage4_hybrid.py --dense_run main

# Stage 5: category classifiers (reviews -> category, metadata -> category) and
# category-agreement features for the reranker. Needs the Stage 4 candidates.
python scripts/stage5_category.py --dense_run main

# Stage 6: BERT cross-encoder trained with a listwise loss, scores the fused
# top-30 candidates, then combined with the Stage 4 signals.
python scripts/stage6_crossencoder.py --mode all

# Deeper reranking (top-50) with the same model; only the new candidates are scored.
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50
python scripts/stage6_crossencoder.py --mode fuse --rerank_n 50 --out_suffix _n50

# Stage 7 is analysis only and not needed for the submission:
#   python scripts/stage7_diagnose.py

# Stage 8: training reviews as a k-NN memory; memory features for the reranker.
# Needs the Stage 4 candidates and the top-50 cross-encoder scores.
python scripts/stage8_memory.py

# Later stages are appended here.
