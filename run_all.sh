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

# Later stages (fine-tuning, fusion, reranking) are appended here.
