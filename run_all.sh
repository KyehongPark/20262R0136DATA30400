#!/usr/bin/env bash
# Reproduces the final submission from the raw data files.
#
#   bash run_all.sh                    # final system only
#   RUN_ABLATIONS=1 bash run_all.sh    # also the baselines / ablations of the README table
#
# The four provided data files are expected under ./data (or $DATA_DIR).
# Result: outputs/final/<STUDENT_ID>_final.csv
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
RUN_ABLATIONS="${RUN_ABLATIONS:-0}"

# Stage 0: data checks, EDA, validation split, random-baseline sanity check
python scripts/stage0_setup.py

# Stage 1: BM25 with the tuned config stored in configs/bm25_best.json
# (the config was produced by: python scripts/stage1_bm25.py --mode tune)
python scripts/stage1_bm25.py --mode run

# Stage 2 (baseline only): zero-shot dense retrieval with bert-base-uncased
if [ "$RUN_ABLATIONS" = "1" ]; then
    python scripts/stage2_dense_zeroshot.py --mode run
fi

# Stage 3: fine-tune the bi-encoder (InfoNCE, in-batch + BM25 hard negatives).
# Needs outputs/bm25/train_top100.npz from Stage 1.
python scripts/stage3_biencoder.py --run_name main --save_model

# Stage 4: hybrid candidates (BM25 + bi-encoder), score fusion and the
# listwise feature reranker. Writes configs/hybrid_best.json.
python scripts/stage4_hybrid.py --dense_run main

# Stage 5 (ablation only): category classifiers and category features
if [ "$RUN_ABLATIONS" = "1" ]; then
    python scripts/stage5_category.py --dense_run main
fi

# Stage 6: BERT cross-encoder trained with a listwise loss; it scores the fused
# top-50 candidates of every validation and test query.
python scripts/stage6_crossencoder.py --mode train
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50

# Stage 6 / 7 (ablation and analysis only): cross-encoder fusion results and
# the test-set diagnostics. Neither changes the final submission.
if [ "$RUN_ABLATIONS" = "1" ]; then
    python scripts/stage6_crossencoder.py --mode fuse --rerank_n 50 --out_suffix _n50
    python scripts/stage7_diagnose.py \
        --system_npz "$OUTPUT_DIR/crossencoder/main/ranked_ce_rerank_n50.npz"
fi

# Stage 8: training reviews as a k-NN memory; memory features for the reranker.
python scripts/stage8_memory.py

# Stage 9: final submission file with the one-to-one correction (inverted softmax,
# parameters in configs/postprocess_best.json from scripts/tune_postprocess.py).
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax
