#!/usr/bin/env bash
# Rebuilds the final submission from the intermediate files of the external
# link in README.md (no model training, about 10 minutes).
#
# Unpack the archive in the repository root first, so that these files exist:
#   outputs/hybrid3r2/raw_val.npz, outputs/hybrid3r2/raw_test.npz
#   outputs/crossencoder/k5r2n100/ce_val.npz, outputs/crossencoder/k5r2n100/ce_test.npz
#   outputs/crossencoder/k5r2n100_tail/ce_val.npz, outputs/crossencoder/k5r2n100_tail/ce_test.npz
# The four provided data files are expected under ./data (or $DATA_DIR).
# The GPT-4o mini logs under llm_logs/ are part of the repository; no API call
# is made here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"

for f in "$OUTPUT_DIR/hybrid3r2/raw_val.npz" "$OUTPUT_DIR/hybrid3r2/raw_test.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100/ce_test.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100_tail/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100_tail/ce_test.npz" \
         "configs/bm25_best.json" "configs/hybrid3r2_best.json" \
         "configs/postprocess_best.json" "llm_logs/ledger.jsonl"; do
    if [ ! -f "$f" ]; then
        echo "Missing file: $f (see 'Large artifacts' in README.md)" >&2
        exit 1
    fi
done

python scripts/stage10_audit_llm.py
# cross-encoder k5 (domain-adapted start, B1) on the fusion top-100 (K6):
# average of its two review views
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail --out_run k5r2n100_tta
# Stage 8 with the review-date features (M5) and Stage 9: the submitted file
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5r2n100_tta --tag memory_s1k5r2n100_m5 \
    --syn_task syn_memory_v1 --time_feats
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_s1k5r2n100_m5 --hybrid_tag hybrid3r2
