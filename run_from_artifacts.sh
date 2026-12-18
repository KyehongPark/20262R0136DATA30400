#!/usr/bin/env bash
# Rebuilds the submission files from the intermediate files of the external
# link in README.md (no model training, about 30 minutes on CPU or GPU).
#
# Unpack both archives in the repository root first (artifacts_k6.tar.gz and
# artifacts_k7_addon.tar.gz), so that these files exist:
#   outputs/hybrid3r2/raw_val.npz, outputs/hybrid3r2/raw_test.npz
#   outputs/crossencoder/k5r2n100/ce_val.npz, outputs/crossencoder/k5r2n100/ce_test.npz
#   outputs/crossencoder/k5r2n100_tail/ce_val.npz, outputs/crossencoder/k5r2n100_tail/ce_test.npz
#   outputs/crossencoder/k7r2n100/ce_val.npz, outputs/crossencoder/k7r2n100/ce_test.npz
#   outputs/crossencoder/k7r2n100_tail/ce_val.npz, outputs/crossencoder/k7r2n100_tail/ce_test.npz
# The four provided data files are expected under ./data (or $DATA_DIR).
# The GPT-4o mini logs under llm_logs/ are part of the repository; no API call
# is made here.
#
# Writes outputs/final/<STUDENT_ID>_final.csv (final system, K7, Kaggle 0.87249),
# outputs/final_e1k7/<STUDENT_ID>_final.csv (second Kaggle selection: K7 with a
# reranker ensemble) and outputs/final_k6/<STUDENT_ID>_final.csv (previous final
# system, K6, Kaggle 0.86343).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"

missing=0
for f in "$OUTPUT_DIR/hybrid3r2/raw_val.npz" "$OUTPUT_DIR/hybrid3r2/raw_test.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100/ce_test.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100_tail/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100_tail/ce_test.npz" \
         "$OUTPUT_DIR/crossencoder/k7r2n100/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k7r2n100/ce_test.npz" \
         "$OUTPUT_DIR/crossencoder/k7r2n100_tail/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k7r2n100_tail/ce_test.npz" \
         "configs/bm25_best.json" "configs/hybrid3r2_best.json" \
         "configs/postprocess_best.json" "llm_logs/ledger.jsonl"; do
    if [ ! -f "$f" ]; then
        echo "Missing file: $f (see 'Large artifacts' in README.md)" >&2
        missing=1
    fi
done
[ "$missing" = "0" ] || exit 1

python scripts/stage10_audit_llm.py

# Previous final system (K6): cross-encoder k5 (domain-adapted start, B1) on the
# fusion top-100, mean of its two review views. Stage 9 runs right after its
# Stage 8, because every Stage 8 run rewrites the shared files under
# outputs/submissions/ that Stage 9 compares against.
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail --out_run k5r2n100_tta
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5r2n100_tta --tag memory_s1k5r2n100_m5 \
    --syn_task syn_memory_v1 --time_feats
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_s1k5r2n100_m5 --hybrid_tag hybrid3r2 --out_name final_k6

# Final system (K7): k5 and the DeBERTa-v3 cross-encoder k7, two review views
# each; every run is divided by the spread of its validation logits before the
# four are averaged (--how scaled). Then Stage 8 with the review-date features
# (M5) and Stage 9: the submitted file.
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail,k7r2n100,k7r2n100_tail \
    --out_run k5k7r2n100 --how scaled
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5k7r2n100 --tag memory_k7 \
    --syn_task syn_memory_v1 --time_feats
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_k7 --hybrid_tag hybrid3r2

# Second submission selected on Kaggle (E1-K7): the same final features, scored
# by an ensemble of rerankers (linear and mlp16, 10 repeats each, logits
# averaged), then the same Stage 9 -> outputs/final_e1k7/. Stage 8 runs once
# more only to store the reranker inputs (--dump_feats); its scores equal
# memory_k7. About 10 minutes.
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5k7r2n100 --tag memory_k7dump \
    --syn_task syn_memory_v1 --time_feats --dump_feats
python scripts/e1_ensemble.py --dump_tag memory_k7dump --ref_tag memory_k7 --out_prefix e1k7 \
    --no_lgb --min_gain 0.0
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag e1k7_e1 --hybrid_tag hybrid3r2 --out_name final_e1k7
