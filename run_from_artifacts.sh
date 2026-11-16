#!/usr/bin/env bash
# Rebuilds the final submission from the intermediate files of the external
# link in README.md (no model training, about 10 minutes).
#
# Unpack the archive in the repository root first, so that these files exist:
#   outputs/hybrid/raw_val.npz, outputs/hybrid/raw_test.npz
#   outputs/crossencoder/main/ce_val.npz, outputs/crossencoder/main/ce_test.npz
# The four provided data files are expected under ./data (or $DATA_DIR).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"

for f in "$OUTPUT_DIR/hybrid/raw_val.npz" "$OUTPUT_DIR/hybrid/raw_test.npz" \
         "$OUTPUT_DIR/crossencoder/main/ce_val.npz" "$OUTPUT_DIR/crossencoder/main/ce_test.npz" \
         "configs/bm25_best.json" "configs/hybrid_best.json"; do
    if [ ! -f "$f" ]; then
        echo "Missing file: $f (see 'Large artifacts' in README.md)" >&2
        exit 1
    fi
done

python scripts/stage8_memory.py
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax
