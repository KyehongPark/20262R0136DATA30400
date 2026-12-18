#!/usr/bin/env bash
# K7 phase 2, only after G2 PASS: score the TEST candidates with k7 (both views),
# full Stage 8 and Stage 9 into outputs/final_k7/ (never outputs/final/).
#
#   nohup bash scripts/run_k7_phase2.sh > outputs/logs/k7_phase2.log 2>&1 &
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
EB="${EB:-128}"
LOG="$OUTPUT_DIR/logs"
R2="--hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2"
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

python - <<'PY'
import json, os, sys
out = os.environ.get("OUTPUT_DIR", "./outputs")
g2 = json.load(open(os.path.join(out, "k7_gate_g2.json")))
sys.exit(0 if g2.get("pass") else "G2 did not pass: phase 2 must not run.")
PY
read -r _ CE_RUN CE_RUNS CE_HOW < <(grep '^CE_SPEC ' "$LOG/k7_gate_g1.log")
# everything that could otherwise fail only after the ~12 h of scoring
python scripts/k7_phase2_precheck.py 2>&1 | tee "$LOG/k7_phase2_precheck.log"
stamp "precheck ok: $CE_RUN = $CE_HOW of $CE_RUNS"

stamp "1/4 test scoring (head view)"
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100 \
    --model_run k7 --splits test --bf16 --eval_batch "$EB" $R2 2>&1 | tee "$LOG/stage6_k7r2n100_test.log"
stamp "1/4 test scoring (tail view)"
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100_tail \
    --model_run k7 --review_view tail --splits test --bf16 --eval_batch "$EB" $R2 \
    2>&1 | tee "$LOG/stage6_k7r2n100_tail_test.log"

stamp "2/4 combined scores ($CE_HOW of $CE_RUNS) -> $CE_RUN"
python scripts/ce_average_runs.py --runs "$CE_RUNS" --out_run "$CE_RUN" --how "$CE_HOW" \
    --splits val,test 2>&1 | tee "$LOG/ce_average_${CE_RUN}.log"

stamp "3/4 Stage 8 (full) -> memory_k7"
python scripts/stage8_memory.py --rerank_n 100 $R2 --ce_run "$CE_RUN" --tag memory_k7 \
    --syn_task syn_memory_v1 --time_feats 2>&1 | tee "$LOG/stage8_k7.log"
# the validation part must equal the gate run exactly
python scripts/compare_val_grids.py --a memory_k7_val --b memory_k7 2>&1 | tee "$LOG/compare_k7_val_vs_full.log"
python scripts/compare_val_grids.py --a memory_s1k5r2n100_m5 --b memory_k7 2>&1 | tee "$LOG/compare_k7.log"

stamp "4/4 Stage 9 -> outputs/final_k7/"
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_k7 --hybrid_tag hybrid3r2 --out_name final_k7 2>&1 | tee "$LOG/stage9_k7.log"
stamp "K7 phase 2 done. Submit outputs/final_k7/2022320112_final.csv to Kaggle once; adopt only if public >= 0.86343."
