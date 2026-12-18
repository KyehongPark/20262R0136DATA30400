#!/usr/bin/env bash
# K7 phase 1 (rules fixed before the run, README Stage 6): train a cross-encoder from
# microsoft/deberta-v3-base (k5 recipe, bf16), score the VALIDATION candidates
# only, and read the two validation gates. No test query is scored here.
#
#   nohup bash scripts/run_k7_phase1.sh > outputs/logs/k7_phase1.log 2>&1 &
#
# Optional overrides (after the smoke run): MB (micro-batch, default 1),
# ACC (accumulation, default 16; keep MB * ACC = 16), EB (inference batch, default 128).
# The submitted run used MB=1 ACC=16 (MB=2 ran out of memory on a 24 GB L4).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
MB="${MB:-1}"; ACC="${ACC:-16}"; EB="${EB:-128}"
LOG="$OUTPUT_DIR/logs"; mkdir -p "$LOG"
R2="--hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2"
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

if [ $((MB * ACC)) -ne 16 ]; then echo "MB * ACC must be 16 (k5 recipe)"; exit 2; fi

# ---- 0. preflight: every input must already exist --------------------------
missing=0
for f in "$DATA_DIR/catalog.json" "$DATA_DIR/train_gold.json" "$DATA_DIR/test_queries.json" \
         "$OUTPUT_DIR/bm25/train_top100.npz" \
         "$OUTPUT_DIR/biencoder/main/train_top100.npz" \
         "$OUTPUT_DIR/biencoder/contriever/train_top100.npz" \
         "$OUTPUT_DIR/hybrid3/raw_val.npz" "$OUTPUT_DIR/hybrid3/raw_test.npz" \
         "$OUTPUT_DIR/hybrid3r2/raw_val.npz" "$OUTPUT_DIR/hybrid3r2/raw_test.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100/ce_val.npz" \
         "$OUTPUT_DIR/crossencoder/k5r2n100_tail/ce_val.npz" \
         "$OUTPUT_DIR/memory_s1k5r2n100_m5/scores_val_mem.npz" \
         "$OUTPUT_DIR/memory_s1k5r2n100_m5/metrics.json" \
         configs/hybrid3_best.json configs/hybrid3r2_best.json configs/bm25_best.json \
         llm_logs/syn_memory_v1; do
  if [ ! -e "$f" ]; then echo "MISSING: $f"; missing=1; fi
done
python -c "import sentencepiece, google.protobuf" 2>/dev/null \
  || { echo "MISSING: pip install sentencepiece protobuf"; missing=1; }
if [ "$missing" -ne 0 ]; then echo "Preflight failed: nothing was run."; exit 2; fi
stamp "preflight ok (MB=$MB ACC=$ACC EB=$EB)"

# ---- 1. training with the epoch-1 stop rule (exit code 3) -------------------
stamp "1/5 training k7"
set +e
python scripts/stage6_crossencoder.py --mode train --run_name k7 \
    --model_name microsoft/deberta-v3-base --hybrid_tag hybrid3 --dense_run2 contriever \
    --group_size 16 --q_max_len 320 --micro_batch "$MB" --accum "$ACC" --bf16 \
    --eval_batch "$EB" --min_monitor_r10 0.70 2>&1 | tee "$LOG/stage6_k7_train.log"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" -eq 3 ]; then
  stamp "K7 STOP: epoch-1 monitor below 0.70 (pre-registered). Nothing else runs."; exit 0
elif [ "$rc" -ne 0 ]; then
  stamp "training failed (exit $rc), see $LOG/stage6_k7_train.log"; exit "$rc"
fi

# ---- 2. validation scoring only, both review views, fusion top-100 ----------
stamp "2/5 validation scoring (head view)"
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100 \
    --model_run k7 --splits val --bf16 --eval_batch "$EB" $R2 2>&1 | tee "$LOG/stage6_k7r2n100_val.log"
stamp "2/5 validation scoring (tail view)"
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100_tail \
    --model_run k7 --review_view tail --splits val --bf16 --eval_batch "$EB" $R2 \
    2>&1 | tee "$LOG/stage6_k7r2n100_tail_val.log"

# ---- 3. G1: ADD / REPLACE / STOP on the base+ce reranker --------------------
stamp "3/5 G1 ce_view_eval"
python scripts/ce_view_eval.py --base_runs k5r2n100,k5r2n100_tail \
    --new_runs k7r2n100,k7r2n100_tail --how scaled --rerank_n 100 $R2 \
    2>&1 | tee "$LOG/ce_view_eval_k7.log"
set +e
python scripts/k7_gate.py --step g1 2>&1 | tee "$LOG/k7_gate_g1.log"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" -eq 10 ]; then stamp "K7 STOP at G1. Nothing else runs."; exit 0; fi
if [ "$rc" -ne 0 ]; then stamp "G1 script failed (exit $rc)"; exit "$rc"; fi
read -r _ CE_RUN CE_RUNS CE_HOW < <(grep '^CE_SPEC ' "$LOG/k7_gate_g1.log")

# ---- 4. combined validation scores + validation-only Stage 8 ----------------
stamp "4/5 Stage 8 (validation only) with --ce_run $CE_RUN"
python scripts/ce_average_runs.py --runs "$CE_RUNS" --out_run "$CE_RUN" --how "$CE_HOW" \
    --splits val 2>&1 | tee "$LOG/ce_average_${CE_RUN}_val.log"
python scripts/stage8_memory.py --rerank_n 100 $R2 --ce_run "$CE_RUN" --tag memory_k7_val \
    --syn_task syn_memory_v1 --time_feats --val_only 2>&1 | tee "$LOG/stage8_k7_val.log"
python scripts/compare_val_grids.py --a memory_s1k5r2n100_m5 --b memory_k7_val \
    2>&1 | tee "$LOG/compare_k7_val.log"

# ---- 5. G2 -------------------------------------------------------------------
stamp "5/5 G2"
set +e
python scripts/k7_gate.py --step g2 --b_tag memory_k7_val 2>&1 | tee "$LOG/k7_gate_g2.log"
rc=${PIPESTATUS[0]}
set -e
if [ "$rc" -eq 0 ]; then stamp "K7 phase 1 done: G2 PASS. Next: scripts/run_k7_phase2.sh"
elif [ "$rc" -eq 10 ]; then stamp "K7 phase 1 done: G2 STOP. final_k6 stays."
else stamp "G2 script failed (exit $rc)"; exit "$rc"; fi
