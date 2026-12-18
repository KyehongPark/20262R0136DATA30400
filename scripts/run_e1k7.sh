#!/usr/bin/env bash
# Second Kaggle submission: reranker ensemble on the final system (K7).
# Rules fixed before the run (README, Stage 8):
#   - the re-run Stage 8 grid equals memory_k7 (+0 / -0), and the re-fit
#     reference reranker reproduces it (top-10 hit differs on 0 queries);
#   - E1 = linear + mlp16 rerankers, 10 repeats each, logits averaged, passes if
#     its validation Recall@10 (averaged out-of-fold scores) is at least that of
#     K7 (0.8265), it gains more queries than it loses, and neither the seen nor
#     the unseen half drops by more than 0.5 points.
# Only then Stage 9 writes outputs/final_e1k7/. CPU is enough (about 30-40 min);
# run it on the instance of the submitted K7 run so that the fits match.
#
#   nohup bash scripts/run_e1k7.sh > outputs/logs/e1k7.log 2>&1 &
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=42
export DATA_DIR="${DATA_DIR:-./data}"
export OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
LOG="$OUTPUT_DIR/logs"; mkdir -p "$LOG"
R2="--hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2"
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

for f in "$OUTPUT_DIR/memory_k7/scores_val_mem.npz" "$OUTPUT_DIR/crossencoder/k5k7r2n100/ce_test.npz"; do
    [ -f "$f" ] || { echo "missing $f: run the K7 pipeline first" >&2; exit 1; }
done

stamp "1/4 Stage 8 again with --dump_feats (tag memory_k7dump)"
python scripts/stage8_memory.py --rerank_n 100 $R2 --ce_run k5k7r2n100 --tag memory_k7dump \
    --syn_task syn_memory_v1 --time_feats --dump_feats 2>&1 | tee "$LOG/stage8_k7dump.log"

stamp "2/4 the grid must equal memory_k7"
python scripts/compare_val_grids.py --a memory_k7 --b memory_k7dump 2>&1 | tee "$LOG/compare_k7_dump.log"
if ! grep -E "^all " "$LOG/compare_k7_dump.log" | grep -q -- "+0/-0"; then
    stamp "STOP: memory_k7dump differs from memory_k7. Nothing is written."; exit 0
fi

stamp "3/4 reranker ensemble"
python scripts/e1_ensemble.py --dump_tag memory_k7dump --ref_tag memory_k7 --out_prefix e1k7 \
    --no_lgb --min_gain 0.0 2>&1 | tee "$LOG/e1k7_ensemble.log"
if ! grep -q "top-10 hit differs on 0 queries" "$LOG/e1k7_ensemble.log"; then
    stamp "STOP: the re-fit reference does not reproduce memory_k7. Nothing is written."; exit 0
fi
if ! grep -q "E1 gate: PASS" "$LOG/e1k7_ensemble.log"; then
    stamp "STOP: E1 does not pass. The second Kaggle selection stays K6."; exit 0
fi

stamp "4/4 Stage 9 -> outputs/final_e1k7/"
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag e1k7_e1 --hybrid_tag hybrid3r2 --out_name final_e1k7 2>&1 | tee "$LOG/stage9_e1k7.log"
stamp "done: outputs/final_e1k7/ (do not submit before the code is pushed)"
