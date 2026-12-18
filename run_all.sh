#!/usr/bin/env bash
# Reproduces the final submission from the raw data files.
#
#   bash run_all.sh                    # final system only
#   RUN_ABLATIONS=1 bash run_all.sh    # also the baselines / ablations of the README table
#
# The four provided data files are expected under ./data (or $DATA_DIR).
# Result: outputs/final/<STUDENT_ID>_final.csv (final system, K7),
# outputs/final_e1k7/<STUDENT_ID>_final.csv (second Kaggle selection: K7 with a
# reranker ensemble) and outputs/final_k6/<STUDENT_ID>_final.csv (previous final
# system, K6).
# The whole run takes about 27.5 hours on one NVIDIA L4 (24 GB), 18 of them for
# the second cross-encoder (K7: about 5 h of training and 13 h of scoring).
# run_from_artifacts.sh rebuilds the three files from the stored intermediate
# files in about 30 minutes.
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

# Stage 3: fine-tune the two bi-encoders (InfoNCE, in-batch + BM25 hard negatives).
# Needs outputs/bm25/train_top100.npz from Stage 1.
python scripts/stage3_biencoder.py --run_name main --save_model
python scripts/stage3_biencoder.py --run_name contriever --save_model \
    --model_name facebook/contriever-msmarco --no_side_token_type

# Stage 4: hybrid candidates, score fusion and the listwise feature reranker.
# The first run (BM25 + BERT bi-encoder) is an ablation row; the final system
# uses the second run, which adds the contriever bi-encoder as a third retriever.
# Writes configs/hybrid_best.json and configs/hybrid3_best.json.
python scripts/stage4_hybrid.py --dense_run main
python scripts/stage4_hybrid.py --dense_run main --dense_run2 contriever --tag hybrid3
# R2: both bi-encoders also read a second view of each review set (reverse
# order, the last words of every review); the query embedding is the
# normalized mean of the two views (new runs main_r2 / contriever_r2, item
# embeddings unchanged). The final candidates (hybrid3r2) are built from them;
# writes configs/hybrid3r2_best.json.
python scripts/r2_build_embeddings.py
python scripts/stage4_hybrid.py --dense_run main_r2 --dense_run2 contriever_r2 --tag hybrid3r2

# Stage 5 (ablation only): category classifiers and category features
if [ "$RUN_ABLATIONS" = "1" ]; then
    python scripts/stage5_category.py --dense_run main
fi

# Stage 6: BERT cross-encoder trained with a listwise loss on the candidates
# of the three-retriever system (1 positive + 15 hard negatives per query,
# 320 review tokens); it scores the top-50 candidates of the fusion.
# B1: bert-base-uncased is first adapted to the task text with masked-LM
# training (every review of train_gold.json and test_queries.json and the
# catalog text; no label is used), and the cross-encoder k5 starts from that
# checkpoint instead of bert-base-uncased (about 70 min on one L4).
python scripts/b1_dapt_mlm.py --data_dir "$DATA_DIR" --out_dir "$OUTPUT_DIR/dapt/bert_dapt"
python scripts/stage6_crossencoder.py --mode train --run_name k5 \
    --model_name "$OUTPUT_DIR/dapt/bert_dapt" --hybrid_tag hybrid3 --dense_run2 contriever \
    --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8
# It scores the top-50 of the final candidates (hybrid3r2) twice. K2: the same
# cross-encoder also reads the second view of each review set (reverse order,
# the last words of every review instead of the first); the two scores are
# averaged (raw logits, same model).
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k5r2 \
    --model_run k5 --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k5r2_tail \
    --model_run k5 --review_view tail --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
# K6: the cross-encoder also scores ranks 51-100 of the same candidates. The
# top-50 scores above are copied (--reuse_run), so every pair is scored once,
# in the same batches as in the submitted run.
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k5r2n100 \
    --model_run k5 --reuse_run k5r2 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k5r2n100_tail \
    --model_run k5 --review_view tail --reuse_run k5r2_tail --hybrid_tag hybrid3r2 \
    --dense_run main_r2 --dense_run2 contriever_r2
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail --out_run k5r2n100_tta

# K7: a second cross-encoder, trained with the same listwise recipe from
# microsoft/deberta-v3-base (no domain adaptation). DeBERTa-v3 overflows in
# fp16, so it trains and scores under bf16 autocast; one list per micro-batch
# with 16 accumulation steps keeps the 16 lists per update of k5 within 24 GB.
python scripts/stage6_crossencoder.py --mode train --run_name k7 \
    --model_name microsoft/deberta-v3-base --hybrid_tag hybrid3 --dense_run2 contriever \
    --group_size 16 --q_max_len 320 --micro_batch 1 --accum 16 --bf16 --eval_batch 128
# k7 scores the same fusion top-100 in both review views.
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100 \
    --model_run k7 --bf16 --eval_batch 128 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100_tail \
    --model_run k7 --review_view tail --bf16 --eval_batch 128 --hybrid_tag hybrid3r2 \
    --dense_run main_r2 --dense_run2 contriever_r2
# The cross-encoder feature of the final system is the mean of four logits
# (two models x two views). The two models score on different scales, so each
# run is first divided by the spread of its validation logits (--how scaled).
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail,k7r2n100,k7r2n100_tail \
    --out_run k5k7r2n100 --how scaled

# Stage 10: synthetic memory texts written by GPT-4o mini from product metadata.
# NO API CALL HAPPENS HERE. The texts were generated once (801 of the 1,000
# allowed calls) with scripts/stage10_generate_syn.py, and every prompt and output
# is committed under llm_logs/. This step only re-checks those logs offline
# (call count, model, and that every prompt is rebuilt exactly from catalog
# metadata); it stops the pipeline if a check fails.
if [ ! -d llm_logs/syn_memory_v1/calls ]; then
    echo "Missing llm_logs/syn_memory_v1/calls (committed GPT-4o mini logs)." >&2
    exit 1
fi
python scripts/stage10_audit_llm.py

# Ablations and analysis only (none of these changes the final submission):
# the cross-encoder from bert-base-uncased (K1) and the systems built on it,
# the first cross-encoder (7 negatives, two retrievers) and its results, memory
# features of the earlier systems, the test-set diagnostics and the analysis of
# the post-processing step.
if [ "$RUN_ABLATIONS" = "1" ]; then
    # K1: the same cross-encoder recipe from bert-base-uncased (earlier final
    # systems), scored in the two review views on the final candidates
    python scripts/stage6_crossencoder.py --mode train --run_name k1 --hybrid_tag hybrid3 \
        --dense_run2 contriever --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1r2 \
        --model_run k1 --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1r2_tail \
        --model_run k1 --review_view tail --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2
    python scripts/ce_average_runs.py --runs k1r2,k1r2_tail --out_run k1r2_tta
    # B1 check on validation: k5 (domain-adapted start) against k1
    python scripts/ce_view_eval.py --base_runs k1r2,k1r2_tail --new_runs k5r2,k5r2_tail \
        --how scaled --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
    python scripts/stage6_crossencoder.py --mode train
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50
    python scripts/stage6_crossencoder.py --mode fuse --rerank_n 50 --out_suffix _n50
    python scripts/stage7_diagnose.py \
        --system_npz "$OUTPUT_DIR/crossencoder/main/ranked_ce_rerank_n50.npz"
    python scripts/stage8_memory.py
    python scripts/tune_postprocess.py
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name r1 \
        --model_run main --hybrid_tag hybrid3 --dense_run2 contriever
    # the retrained cross-encoder on the one-view candidates (hybrid3); scores of
    # pairs shared with hybrid3r2 are copied, only the other pairs are scored
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1 \
        --hybrid_tag hybrid3 --dense_run2 contriever --reuse_run k1r2
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1_tail \
        --model_run k1 --review_view tail --hybrid_tag hybrid3 --dense_run2 contriever \
        --reuse_run k1r2_tail
    python scripts/ce_average_runs.py --runs k1,k1_tail --out_run k1_tta
    python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
        --ce_run r1 --tag memory3
    # retrained cross-encoder + memory, without the synthetic memory (Kaggle 0.79726)
    python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
        --ce_run k1 --tag memory_k1
    python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
        --memory_tag memory_k1 --hybrid_tag hybrid3 --out_name final_k1
    # synthetic memory with the single-view cross-encoder (Kaggle 0.80279)
    python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
        --ce_run k1 --tag memory_s1 --syn_task syn_memory_v1
    python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
        --memory_tag memory_s1 --hybrid_tag hybrid3 --out_name final_s1
    # two cross-encoder views on the one-view candidates (Kaggle 0.80561)
    python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
        --ce_run k1_tta --tag memory_s1k2 --syn_task syn_memory_v1
    python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
        --memory_tag memory_s1k2 --hybrid_tag hybrid3 --out_name final_s1k2
    # K2 check on validation (head view alone vs the average of the two views)
    python scripts/ce_view_eval.py --base_runs k1 --new_runs k1_tail
    # R2 check on validation (one vs two query views for the bi-encoders)
    python scripts/r2_query_views_probe.py
    # two query views, without the review-date features (Kaggle 0.80753)
    python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2 --ce_run k1r2_tta --tag memory_s1k2r2 --syn_task syn_memory_v1
    python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
        --memory_tag memory_s1k2r2 --hybrid_tag hybrid3r2 --out_name final_s1k2r2
    # M4: exact 5-vs-5 null of the text memory against the submission above
    # (diagnostic only, writes no submission), then D2: do review dates and
    # ratings separate a product from its look-alikes? (training labels only)
    python scripts/m4_memory_route.py --no_write \
        --final_csv "$OUTPUT_DIR/final_s1k2r2/2022320112_final.csv"
    python scripts/d2_review_meta_probe.py
    # M5 review-date features with the K1 cross-encoder (Kaggle 0.85063); runs
    # before the final Stage 8 below, which then rewrites the Stage 8 submissions
    python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2 --ce_run k1r2_tta --tag memory_s1k2r2_m5 \
        --syn_task syn_memory_v1 --time_feats
    python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
        --memory_tag memory_s1k2r2_m5 --hybrid_tag hybrid3r2 --out_name final_m5
    # B1 system: the same cross-encoder on the top-50 only (Kaggle 0.85829)
    python scripts/ce_average_runs.py --runs k5r2,k5r2_tail --out_run k5r2_tta
    python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2 --ce_run k5r2_tta --tag memory_s1k5r2_m5 \
        --syn_task syn_memory_v1 --time_feats
    python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
        --memory_tag memory_s1k5r2_m5 --hybrid_tag hybrid3r2 --out_name final_b1
    # M6: stored review sets ranked by text and dates together, on the B1 system
    # (not adopted; the rule fixed before the run asked for +0.005, the run gave
    # +0.0038)
    python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
        --dense_run2 contriever_r2 --ce_run k5r2_tta --tag memory_s1k5r2_m6 \
        --syn_task syn_memory_v1 --time_feats --date_rank
    # B2: the BERT bi-encoder started from the masked-LM-adapted BERT, its two
    # query views, new candidates (hybrid3r2d), k5 on their top-100 (pairs
    # shared with k5r2n100 copied) and Stage 8 (not adopted: averaged scores
    # unchanged, 38 queries gained and 38 lost)
    python scripts/stage3_biencoder.py --run_name main_dapt --save_model \
        --model_name "$OUTPUT_DIR/dapt/bert_dapt"
    python scripts/r2_build_embeddings.py --runs main_dapt
    python scripts/stage4_hybrid.py --dense_run main_dapt_r2 --dense_run2 contriever_r2 \
        --tag hybrid3r2d
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k5r2dn100 \
        --model_run k5 --reuse_run k5r2n100 --hybrid_tag hybrid3r2d \
        --dense_run main_dapt_r2 --dense_run2 contriever_r2
    python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 \
        --run_name k5r2dn100_tail --model_run k5 --review_view tail \
        --reuse_run k5r2n100_tail --hybrid_tag hybrid3r2d --dense_run main_dapt_r2 \
        --dense_run2 contriever_r2
    python scripts/ce_average_runs.py --runs k5r2dn100,k5r2dn100_tail --out_run k5r2dn100_tta
    python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2d \
        --dense_run main_dapt_r2 --dense_run2 contriever_r2 --ce_run k5r2dn100_tta \
        --tag memory_s1k5r2dn100_m5 --syn_task syn_memory_v1 --time_feats
    # K7 check on validation (reranker on retrieval + cross-encoder features,
    # no memory): k5 alone, k7 alone and both
    python scripts/ce_view_eval.py --base_runs k5r2n100,k5r2n100_tail \
        --new_runs k7r2n100,k7r2n100_tail --how scaled --rerank_n 100 \
        --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
fi

# Stage 8: training reviews as a k-NN memory, plus the synthetic memory of the
# products without training reviews; memory features for the reranker. M5
# (--time_feats): agreement of the review dates of the query and of each
# candidate's stored reviews, two more features (src/memory.py, TIME_FEATURES).
#
# First the previous final system (K6, Kaggle 0.86343, the second submission
# selected on Kaggle): k5 alone on the fusion top-100 -> outputs/final_k6/.
# Stage 9 follows right away, because every Stage 8 run rewrites the shared
# files under outputs/submissions/ that Stage 9 compares against.
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5r2n100_tta --tag memory_s1k5r2n100_m5 \
    --syn_task syn_memory_v1 --time_feats
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_s1k5r2n100_m5 --hybrid_tag hybrid3r2 --out_name final_k6

# Final system (K7): the cross-encoder scores are the scaled mean of k5 (B1)
# and k7 on the fusion top-100 (K6), two review views each.
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5k7r2n100 --tag memory_k7 \
    --syn_task syn_memory_v1 --time_feats

# Stage 9: final submission file with the one-to-one correction (inverted softmax,
# parameters in configs/postprocess_best.json).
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

if [ "$RUN_ABLATIONS" = "1" ]; then
    # query-by-query validation comparisons: two vs one query view (R2), with vs
    # without the review-date features (M5), k5 vs k1 (B1), the date-aware
    # ranking of the stored review sets (M6, not adopted), cross-encoder depth
    # 100 vs 50 (K6), the adapted BERT bi-encoder (B2, not adopted) and the
    # second cross-encoder (K7)
    python scripts/compare_val_grids.py --a memory_s1k2 --b memory_s1k2r2
    python scripts/compare_val_grids.py --a memory_s1k2r2 --b memory_s1k2r2_m5
    python scripts/compare_val_grids.py --a memory_s1k2r2_m5 --b memory_s1k5r2_m5
    python scripts/compare_val_grids.py --a memory_s1k5r2_m5 --b memory_s1k5r2_m6
    python scripts/compare_val_grids.py --a memory_s1k5r2_m5 --b memory_s1k5r2n100_m5
    python scripts/compare_val_grids.py --a memory_s1k5r2n100_m5 --b memory_s1k5r2dn100_m5
    python scripts/compare_val_grids.py --a memory_s1k5r2n100_m5 --b memory_k7
fi
