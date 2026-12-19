# Which Product Are These Reviews About? (DATA304 Final Project, Fall 2026)

Given five reviews of one unidentified product, rank the 50,000 catalog products
and return the 10 most likely `item_id`s. Metric: Recall@10.

## Final system

1. **BM25F** over the product metadata (title, store, features, description)
   with stemming, bigrams and tuned field weights.
2. **Two bi-encoders**, `bert-base-uncased` and `facebook/contriever-msmarco`,
   each fine-tuned on the training pairs with a symmetric InfoNCE loss
   (in-batch negatives plus BM25 hard negatives). Each query is encoded in two
   views (the first words of every review, and the last words in reverse
   review order) and the two embeddings are averaged.
3. **Candidates**: union of the BM25 top-100 and the top-100 of both
   bi-encoders (up to 300 items), fused by a weighted sum of z-scored scores
   (weights 0.3 BM25, 0.2 BERT bi-encoder, 0.5 contriever bi-encoder).
4. **Two cross-encoders** score the fused top-100 candidates. The first is
   `bert-base-uncased`, first adapted to the language of
   reviews and product metadata by continued masked-LM training on the
   provided text (every review of the training and test instances and the
   catalog; no label), then fine-tuned with a listwise softmax cross-entropy
   over one positive and 15 hard negatives drawn from the three retrievers; it
   scores the fused top-100 candidates. It reads each query in two views (the
   first words of every review, and the last words in reverse review order)
   and the two scores are averaged, so it sees about 75% of the review text
   instead of 55%. The second is `microsoft/deberta-v3-base`, fine-tuned with
   the same listwise recipe (no domain adaptation, bf16) and read in the same
   two views. Each of the four logits (two models x two views) is divided by
   the spread of its run's validation logits, and the four are averaged into
   one cross-encoder score.
5. **Training-review memory**: BM25 between the query reviews and the stored
   training reviews of each candidate item (nearest-neighbour use of the
   labeled training set).
6. **Review dates of the memory**: for every candidate with stored training
   reviews, how close the dates of the query reviews are to the dates of its
   stored reviews (two features). Reviews of one product are written during
   its selling life, so the dates separate the right product from look-alike
   products whose reviews read almost the same.
7. **Synthetic memory** for the 30,000 products without training reviews:
   short shopper-style sentences and search phrases written by GPT-4o mini
   from the product metadata only (never from reviews), matched against the
   query reviews with a second BM25 index.
8. **Listwise feature reranker**: a small MLP (16 hidden units) over the
   features of steps 1-7 (selected over a linear scorer on out-of-fold
   validation, Recall@10 0.8223 against 0.8222), trained with a listwise
   softmax cross-entropy, scores every candidate.
9. **One-to-one correction** (test-time post-processing): the reranker scores
   of all test queries are corrected jointly with an inverted softmax, so that
   an item claimed by many queries costs something for each of them
   (`scripts/stage9_final.py --postprocess inverted_softmax`). The corrected
   scores give the final top-10.

Kaggle public leaderboard Recall@10 of the final submission: **0.87249**.
The previous final system, the same pipeline without the second cross-encoder
(K6), scored 0.86343; both files are rebuilt by the scripts below
(`outputs/final/` and `outputs/final_k6/`).

Second submission selected on Kaggle (E1-K7, Kaggle 0.87309): the same features
and steps, with the reranker of step 8 replaced by an ensemble (the linear and
the MLP reranker, 10 fits each with different fold seeds, logits averaged).
Validation Recall@10 0.8315 against 0.8265 for the final system (averaged
out-of-fold scores, 15 queries gained, 5 lost); see Stage 8. Kaggle grades the
better of the two selected submissions on the private part, so both are
rebuilt by the scripts below (`outputs/final_e1k7/`).

## Rules followed

- Only the provided files are used (`catalog.json`, `train_gold.json`,
  `test_queries.json`, `category_taxonomy.txt`). No external data. The review
  dates of step 6 are the `timestamp` field of the provided review entries.
  The masked-LM adaptation of step 4 reads the review text of the test
  instances, without any label; the project rules allow all provided data for
  training, including the reviews in `test_queries.json`.
- Pretrained models: `bert-base-uncased` and `facebook/contriever-msmarco`
  (both loaded with `transformers`). The instructor named the second one as an
  allowed checkpoint. Its model card describes it as the fine-tuned version of
  `facebook/contriever` following Izacard et al., "Towards Unsupervised Dense
  Information Retrieval with Contrastive Learning" (arXiv:2112.09118); in that
  paper the supervised fine-tuning data is MS MARCO.
- `microsoft/deberta-v3-base` (second cross-encoder) is a pre-trained
  backbone without any task head (`config.json`: `deberta-v2`, no
  architectures entry). Its model card says it "was trained using the 160GB
  data as DeBERTa V2"; the DeBERTaV3 paper (He et al., ICLR 2023,
  arXiv:2111.09543, Section 4.1 and Appendix A.2) names that data as
  Wikipedia, BookCorpus, CC-News, Stories and OpenWebText, used for replaced
  token detection only. No downstream data and no Amazon data are involved.
  `scripts/check_plm_provenance.py microsoft/deberta-v3-base` records the
  checkpoint commit and the metadata of the card
  (`outputs/logs/plm_provenance_microsoft__deberta-v3-base.json`).
- LLM API (course limit: at most 1,000 calls, GPT-4o mini only, no review
  text, all prompts and outputs submitted). The synthetic memory used
  **801 calls** of `gpt-4o-mini`, made once with
  `scripts/stage10_generate_syn.py`. A prompt contains fixed instructions and
  the title, store, features and description of the products of the batch from
  `catalog.json`; the generation script never opens `train_gold.json` or
  `test_queries.json`. Every call was counted in `llm_logs/ledger.jsonl` before
  it was sent, and its prompt and output are stored as separate files in
  `llm_logs/syn_memory_v1/calls/` (`<call>_prompt.json`, `<call>_output.json`).
  `scripts/stage10_audit_llm.py` re-checks the logs offline: call count, model,
  and that each of the 801 prompts is rebuilt character for character from the
  catalog metadata (result: PASS, `llm_logs/audit_report.json`). Reproducing
  the results reads these logs and makes **no** API call. The API key was kept
  in a git-ignored `.env` file and is not part of the repository.
- Seeds are fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`), see `src/config.py`.
- No absolute paths: everything is resolved from the repository root,
  `DATA_DIR` and `OUTPUT_DIR`.

## Setup

```bash
pip install -r requirements.txt
mkdir -p data    # copy the four provided data files into ./data
```

`openai` and `python-dotenv` (in `requirements.txt`) are only needed by
`scripts/stage10_generate_syn.py`, which is not part of the reproduction.

Tested with Python 3.10 on one NVIDIA L4 (24 GB). Optional environment
variables: `DATA_DIR` (default `./data`), `OUTPUT_DIR` (default `./outputs`),
`STUDENT_ID` (default set in `src/config.py`; used for the file name
`<STUDENT_ID>_final.csv`).

## Reproduce the final submission

```bash
bash run_all.sh
```

This runs every step from the raw data files and writes
`outputs/final/<STUDENT_ID>_final.csv` (the submitted file of the final
system), `outputs/final_e1k7/<STUDENT_ID>_final.csv` (the second selected
submission, about 10 extra minutes) and `outputs/final_k6/<STUDENT_ID>_final.csv`
(the previous final system), all validated with the checks of
`dummy_baseline.ipynb`. It takes about 27.5 hours on the GPU above. The pipeline up to the first cross-encoder
takes about 9.3 hours (measured on a fresh clone, see "Reproduction check"):
about 1 hour of training for each of the two bi-encoders, a few minutes for
the second query view of both bi-encoders, about 70 minutes of masked-LM
adaptation of BERT, cross-encoder training about 1.5 to 2 hours, and four
cross-encoder scorings of about 1 hour each: the top-50 candidates, then
ranks 51-100, each in two review views. The second cross-encoder adds about
18 hours: 5.1 hours of training and about 6.6 hours of scoring per review view
(validation and test, 100 candidates per query, about 93 pairs per second).

```bash
RUN_ABLATIONS=1 bash run_all.sh    # additionally runs the baselines / ablations of the table below
```

Faster path from the intermediate files of the external link (no training,
about 30 minutes for the three files):

```bash
bash run_from_artifacts.sh
```

Note on exactness: GPU training with fp16 / bf16 is not bit-deterministic, so
a full re-run trains slightly different models and may change a small share of
the rankings; the Recall@10 stays within a few tenths of a point. The
intermediate files of the submitted run are provided under "Large artifacts".
`python scripts/compare_submissions.py A.csv B.csv` reports how close two
submission files are. sha256 of the submitted files:

- final system, `outputs/final/` (Kaggle 0.87249):
  `f26ef4f7295d4b7039c5b66cfd905c5539bfa59f7dc17340f09614036d1cbb40`
- second selected submission E1-K7, `outputs/final_e1k7/` (Kaggle 0.87309):
  `f44663660bfe3c0d1c5f80bbaf9468c8fa1fb49ab84825eaa9e13e2fc795d9f0`
- previous final system K6, `outputs/final_k6/` (Kaggle 0.86343):
  `68b3ed5c4792ad75044988465c7343c3e7e4929b817e016413c51438be85af5b`

## Results

Validation = 2,000 held-out training instances (seed 42), always searched
against all 50,000 items. "Out-of-fold" = 5-fold cross-validation of the
reranker on the validation queries.

| Method | Val Recall@10 | Kaggle Recall@10 |
|---|---|---|
| Random | ~0.0002 | - |
| BM25 (default: k1=1.2, b=0.75, equal field weights) | 0.4045 | - |
| BM25F (tuned: stemming, bigrams, field weights) | 0.5415 | 0.57468 |
| Dense zero-shot, BERT mean pooling, cosine | 0.0300 | 0.03061 |
| Dense zero-shot + whitening | 0.1515 | 0.17363 |
| Fine-tuned bi-encoder (InfoNCE, BM25 hard negatives) | 0.5555 | 0.59381 |
| Hybrid score fusion (BM25 + bi-encoder, z-score sum) | 0.6775 | 0.70893 |
| Hybrid + listwise feature reranker | 0.6810 (out-of-fold) | 0.71205 |
| Hybrid fusion + category re-scoring | 0.6825 | 0.70933 |
| Hybrid + listwise reranker with category features | 0.6838 (out-of-fold) | 0.71094 |
| Hybrid fusion + cross-encoder (top-30 reranking) | 0.7100 | 0.72968 |
| Hybrid + listwise reranker with cross-encoder features (top-30) | 0.7048 (out-of-fold) | 0.73824 |
| Cross-encoder order only (top-50 reranking) | 0.6605 | 0.67751 |
| Hybrid fusion + cross-encoder (top-50 reranking) | 0.7125 | 0.73542 |
| Hybrid + listwise reranker with cross-encoder features (top-50) | 0.7062 (out-of-fold) | 0.73914 |
| + training-review memory features, matched regime | 0.7087 (simulation, out-of-fold) | 0.75405 |
| + training-review memory features, full reviews | 0.7087 (simulation, out-of-fold) | 0.76503 |
| + one-to-one correction, inverted softmax | 0.6925, from 0.6850 without it (see Stage 9) | 0.78406 |
| Fine-tuned contriever bi-encoder (same loss as the BERT bi-encoder) | 0.6485 | - |
| Three-retriever fusion (BM25 + both bi-encoders, z-score sum) | 0.7095 | - |
| Three-retriever fusion + listwise feature reranker | 0.7070 (out-of-fold) | - |
| Three retrievers + cross-encoder and memory features | 0.7190 (simulation, out-of-fold) | - |
| Three retrievers + one-to-one correction (first cross-encoder) | - | 0.79454 |
| Cross-encoder retrained (15 negatives, 320 review tokens) + memory features | 0.7257 (simulation, out-of-fold) | - |
| Retrained cross-encoder + one-to-one correction | - | 0.79726 |
| + synthetic memory (GPT-4o mini, metadata only) | 0.7248 (simulation, out-of-fold) | - |
| + synthetic memory + one-to-one correction | - | 0.80279 |
| + second review view for the cross-encoder (two views averaged) | 0.7358 (simulation, out-of-fold) | - |
| + second review view + one-to-one correction | - | 0.80561 |
| + two query views for the bi-encoders (new candidates) | 0.7402 (simulation, out-of-fold) | - |
| + two query views + one-to-one correction | - | 0.80753 |
| + review-date features of the memory | 0.7903 (simulation, out-of-fold) | - |
| + review dates + one-to-one correction | - | 0.85063 |
| Cross-encoder from the domain-adapted BERT, retrieval + cross-encoder features only | 0.7557, from 0.7358 with the first BERT (out-of-fold) | - |
| + all memory features with the domain-adapted cross-encoder | 0.8020 (simulation, out-of-fold) | - |
| + domain-adapted cross-encoder + one-to-one correction | - | 0.85829 |
| Cross-encoder scores for the fusion top-100 instead of the top-50, all memory features | 0.8072 (simulation, out-of-fold) | - |
| + cross-encoder depth 100 + one-to-one correction (K6, previous final) | - | 0.86343 |
| Second cross-encoder from DeBERTa-v3-base added, retrieval + cross-encoder features only | 0.7798, from 0.7593 with the domain-adapted cross-encoder alone in the same check (out-of-fold) | - |
| + all memory features with both cross-encoders | 0.8223 (simulation, out-of-fold); averaged over the repeats 0.8265, from 0.8135 | - |
| **+ second cross-encoder + one-to-one correction (final)** | - | **0.87249** |
| Final features, ensemble of rerankers (linear + MLP, 10 fits each), all memory features | 0.8315, from 0.8265 (simulation, averaged out-of-fold) | - |
| + reranker ensemble + one-to-one correction (second selected submission, E1-K7) | - | 0.87309 |
| Retrieval-only reranker, third (middle) query view for the bi-encoders (not adopted) | 0.7177, from 0.7158 with two views | - |
| Stored review sets ranked by text and dates together (not adopted) | 0.8058, from 0.8020 (simulation, out-of-fold) | - |
| BERT bi-encoder from the masked-LM-adapted BERT, new candidates (not adopted) | 0.8140, from 0.8072 (simulation, out-of-fold); averaged over the repeats 0.8135, unchanged | - |

The validation items have no training reviews, so the memory features are
validated with a simulation that is deliberately weaker than the test setting
(3 query reviews against 2 stored reviews instead of 5 against 5); see Stage 8.
In that simulation the synthetic memory is neutral (0.7257 -> 0.7248, paired
standard error 0.0035), while the leaderboard gain is +0.55 points; see
Stage 10. The review-date features gain 5.0 points in the simulation (123
queries gained, 22 lost) and 4.3 points on the leaderboard; see Stage 8. The
cross-encoder from the domain-adapted BERT adds 1.2 points in the simulation
(45 queries gained, 20 lost; most of the gain on queries whose product has no
training reviews) and 0.8 points on the leaderboard; see Stage 6. Scoring
the fusion top-100 with the cross-encoder instead of the top-50 adds 0.5
points in the simulation (averaged over the three repeats 0.8035 -> 0.8135;
49 queries gained, 29 lost) and 0.5 points on the leaderboard; see Stage 6.
Adding a second cross-encoder from DeBERTa-v3-base adds 1.3 points in the
simulation (averaged over the three repeats 0.8135 -> 0.8265; 52 queries
gained, 26 lost; queries with and without training reviews both gain) and
0.9 points on the leaderboard; see Stage 6. Averaging ten fits of each
reranker type (the second selected submission) adds 0.5 points in the
simulation (15 queries gained, 5 lost) and gives 0.87309 on the leaderboard;
see Stage 8.

Five later ideas were stopped by rules fixed before their runs and are not
part of the final system: a third query view for the bi-encoders (Stage 4),
graph features over the candidates of a query (Stage 11), adding the best
text match of the memory to the top-10 when it is confident (Stage 12),
ranking the stored review sets by text and dates together (Stage 8), and
starting the BERT bi-encoder from the masked-LM-adapted BERT (Stage 3).

## Stages

### Stage 0 - data checks, EDA, validation split

```bash
python scripts/stage0_setup.py
```

Holds out 2,000 of the 20,000 training instances (seed 42). Validation always
searches the full 50,000-item catalog, exactly like the test setting.

### Stage 1 - BM25

```bash
python scripts/stage1_bm25.py --mode verify   # optional check against rank-bm25
python scripts/stage1_bm25.py --mode tune     # writes configs/bm25_best.json
python scripts/stage1_bm25.py --mode run      # metrics, candidates, submission
```

Vectorized BM25F on scipy sparse matrices. `--mode run` writes the validation
metrics, per-instance top-10 lists with the most contributing terms (case
study), the cached top-100 candidates of all train and test queries and a
validated submission file.

### Stage 2 - zero-shot dense retrieval (baseline)

```bash
python scripts/stage2_dense_zeroshot.py --mode tune   # writes configs/dense_zs_best.json
python scripts/stage2_dense_zeroshot.py --mode run
```

No training. Compares item text (full / title only), query construction
(average of per-review embeddings / concatenated reviews), pooling (mean / CLS)
and label-free post-processing of the embeddings (none / centering / whitening).

### Stage 3 - fine-tuned bi-encoder

```bash
python scripts/stage3_biencoder.py --run_name smoke --smoke   # 4 real-size steps
python scripts/stage3_biencoder.py --run_name main --save_model
python scripts/stage3_biencoder.py --run_name contriever --save_model \
    --model_name facebook/contriever-msmarco --no_side_token_type
# B2 (not adopted): the BERT bi-encoder started from the masked-LM-adapted BERT
# of Stage 6; the commands of the whole check are in run_all.sh (ablations)
python scripts/stage3_biencoder.py --run_name main_dapt --save_model \
    --model_name outputs/dapt/bert_dapt
```

A single BERT encodes both the review set and the product metadata (mean
pooling, L2 normalization; the side is marked with the segment embedding).
Training uses a symmetric InfoNCE loss over in-batch positives plus BM25 hard
negatives, review-subset / review-order augmentation, AdamW with warmup and
linear decay, fp16 autocast and gradient checkpointing. The best epoch is
selected by validation Recall@10 against the full catalog (early stopping).

The second run fine-tunes `facebook/contriever-msmarco` with the same loss and
settings. Contriever was trained with one segment for both sides, so the
segment marking is switched off for it. It reaches a validation Recall@10 of
0.6485 (best epoch 4) against 0.5555 for the BERT bi-encoder.

**BERT bi-encoder from the adapted BERT (B2, not adopted).** The same recipe
started from the masked-LM-adapted checkpoint of the cross-encoder (Stage 6,
B1) instead of `bert-base-uncased` gives a much better retriever: validation
Recall@10 0.6065 against 0.5555 (best epoch 10 of 13; 0.6165 against 0.5720
with two query views), so the rule fixed for this first step (at least 0.5655)
was met. In place of the BERT bi-encoder it raises the fused Recall@10 from
0.7190 to 0.7325 (new weights 0.3 BM25, 0.4 adapted BERT bi-encoder, 0.3
contriever) and candidate recall from 0.9760 to 0.9775. With the cross-encoder
on the new top-100 and all memory features the gain is gone: the final
reranker reaches a mean Recall@10 of 0.8140 against 0.8072 (rule: at least
0.8122), but its scores averaged over the three repeats stay at 0.8135, with
38 validation queries gained and 38 lost (queries with training reviews 24
gained, 18 lost; without 14 gained, 20 lost). The rule asked for both, so the
step was stopped and not submitted. Compared reranker type by reranker type, the new candidates gain
0.7 points for the linear scorer and nothing for the MLP; the 2,000 validation
queries cannot separate an effect of this size from the choice of reranker.

### Stage 4 - hybrid fusion and listwise reranker

```bash
python scripts/stage4_hybrid.py --dense_run main
python scripts/stage4_hybrid.py --dense_run main --dense_run2 contriever --tag hybrid3
```

Candidates are the union of the BM25 top-100 and the bi-encoder top-100, with
exact scores and ranks from both retrievers. Fusion (weighted RRF, weighted sums
of normalized scores) is tuned on the validation queries. The reranker is a
small MLP over retrieval features trained with a listwise softmax cross-entropy
loss; because the bi-encoder has seen the training queries, the reranker is
trained on validation queries only and evaluated with 5-fold cross-validation.
The selected settings are stored in `configs/hybrid_best.json`.

The second command adds the contriever bi-encoder as a third retriever (final
system, `configs/hybrid3_best.json`). The union then holds up to 300 items and
the three fusion weights are searched on a grid with step 0.1. Candidate recall
on validation rises from 0.9545 to 0.9720 and the fused Recall@10 from 0.6790
(best weights without the contriever scores, same candidates) to 0.7095. Giving
the BERT bi-encoder no weight at all costs little (0.7055), so most of the gain
comes from the stronger second bi-encoder.

**Two query views for the bi-encoders (R2, final candidates).**

```bash
python scripts/r2_query_views_probe.py     # validation check (step 1)
python scripts/r2_build_embeddings.py      # runs main_r2 and contriever_r2
python scripts/stage4_hybrid.py --dense_run main_r2 --dense_run2 contriever_r2 --tag hybrid3r2
python scripts/compare_val_grids.py --a memory_s1k2 --b memory_s1k2r2   # after Stage 8
```

The bi-encoder query text keeps the first words of every review within
int(256 x 0.74) = 189 words in total, so it reads only 46.4% of the review
words of a validation query (77.0% of the queries are over the budget). As for
the cross-encoder (Stage 6, two review views), each query is also encoded with
the reviews in reverse order and the last words of every review (67.4% of the
words read together), and the query embedding is the L2-normalized mean of
the two views. No model is retrained; the item embeddings are unchanged.

Step 1 (`scripts/r2_query_views_probe.py`, validation only, current fusion
weights): BERT bi-encoder alone Recall@10 0.5555 -> 0.5720, contriever alone
0.6485 -> 0.6580, candidate recall 0.9720 -> 0.9760, fused Recall@50 0.8995 ->
0.9055, Stage 4 reranker on retrieval features 0.7093 -> 0.7158 (53 queries
gained, 42 lost). This passed a rule fixed in advance (at least +0.005, more
queries gained than lost, no loss of candidate recall). Step 2 rebuilt the
candidates (`hybrid3r2`): the re-tuned fusion is 0.3 BM25 / 0.2 BERT / 0.5
contriever with Recall@10 0.7190 (0.7095 before) and Recall@50 0.9060. Of the
cross-encoder pairs of the new top-50, 88.5% (test) and 87.1% (validation)
were already scored on the old candidates and are reused (`--reuse_run`); only
the new pairs are scored. In
Stage 8 the reranker with retrieval and cross-encoder features goes from
0.7292 to 0.7358 and the final reranker from 0.7358 to 0.7402 (37 queries
gained, 31 lost); Kaggle 0.80561 -> 0.80753.

**Third query view (M3, not adopted).**

```bash
python scripts/middle_view_coverage.py     # unread words a middle window would add
python scripts/m3_middle_view_probe.py     # validation check, same rule as R2 step 1
```

A third window of the same per-review size, centred in the middle of every
review, adds 11.2% of the review words at the bi-encoder budget (67.4% ->
78.6% read) and 9.4% at the cross-encoder budget (74.9% -> 84.4%). A third
view was only tried where it adds at least 10% (rule fixed before the count),
i.e. for the two bi-encoders. Averaging the three views raises the candidate
recall from 0.9760 to 0.9785 and Recall@50 of both bi-encoders (BERT 0.8195 ->
0.8235, contriever 0.8785 -> 0.8825), but not their Recall@10 (0.5720 ->
0.5680, 0.6580 -> 0.6575). The retrieval-only reranker goes from 0.7158 to
0.7177 (+0.0018; 40 queries gained, 28 lost), below the +0.005 of the rule, so
the test queries were not encoded. The three-view query embedding is close to
the two-view one (mean cosine 0.989 for BERT, 0.987 for contriever).

### Stage 5 - category signal (ablation)

```bash
python scripts/stage5_category.py --dense_run main
```

Two 500-way softmax classifiers: reviews -> category (trained on the 18,000
non-validation instances) and metadata -> category (trained on the 20,000 items
with a known category, cross-fitted so that the known label of an item is never
used as a feature). The agreement `sum_c P(c|reviews) * P(c|item)` at the leaf
and at three coarser taxonomy levels was added to the reranker. It gave no gain
on the leaderboard and is not part of the final system.

### Stage 6 - cross-encoder reranker (fine-tuning with learning-to-rank)

```bash
python scripts/stage6_crossencoder.py --smoke
# final system (B1): masked-LM adaptation of bert-base-uncased, then the
# cross-encoder k5 from it, trained on the three-retriever candidates and
# scored on the final candidates (hybrid3r2) in two review views
python scripts/b1_dapt_mlm.py --smoke      # throughput, memory, projected time
python scripts/b1_dapt_mlm.py              # writes outputs/dapt/bert_dapt
python scripts/stage6_crossencoder.py --mode train --run_name k5 \
    --model_name outputs/dapt/bert_dapt --hybrid_tag hybrid3 --dense_run2 contriever \
    --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k5r2 \
    --model_run k5 --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k5r2_tail \
    --model_run k5 --review_view tail --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
# K6 (final system): ranks 51-100 of the same candidates; the top-50 scores are
# copied from the runs above (--reuse_run), only the new pairs are scored
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k5r2n100 \
    --model_run k5 --reuse_run k5r2 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k5r2n100_tail \
    --model_run k5 --review_view tail --reuse_run k5r2_tail --hybrid_tag hybrid3r2 \
    --dense_run main_r2 --dense_run2 contriever_r2
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail --out_run k5r2n100_tta
python scripts/ce_average_runs.py --runs k5r2,k5r2_tail --out_run k5r2_tta   # top-50 (B1)
python scripts/ce_view_eval.py --base_runs k1r2,k1r2_tail --new_runs k5r2,k5r2_tail \
    --how scaled --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
# K7 (final system): second cross-encoder from microsoft/deberta-v3-base, same
# listwise recipe, bf16, one list per micro-batch with 16 accumulation steps;
# it scores the same fusion top-100 in both review views
python scripts/check_plm_provenance.py microsoft/deberta-v3-base   # card / checkpoint record
python scripts/stage6_crossencoder.py --mode train --run_name k7 \
    --model_name microsoft/deberta-v3-base --hybrid_tag hybrid3 --dense_run2 contriever \
    --group_size 16 --q_max_len 320 --micro_batch 1 --accum 16 --bf16 --eval_batch 128
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100 \
    --model_run k7 --bf16 --eval_batch 128 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 100 --run_name k7r2n100_tail \
    --model_run k7 --review_view tail --bf16 --eval_batch 128 --hybrid_tag hybrid3r2 \
    --dense_run main_r2 --dense_run2 contriever_r2
python scripts/ce_view_eval.py --base_runs k5r2n100,k5r2n100_tail \
    --new_runs k7r2n100,k7r2n100_tail --how scaled --rerank_n 100 \
    --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
python scripts/ce_average_runs.py --runs k5r2n100,k5r2n100_tail,k7r2n100,k7r2n100_tail \
    --out_run k5k7r2n100 --how scaled
# how the K7 decision was run: validation only first, with the gates
# (scripts/run_k7_phase1.sh, scripts/k7_gate.py), test queries only after both
# gates passed (scripts/run_k7_phase2.sh, scripts/k7_phase2_precheck.py)
# the same recipe from bert-base-uncased (k1; the cross-encoder of the earlier
# final systems), scored the same way
python scripts/stage6_crossencoder.py --mode train --run_name k1 --hybrid_tag hybrid3 \
    --dense_run2 contriever --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1r2 \
    --model_run k1 --hybrid_tag hybrid3r2 --dense_run main_r2 --dense_run2 contriever_r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1r2_tail \
    --model_run k1 --review_view tail --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2
python scripts/ce_average_runs.py --runs k1r2,k1r2_tail --out_run k1r2_tta
# the same on the one-view candidates (hybrid3, ablation rows); --reuse_run copies
# the scores of pairs shared with hybrid3r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1 \
    --hybrid_tag hybrid3 --dense_run2 contriever --reuse_run k1r2
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k1_tail \
    --model_run k1 --review_view tail --hybrid_tag hybrid3 --dense_run2 contriever \
    --reuse_run k1r2_tail
python scripts/ce_average_runs.py --runs k1,k1_tail --out_run k1_tta
# analysis of the two views (on hybrid3)
python scripts/ce_input_stats.py                                  # how much text is read
python scripts/ce_view_eval.py --base_runs k1 --new_runs k1_tail  # validation check
# second cross-encoder (checked on validation, not used; see below)
python scripts/stage6_crossencoder.py --mode train --run_name k3 --hybrid_tag hybrid3 \
    --dense_run2 contriever --group_size 16 --q_max_len 320 --micro_batch 2 --accum 8 \
    --seed 43 --tail_prob 0.5
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k3 --splits val \
    --hybrid_tag hybrid3 --dense_run2 contriever
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name k3_tail \
    --model_run k3 --review_view tail --splits val --hybrid_tag hybrid3 --dense_run2 contriever
python scripts/ce_view_eval.py --base_runs k1,k1_tail --new_runs k3,k3_tail --how scaled
# first cross-encoder (ablation rows)
python scripts/stage6_crossencoder.py --mode train
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50 --run_name r1 \
    --model_run main --hybrid_tag hybrid3 --dense_run2 contriever
python scripts/stage6_crossencoder.py --mode fuse --rerank_n 50 --out_suffix _n50   # ablation rows
```

`bert-base-uncased` is fine-tuned as a cross-encoder on
`[CLS] reviews [SEP] metadata [SEP]` pairs. Each of the 18,000 non-validation
training queries forms a list with its gold item and seven hard negatives
sampled from the BM25 top-30 and the bi-encoder top-30; the loss is a listwise
softmax cross-entropy (fp16, gradient accumulation). The model scores the fused
top-50 candidates of every validation and test query. `--mode fuse` combines
the score with the Stage 4 signals (interpolation, or features of the listwise
reranker) and writes the ablation submissions.

The description above is the first cross-encoder (`outputs/crossencoder/main`),
trained before the contriever bi-encoder was added. Scoring the three-retriever
candidates with it (`--run_name r1 --model_run main`) is kept as an ablation.

The final system retrains the cross-encoder on the three-retriever candidates
(`outputs/crossencoder/k1`): 15 hard negatives per query instead of 7, sampled
from the top-30 of BM25 and of both bi-encoders, and 320 review tokens instead
of 224 (483 tokens per pair with the metadata). Everything else is unchanged
(2 epochs, lr 2e-5, fp16; 2 queries per forward pass with 8 accumulation
steps, peak GPU memory 7.9 GB in the smoke run, 47 minutes per epoch).

**Two review views (test-time ensemble).** The query text keeps, of every
review, its first words within a shared budget of 236 words (320 tokens x
0.74; short reviews whole, the rest shared by the long ones). For 64.7% of the
validation queries the reviews are longer than that, and only 55.1% of all
review words are read (`scripts/ce_input_stats.py`). The same model therefore
scores every pair a second time with the reviews in reverse order and the
*last* words of each review (`--review_view tail`, run `k1_tail`). This adds
19.8% of the review words (74.9% read together), and the two logits are
averaged (`scripts/ce_average_runs.py`, run `k1_tta`). The model was trained on
random review subsets in random order, so only the choice of words inside a
long review is new to it.

On the 2,000 validation queries (`scripts/ce_view_eval.py`): the cross-encoder
order alone inside the top-50 goes from Recall@10 0.6805 (first words) and
0.6615 (last words) to 0.7060 for the average (90 queries gained, 39 lost);
the two views share their top-1 for only 56.9% of the queries. In the listwise
reranker with retrieval and cross-encoder features (no memory feature) the
best Recall@10 goes from 0.7232 to 0.7292 (34 gained, 19 lost). The test
queries were scored only because this passed a rule fixed in advance (at least
+0.005 and more queries gained than lost). A third, middle window would add
only 9.4% of the review words at this budget
(`scripts/middle_view_coverage.py`), below the 10% rule fixed before the
count, so no third view was scored.

A second, independently trained cross-encoder did not help on top of the two
views and is not used: seed 43 instead of 42 and, in training, the last words
of the reviews for half of the queries (`--tail_prob 0.5`). Alone it is as good
as the first one (top-50 order Recall@10 0.6830 / 0.6665 for the two views,
against 0.6805 / 0.6615), but averaging all four runs leaves the cross-encoder
order at 0.7045 (0.7055 for the two views of the first model) and the
reranker at 0.7312 against 0.7292 (+0.0020; 25 gained, 20 lost), below the
rule, so its test queries were not scored. A second view of the same input
text added new evidence; a second model reading the same text did not.

Two more variants were checked on validation with the same rule and are not
used (commands in `scripts/stage6_crossencoder.py`):

- Metadata view (`--item_view desc`). The metadata text is cut at 160 tokens
  for 76.4% of the products (196 tokens lost on average, the end of the
  description). Reading title, store, description, features instead and
  averaging over the 2 x 2 review and metadata views raised the cross-encoder
  order Recall@1 (0.3685 -> 0.3815) but not Recall@10 (0.7060 -> 0.7050); the
  reranker gained +0.0008.
- Cross-encoder initialized from `facebook/contriever-msmarco` (same recipe as
  `k1`). It learned worse (training list accuracy 0.403 against 0.485 after
  two epochs; top-50 order Recall@10 0.6405 / 0.6175 for the two views against
  0.6805 / 0.6615), and adding it lowered the reranker (-0.0028).

**Domain-adapted BERT (B1, final system).** Reviews and product metadata read
very differently from the Wikipedia and book text of BERT's pre-training. Before
fine-tuning, `scripts/b1_dapt_mlm.py` continues the masked-LM objective of
`bert-base-uncased` on the provided text (domain- / task-adaptive pre-training,
Gururangan et al., ACL 2020): every review of `train_gold.json` and
`test_queries.json` as one document and every catalog item as
"title | store | features | description", 33.8 M tokens in blocks of 256, 15%
masking, 4 epochs (AdamW, lr 1e-4, 128 sequences per update, bf16, 69 minutes,
7.3 GB). No label is used. Every 100th review set or item is held out: its
masked-LM loss falls from 3.040 to 1.683 (perplexity 20.9 -> 5.4). The saved
checkpoint (`outputs/dapt/bert_dapt`) keeps the pooler of `bert-base-uncased`,
which the masked-LM model does not train.

The cross-encoder `k5` is the `k1` recipe started from this checkpoint. After
two epochs its training list accuracy is 0.522 (k1: 0.485). On the 2,000
validation queries (`scripts/ce_view_eval.py`, top-50 of the final candidates):

| Cross-encoder | Order alone R@1 / R@10 / MRR | Reranker with retrieval + CE features, R@10 |
|---|---|---|
| k1, two views | 0.3680 / 0.7050 / 0.4813 | 0.7380 |
| k5, two views | 0.3990 / 0.7315 / 0.5088 | 0.7567 |
| k1 + k5, four runs | 0.3940 / 0.7265 / 0.5044 | 0.7488 |

Both "add k5 to k1" and "replace k1 by k5" passed the rule fixed in advance (at
least +0.005 and more queries gained than lost). The rule as coded in
`ce_view_eval.py` prefers adding; replacing was chosen instead, before any test
query was scored, because k5 alone is higher in each of the three
cross-validation repeats and in the cross-encoder order alone (k1 dilutes it);
this is a documented deviation from the written rule. With all memory features
(Stage 8) the final reranker goes from 0.7903 to 0.8020 (45 queries gained, 20
lost; queries without training reviews 0.7340 -> 0.7540, with training reviews
0.8480 -> 0.8530), and the Kaggle Recall@10 from 0.85063 to 0.85829.

**Cross-encoder depth 100 (K6, final system).** The cross-encoder scored only
the fusion top-50 of the up to 300 candidates (it holds the right product for
90.6% of the validation queries), while the fusion top-100 holds it for 95.9%:
for 5.3% of the queries the right product sat at ranks 51-100, where the
reranker had no cross-encoder score. Depth had last been tested when the
cross-encoder alone was weaker than the fusion (top-30 -> top-50: +0.09 points
on Kaggle); k5 alone is now stronger than the fusion on the top-50 (Recall@10
0.7315 against 0.7190). k5 scores ranks 51-100 in both review views; the
top-50 scores are copied from `k5r2` / `k5r2_tail` (`--reuse_run`), so every
pair is scored once, about 1 hour per view. The cross-encoder order alone
barely moves with the extra candidates (Recall@10 0.7030 -> 0.7010 for the
first view, 0.6890 -> 0.6840 for the second), but the reranker uses the new
scores: with retrieval and cross-encoder features only 0.7557 -> 0.7575, with
all features 0.8020 -> 0.8072 (rule fixed in advance: at least 0.8070 and more
queries gained than lost; averaged over the repeats 0.8035 -> 0.8135, 49
queries gained, 29 lost; queries without training reviews 0.7540 -> 0.7680,
their Recall@50 0.9160 -> 0.9370). The selected reranker becomes the MLP
(0.8072 against 0.8068 for the linear scorer). Kaggle Recall@10 0.85829 ->
0.86343 (one submission).

**Second cross-encoder from DeBERTa-v3 (K7, final system).** A second model
reading the same text had not helped so far (`k3` with another seed, the
contriever start above, the adapted BERT bi-encoder of Stage 3): models from
the same family make the same mistakes. K7 tests a reader that was pre-trained
differently: `microsoft/deberta-v3-base` (replaced token detection, no domain
adaptation), fine-tuned as cross-encoder `k7` with the `k5` recipe (15 hard
negatives from the three retrievers, 320 + 160 tokens, 2 epochs, lr 2e-5,
seed 42). DeBERTa-v3 overflows in fp16, so it trains and scores under bf16
autocast (`--bf16`); two lists per forward pass ran out of memory on the
24 GB L4, so it uses one list with 16 accumulation steps (the same 16 lists
per update, peak memory 12.4 GB, 148 minutes per epoch). After two epochs its
training list accuracy is 0.555 (k5: 0.522).

Rules fixed before the run, in two phases (`scripts/run_k7_phase1.sh`,
`scripts/k7_gate.py`; no test query was scored before both gates passed):

1. Stop after epoch 1 if the monitor Recall@10 (cross-encoder order on 500
   validation queries) is below 0.700: it was 0.7200 (k5: 0.7160).
2. Add or replace, decided on validation (`scripts/ce_view_eval.py`, reranker
   with retrieval and cross-encoder features, no memory): k5 alone 0.7593,
   k7 alone 0.7792, both 0.7798 (76 queries gained, 25 lost) -> add.
   The cross-encoder order alone (two views) reaches Recall@10 0.7560 against
   0.7295 for k5; the first view of k7 alone (0.7385) is above the fusion of
   the three retrievers (0.7190).
3. With all memory features (Stage 8, validation only, `--val_only`): mean
   Recall@10 over the repeats at least 0.8122 (the K6 value 0.8072 + 0.005)
   and more queries gained than lost. Result 0.8223; averaged over the repeats
   0.8135 -> 0.8265 (52 queries gained, 26 lost, paired standard error
   0.0044), queries with training reviews 0.8590 -> 0.8690 and without
   0.7680 -> 0.7840.

Both views of the test queries were then scored (`scripts/run_k7_phase2.sh`,
about 6 hours per view at about 93 pairs per second, against about 1 hour per
view for k5 at depth 51-100). The full Stage 8 run reproduced the validation
grid of the gate run exactly. Kaggle Recall@10 0.86343 -> 0.87249 (one
submission).

### Stage 7 - diagnostics (analysis only)

```bash
python scripts/stage7_diagnose.py
```

Measures, from the provided files and the cached predictions, where confident
predictions land and how often two queries share the same top prediction, and
simulates on labeled queries what test-set assumptions could be worth. It
changes no prediction and writes no submission.

### Stage 8 - training reviews as a k-NN memory

```bash
python scripts/stage8_memory.py --smoke
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5k7r2n100 --tag memory_k7 \
    --syn_task syn_memory_v1 --time_feats                   # final system (K7)
python scripts/stage8_memory.py --rerank_n 100 --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5r2n100_tta --tag memory_s1k5r2n100_m5 \
    --syn_task syn_memory_v1 --time_feats                   # previous final system (K6)
python scripts/compare_val_grids.py --a memory_s1k5r2n100_m5 --b memory_k7
# second selected submission (E1-K7): Stage 8 again with --dump_feats, the
# reranker ensemble (scripts/e1_ensemble.py) and Stage 9, with its rule
bash scripts/run_e1k7.sh
# the same ensemble on K6 (not adopted): Stage 8 with --dump_feats into
# memory_e1dump, then python scripts/e1_ensemble.py
# --val_only: validation part only, no test scores (used for the K7 gate,
# tag memory_k7_val); --dump_feats also stores the feature tensors for offline
# reranker checks
python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5r2_tta --tag memory_s1k5r2_m5 \
    --syn_task syn_memory_v1 --time_feats                   # cross-encoder top-50 (B1)
python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k1r2_tta --tag memory_s1k2r2_m5 \
    --syn_task syn_memory_v1 --time_feats                   # k1 cross-encoder (ablation)
python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k1r2_tta --tag memory_s1k2r2 \
    --syn_task syn_memory_v1                                # without review dates (ablation)
python scripts/compare_val_grids.py --a memory_s1k2r2 --b memory_s1k2r2_m5
python scripts/compare_val_grids.py --a memory_s1k2r2_m5 --b memory_s1k5r2_m5
python scripts/stage8_memory.py --hybrid_tag hybrid3r2 --dense_run main_r2 \
    --dense_run2 contriever_r2 --ce_run k5r2_tta --tag memory_s1k5r2_m6 \
    --syn_task syn_memory_v1 --time_feats --date_rank       # M6 (not adopted)
python scripts/compare_val_grids.py --a memory_s1k5r2_m5 --b memory_s1k5r2_m6
python scripts/compare_val_grids.py --a memory_s1k5r2_m5 --b memory_s1k5r2n100_m5
python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
    --ce_run k1_tta --tag memory_s1k2 --syn_task syn_memory_v1   # one query view (ablation)
python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
    --ce_run k1 --tag memory_s1 --syn_task syn_memory_v1   # one review view (ablation)
python scripts/stage8_memory.py --hybrid_tag hybrid3 --dense_run2 contriever \
    --ce_run k1 --tag memory_k1      # without the synthetic memory (ablation)
python scripts/stage8_memory.py      # two-retriever system (ablation rows)
```

A training gold item can also be the correct answer of a test query (confirmed
on the course Q&A board). For such an item the five training reviews are a
second description, written in the same language as a query. A BM25 index over
the stored review sets scores "query reviews vs stored reviews of a candidate",
and the resulting features (match score, rank, margin of the best stored match)
are added to the listwise reranker. Only labeled training data is used and no
item is removed from the candidates.

No validation item has training reviews, so the effect is validated with a
simulation on the 2,000 validation instances: a random half stores 2 of its own
reviews and is queried with the other 3, the other half stores nothing, and the
18,000 remaining training instances store 2 random reviews each (features are
averaged over several random draws). For the test set the memory holds all
20,000 training instances; two feature variants are written, `matched` (same 3
vs 2 review regime, averaged draws) and `full` (5 vs 5 reviews, used for the
final submission). Settings are stored in `configs/memory_k7_best.json`
(`configs/memory_s1k5r2n100_m5_best.json` for the previous final system K6,
(`configs/memory_s1k5r2_m5_best.json` with the cross-encoder top-50,
`configs/memory_s1k5r2_m6_best.json` with the date-aware ranking, not adopted,
`configs/memory_s1k5r2dn100_m5_best.json` with the adapted BERT bi-encoder,
not adopted,
`configs/memory_s1k2r2_m5_best.json` with the k1 cross-encoder,
`configs/memory_s1k2r2_best.json` without the review dates,
`configs/memory_s1k2_best.json` with one query view for the bi-encoders,
`configs/memory_s1_best.json` with one review view for the cross-encoder,
`configs/memory_k1_best.json` without the synthetic memory,
`configs/memory_best.json` for the two-retriever system).

With `--syn_task` the synthetic memory of Stage 10 is added as a second,
separate index, with the same six features under a `syn_` prefix. It holds
exactly the products that have no stored reviews in a regime: in the
simulation the non-training products plus the "unseen" validation items, at
test time the 30,000 non-training products. Both regimes query it with all five
reviews (the texts come from metadata, so a query never meets its own reviews
there).

Note on the simulation numbers. The first of the three cross-validation repeats
uses the same random permutation as the choice of the "seen" half, so two of
its folds contain only seen queries and two only unseen ones. With memory
features that repeat is clearly lower (two-retriever system: 0.6850, against
0.7190 and 0.7220 for the other two repeats), while without memory features
the three repeats agree within 0.2 points. The reported averages therefore
understate the memory features. The split is left as it is, because the
reranker type is selected on these averages and the test predictions were
produced with that selection.

**Review dates (final system, `--time_feats`).** Every review entry carries a
`timestamp` (and a `rating`, `helpful_vote`, `verified_purchase`); no earlier
stage read these fields. By text alone, the stored reviews of the right
product are only slightly closer to the query than the stored reviews of
look-alike products (Stage 12). Reviews of one product are written during its
selling life, so the dates should separate the two. A probe on the training
labels confirmed this before any change to Stage 8 (`scripts/d2_review_meta_probe.py`,
Stage 12): inside the BM25 top-20 of the stored review sets, the dates rank the
right set above a look-alike more often than the text does (within-query AUC
0.84 against 0.77) and together they raise its Recall@1 from 0.157 to 0.226;
ratings add almost nothing (AUC 0.54) and are not used.

Two features are added for every candidate with stored reviews
(`src/memory.py`, `TIME_FEATURES`): the closeness of the median query date and
the median stored date, and the closeness of the closest pair of dates, with
closeness = 1 - log(1 + days) / log(1 + 3650) clipped to [0, 1] (1 = same day,
0 = ten years or more); candidates without stored reviews get 0. They are
always computed with 3 query reviews against 2 stored reviews, averaged over
the random draws: in the simulation with the review subsets of the text
memory, and on the test set with the draws of the `matched` variant, also for
the final `full` variant (whose text memory stays 5 against 5). The reranker
is fit on the simulation, so the date features keep the distribution it was
trained on (mean over candidates with stored reviews: 0.2085 in the simulation,
0.2055 on the test set for the median closeness).

Result, with rules fixed before the run (at least +0.005 and more queries
gained than lost, within the run and against the previous score grid): the
final reranker goes from 0.7402 to 0.7903 (seen queries 0.7523 -> 0.8490,
unseen 0.7280 -> 0.7317; 123 queries gained, 22 lost, paired standard error
0.0060), and the Kaggle Recall@10 from 0.80753 to 0.85063 with the same
one-to-one correction (one submission). The gain sits on the queries whose
product has stored reviews, as expected, since the features are 0 otherwise.

**Date-aware ranking of the stored review sets (M6, `--date_rank`, not
adopted).** The rank and margin features of the memory compare the stored
sets by text alone. M6 re-ranks the 100 best text matches of a query by
z_text + b_med x closeness_median + b_min x closeness_min and adds four
features: the log rank of the candidate's stored set in that order, its margin
when it comes first, and, for candidates without stored reviews, the best
combined score and its margin (`src/memory.py`, `DATE_RANK_FEATURES`). The two
weights are fit on the training labels only, before any validation number is
seen: each of the 18,000 non-validation items is queried with its 3 reviews
that are not stored in the first draw, and a conditional logit over the text
top-100 gives b_med 6.19 and b_min 7.33 (z units per unit of closeness). On
those queries the right stored set comes first 22.5% of the time instead of
14.4% (top-10 51.6% instead of 39.3%; in-sample, three parameters). In the
reranker (system with the cross-encoder top-50) the gain is smaller: 0.8020 -> 0.8058 (seen +0.07 points, unseen
+0.70; 23 queries gained, 18 lost, paired standard error 0.0032), below the
+0.005 fixed before the run, so nothing was submitted. The reranker already
combines the text score and both date features of each candidate, so what M6
adds is mainly the comparison with the other stored sets.

**Reranker ensemble (E1 on K6; E1-K7, the second selected submission).** The
listwise reranker is fitted on only 2,000 validation queries, so its
out-of-fold Recall@10 moves with the fold seed (0.8090 / 0.8305 / 0.8275 for
the three repeats of the final system). `scripts/e1_ensemble.py` reads the
reranker inputs that Stage 8 stores with `--dump_feats`, refits the linear and
the MLP reranker 10 times each with different fold seeds and averages their
logits; a refit of the stored reranker must first reproduce it exactly. On K6
this gained 0.25 points (averaged scores 0.8135 -> 0.8160, 22 queries gained,
17 lost), below the rule fixed in advance (+0.5 points), and was not used;
LightGBM LambdaRank (0.8055) and a mix of all three (0.8140) were lower. On the
final system it was run once more as a candidate for the second Kaggle
selection (`scripts/run_e1k7.sh`, without LightGBM), with a rule fixed before
the run: at least the validation Recall@10 of the final system, more queries
gained than lost, and neither the queries with nor those without training
reviews down by more than 0.5 points. Result 0.8265 -> 0.8315 (15 gained, 5
lost, paired standard error 0.0022; with training reviews 0.8690 -> 0.8760,
without 0.7840 -> 0.7870); 0.8300 after the one-to-one correction. Kaggle
Recall@10 0.87309 (one submission). Kaggle grades the better of the two selected
submissions on the private part; the first selection stays the final system.

### Stage 9 - final submission

```bash
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_k7 --hybrid_tag hybrid3r2              # final system -> outputs/final/
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag memory_s1k5r2n100_m5 --hybrid_tag hybrid3r2 --out_name final_k6   # K6
python scripts/stage9_final.py --variant mem_full --postprocess inverted_softmax \
    --memory_tag e1k7_e1 --hybrid_tag hybrid3r2 --out_name final_e1k7   # second selection
python scripts/tune_postprocess.py     # analysis behind the choice (two-retriever system)
```

Reads the Stage 8 score grid, applies the selected post-processing plug-in
(`src/postprocess.py`) and writes `outputs/final/<STUDENT_ID>_final.csv` with
the dummy-baseline checks.

The post-processing step uses one assumption: a catalog item is the answer of
at most one test query. In `train_gold.json` every item appears exactly once,
and the label-free check of Stage 7 shows the same pattern for the test set.
Under this assumption, an item that is ranked first by k queries makes at least
k - 1 of them wrong at rank 1. The step was introduced and analysed on the
two-retriever system (`outputs/memory`), and the numbers in this section refer
to that system. Without correction 46.0% of its test queries share their top-1
item with another query, which puts that lower bound at 28.1% of the test
queries.

The reranker logits of a query are turned into probabilities `p(q, i)` over its
candidates, and every candidate is re-scored with
`log p(q, i) + log P(q | i)`, where `P(q | i) = p(q, i) / sum_q' p(q', i)` is
the share of query q in the total probability the test queries give to item i
(inverted softmax). An item wanted by one query keeps its score; an item wanted
by many is pushed down for the queries with a weak claim. Nothing is removed
from the candidates, and no label is used. Temperature and strength are both 1
(`configs/postprocess_best.json`); they were not tuned on the leaderboard.

Effect: the lower bound of forced top-1 errors on the test set drops from 28.1%
to 16.0%, and the Kaggle Recall@10 rises from 0.76503 to 0.78406. On the 2,000
validation queries alone (their gold items are all different, but 2,000 queries
collide far less often than 19,858) Recall@10 goes from 0.6850 to 0.6925; these
two numbers were measured on the out-of-fold scores of the first
cross-validation repeat of Stage 8, which is why 0.6850 differs from the 0.7087
average in the table (Stage 8 now stores the scores averaged over the repeats,
0.7130 without correction). `scripts/tune_postprocess.py` prints these measurements,
a second method (capped Sinkhorn) and a pooled validation + test measurement.
The pooled one is biased against the correction: a validation gold item is a
training item and can also be the answer of a test query, so the validation
query gets a legitimate rival that the real test set does not contain.

The final system applies the same step with the same parameters to the scores
of the three-retriever system. On its validation queries the step is neutral
(0.8265 -> 0.8255 averaged over the repeats; queries with training reviews
0.8690 -> 0.8730, without 0.7840 -> 0.7780), as it was for K6 (0.8135 ->
0.8135); the step rests on the test-set collisions above, which 2,000
validation queries barely show.

### Stage 10 - synthetic memory with GPT-4o mini (product metadata only)

```bash
# Generation: done once. Do NOT run again - it calls the API, and the course
# allows 1,000 calls in total (801 used). Reproduction only needs the logs.
python scripts/stage10_select_items.py
python scripts/stage10_generate_syn.py --dry_run    # prints the first prompt, no call
python scripts/stage10_generate_syn.py              # the calls
python scripts/stage10_generate_syn.py --repair     # products missing from good answers
# Offline check of the committed logs (no API call; run by run_all.sh):
python scripts/stage10_audit_llm.py --scan_reviews
```

Stage 8 shows that the training reviews of an item are a strong second
description of it, but 30,000 of the 50,000 products have no training reviews,
so the memory can only ever speak for training items. Stage 10 gives those
products a stand-in: GPT-4o mini writes, for each product, three one-sentence
shopper-style reviews (at most 20 words) and five search phrases, from the
product's title, store, features and description (word budgets 40 / 10 / 60 /
60). The course Q&A board confirmed that keywords and synthetic reviews
generated from the provided metadata are allowed and that one request with
several products is one call.

- Products: the 30,000 non-training products plus the 2,000 validation items
  (needed for the Stage 8 simulation), 40 per call.
- Calls: 801 in total. Prompt version 1 (JSON mode, 2 pilot calls) answered only
  45 of 80 products: the model closed the list early. Version 2 (799 calls)
  uses Structured Outputs with a strict schema that has one required field per
  product and text type, so an answer cannot end before every product is
  written; it returned usable texts for every product it was given. The last
  of these calls re-sent the 35 products missing from the pilot. All 32,000
  products have texts. No call failed. Tokens: 6.15 M input, 2.19 M output.
- Safeguards (`src/llm_client.py`): the model name is a constant; a request is
  written to the ledger before it is sent (failed ones included), the SDK's
  automatic retries are off, and the client refuses to send once the ledger
  holds 1,000 lines. The prompt file is written before the request leaves the
  machine.
- Audit (`llm_logs/audit_report.json`): 801 calls, all to `gpt-4o-mini`, all 801
  prompts identical to their rebuild from `catalog.json`. As an extra,
  informational scan, 47 of 100,000 training reviews and 124 of 99,290 test
  reviews share a 10-word sequence with some prompt; since every prompt is
  rebuilt from metadata alone, these are reviews that repeat catalog text (for
  example a product name), not review text that was sent.

Results. On its own, the synthetic text of the gold product is in the top 10
of 31,000 indexed products for 50.1% of the 1,000 unseen validation queries
(top 1: 19.6%, top 100: 89.0%; BM25 k1 = 2.4, b = 0.9). Added to the
reranker, it is neutral in the simulation (Recall@10 0.7257 -> 0.7248; unseen
queries +0.33 points, seen queries -0.50 points; 20 queries gained and 28
lost, paired standard error 0.35 points), and raises the Kaggle score from
0.79726 to 0.80279 with the same one-to-one correction (one submission, no
setting tuned on the leaderboard). As with the training-review memory, the
simulation is a weak guide; a likely reason (not tested) is that its seen
queries have only 2 stored reviews to set against the synthetic texts of
competing products, while at test time the stored reviews are 5 against 5.

### Stage 11 - graph features over the candidates (analysis only, not adopted)

```bash
python scripts/g0_graph_error_anatomy.py   # CPU, validation only, about a minute
```

The graph models of the course (GCN, and its one-step simplification) average
a node with its neighbours, which helps when neighbours share the label. Here
every product is its own class, and the products that are close in embedding
space are the variants that compete for the same query. A graph over the
candidates of a query could still help if the near misses (gold item at final
rank 11-50) are siblings of the current top 10 more often than the other
candidates at those ranks. One propagation step over the cross-encoder top-50
(A_hat X and X - A_hat X of the fusion and cross-encoder scores, with the
listwise reranker as the learned weight) would then add product-line evidence;
a second variant would pass the training-review memory of a top-10 item on to
its siblings.

Before any graph feature was built, both conditions were measured on the final
validation ranking with rules fixed in advance. A sibling is an item whose
contriever embedding has cosine >= tau* = 0.8095 with a top-10 item (tau* = the
90th percentile over the control candidates, so 10% of them pass by
construction).

- Near misses: 339 queries. 16.5% of their gold items are siblings of a top-10
  item, against 10.0% of the other candidates at ranks 11-50 (lift 1.65; the
  rule asked for 20%). With "same store" instead of cosine: 17.7% against
  11.1%.
- Memory siblings, unseen-simulated near misses: 11.5% against 7.3% (lift 1.58,
  21 queries; the rule asked for lift 2 and 25 queries).
- In the graph the features would have used (cross-encoder top-50, edges at
  tau*), 73.1% of the nodes have no neighbour, and a near-miss gold item has
  as many neighbours as its competitors (mean degree 1.12 against 1.16).

Both rules failed, so no graph feature was built and nothing was submitted.

### Stage 12 - checks of the training-review memory (analysis; run with `RUN_ABLATIONS=1`)

```bash
# exact 5-vs-5 null of the text memory against the submission without review dates
python scripts/m4_memory_route.py --no_write \
    --final_csv outputs/final_s1k2r2/<STUDENT_ID>_final.csv
# do review dates and ratings separate a product from its look-alikes? (training labels)
python scripts/d2_review_meta_probe.py
```

**Memory route with an exact null (M4, not adopted).** Every item appears once
in `train_gold.json`, so the five reviews of a training instance searched
against the stored review sets of the other 19,999 training items never meet
their own item: an exact sample of the best text match of the memory when the
answer is not stored, in the same 5-against-5 regime as the test queries
(BM25 over each item's five reviews, unigrams, no stemming). Comparing the test
queries with this null gives, without any label, the share of test queries
whose answer is a training item (Storey's estimate: at least 18.0%; a lower
bound, because weak matches look null) and, per test query, the chance that its
best text match is a chance match (binned local false discovery rate). A rule
fixed in advance would have put the best match into the submitted top-10 where
this chance is at most 0.2 and the item is missing. Every one of the 40 such
queries already had that item at rank 1, and 2,063 of the 2,222 queries with a
chance of 0.2-0.5 already had it in the top-10, so the expected gain was 0 and
nothing was written or submitted. The text match on its own separates poorly
(125 test queries beyond the null's 0.1% tail, where about 16 are expected),
which motivated the date probe below.

**Review dates and ratings (D2, led to the review-date features).** Every
training instance is split once (seed 42) into 3 query reviews and 2 stored
reviews, the regime of the Stage 8 simulation, and the query reviews are
searched against the stored reviews of all 20,000 training items. BM25 alone
puts the right stored set first for 15.7% of the queries (top-5 32.0%, top-20
48.9%). Inside the top-20, a logistic model fit on the even queries and
evaluated on the odd ones re-ranks with dates and ratings: Recall@1 0.157 ->
0.224 with the dates (top-5 0.319 -> 0.425), 0.159 with the rating alone,
0.226 with both (rule fixed in advance: at least +0.03). The median date
difference between the query and the right stored set is 165 days, against
928 days for the other sets of the top-20. On the test set, the best text match
of the memory lies within 30 days of the query for 6.7% of the queries,
against 3.4% under the null.

## Large artifacts

Model checkpoints and intermediate files of the submitted run are not stored in
git. Download link: https://drive.google.com/drive/folders/1kbqQwfuSxREKzwx4RXNOqTdU2Fkk0uU4?usp=drive_link

The folder holds two archives; unpack both in the repository root.
`artifacts_k7_addon.tar.gz` adds the second cross-encoder of the final system:

```
outputs/crossencoder/k7/model/             fine-tuned DeBERTa-v3 cross-encoder (k7)
outputs/crossencoder/k7/args.json, outputs/crossencoder/k7/train_log.jsonl
                                           its settings and training log
outputs/crossencoder/k7r2n100/ce_val.npz, outputs/crossencoder/k7r2n100/ce_test.npz
                                           its scores of the fusion top-100 (first review view)
outputs/crossencoder/k7r2n100_tail/ce_val.npz, outputs/crossencoder/k7r2n100_tail/ce_test.npz
                                           the same with the second review view
outputs/crossencoder/{k7r2n100,k7r2n100_tail}/args.json
                                           settings of these runs
outputs/k7_gate_g1.json, outputs/k7_gate_g2.json
                                           results of the two validation gates
outputs/logs/                              logs of the submitted K7 runs (training,
                                           scoring, gates, Stage 8, Stage 9)
```

`artifacts_k6.tar.gz` contains everything up to the first cross-encoder:

```
outputs/biencoder/main/model/              fine-tuned BERT bi-encoder
outputs/biencoder/main/embeddings/         its item / query embeddings (float16)
outputs/biencoder/contriever/model/        fine-tuned contriever bi-encoder
outputs/biencoder/contriever/embeddings/   its item / query embeddings (float16)
outputs/biencoder/main_r2/embeddings/      two-view query embeddings, BERT bi-encoder
outputs/biencoder/contriever_r2/embeddings/  two-view query embeddings, contriever
outputs/dapt/bert_dapt/                    BERT after the masked-LM adaptation (B1)
outputs/crossencoder/k5/model/             fine-tuned cross-encoder from the adapted BERT (k5)
outputs/hybrid3r2/raw_val.npz              final candidates and retrieval features (validation)
outputs/hybrid3r2/raw_test.npz             final candidates and retrieval features (test)
outputs/crossencoder/k5r2n100/ce_val.npz   cross-encoder scores of their top-100 (validation)
outputs/crossencoder/k5r2n100/ce_test.npz  cross-encoder scores of their top-100 (test)
outputs/crossencoder/k5r2n100_tail/ce_val.npz, outputs/crossencoder/k5r2n100_tail/ce_test.npz
                                           the same with the second review view
outputs/crossencoder/k5r2/ce_{val,test}.npz, outputs/crossencoder/k5r2_tail/ce_{val,test}.npz
                                           their top-50 scores, copied into the runs above
                                           (and the rows of the top-50 system)
outputs/crossencoder/{k5r2,k5r2_tail,k5r2n100,k5r2n100_tail}/args.json
                                           settings of these runs (checked by --reuse_run)
outputs/crossencoder/k1/model/             cross-encoder from bert-base-uncased (ablation rows)
outputs/crossencoder/k1r2/ce_{val,test}.npz, outputs/crossencoder/k1r2_tail/ce_{val,test}.npz
                                           its scores on the final candidates (ablation rows)
outputs/hybrid3/raw_{val,test}.npz         one-view candidates (ablation rows)
outputs/crossencoder/k1/ce_{val,test}.npz, outputs/crossencoder/k1_tail/ce_{val,test}.npz
                                           their cross-encoder scores (ablation rows)
```

With both archives unpacked, `bash run_from_artifacts.sh` rebuilds both
submission files. The review-date features need no extra file: the dates come from
`train_gold.json` and `test_queries.json`.

## Repository layout

```
run_all.sh              full pipeline from the raw data to the final CSV
run_from_artifacts.sh   final CSV from the intermediate files of the external link
src/config.py           paths, seed, dataset constants
src/text.py             cleaning, tokenization, stop words, stemming, bigrams
src/data.py             loaders, field flattening, validation split
src/evalu.py            Recall@K, rank statistics, per-instance dumps
src/bm25.py             vectorized BM25 / BM25F on scipy sparse matrices
src/dense.py            BERT encoder, embedding cache, centering / whitening, top-k search
src/biencoder.py        shared-BERT bi-encoder, InfoNCE loss, save / load
src/fuse.py             union candidates of two or three retrievers, score fusion
src/rerank.py           retrieval features and the listwise MLP reranker
src/category.py         taxonomy levels, softmax category classifier, agreement features
src/crossencoder.py     cross-encoder (BERT or DeBERTa-v3, fp16 or bf16): pair encoding,
                        listwise loss, scoring
src/memory.py           BM25 over stored training review sets, memory match features,
                        review-date features
src/llm_client.py       GPT-4o mini client: call ledger (1,000-call limit), prompt / output logs
src/llm_syn.py          metadata-only prompts, answer parsing, reading the logs
src/synmem.py           synthetic memory index and features
src/postprocess.py      test-time post-processing: inverted softmax, capped Sinkhorn
src/submit.py           submission writer and validator (dummy-baseline asserts)
scripts/                one entry point per stage, plus tune_postprocess.py,
                        compare_submissions.py, the masked-LM adaptation of BERT
                        (b1_dapt_mlm.py), the cross-encoder view tools
                        (ce_input_stats.py, ce_view_eval.py, ce_average_runs.py),
                        the query-view tools of the bi-encoders
                        (r2_query_views_probe.py, r2_build_embeddings.py),
                        compare_val_grids.py, the checks of the memory
                        (m4_memory_route.py, d2_review_meta_probe.py), and the
                        checks of the ideas that were not adopted
                        (middle_view_coverage.py, m3_middle_view_probe.py,
                        g0_graph_error_anatomy.py), and the second cross-encoder
                        (K7) runs: run_k7_phase1.sh, run_k7_phase2.sh, k7_gate.py,
                        k7_phase2_precheck.py, check_plm_provenance.py, and the
                        reranker ensemble (e1_ensemble.py, run_e1k7.sh)
configs/                selected hyper-parameters (committed)
llm_logs/               every GPT-4o mini prompt and output, call ledger, audit report
outputs/                generated files (not committed)
```
## Reproduction check

Previous final system (K6), checked on 2026-12-09 on a fresh AWS SageMaker instance (NVIDIA L4, 24 GB,
Python 3.10, transformers 4.52.4), from a fresh clone of this repository:

- `bash run_from_artifacts.sh` with `artifacts_k6.tar.gz` (sha256 `9a118f64a2038f9dc9c8fa18f59ee658b47270a02219d38ffcc0273115e55b48`)
  rebuilt the submitted file bit for bit (sha256
  `68b3ed5c4792ad75044988465c7343c3e7e4929b817e016413c51438be85af5b`) in 8.4 minutes.
- `bash run_all.sh` from the four data files ran without modification in 9.3 hours.
  Stage 8 validation Recall@10 0.8060 (submitted run 0.8072), Stage 9 0.8095 (0.8135);
  86.12% of the test top-1 predictions agree with the submitted file.

Final system (K7), checked on 2026-12-18 on the same instance type (NVIDIA L4,
Python 3.10, transformers 4.52.4), from a fresh clone of this repository (commit 4923140):

- `bash run_from_artifacts.sh` with `artifacts_k6.tar.gz` (sha256 `9a118f64a2038f9dc9c8fa18f59ee658b47270a02219d38ffcc0273115e55b48`)
  and `artifacts_k7_addon.tar.gz` (sha256 `eea11a873aa52c3282559f7db91ffe3efc82d536338e522abe64db7a12c867bd`) rebuilt both submitted
  files bit for bit in 18 minutes: `outputs/final/` (sha256 `f26ef4f7295d4b7039c5b66cfd905c5539bfa59f7dc17340f09614036d1cbb40`) and
  `outputs/final_k6/` (sha256 `68b3ed5c4792ad75044988465c7343c3e7e4929b817e016413c51438be85af5b`).
- A full `bash run_all.sh` of the final system takes about 27.5 hours and was not
  repeated on a fresh clone. The part up to the first cross-encoder is the
  9.3-hour run above; the logs of the training and scoring of the second
  cross-encoder are in `artifacts_k7_addon.tar.gz` (`outputs/logs/`).

Second Kaggle selection (E1-K7) with the two other files, checked on 2026-12-18
on the same instance type (NVIDIA L4, Python 3.10, transformers 4.52.4), from a fresh
clone of this repository (commit e364675):

- `bash run_from_artifacts.sh` with `artifacts_k6.tar.gz` (sha256 `9a118f64a2038f9dc9c8fa18f59ee658b47270a02219d38ffcc0273115e55b48`)
  and `artifacts_k7_addon.tar.gz` (sha256 `eea11a873aa52c3282559f7db91ffe3efc82d536338e522abe64db7a12c867bd`) rebuilt the three
  files bit for bit in 27 minutes: `outputs/final/` (sha256 `f26ef4f7295d4b7039c5b66cfd905c5539bfa59f7dc17340f09614036d1cbb40`),
  `outputs/final_e1k7/` (sha256 `f44663660bfe3c0d1c5f80bbaf9468c8fa1fb49ab84825eaa9e13e2fc795d9f0`) and `outputs/final_k6/`
  (sha256 `68b3ed5c4792ad75044988465c7343c3e7e4929b817e016413c51438be85af5b`).

### Table 1 baselines submitted on 2026-12-19

These two Kaggle submissions only fill rows 1 and 6 of Table 1 in the report. They are not final selections.

- **Row 1, BM25 with the default configuration** (k1 = 1.2, b = 0.75, equal field weights, no stemming or bigrams). `scripts/stage1_bm25.py --mode run` falls back to this configuration when `configs/bm25_best.json` is absent. Run it in a temporary clone so that the tuned outputs stay untouched:

  ```bash
  git clone -q https://github.com/KyehongPark/20262R0136DATA30400.git tmp_bm25default && cd tmp_bm25default
  rm -f configs/bm25_best.json
  python scripts/stage1_bm25.py --mode run --data_dir <data dir> --out_dir <temporary output dir>
  ```

  Validation Recall@10 0.4045. The file `<temporary output dir>/submissions/bm25/2022320112_final.csv` scored 0.43428 on the public leaderboard.

- **Row 6, Contriever bi-encoder** (head view, best epoch 4). This is the file that Stage 3 writes to `outputs/submissions/biencoder_contriever/2022320112_final.csv`, taken from the full `run_all.sh` re-run of the reproduction check. That re-run reached validation Recall@10 0.6480 (the original run reached 0.6485). Public leaderboard: 0.65736.
