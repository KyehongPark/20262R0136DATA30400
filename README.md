# Which Product Are These Reviews About? (DATA304 Final Project, Fall 2026)

Given five reviews of one unidentified product, rank the 50,000 catalog products
and return the 10 most likely `item_id`s. Metric: Recall@10.

This README is updated after every stage; the final reproduction steps are
completed in the packaging stage.

## Rules followed

- Only the provided files are used (`catalog.json`, `train_gold.json`,
  `test_queries.json`, `category_taxonomy.txt`). No external data.
- Seeds are fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`), see `src/config.py`.
- No absolute paths: everything is resolved from the repository root,
  `DATA_DIR` and `OUTPUT_DIR`.
- No LLM API is called by any code in this repository so far.

## Setup

```bash
pip install -r requirements.txt
mkdir -p data    # copy the four provided data files into ./data
```

Optional environment variables: `DATA_DIR` (default `./data`), `OUTPUT_DIR`
(default `./outputs`), `STUDENT_ID` (used for the file name `<STUDENT_ID>_final.csv`).

## Reproduce everything

```bash
bash run_all.sh
```

## Repository layout

```
src/config.py     paths, seed, dataset constants
src/text.py       cleaning, tokenization, stop words, stemming, bigrams
src/data.py       loaders, field flattening, validation split
src/evalu.py      Recall@K, rank statistics, per-instance dumps
src/bm25.py       vectorized BM25 / BM25F on scipy sparse matrices
src/dense.py      BERT encoder, embedding cache, centering / whitening, top-k search
src/biencoder.py  shared-BERT bi-encoder, InfoNCE loss, save / load
src/fuse.py       union candidates, score normalization, RRF / weighted fusion
src/rerank.py     retrieval features and the listwise MLP reranker
src/category.py   taxonomy levels, softmax category classifier, agreement features
src/crossencoder.py  BERT cross-encoder: pair encoding, listwise loss, scoring
src/memory.py     BM25 over stored training review sets, memory match features
src/submit.py     submission writer and validator (dummy-baseline asserts)
scripts/          one entry point per stage
configs/          selected hyper-parameters (committed)
outputs/          generated files (not committed)
```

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

`--mode run` writes:

- `outputs/bm25/metrics.json` - validation Recall@1/10/50/100/1000 and MRR
- `outputs/bm25/val_top10.jsonl` - per-instance top-10 with the terms that
  contributed most to the gold item and to the top-1 item (case study)
- `outputs/bm25/train_top100.npz`, `outputs/bm25/test_top100.npz` - cached candidates
- `outputs/submissions/bm25/<STUDENT_ID>_final.csv` - validated submission file

### Stage 2 - zero-shot dense retrieval (bert-base-uncased)

```bash
python scripts/stage2_dense_zeroshot.py --mode tune   # writes configs/dense_zs_best.json
python scripts/stage2_dense_zeroshot.py --mode run    # metrics, candidates, submissions
```

No training. Compares item text (full / title only), query construction
(average of per-review embeddings / concatenated reviews), pooling (mean / CLS)
and label-free post-processing (none / centering / whitening). Embeddings are
encoded with fp16 autocast and cached under `outputs/dense_zs/embeddings/`.

### Stage 3 - fine-tuned bi-encoder (bert-base-uncased)

```bash
python scripts/stage3_biencoder.py --run_name smoke --smoke   # 4 real-size steps
python scripts/stage3_biencoder.py --run_name main --save_model
```

A single BERT encodes both the review set and the product metadata (mean
pooling, L2 normalization; the side is marked with the segment embedding).
Training uses a symmetric InfoNCE loss over in-batch positives plus BM25 hard
negatives, review-subset / review-order augmentation, AdamW with warmup and
linear decay, fp16 autocast and gradient checkpointing. The best epoch is
selected by validation Recall@10 against the full catalog (early stopping).
Outputs are written to `outputs/biencoder/<run_name>/`.

### Stage 4 - hybrid fusion and listwise reranker

```bash
python scripts/stage4_hybrid.py --smoke
python scripts/stage4_hybrid.py --dense_run main
```

Candidates are the union of the BM25 top-100 and the bi-encoder top-100, with
exact scores and ranks from both retrievers. Fusion (weighted RRF, weighted sums
of normalized scores) is tuned on the validation queries. The reranker is a
small MLP over retrieval features trained with a listwise softmax cross-entropy
loss; because the bi-encoder has seen the training queries, the reranker is
trained on validation queries only and evaluated with 5-fold cross-validation.
Outputs are written to `outputs/hybrid/`; the selected settings are stored in
`configs/hybrid_best.json`.

### Stage 5 - category signal

```bash
python scripts/stage5_category.py --smoke
python scripts/stage5_category.py --dense_run main
```

Two 500-way softmax classifiers are trained on the GPU: reviews -> category
(on the 18,000 non-validation instances) and metadata -> category (on the
20,000 items with a known category). Item predictions are cross-fitted: every
labeled item is predicted by a fold model that did not see its label and every
unlabeled item by one of the same fold models, so the known label of an item is
never used as a feature. Classifier inputs are TF-IDF (unigrams + bigrams) and
the bi-encoder embeddings. The agreement `sum_c P(c|reviews) * P(c|item)` at
the leaf and at three coarser taxonomy levels is added to the listwise
reranker and is also tested as an additive re-scoring of the fusion score.
Outputs are written to `outputs/category/`; the selected settings are stored
in `configs/category_best.json`. No LLM is used.

### Stage 6 - cross-encoder reranker (fine-tuning with learning-to-rank)

```bash
python scripts/stage6_crossencoder.py --smoke
python scripts/stage6_crossencoder.py --mode all       # train -> predict -> fuse
python scripts/stage6_crossencoder.py --mode predict   # reuse the saved model
python scripts/stage6_crossencoder.py --mode fuse      # reuse the saved scores
```

`bert-base-uncased` is fine-tuned as a cross-encoder on
`[CLS] reviews [SEP] metadata [SEP]` pairs. Each of the 18,000 non-validation
training queries forms a list with its gold item and seven hard negatives
sampled from the BM25 top-30 and the bi-encoder top-30; the loss is a listwise
softmax cross-entropy (fp16, gradient accumulation). The model scores the fused
top-30 candidates of every validation and test query. Its score is combined
with the Stage 4 fusion score by interpolation and, alternatively, added as
features to the listwise reranker; both are tuned on validation queries only.
Outputs are written to `outputs/crossencoder/<run_name>/`; the selected
settings are stored in `configs/crossencoder_best.json`.

Deeper reranking reuses the saved model and scores only the new candidates:

```bash
python scripts/stage6_crossencoder.py --mode predict --rerank_n 50
python scripts/stage6_crossencoder.py --mode fuse --rerank_n 50 --out_suffix _n50
```

### Stage 7 - diagnostics (analysis only, not part of the pipeline)

```bash
python scripts/stage7_diagnose.py
```

Measures, from the provided files and the cached predictions, whether two
assumptions about the test set are plausible (test gold items disjoint from the
training gold items; one test query per item) and simulates on labeled queries
what they could be worth. It changes no prediction and writes no submission;
the report goes to `outputs/diagnostics/report.json`.

### Stage 8 - training reviews as a k-NN memory

```bash
python scripts/stage8_memory.py --smoke
python scripts/stage8_memory.py
```

The five training reviews of an item are a second description of that item,
written in the same language as a query. A BM25 index over the stored review
sets scores "query reviews vs stored reviews of a candidate", and the resulting
features (match score, rank, margin of the best stored match) are added to the
listwise reranker. Only labeled training data is used and no item is removed
from the candidates.

No validation item has training reviews, so the effect is validated with a
simulation on the 2,000 validation instances: a random half stores 2 of its own
reviews and is queried with the other 3, the other half stores nothing, and the
18,000 remaining training instances store 2 random reviews each (features are
averaged over several random draws). For the test set the memory holds all
20,000 training instances; two feature variants are written, `matched` (same 3
vs 2 review regime, averaged draws) and `full` (5 vs 5 reviews). Outputs are
written to `outputs/memory/`; settings are stored in `configs/memory_best.json`.

## Results

Validation = 2,000 held-out training instances, searched against all 50,000 items.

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
| + training-review memory features, matched regime | TBD (simulation) | TBD |
| + training-review memory features, full reviews | TBD (simulation) | TBD |

## Large artifacts

Checkpoints and embeddings will be shared through an external link (added later).
