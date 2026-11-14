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

## Results

Validation = 2,000 held-out training instances, searched against all 50,000 items.

| Method | Val Recall@10 | Kaggle Recall@10 |
|---|---|---|
| Random | ~0.0002 | - |
| BM25 (default: k1=1.2, b=0.75, equal field weights) | 0.4045 | - |
| BM25F (tuned: stemming, bigrams, field weights) | 0.5415 | 0.57468 |
| Dense zero-shot (bert-base-uncased) | TBD | TBD |

## Large artifacts

Checkpoints and embeddings will be shared through an external link (added later).
