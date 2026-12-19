# DATA304 review-to-product retrieval

Given five reviews of one unidentified product, return ten candidate product IDs from a 50,000-product catalog (metric: Recall@10).

Final pipeline:

1. **Stage 1, candidate retrieval.** Tuned BM25 (`run_bm25_v2.py`) and a fine-tuned DistilBERT bi-encoder each retrieve 100 products. Reciprocal rank fusion merges them into a pool of 100.
2. **Stage 2, ELECTRA-base reranker.** An ELECTRA-base cross-encoder, trained with a listwise learning-to-rank loss over hard negatives, reranks the pool. Its score is `logit + 1.0·z(RRF) + 0.25·z(dense cosine)`.
3. **Stage 3, ELECTRA-large cascade.** An ELECTRA-large cross-encoder rescores the stage-2 top 30 with `z(stage 2) + 3·z(large logit)`. The final model is trained on all 20,000 labelled queries (v7); depth and weight were chosen on the holdout with v5/v6.
4. **Post-processing, one-to-one prior.** All training answers are distinct products. So a product keeps its place only for the test query that claims it most strongly (`one_to_one.py`).

The local holdout is 2,000 of the 20,000 labelled queries (`final-project-data/holdout-seed42.json`). All hyperparameters were chosen on it.

## Results

| Version | Method | Holdout R@10 | Kaggle public R@10 |
|---|---|---|---|
| v1 | BM25 (title + description, defaults) top 50 + DistilBERT pairwise reranker | 0.195 | 0.20747 |
| v2 | BM25 v2 (title x3 + store + features + description, k1=12, b=1.0, distinct query tokens) | 0.5125 | 0.50538 |
| v2-excl | v2 with labelled products excluded (`EXCLUDE_LABELED=1`) | 0.596 | 0.28643 |
| dense | fine-tuned DistilBERT bi-encoder alone, top 10 by cosine (`dense_only.py`) | 0.5205 | 0.54456 |
| v3 hybrid | BM25 v2 top 100 + fine-tuned dense top 100, RRF | 0.6335 | 0.64185 |
| v3 | + DistilBERT listwise reranker | 0.6625 | 0.68153 |
| v4 | + ELECTRA-base listwise reranker, dense-cosine feature | 0.699 | 0.72404 |
| v5 | + ELECTRA-large cascade on the v4 top 30 (w = 3) | 0.7195 | 0.75113 |
| v6 | v5 model, cascade depth tuned on the holdout (K = 50, w = 1.5) | 0.720 | not submitted alone |
| v6 + prior | v6 + one-to-one prior (T = 2, tau = 3) | 0.725 | 0.75324 |
| **final (v7)** | **ELECTRA-large retrained on all 20,000 labelled queries, 3 epochs, v5 settings, + one-to-one prior** | **— (no holdout)** | **0.76150** |
| v5 + v7 | average of the v5 and v7 ELECTRA-large scores, + one-to-one prior | — | 0.76140 |

Excluding labelled products helps on the holdout but cuts the public score from 0.505 to 0.286. Test products overlap labelled products, so it is off by default. The one-to-one prior only assumes distinct answers *within* the test set.

## Files

| File | Purpose |
|---|---|
| `final-project-data/run_bm25_v2.py` | BM25 v2 candidates (`bm25v2-candidates/`) and a BM25-only submission |
| `final-project-data/ltr-distilbert.ipynb` | Stages 1-2 (v4). Writes `hybrid-ltr-results/` with `holdout.json`, `holdout-scores.jsonl`, `test-scores.jsonl` and a stage-2 submission |
| `final-project-data/v5-electra-large.ipynb` | Trains ELECTRA-large and runs the top-30 cascade. Writes `v5-results/`, including the model in `electra-large-reranker/` |
| `final-project-data/v6-wide-cascade.ipynb` | Reloads the v5 model and tunes the cascade depth K and weight w on the holdout. Writes `v6-results/` |
| `final-project-data/one_to_one.py` | Post-processing. Reads `v7-results/` (or another results folder) and writes `final/2023320146_final.csv` (the best submission) |
| `final-project-data/v7-electra-large-all.ipynb` | Final stage 3: v5 retrained on all labelled queries for 3 epochs. Writes `v7-results/` |
| `final-project-data/dense_only.py` | Dense-only ablation for the report: ranks `hybrid-ltr-results/` candidates by bi-encoder cosine |
| `final-project-data/check_submission.py` | Validates a submission CSV |
| `run_notebook.py` | Runs a notebook's code cells in order (`python run_notebook.py <notebook>`) |
| `report/main.tex`, `report/framework.png`, `report/main.pdf` | Final report (ACM small template) and its framework figure (`report/make_framework.py`) |

## Running the experiment

1. Use Python with NumPy, PyTorch (with CUDA) and Transformers. Seeds are fixed to 42.
2. Extract the instructor-provided files into `final-project-data/project_release/`. They must match `project_release.sha256`.
3. Optional: download the five files listed in `distilbert-12040acc.sha256` into `final-project-data/distilbert-12040acc/` from the [pinned DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be). Without them the notebook downloads the same revision. The ELECTRA checkpoints are downloaded at pinned revisions:
   - `google/electra-base-discriminator@1ae76a97`
   - `google/electra-large-discriminator@c13c3df7`
4. From a fresh clone, run `bash run.sh`. It runs BM25, `ltr-distilbert.ipynb`, `v7-electra-large-all.ipynb` and `one_to_one.py`, then validates `final-project-data/final/2023320146_final.csv`. The v5/v6 ablations are listed at the end of `run.sh`.

Each notebook reads the previous one's outputs from `final-project-data/`.

### Running on Kaggle (GPU)

Each notebook was run as a Kaggle notebook with **Internet** on and **GPU T4 x2**:

| Notebook | Kaggle input | Run time |
|---|---|---|
| `ltr-distilbert.ipynb` | none | 4.6 h |
| `v5-electra-large.ipynb` | the first notebook's output | 7.5 h |
| `v6-wide-cascade.ipynb` | the outputs of the first notebook and v5 | 1.5 h |
| `v7-electra-large-all.ipynb` (final) | the first notebook's output | 9.8 h |

No Kaggle dataset is needed:
- The first cell downloads `project_release.zip` from the course link in the guideline (Google Drive id `1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q`).
- It checks the SHA-256 hashes and builds the BM25 v2 candidates.
- Later notebooks find the earlier outputs under `/kaggle/input/` automatically.

Finally, run `python final-project-data/one_to_one.py <v7-results dir>` on the downloaded `v7-results/`.

BM25 candidate generation is deterministic (query terms are summed in sorted order); identical files were produced under different `PYTHONHASHSEED` values. GPU training can still differ slightly across hardware.

## Data and model policy

- Only the provided files are used.
- The pretrained checkpoints (DistilBERT, ELECTRA-base, ELECTRA-large) are general-domain models pretrained on Wikipedia/BooksCorpus-style text. None was fine-tuned on Amazon data.
- No review text is sent to any external service, and no LLM API is called.
