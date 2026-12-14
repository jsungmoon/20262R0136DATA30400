# DATA304 review-to-product retrieval

Pipeline: tuned BM25 and a fine-tuned DistilBERT bi-encoder each retrieve 100 candidates, reciprocal rank fusion merges them into a 100-product pool, and a DistilBERT cross-encoder trained with a listwise learning-to-rank objective reranks the pool. The local holdout contains 2,000 of the 20,000 labelled queries (`final-project-data/holdout-seed42.json`).

| Version | Stage 1 | Stage 2 | Holdout R@10 | Kaggle public R@10 |
|---|---|---|---|---|
| v1 | BM25 (title + description, rank-bm25 defaults), top 50 | DistilBERT, pairwise loss | 0.195 | 0.20747 |
| v2 BM25, labelled products excluded | BM25 (title x3 + store + features + description, k1=12, b=1.0, distinct query tokens) | — | 0.596 | 0.28643 |
| v2 BM25 | same, no exclusion | — | 0.5125 | 0.50538 |
| v3 | BM25 top 100 + fine-tuned dense top 100, RRF | DistilBERT, listwise CE over 7 hard negatives, RRF score fusion | after GPU run | after GPU run |

`EXCLUDE_LABELED=1` removes products linked to labelled training instances from the candidates. It helps on the holdout but cuts the public score from 0.505 to 0.286, because test products overlap labelled products, so it is off by default.

## Running the experiment

1. Use Python with NumPy, PyTorch (CUDA recommended) and Transformers. The local preparation used PyTorch 2.6.0 and Transformers 4.57.6. Seeds are fixed to 42 for Python, NumPy and PyTorch.
2. Extract the instructor-provided files into `final-project-data/project_release/`. They must match `project_release.sha256`.
3. Optional: download the five files listed in `distilbert-12040acc.sha256` into `final-project-data/distilbert-12040acc/` from the [pinned DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be). Without them the notebook downloads the same revision.
4. From a fresh clone run `bash run.sh`. It checks the hashes, builds the BM25 v2 candidates (`final-project-data/bm25v2-candidates/`) and a BM25-only submission (`final-project-data/bm25v2-results/`), then fine-tunes the dense retriever, builds the RRF hybrid pool, trains the reranker, picks the fusion weight on the holdout, predicts the 19,858 test queries and validates the CSV.
5. Results appear in `final-project-data/hybrid-ltr-results/`: `holdout.json` for validation and `2023320146_final.csv` for test predictions.

### Running on Kaggle (GPU)

Import `final-project-data/ltr-distilbert.ipynb` into a Kaggle notebook, turn on **Internet** and a **GPU**, and run all cells. No Kaggle dataset is needed: the first cell downloads `project_release.zip` from the course link in the guideline (Google Drive id `1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q`), checks the SHA-256 hashes in `project_release.sha256`, and builds the BM25 v2 candidates. Outputs are written to `/kaggle/working/final-project-data/hybrid-ltr-results/` (`holdout.json`, `2023320146_final.csv`, and the reranker-free ablation `hybrid-only/2023320146_final.csv`).

BM25 candidate generation is deterministic (query terms are summed in sorted order); identical files were produced under different `PYTHONHASHSEED` values. GPU training can still differ slightly across hardware.
