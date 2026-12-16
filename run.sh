#!/usr/bin/env bash
# Reproduces the best Kaggle submission (public Recall@10 0.75324).
# Stages 2-4 need a CUDA GPU (they were run on Kaggle with 2x T4: about 4.6 h, 7.5 h and 1.5 h).
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check project_release.sha256
# The DistilBERT checkpoint is optional locally: without it the notebook downloads the pinned revision.
if [ -d final-project-data/distilbert-12040acc ]; then sha256sum --check distilbert-12040acc.sha256; fi
python final-project-data/run_bm25_v2.py            # stage 1a: tuned BM25 candidates + BM25-only submission
python run_notebook.py ltr-distilbert.ipynb         # stages 1b-2: dense bi-encoder, RRF pool, ELECTRA-base reranker -> hybrid-ltr-results/
python run_notebook.py v5-electra-large.ipynb       # stage 3: train ELECTRA-large, cascade on the top 30 -> v5-results/ (incl. the model)
python run_notebook.py v6-wide-cascade.ipynb        # stage 3: reuse the v5 model, tune the cascade depth K on the holdout -> v6-results/
python final-project-data/one_to_one.py             # post-processing: one-to-one prior -> final/2023320146_final.csv
python final-project-data/check_submission.py final-project-data/final/2023320146_final.csv
