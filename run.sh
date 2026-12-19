#!/usr/bin/env bash
# Reproduces the best Kaggle submission (public Recall@10 0.76150).
# The notebooks need a CUDA GPU (run on Kaggle with 2x T4: about 4.6 h and 9.8 h).
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check project_release.sha256
# The DistilBERT checkpoint is optional locally: without it the notebook downloads the pinned revision.
if [ -d final-project-data/distilbert-12040acc ]; then sha256sum --check distilbert-12040acc.sha256; fi
python final-project-data/run_bm25_v2.py              # stage 1a: tuned BM25 candidates + BM25-only submission
python run_notebook.py ltr-distilbert.ipynb           # stages 1b-2: dense bi-encoder, RRF pool, ELECTRA-base reranker -> hybrid-ltr-results/
python run_notebook.py v7-electra-large-all.ipynb     # stage 3: ELECTRA-large on all labelled queries, top-30 cascade -> v7-results/
python final-project-data/one_to_one.py               # post-processing: one-to-one prior -> final/2023320146_final.csv
python final-project-data/check_submission.py final-project-data/final/2023320146_final.csv
# Ablations reported in the README and the report (need hybrid-ltr-results/ from above):
#   python run_notebook.py v5-electra-large.ipynb     # ELECTRA-large on the 18,000 training queries, cascade weight tuned on the holdout
#   python run_notebook.py v6-wide-cascade.ipynb      # reuses the v5 model, tunes the cascade depth on the holdout
#   python final-project-data/one_to_one.py final-project-data/v6-results final-project-data/final-v6/2023320146_final.csv
#   python final-project-data/dense_only.py             # dense retrieval alone -> dense-only/2023320146_final.csv
