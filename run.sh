#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check project_release.sha256
# The DistilBERT checkpoint is optional locally: without it the notebook downloads the pinned revision.
if [ -d final-project-data/distilbert-12040acc ]; then sha256sum --check distilbert-12040acc.sha256; fi
python final-project-data/run_bm25_v2.py          # stage 1: tuned BM25 candidates + BM25-only submission
python run_notebook.py                            # stages 2-4: dense fine-tune, RRF hybrid pool, reranker, predict test
python final-project-data/check_submission.py final-project-data/hybrid-ltr-results/2023320146_final.csv
