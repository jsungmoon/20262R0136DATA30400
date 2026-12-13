#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check project_release.sha256
sha256sum --check distilbert-12040acc.sha256
python final-project-data/run_ltr_candidates.py
python run_notebook.py
python final-project-data/check_submission.py final-project-data/distilbert-ltr-results/2023320146_final.csv
