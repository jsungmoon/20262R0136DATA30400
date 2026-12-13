# DATA304 review-to-product retrieval

The submitted DistilBERT reranker achieved public Recall@10 of 0.20747. It reranks 50 BM25 candidates per query. The local holdout contains 2,000 of the 20,000 labeled queries.

## Running the experiment

1. Use a Linux environment with Bash, Python and a CUDA-enabled PyTorch installation. The local preparation used PyTorch 2.6.0, Transformers 4.57.6 and rank-bm25 0.2.2. Install NumPy, PyTorch, Transformers and rank-bm25 into the same environment. The training run resumed on GPU from a CPU checkpoint. An uninterrupted run with different hardware can produce different weights and rankings.
2. Extract the instructor-provided files into `final-project-data/project_release/`. The repository includes the split identifiers. It expects the official files listed in `project_release.sha256`.
3. Download the five files listed in `distilbert-12040acc.sha256` into `final-project-data/distilbert-12040acc/` from the [pinned DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be). The script checks the hashes before execution.
4. From a fresh clone run `bash run.sh`. This builds BM25 candidates, trains the reranker, evaluates the holdout, predicts test rankings, and validates the CSV. For a fresh training run use a new directory. A saved training state in the results directory resumes training on subsequent runs.
5. Results appear under `final-project-data/distilbert-ltr-results/`. Read `holdout.json` for validation and `2023320146_final.csv` for test predictions. The submitted CSV had SHA-256 `883bdbf40e29246a89024f0a77f71ca4a6d546062af309381f3cf8cadbc79a6f` and 19,858 rows. Use `sha256sum final-project-data/distilbert-ltr-results/2023320146_final.csv` to compare.
