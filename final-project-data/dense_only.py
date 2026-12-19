"""Dense-retrieval-only baseline for the results table (Kaggle public 0.54456).

Ranks each query's candidates by the fine-tuned DistilBERT bi-encoder cosine alone,
using the score files written by ltr-distilbert.ipynb. On the holdout this gives
Recall@10 0.5205, the same as full-catalog dense retrieval (0.520 in holdout.json).

usage: python dense_only.py [hybrid-ltr-results dir] [output csv]
"""
import csv
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
results = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "hybrid-ltr-results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "dense-only" / "2023320146_final.csv"


def top10(row):
    order = sorted(zip(row["cos"], row["ids"]), key=lambda t: -t[0])
    return [item for _, item in order[:10]]


gold_path = here / "project_release" / "train_gold.json"
if gold_path.exists() and (results / "holdout-scores.jsonl").exists():
    gold = {r["query_id"]: r["item_id"] for r in json.loads(gold_path.read_text(encoding="utf-8"))}
    hit = n = 0
    with open(results / "holdout-scores.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n += 1
            hit += gold[row["query_id"]] in top10(row)
    print(f"holdout dense-only Recall@10 = {hit / n:.4f} ({n} queries)")

out.parent.mkdir(parents=True, exist_ok=True)
with open(results / "test-scores.jsonl", encoding="utf-8") as f, open(out, "w", newline="") as g:
    writer = csv.writer(g)
    writer.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
    for line in f:
        row = json.loads(line)
        writer.writerow([row["query_id"]] + top10(row))
print(f"wrote {out}")
