"""Stage 1 (v2): tuned BM25 over all catalog fields.

Changes from v1 (title + description, rank-bm25 defaults, raw concatenated query):
  * documents = title x TITLE_REPEAT + store + features + description
  * k1 = 12, b = 1.0 (near-linear term frequency, full length normalisation)
  * query = set of distinct tokens over the five reviews (each term counted once)
  * optional EXCLUDE_LABELED: products already linked to a labelled training
    instance are removed from the candidate list (each product occurs in at most
    one instance of the provided data).

Writes per-split candidate caches (top CANDIDATES ids + BM25 scores), a holdout
report and a BM25-only Kaggle submission.
Run from the repository root:  python final-project-data/run_bm25_v2.py
"""
import collections
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

random.seed(42)
np.random.seed(42)

K1 = float(os.environ.get("BM25_K1", 12.0))
B = float(os.environ.get("BM25_B", 1.0))
TITLE_REPEAT = int(os.environ.get("BM25_TITLE_REPEAT", 3))
CANDIDATES = int(os.environ.get("BM25_CANDIDATES", 100))
EXCLUDE_LABELED = os.environ.get("EXCLUDE_LABELED", "0") == "1"

root = Path("final-project-data")
release = root / "project_release"
cache = root / "bm25v2-candidates"
results = root / "bm25v2-results"
cache.mkdir(exist_ok=True)
results.mkdir(exist_ok=True)


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def tokenize(text):
    return re.findall(r"\w+", (text or "").lower())


start = time.monotonic()
catalog = read_json(release / "catalog.json")
labelled = read_json(release / "train_gold.json")
test = read_json(release / "test_queries.json")
holdout_ids = set(read_json(root / "holdout-seed42.json")["validation_query_ids"])
training = [row for row in labelled if row["query_id"] not in holdout_ids]
validation = [row for row in labelled if row["query_id"] in holdout_ids]
assert (len(catalog), len(training), len(validation), len(test)) == (50_000, 18_000, 2_000, 19_858)

product_ids = [item["item_id"] for item in catalog]
position = {pid: i for i, pid in enumerate(product_ids)}
fields = ["title"] * TITLE_REPEAT + ["store", "features", "description"]
documents = [tokenize(" ".join(item.get(f) or "" for f in fields)) for item in catalog]

# BM25 weights, precomputed per (term, document) on an inverted index.
n_docs = len(documents)
lengths = np.array([len(d) for d in documents], dtype=np.float64)
norm = K1 * (1 - B + B * lengths / lengths.mean())
postings = collections.defaultdict(lambda: ([], []))
for index, document in enumerate(documents):
    for term, freq in collections.Counter(document).items():
        postings[term][0].append(index)
        postings[term][1].append(freq)
weights = {}
for term, (docs, freqs) in postings.items():
    docs = np.asarray(docs, dtype=np.int32)
    freqs = np.asarray(freqs, dtype=np.float64)
    idf = max(np.log((n_docs - len(docs) + 0.5) / (len(docs) + 0.5)), 0.0)
    weights[term] = docs, (idf * freqs * (K1 + 1) / (freqs + norm[docs])).astype(np.float32)
del postings, documents
print(f"Indexed {n_docs:,} products in {time.monotonic() - start:.0f}s "
      f"(k1={K1}, b={B}, title x{TITLE_REPEAT}, exclude_labeled={EXCLUDE_LABELED})", flush=True)


def mask_for(items):
    mask = np.zeros(n_docs, dtype=bool)
    mask[[position[i] for i in items]] = True
    return mask


# Validation mimics test: training-split products are known to belong elsewhere.
masks = {
    "training": mask_for({row["item_id"] for row in training}),
    "validation": mask_for({row["item_id"] for row in training}),
    "test": mask_for({row["item_id"] for row in labelled}),
}


def score(reviews):
    scores = np.zeros(n_docs, dtype=np.float32)
    for term in sorted(set(tokenize(" ".join(r.get("text", "") for r in reviews)))):  # fixed order: deterministic float sums
        match = weights.get(term)
        if match is not None:
            scores[match[0]] += match[1]
    return scores


def ranked(row, split):
    scores = score(row["reviews"])
    if EXCLUDE_LABELED:
        keep = position[row["item_id"]] if split == "training" else None
        own = scores[keep] if keep is not None else None
        scores[masks[split]] = -np.inf
        if keep is not None:  # a training query keeps its own product
            scores[keep] = own
    top = np.argpartition(-scores, CANDIDATES)[:CANDIDATES]
    top = top[np.lexsort((top, -scores[top]))]
    return [product_ids[i] for i in top], [round(float(scores[i]), 4) for i in top]


summary = {"k1": K1, "b": B, "title_repeat": TITLE_REPEAT, "candidates": CANDIDATES,
           "exclude_labeled": EXCLUDE_LABELED}
for split, rows in (("validation", validation), ("test", test), ("training", training)):
    found = collections.Counter()
    for offset in range(0, len(rows), 256):
        target = cache / f"{split}-{offset:05d}.json"
        chunk = rows[offset:offset + 256]
        if target.exists():
            part = read_json(target)
            assert [p[0] for p in part] == [r["query_id"] for r in chunk]
        else:
            part = [[row["query_id"], *ranked(row, split)] for row in chunk]
            tmp = target.with_suffix(".part")
            tmp.write_text(json.dumps(part), encoding="utf-8")
            tmp.replace(target)
        if split == "validation":
            for row, (_, ids, _) in zip(chunk, part):
                rank = ids.index(row["item_id"]) + 1 if row["item_id"] in ids else None
                for k in (1, 10, 50, CANDIDATES):
                    found[k] += rank is not None and rank <= k
        print(f"{split}: {min(offset + 256, len(rows)):,}/{len(rows):,}", flush=True)
    if split == "validation":
        summary["holdout_recall"] = {f"@{k}": found[k] / len(rows) for k in sorted(found)}
        print(summary, flush=True)
    if split == "test":
        sys.path.insert(0, str(root))
        from check_submission import validate
        out = results / "2023320146_final.csv"
        with out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", *(f"item_id_{r}" for r in range(1, 11))])
            for offset in range(0, len(rows), 256):
                for qid, ids, _ in read_json(cache / f"test-{offset:05d}.json"):
                    writer.writerow([qid, *ids[:10]])
        print(f"Validated {validate(out, release):,} BM25 v2 predictions -> {out}", flush=True)

(results / "holdout.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Done in {time.monotonic() - start:.0f}s", flush=True)
