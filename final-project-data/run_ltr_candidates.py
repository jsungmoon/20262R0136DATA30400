import csv
import json
import sys
import time
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path("final-project-data")
sys.path.insert(0, str(root / ".python-deps"))
notebook = json.loads((root / "bm25-workbench.ipynb").read_text(encoding="utf-8"))
scope = {}
start = time.monotonic()
for cell in notebook["cells"][1:3]:
    exec("".join(cell["source"]), scope)
model = scope["bm25"]
validation = scope["validation"]
product_ids = scope["product_ids"]
tokenize = scope["tokenize"]
postings = defaultdict(lambda: (array("I"), array("I")))
for index, document in enumerate(model.doc_freqs):
    for term, freq in document.items():
        docs, counts = postings[term]
        docs.append(index)
        counts.append(freq)

norm = model.k1 * (1 - model.b + model.b * np.array(model.doc_len) / model.avgdl)
weighted = {}
for term, (docs, counts) in postings.items():
    index = np.asarray(docs)
    frequency = np.asarray(counts)
    weighted[term] = index, model.idf[term] * (
        frequency * (model.k1 + 1) / (frequency + norm[index])
    )
del postings

def score(reviews):
    scores = np.zeros(model.corpus_size)
    for term in tokenize(" ".join(review.get("text", "") for review in reviews)):
        match = weighted.get(term)
        if match is not None:
            docs, weights = match
            scores[docs] += weights
    return scores

def top(scores):
    return [product_ids[i] for i in np.argsort(-scores, kind="stable")[:10]]

for index in (0, 1, 17, 319, 999, 1999):
    reviews = validation[index]["reviews"]
    reference = model.get_scores(tokenize(" ".join(review.get("text", "") for review in reviews)))
    accelerated = score(reviews)
    np.testing.assert_array_equal(reference, accelerated)
    assert top(reference) == top(accelerated)
print("Exact score and ranking parity on six holdout queries.", flush=True)


cache = root / "ltr-candidates"
cache.mkdir(exist_ok=True)
test = json.loads((root / "project_release" / "test_queries.json").read_text(encoding="utf-8"))
for split, records in (("training", scope["training"]), ("validation", validation), ("test", test)):
    for start in range(0, len(records), 256):
        chunk = records[start:start + 256]
        target = cache / f"{split}-{start:05d}.json"
        if target.exists():
            saved = json.loads(target.read_text(encoding="utf-8"))
            assert [row[0] for row in saved] == [row["query_id"] for row in chunk]
            continue
        result = []
        for row in chunk:
            ranks = np.argsort(-score(row["reviews"]), kind="stable")[:50]
            ranked_ids = [product_ids[index] for index in ranks]
            assert len(set(ranked_ids)) == 50
            result.append([row["query_id"], ranked_ids])
        temporary = target.with_suffix(".part")
        temporary.write_text(json.dumps(result), encoding="utf-8")
        temporary.replace(target)
        print(f"{split}: {min(start + len(chunk), len(records)):,}/{len(records):,}", flush=True)
