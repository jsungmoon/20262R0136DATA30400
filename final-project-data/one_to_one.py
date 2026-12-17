"""Post-processing: one-to-one prior within the test set.

All 20,000 training answers are distinct products, so a product is the answer to at most one query of a split.
Each query's cascade scores (z(stage 2) + w * z(ELECTRA-large) over the top-K) become a softmax with temperature T.
A product keeps its place only for the query that gives it the highest probability, or where its probability is at
least 1/TAU of that maximum; elsewhere it is moved behind the other candidates. T and TAU were tuned on the holdout.

usage: python one_to_one.py [v7-results or v6-results dir] [output csv]
"""
import csv, json, sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
results = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "v7-results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "final" / "2023320146_final.csv"
T, TAU = 2.0, 3.0
if (results / "holdout.json").exists():  # v6: depth and weight tuned on the holdout
    report = json.loads((results / "holdout.json").read_text(encoding="utf-8"))
    K, W = report["best_k"], report["best_w"]
else:  # v7: trained on all labelled queries, fixed v5 holdout settings
    report = json.loads((results / "train.json").read_text(encoding="utf-8"))
    K, W = report["cascade_k"], report["w"]


def z(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


def load(path):
    rows = []
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        k = min(K, len(d["large"]))
        s = z(d["v4"][:k]) + W * z(d["large"][:k])
        order = np.argsort(-s, kind="stable")
        rows.append((d["query_id"], [d["ids"][i] for i in order], s[order]))
    return rows


def one_to_one(rows):
    probs = [np.exp((s - s.max()) / T) / np.exp((s - s.max()) / T).sum() for _, _, s in rows]
    best = {}
    for qi, ((_, ids, _), p) in enumerate(zip(rows, probs)):
        for pid, pr in zip(ids, p):
            if pid not in best or pr > best[pid][0]:
                best[pid] = (pr, qi)
    tops = []
    for qi, ((_, ids, _), p) in enumerate(zip(rows, probs)):
        keep = [pid for pid, pr in zip(ids, p) if best[pid][1] == qi or best[pid][0] < TAU * pr]
        kept = set(keep)
        tops.append((keep + [pid for pid in ids if pid not in kept])[:10])
    return tops


gold_path = here / "project_release" / "train_gold.json"
if gold_path.exists() and (results / "holdout-large.jsonl").exists():
    gold = {r["query_id"]: r["item_id"] for r in json.loads(gold_path.read_text(encoding="utf-8"))}
    hold = load(results / "holdout-large.jsonl")
    before = np.mean([gold[q] in ids[:10] for q, ids, _ in hold])
    after = np.mean([gold[q] in t for (q, _, _), t in zip(hold, one_to_one(hold))])
    print(f"holdout Recall@10: cascade {before:.4f}, with one-to-one prior {after:.4f}")

test = load(results / "test-large.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
    for (q, _, _), top in zip(test, one_to_one(test)):
        writer.writerow([q] + top)
print(f"wrote {out}")
