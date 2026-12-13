"""Validate a DATA304 prediction CSV against the official release files."""

import argparse
import csv
import json
from pathlib import Path


def load_ids(path, field):
    with path.open(encoding="utf-8") as source:
        return {str(row[field]) for row in json.load(source)}


def validate(predictions, release):
    products = load_ids(release / "catalog.json", "item_id")
    missing_queries = load_ids(release / "test_queries.json", "query_id")
    columns = ["query_id", *(f"item_id_{rank}" for rank in range(1, 11))]
    expected_rows = len(missing_queries)

    with predictions.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != columns:
            raise ValueError("Header must be query_id followed by item_id_1 through item_id_10.")
        for line, row in enumerate(reader, start=2):
            if len(row) != len(columns):
                raise ValueError(f"Line {line} must have {len(columns)} columns.")
            query_id, *ranked_products = row
            if query_id not in missing_queries:
                raise ValueError(f"Line {line} has an unknown or repeated query ID.")
            if len(set(ranked_products)) != 10 or not products.issuperset(ranked_products):
                raise ValueError(f"Line {line} must contain 10 distinct catalog product IDs.")
            missing_queries.remove(query_id)

    if missing_queries:
        raise ValueError(f"Missing predictions for {len(missing_queries)} test queries.")
    return expected_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--release", type=Path, default=Path(__file__).parent / "project_release")
    args = parser.parse_args()
    try:
        count = validate(args.predictions, args.release)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Validation failed: {error}\n")
    print(f"Validated {count:,} predictions with 10 distinct catalog products each.")
