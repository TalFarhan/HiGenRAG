"""
Export QA pairs (the "golden dataset") for the supported benchmarks to flat CSVs.

Each row maps a single query to a single relevant (evidence) document. A query
that has several relevant documents appears on multiple rows (one-to-many).

Works uniformly for BEIR datasets (scifact, fiqa, hotpotqa) via ``ir_datasets``
and for TopiOCQA via HuggingFace + Zenodo gold passages, by reusing the shared
loaders in :mod:`src.data.dataset_loader`.

Usage:
    python scripts/export_qa_pairs.py                 # export all datasets
    python scripts/export_qa_pairs.py scifact fiqa    # export selected datasets
"""

import csv
import os
import sys

# Allow running as a plain script (``python scripts/export_qa_pairs.py``).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_loader import (  # noqa: E402
    load_corpus,
    load_queries_with_ground_truth,
)
from src.data.dataset_paths import normalize_dataset_name  # noqa: E402

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "full_data_dump")

# Supported datasets exported by default.
DEFAULT_DATASETS = ["scifact", "fiqa", "hotpotqa", "topiocqa"]

FIELDNAMES = ["Query_ID", "Claim_Text", "Evidence_Doc_ID", "Evidence_Text"]


def output_path_for(dataset_name: str) -> str:
    slug = normalize_dataset_name(dataset_name)
    return os.path.join(OUTPUT_DIR, f"{slug}_qa_pairs.csv")


def collect_qa_pairs(dataset_name):
    """Yield one row per (query, relevant-document) pair for *dataset_name*."""
    corpus = load_corpus(dataset_name)
    corpus_lookup = {str(doc["doc_id"]): doc.get("text", "") for doc in corpus}
    indexed_doc_ids = set(corpus_lookup)

    queries = load_queries_with_ground_truth(dataset_name, indexed_doc_ids)

    for query in queries:
        query_id = query["claim_id"]
        claim_text = query["text"]
        for doc_id in sorted(query["ground_truth_doc_ids"]):
            yield {
                "Query_ID": query_id,
                "Claim_Text": claim_text,
                "Evidence_Doc_ID": doc_id,
                "Evidence_Text": corpus_lookup.get(str(doc_id), ""),
            }


def export_to_csv(rows, path):
    """Write QA-pair rows to a UTF-8 CSV file, returning the row count."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        count = 0
        for row in rows:
            writer.writerow(row)
            count += 1

    return count


def export_dataset(dataset_name):
    slug = normalize_dataset_name(dataset_name)
    path = output_path_for(slug)
    print(f"\n=== Exporting golden dataset: {slug} ===")
    rows = collect_qa_pairs(slug)
    print(f"Writing CSV to {path} ...")
    total = export_to_csv(rows, path)
    print(f"Done. {total:,} QA-pair rows written for {slug}.")
    return total


def main():
    datasets = sys.argv[1:] or DEFAULT_DATASETS
    grand_total = 0
    for dataset_name in datasets:
        try:
            grand_total += export_dataset(dataset_name)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR exporting {dataset_name}: {exc}")

    print(f"\nAll done. {grand_total:,} total QA-pair rows across {len(datasets)} dataset(s).")


if __name__ == "__main__":
    main()
