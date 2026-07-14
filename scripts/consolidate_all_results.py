"""Consolidate every ablation comparison report into a single unified JSON.

Scans both result layouts and merges them:
  - output_100/{dataset}_output_100/{dataset}/comparison_report.json  (4 baseline methods)
  - output/{dataset}/comparison_report.json                           (new entities method)

The output file contains:
  - "summary_matrix": a flat list of every dataset x collection x mode cell with its
    headline metrics (fast to scan / load into pandas).
  - "datasets": the full per-dataset reports (metadata + cells), preserving the
    per-claim detailed_results unless --no-details is passed.

Usage:
    python scripts/consolidate_all_results.py
    python scripts/consolidate_all_results.py --no-details -o output/all_results_summary.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_NAME = "comparison_report.json"


def discover_reports() -> list[tuple[str, Path]]:
    """Return (dataset, json_path) pairs for every comparison report found."""
    found: list[tuple[str, Path]] = []

    # Layout A: output_100/{dataset}_output_100/{dataset}/comparison_report.json
    output_100 = REPO_ROOT / "output_100"
    if output_100.is_dir():
        for child in sorted(output_100.iterdir()):
            if not child.is_dir() or not child.name.endswith("_output_100"):
                continue
            dataset = child.name[: -len("_output_100")]
            report = child / dataset / REPORT_NAME
            if report.is_file():
                found.append((dataset, report))

    # Layout B: output/{dataset}/comparison_report.json
    output_dir = REPO_ROOT / "output"
    if output_dir.is_dir():
        for child in sorted(output_dir.iterdir()):
            if not child.is_dir():
                continue
            report = child / REPORT_NAME
            if report.is_file():
                found.append((child.name, report))

    return found


def approach_from_collection(collection: str, dataset: str) -> str:
    """Strip the dataset prefix from a collection name."""
    prefix = f"{dataset}_"
    if collection.startswith(prefix):
        return collection[len(prefix) :]
    return collection


def build_summary_rows(dataset: str, source_file: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one report's cells into compact metric rows."""
    rows: list[dict[str, Any]] = []
    for cell in payload.get("cells") or []:
        collection = cell.get("collection")
        mode = cell.get("mode")
        if not collection or not mode:
            continue
        metrics = cell.get("summary_metrics") or {}
        rows.append(
            {
                "dataset": dataset,
                "collection": collection,
                "approach": approach_from_collection(str(collection), dataset),
                "mode": mode,
                "hit_at_3": metrics.get("hit_at_k"),
                "mrr": metrics.get("mrr"),
                "precision_at_3": metrics.get("precision_at_k"),
                "total_claims": metrics.get("total_claims"),
                "hits": metrics.get("hits"),
                "source_file": source_file,
            }
        )
    return rows


def strip_details(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of the report with per-claim detailed_results removed."""
    slim = {"metadata": payload.get("metadata", {}), "cells": []}
    for cell in payload.get("cells") or []:
        cell_copy = {k: v for k, v in cell.items() if k != "detailed_results"}
        slim["cells"].append(cell_copy)
    return slim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=REPO_ROOT / "output" / "all_results_combined.json",
        help="Destination JSON path (default: output/all_results_combined.json).",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Drop per-claim detailed_results to keep the file small.",
    )
    args = parser.parse_args()

    reports = discover_reports()
    if not reports:
        raise SystemExit("No comparison_report.json files found under output/ or output_100/.")

    datasets: dict[str, dict[str, Any]] = {}
    summary_matrix: list[dict[str, Any]] = []
    sources: list[str] = []

    for dataset, path in reports:
        rel = path.relative_to(REPO_ROOT).as_posix()
        sources.append(rel)
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)

        summary_matrix.extend(build_summary_rows(dataset, rel, payload))

        report_entry = strip_details(payload) if args.no_details else payload
        report_entry = {"source_file": rel, **report_entry}

        datasets.setdefault(dataset, {"reports": []})
        datasets[dataset]["reports"].append(report_entry)

    consolidated = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "num_datasets": len(datasets),
        "num_reports": len(reports),
        "num_summary_cells": len(summary_matrix),
        "details_included": not args.no_details,
        "summary_matrix": summary_matrix,
        "datasets": datasets,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(consolidated, handle, ensure_ascii=False, indent=2)

    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.output.relative_to(REPO_ROOT).as_posix()} ({size_mb:.1f} MB)")
    print(f"  datasets: {sorted(datasets)}")
    print(f"  reports merged: {len(reports)}")
    print(f"  summary cells: {len(summary_matrix)}")


if __name__ == "__main__":
    main()
