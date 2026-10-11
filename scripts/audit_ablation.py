"""Quick audit of the on-disk ablation artefacts.

Reports raw chunk count, enriched chunk count, average / median tokens,
BIC-selected K, presence of anchor_queries / keywords in payloads, and
which Qdrant collections exist locally.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_paths import ablation_dir, method_collections, normalize_dataset_name

DEFAULT_METHODS = tuple(method_collections("topiocqa").keys())


def _load_json(path: Path) -> list | dict | None:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ablation artefacts on disk.")
    parser.add_argument("--dataset", default="topiocqa", help="Dataset slug (default: topiocqa)")
    args = parser.parse_args()

    slug = normalize_dataset_name(args.dataset)
    base = ablation_dir(slug)
    methods = DEFAULT_METHODS

    print(f"Dataset: {slug}  base: {base}")
    print(f"{'Method':<18} {'Raw':>5} {'Enr':>5} {'K':>3} {'AvgTok':>7} {'MedTok':>7} {'anchors':>9} {'kw':>6}")
    print("-" * 72)
    for m in methods:
        raw = _load_json(base / "raw_chunks" / f"{m}.json") or []
        enr = _load_json(base / "enriched_chunks" / f"{m}.json") or []
        anchors = _load_json(base / "anchors" / f"{m}.json") or {}
        tokens = [int(c.get("token_count") or 0) for c in enr]
        avg = round(sum(tokens) / len(tokens), 1) if tokens else 0
        med = int(statistics.median(tokens)) if tokens else 0
        has_anchors = sum(1 for c in enr if c.get("anchor_queries"))
        has_kw = sum(1 for c in enr if c.get("keywords"))
        k = anchors.get("k", "-") if isinstance(anchors, dict) else "-"
        print(f"{m:<18} {len(raw):>5} {len(enr):>5} {k:>3} {avg:>7} {med:>7} {has_anchors:>9} {has_kw:>6}")


if __name__ == "__main__":
    main()
