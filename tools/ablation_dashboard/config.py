"""Shared constants for the ablation dashboard (labels, colors, paths)."""

from __future__ import annotations

from pathlib import Path

# Repository root is two levels above this package (tools/ablation_dashboard/).
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT_DIR = "output_100"
OUTPUT_DIR_ENV_VAR = "ABLATION_OUTPUT_DIR"

# Reports for the newer entities-anchor method live in a flat `output/{dataset}/`
# layout (markdown only) rather than the `output_100/{dataset}_output_100/` layout.
DEFAULT_ENTITIES_OUTPUT_DIR = "output"
ENTITIES_OUTPUT_DIR_ENV_VAR = "ABLATION_ENTITIES_OUTPUT_DIR"

# Chunking approach suffixes and retrieval modes in the 4x3 ablation matrix.
COLLECTION_SUFFIXES: tuple[str, ...] = (
    "fixed_token",
    "llm_chunks",
    "enriched_chunks",
    "enriched_chunks_forced",
    "enriched_chunks_entities",
)
RETRIEVAL_MODES: tuple[str, ...] = ("dense_only", "hybrid", "queries_only", "dense_fusion")

SUFFIX_LABELS: dict[str, str] = {
    "fixed_token": "Fixed Token",
    "llm_chunks": "LLM Chunks",
    "enriched_chunks": "Enriched (Semantic GMM)",
    "enriched_chunks_forced": "Enriched Forced",
    "enriched_chunks_entities": "Enriched + Entities (new)",
}
MODE_LABELS: dict[str, str] = {
    "dense_only": "Dense Only",
    "hybrid": "Hybrid",
    "queries_only": "Queries Only",
    "dense_fusion": "Dense Fusion",
}
SUFFIX_COLORS: dict[str, str] = {
    "fixed_token": "#94A3B8",
    "llm_chunks": "#64748B",
    "enriched_chunks": "#006D77",
    "enriched_chunks_forced": "#83C5BE",
    "enriched_chunks_entities": "#E29578",
}

# Canonical metric column names in the metrics DataFrame.
METRIC_COLUMNS: tuple[str, ...] = ("hit_at_3", "mrr", "precision_at_3")
METRIC_LABELS: dict[str, str] = {
    "hit_at_3": "Hit@3",
    "mrr": "MRR",
    "precision_at_3": "Precision@3",
}

JSON_REPORT_FILENAME = "comparison_report.json"
MD_REPORT_FILENAME = "comparison_report.md"
