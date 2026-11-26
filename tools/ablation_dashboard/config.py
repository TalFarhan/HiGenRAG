"""Shared constants for the ablation dashboard (labels, colors, paths)."""

from __future__ import annotations

from pathlib import Path

# Repository root is two levels above this package (tools/ablation_dashboard/).
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT_DIR = "output"
OUTPUT_DIR_ENV_VAR = "ABLATION_OUTPUT_DIR"
EXPERIMENTS_DIR_NAME = "output_experiments"

# The four chunkers that were run on all five datasets. The main charts show only these.
CORE_METHODS: tuple[str, ...] = (
    "fixed_token",
    "llm_boundary",
    "semantic_gmm_multi",
    "semantic_gmm_local_multi",
)
# Same cuts, plus the full-coverage anchor assignment. Forced does not change the
# chunk boundaries; every chunk receives its majority-topic query. This is the
# comparison that answers whether a query can stand in for the chunk body.
ANCHOR_QUERY_METHODS: tuple[str, ...] = (
    "fixed_token",
    "llm_boundary",
    "semantic_gmm_multi",
    "semantic_gmm_multi_forced",
    "semantic_gmm_local_multi",
    "semantic_gmm_local_multi_forced",
    "semantic_gmm_entities",
)
# Same four cuts under the names used in the QASPER chunking reports.
QASPER_CORE_METHODS: tuple[str, ...] = (
    "fixed_512",
    "llm_boundary",
    "gmm_global",
    "gmm_local",
)

# Canonical method identifiers shown in the dashboard (research method names).
COLLECTION_SUFFIXES: tuple[str, ...] = CORE_METHODS

# Collection-name suffixes in comparison_report.json map onto the canonical methods.
# Reports store Qdrant collection names (e.g. fiqa_llm_chunks) rather than method ids.
COLLECTION_SUFFIX_ALIASES: dict[str, str] = {
    "fixed_token": "fixed_token",
    "llm_chunks": "llm_boundary",
    "llm_boundary": "llm_boundary",
    "enriched_chunks": "semantic_gmm",
    "enriched_chunks_forced": "semantic_gmm_forced",
    "enriched_chunks_multi": "semantic_gmm_multi",
    "enriched_chunks_multi_forced": "semantic_gmm_multi_forced",
    "enriched_chunks_local_multi": "semantic_gmm_local_multi",
    "enriched_chunks_local_multi_forced": "semantic_gmm_local_multi_forced",
    "enriched_chunks_entities": "semantic_gmm_entities",
    "llm_chunks_min256": "llm_boundary_min256",
    "llm_boundary_min256": "llm_boundary_min256",
    "enriched_chunks_multi_min256": "semantic_gmm_multi_min256",
    "semantic_gmm_multi_min256": "semantic_gmm_multi_min256",
    "semantic_gmm": "semantic_gmm",
    "semantic_gmm_forced": "semantic_gmm_forced",
    "semantic_gmm_multi": "semantic_gmm_multi",
    "semantic_gmm_multi_forced": "semantic_gmm_multi_forced",
    "semantic_gmm_local_multi": "semantic_gmm_local_multi",
    "semantic_gmm_local_multi_forced": "semantic_gmm_local_multi_forced",
    "semantic_gmm_entities": "semantic_gmm_entities",
}

RETRIEVAL_MODES: tuple[str, ...] = ("dense_only", "hybrid", "queries_only", "dense_fusion")

SUFFIX_LABELS: dict[str, str] = {
    "fixed_token": "Fixed Token",
    "llm_boundary": "Semantic",
    "llm_chunks": "Semantic",
    "semantic_gmm": "Semantic GMM (legacy)",
    "semantic_gmm_forced": "Semantic GMM Forced (legacy)",
    "semantic_gmm_multi": "Semantic GMM (Global)",
    "semantic_gmm_multi_forced": "Semantic GMM (Global, Forced)",
    "semantic_gmm_local_multi": "Semantic GMM (Local)",
    "semantic_gmm_local_multi_forced": "Semantic GMM (Local, Forced)",
    "semantic_gmm_entities": "Semantic GMM + Entities",
    "llm_boundary_min256": "Semantic (min256)",
    "semantic_gmm_multi_min256": "Semantic GMM (Global, min256)",
    "enriched_chunks": "Semantic GMM (legacy)",
    "enriched_chunks_forced": "Semantic GMM Forced (legacy)",
    "fixed_128": "Fixed 128 (control)",
    "random_like_gmm": "Random boundaries, GMM sizes (control)",
}

MODE_LABELS: dict[str, str] = {
    "dense_only": "Dense Only",
    "hybrid": "Hybrid",
    "queries_only": "Queries Only",
    "dense_fusion": "Dense Fusion",
}

DATASET_LABELS: dict[str, str] = {
    "fiqa": "FiQA",
    "hotpotqa": "HotpotQA",
    "qasper": "QASPER",
    "scifact": "SciFact",
    "topiocqa": "TopiOCQA",
}

SUFFIX_COLORS: dict[str, str] = {
    "fixed_token": "#94A3B8",
    "llm_boundary": "#64748B",
    "semantic_gmm_multi": "#006D77",
    "semantic_gmm_multi_forced": "#83C5BE",
    "semantic_gmm_local_multi": "#0A9396",
    "semantic_gmm_local_multi_forced": "#94D2BD",
    "semantic_gmm_entities": "#E29578",
    "llm_boundary_min256": "#334155",
    "semantic_gmm_multi_min256": "#003F45",
    "semantic_gmm": "#006D77",
    "semantic_gmm_forced": "#83C5BE",
    "fixed_128": "#F4A261",
    "random_like_gmm": "#E63946",
}

DATASET_COLORS: dict[str, str] = {
    "fiqa": "#006D77",
    "hotpotqa": "#E29578",
    "qasper": "#9B2226",
    "scifact": "#0A9396",
    "topiocqa": "#64748B",
}

# Canonical metric column names in the metrics DataFrame.
METRIC_COLUMNS: tuple[str, ...] = ("hit_at_3", "mrr", "precision_at_3")
METRIC_LABELS: dict[str, str] = {
    "hit_at_3": "Hit@3",
    "mrr": "MRR",
    "precision_at_3": "P@3",
}

JSON_REPORT_FILENAME = "comparison_report.json"
MD_REPORT_FILENAME = "comparison_report.md"
METHODOLOGY_FILENAME = "methodology.md"
