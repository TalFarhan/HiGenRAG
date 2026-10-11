"""
Dataset-scoped output paths and Qdrant collection names.

Every artifact for a dataset lives under ``output/<dataset>/`` so runs for
different corpora (e.g. scifact vs topiocqa) never overwrite each other.
"""

from __future__ import annotations

from pathlib import Path

# Base collection names for the 7 active ablation chunking methods (unprefixed).
# The active matrix is: fixed_token, llm_boundary, and the four N=3 multi-query
# GMM variants (global/local x selective/forced) plus the entity-anchor variant.
# Legacy N=1 GMM collection names live in ``src/pipeline/archive_methods.py``.
COLLECTION_FIXED_TOKEN = "fixed_token"
COLLECTION_LLM_CHUNKS = "llm_chunks"
COLLECTION_ENRICHED_CHUNKS_MULTI = "enriched_chunks_multi"
COLLECTION_ENRICHED_CHUNKS_MULTI_FORCED = "enriched_chunks_multi_forced"
COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI = "enriched_chunks_local_multi"
COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI_FORCED = "enriched_chunks_local_multi_forced"
COLLECTION_ENRICHED_CHUNKS_ENTITIES = "enriched_chunks_entities"

# Legacy names kept for reading older on-disk artefacts.
COLLECTION_BASELINE_CHAR = "baseline_char"
COLLECTION_BASELINE_SENTENCE_WINDOW = "baseline_sentence_window"

QUERIES_ONLY_COLLECTION_SUFFIX = "_queries_only"

METHOD_COLLECTION_KEYS: dict[str, str] = {
    "fixed_token": COLLECTION_FIXED_TOKEN,
    "llm_boundary": COLLECTION_LLM_CHUNKS,
    "semantic_gmm_multi": COLLECTION_ENRICHED_CHUNKS_MULTI,
    "semantic_gmm_multi_forced": COLLECTION_ENRICHED_CHUNKS_MULTI_FORCED,
    "semantic_gmm_local_multi": COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI,
    "semantic_gmm_local_multi_forced": COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI_FORCED,
    "semantic_gmm_entities": COLLECTION_ENRICHED_CHUNKS_ENTITIES,
}

# Opt-in variants that enforce the 256-token chunk minimum. They are kept out of
# the active matrix so default runs and existing reports are unchanged.
COLLECTION_LLM_CHUNKS_MIN256 = "llm_chunks_min256"
COLLECTION_ENRICHED_CHUNKS_MULTI_MIN256 = "enriched_chunks_multi_min256"

MIN_SIZE_METHOD_COLLECTION_KEYS: dict[str, str] = {
    "llm_boundary_min256": COLLECTION_LLM_CHUNKS_MIN256,
    "semantic_gmm_multi_min256": COLLECTION_ENRICHED_CHUNKS_MULTI_MIN256,
}


def normalize_dataset_name(dataset_name: str) -> str:
    """Return a short filesystem-safe dataset slug (e.g. ``beir/scifact`` -> ``scifact``)."""
    return dataset_name.strip().lower().split("/")[-1]


def output_root(dataset_name: str) -> Path:
    return Path("output") / normalize_dataset_name(dataset_name)


def ablation_dir(dataset_name: str) -> Path:
    return output_root(dataset_name) / "ablation"


def raw_chunks_dir(dataset_name: str) -> Path:
    return ablation_dir(dataset_name) / "raw_chunks"


def enriched_chunks_dir(dataset_name: str) -> Path:
    return ablation_dir(dataset_name) / "enriched_chunks"


def anchors_dir(dataset_name: str) -> Path:
    return ablation_dir(dataset_name) / "anchors"


def qdrant_db_path(dataset_name: str) -> Path:
    return output_root(dataset_name) / "qdrant_db"


def comparison_report_json(dataset_name: str) -> Path:
    return output_root(dataset_name) / "comparison_report.json"


def comparison_report_md(dataset_name: str) -> Path:
    return output_root(dataset_name) / "comparison_report.md"


def evaluation_report_json(dataset_name: str) -> Path:
    return output_root(dataset_name) / "evaluation_report.json"


def corpus_cache_path(dataset_name: str) -> Path:
    """Cached evidence-filtered corpus JSON for datasets with expensive full corpora."""
    return output_root(dataset_name) / "corpus_evidence_filtered.json"


def prefixed_collection(dataset_name: str, base_name: str) -> str:
    """Prefix a Qdrant collection name with the dataset slug (e.g. ``topiocqa_baseline_char``)."""
    slug = normalize_dataset_name(dataset_name)
    if base_name.startswith(f"{slug}_"):
        return base_name
    return f"{slug}_{base_name}"


def queries_only_collection_name(dataset_name: str, base_collection: str) -> str:
    return prefixed_collection(
        dataset_name,
        f"{base_collection}{QUERIES_ONLY_COLLECTION_SUFFIX}",
    )


def method_collections(
    dataset_name: str, include_min_size: bool = False
) -> dict[str, dict[str, str]]:
    """Return METHODS-style registry with dataset-prefixed Qdrant collection names.

    ``include_min_size`` adds the opt-in ``*_min256`` variants.
    """
    slug = normalize_dataset_name(dataset_name)
    out: dict[str, dict[str, str]] = {}
    labels = {
        "fixed_token": "Fixed-size token (512 / 10% overlap)",
        "llm_boundary": "Local semantic boundary (embedding)",
        "semantic_gmm_multi": "Global semantic GMM (multi-query anchors, N=3, selective)",
        "semantic_gmm_multi_forced": "Global semantic GMM (multi-query anchors, N=3, forced)",
        "semantic_gmm_local_multi": (
            "Local semantic GMM (per-document boundaries, multi-query anchors, N=3, selective)"
        ),
        "semantic_gmm_local_multi_forced": (
            "Local semantic GMM (per-document boundaries, multi-query anchors, N=3, forced)"
        ),
        "semantic_gmm_entities": "Global semantic GMM (entity-driven anchors)",
        "llm_boundary_min256": "Local semantic boundary (embedding, min 256 tokens enforced)",
        "semantic_gmm_multi_min256": (
            "Global semantic GMM (multi-query anchors, N=3, selective, min 256 tokens enforced)"
        ),
    }
    registry = dict(METHOD_COLLECTION_KEYS)
    if include_min_size:
        registry.update(MIN_SIZE_METHOD_COLLECTION_KEYS)
    for method, base in registry.items():
        collection = prefixed_collection(slug, base)
        out[method] = {
            "label": labels[method],
            "collection": collection,
            "queries_only_collection": queries_only_collection_name(slug, base),
        }
    return out
