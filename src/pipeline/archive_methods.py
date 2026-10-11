"""Archived (inactive) N=1 GMM ablation methods.

This module records the legacy single-query (N=1) semantic-GMM ablation
methods that were retired when the active matrix was reduced to exactly seven
methods (see :data:`src.data.dataset_paths.METHOD_COLLECTION_KEYS`).

The active pipeline no longer executes, enriches, indexes, or evaluates any of
the methods listed here. They are preserved only so older on-disk artefacts
(raw/enriched chunks, anchors, and Qdrant collections produced before the
refactor) can still be located and read for archival or comparison purposes.

Nothing in :mod:`src.pipeline.run_comparison` imports these names at runtime;
the base chunking helpers (``chunk_semantic_gmm`` and
``chunk_semantic_gmm_local``) intentionally stay in ``run_comparison`` because
the active N=3 multi-query variants depend on them.

All comments and identifiers are in English to keep the ablation suite
consistent.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Legacy (unprefixed) Qdrant collection names for the archived N=1 methods.
# Retained here only for reading pre-refactor artefacts; never written by the
# active pipeline.
# ---------------------------------------------------------------------------
COLLECTION_ENRICHED_CHUNKS = "enriched_chunks"
COLLECTION_ENRICHED_CHUNKS_FORCED = "enriched_chunks_forced"
COLLECTION_ENRICHED_CHUNKS_LOCAL = "enriched_chunks_local"
COLLECTION_ENRICHED_CHUNKS_LOCAL_FORCED = "enriched_chunks_local_forced"

# The archived single-query (N=1) semantic-GMM methods and the legacy raw-chunk
# key each one used to reuse. ``semantic_gmm`` / ``semantic_gmm_local`` were the
# base chunkers; ``*_forced`` reused those raw chunks with forced anchor
# coverage during enrichment.
ARCHIVED_METHOD_COLLECTION_KEYS: dict[str, str] = {
    "semantic_gmm": COLLECTION_ENRICHED_CHUNKS,
    "semantic_gmm_forced": COLLECTION_ENRICHED_CHUNKS_FORCED,
    "semantic_gmm_local": COLLECTION_ENRICHED_CHUNKS_LOCAL,
    "semantic_gmm_local_forced": COLLECTION_ENRICHED_CHUNKS_LOCAL_FORCED,
}

# Flat list of archived method names for quick membership checks / assertions.
ARCHIVED_METHODS: tuple[str, ...] = tuple(ARCHIVED_METHOD_COLLECTION_KEYS.keys())

# Legacy raw-chunk key each archived method mapped onto before the refactor.
ARCHIVED_RAW_CHUNK_METHOD: dict[str, str] = {
    "semantic_gmm": "semantic_gmm",
    "semantic_gmm_forced": "semantic_gmm",
    "semantic_gmm_local": "semantic_gmm_local",
    "semantic_gmm_local_forced": "semantic_gmm_local",
}


def is_archived_method(method: str) -> bool:
    """Return True if ``method`` is a retired N=1 GMM method (never run actively)."""
    return method in ARCHIVED_METHOD_COLLECTION_KEYS
