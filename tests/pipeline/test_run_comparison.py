"""Unit tests for the active 7-method ablation matrix in ``run_comparison``.

These lock the routing configuration for the seven active methods after the
N=1 GMM variants were archived:

    1. fixed_token
    2. llm_boundary
    3. semantic_gmm_multi                (global GMM, N=3, selective)
    4. semantic_gmm_multi_forced         (global GMM, N=3, forced)
    5. semantic_gmm_local_multi          (per-document GMM, N=3, selective)
    6. semantic_gmm_local_multi_forced   (per-document GMM, N=3, forced)
    7. semantic_gmm_entities             (global GMM, entity anchors, selective)

All comments are in English to keep the ablation suite consistent.
"""

from __future__ import annotations

import pytest

from src.data.dataset_paths import METHOD_COLLECTION_KEYS, method_collections
from src.pipeline.archive_methods import ARCHIVED_METHODS
from src.pipeline.run_comparison import (
    CHUNKING_DISPATCH,
    MULTI_QUERY_N,
    _force_topic_anchors_for_method,
    _n_anchor_queries_for_method,
    _raw_chunk_method,
    chunk_fixed_token,
    chunk_llm_boundary,
    chunk_semantic_gmm,
    chunk_semantic_gmm_local,
)

ACTIVE_METHODS = (
    "fixed_token",
    "llm_boundary",
    "semantic_gmm_multi",
    "semantic_gmm_multi_forced",
    "semantic_gmm_local_multi",
    "semantic_gmm_local_multi_forced",
    "semantic_gmm_entities",
)


# ---------------------------------------------------------------------------
# Registry: exactly the seven active methods, no archived leftovers.
# ---------------------------------------------------------------------------
def test_registry_contains_exactly_seven_active_methods() -> None:
    assert set(METHOD_COLLECTION_KEYS) == set(ACTIVE_METHODS)
    assert len(METHOD_COLLECTION_KEYS) == 7


def test_method_collections_matches_active_matrix() -> None:
    registry = method_collections("scifact")
    assert set(registry) == set(ACTIVE_METHODS)
    for method in ACTIVE_METHODS:
        spec = registry[method]
        assert spec["collection"].startswith("scifact_")
        assert spec["queries_only_collection"].endswith("_queries_only")
        assert spec["label"]


@pytest.mark.parametrize("archived", sorted(ARCHIVED_METHODS))
def test_archived_methods_absent_from_active_registry(archived: str) -> None:
    assert archived not in METHOD_COLLECTION_KEYS
    assert archived not in CHUNKING_DISPATCH


# ---------------------------------------------------------------------------
# _raw_chunk_method: forced/entities variants reuse selective raw chunks.
# ---------------------------------------------------------------------------
def test_raw_chunk_method_global_family_reuses_multi_chunks() -> None:
    assert _raw_chunk_method("semantic_gmm_multi") == "semantic_gmm_multi"
    assert _raw_chunk_method("semantic_gmm_multi_forced") == "semantic_gmm_multi"
    assert _raw_chunk_method("semantic_gmm_entities") == "semantic_gmm_multi"


def test_raw_chunk_method_local_family_reuses_local_multi_chunks() -> None:
    assert _raw_chunk_method("semantic_gmm_local_multi") == "semantic_gmm_local_multi"
    assert (
        _raw_chunk_method("semantic_gmm_local_multi_forced")
        == "semantic_gmm_local_multi"
    )


def test_raw_chunk_method_identity_for_base_chunkers() -> None:
    assert _raw_chunk_method("fixed_token") == "fixed_token"
    assert _raw_chunk_method("llm_boundary") == "llm_boundary"


def test_raw_chunk_method_never_returns_archived_gmm_keys() -> None:
    produced = {_raw_chunk_method(m) for m in ACTIVE_METHODS}
    assert "semantic_gmm" not in produced
    assert "semantic_gmm_local" not in produced


# ---------------------------------------------------------------------------
# _force_topic_anchors_for_method: only the two *_forced variants force.
# ---------------------------------------------------------------------------
def test_force_topic_anchors_true_only_for_forced_variants() -> None:
    assert _force_topic_anchors_for_method("semantic_gmm_multi_forced") is True
    assert _force_topic_anchors_for_method("semantic_gmm_local_multi_forced") is True


def test_force_topic_anchors_false_for_selective_and_baselines() -> None:
    for method in (
        "fixed_token",
        "llm_boundary",
        "semantic_gmm_multi",
        "semantic_gmm_local_multi",
        "semantic_gmm_entities",
    ):
        assert _force_topic_anchors_for_method(method) is False


# ---------------------------------------------------------------------------
# _n_anchor_queries_for_method: N=3 for all four multi variants, else 1.
# ---------------------------------------------------------------------------
def test_n_anchor_queries_is_three_for_all_multi_variants() -> None:
    assert MULTI_QUERY_N == 3
    for method in (
        "semantic_gmm_multi",
        "semantic_gmm_multi_forced",
        "semantic_gmm_local_multi",
        "semantic_gmm_local_multi_forced",
    ):
        assert _n_anchor_queries_for_method(method) == MULTI_QUERY_N


def test_n_anchor_queries_is_one_for_non_multi_methods() -> None:
    for method in ("fixed_token", "llm_boundary", "semantic_gmm_entities"):
        assert _n_anchor_queries_for_method(method) == 1


# ---------------------------------------------------------------------------
# CHUNKING_DISPATCH: exactly the seven methods routed to correct chunkers.
# ---------------------------------------------------------------------------
def test_chunking_dispatch_routes_seven_active_methods() -> None:
    assert set(CHUNKING_DISPATCH) == set(ACTIVE_METHODS)


def test_chunking_dispatch_targets() -> None:
    assert CHUNKING_DISPATCH["fixed_token"] is chunk_fixed_token
    assert CHUNKING_DISPATCH["llm_boundary"] is chunk_llm_boundary
    assert CHUNKING_DISPATCH["semantic_gmm_multi"] is chunk_semantic_gmm
    assert CHUNKING_DISPATCH["semantic_gmm_multi_forced"] is chunk_semantic_gmm
    assert CHUNKING_DISPATCH["semantic_gmm_entities"] is chunk_semantic_gmm
    assert CHUNKING_DISPATCH["semantic_gmm_local_multi"] is chunk_semantic_gmm_local
    assert (
        CHUNKING_DISPATCH["semantic_gmm_local_multi_forced"]
        is chunk_semantic_gmm_local
    )
