"""Validation tests for the ``anchor_queries`` metadata schema (Contract 2).

Phase 2 (SDD) tests for the ``semantic_gmm_multi`` ablation variant. These
lock the behavior of ``validate_anchor_queries`` BEFORE it is implemented, so
they are expected to fail until the helper is added.

Contract under test (see ``spec_multi_query.md`` section 4):

``validate_anchor_queries(value)`` is the single authority that coerces /
validates a chunk's ``anchor_queries`` into a clean ``List[str]`` at the
enrichment boundary (``enrich_chunk_set``) and is reused by the indexer's
payload builder. It is defined in the lightweight, dependency-free module
``src/anchor_query_utils.py`` so both the enrichment layer and the indexer can
import it without pulling heavy ML dependencies.

Rules:
    - ``None``                       -> ``[]``
    - empty list ``[]``              -> ``[]``
    - ``list[str]``                  -> cleaned, de-duplicated, order-preserved
    - empty / whitespace / FALLBACK  -> dropped
    - non-string element             -> raises (fail fast, no silent coercion)
    - nested list element            -> raises
    - non-list, non-None input       -> raises (strict ``List[str]`` schema)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from anchor_query_utils import (  # noqa: E402
    FALLBACK_ANCHOR_QUERY,
    validate_anchor_queries,
)


def test_none_returns_empty_list() -> None:
    assert validate_anchor_queries(None) == []


def test_empty_list_returns_empty_list() -> None:
    assert validate_anchor_queries([]) == []


def test_valid_list_passes_through() -> None:
    out = validate_anchor_queries(["how to file taxes", "tax filing deadline"])
    assert out == ["how to file taxes", "tax filing deadline"]
    assert isinstance(out, list)
    assert all(isinstance(s, str) for s in out)


def test_dedupes_preserving_first_occurrence_order() -> None:
    out = validate_anchor_queries(["a", "b", "a", "c", "b"])
    assert out == ["a", "b", "c"]


def test_drops_empty_and_whitespace_only_strings() -> None:
    out = validate_anchor_queries(["   ", "real query", "", "\t\n"])
    assert out == ["real query"]


def test_drops_fallback_sentinel() -> None:
    out = validate_anchor_queries([FALLBACK_ANCHOR_QUERY, "kept query"])
    assert out == ["kept query"]


def test_strips_surrounding_whitespace_before_dedup() -> None:
    # "query" and "  query  " must be treated as the same string after cleaning.
    out = validate_anchor_queries(["query", "  query  "])
    assert out == ["query"]


def test_rejects_non_string_element() -> None:
    with pytest.raises((ValueError, TypeError)):
        validate_anchor_queries(["ok", 123])


def test_rejects_nested_list_element() -> None:
    with pytest.raises((ValueError, TypeError)):
        validate_anchor_queries(["ok", ["nested", "list"]])


def test_rejects_none_element() -> None:
    with pytest.raises((ValueError, TypeError)):
        validate_anchor_queries(["ok", None])


def test_rejects_non_list_non_none_input() -> None:
    # A bare string is NOT a valid List[str]; the schema gate must reject it
    # rather than silently wrapping it in a list.
    with pytest.raises((ValueError, TypeError)):
        validate_anchor_queries("a bare string")


def test_returns_new_list_not_input_alias() -> None:
    src = ["x", "y"]
    out = validate_anchor_queries(src)
    assert out == ["x", "y"]
    assert out is not src


def test_multi_query_shape_is_accepted() -> None:
    # The List[str] produced by the multi-query variant (3 styles per topic,
    # possibly several topics associated to one chunk) must validate cleanly.
    anchors = [
        "what is the optimal token budget for retrieval chunks",  # technical
        "how big should each chunk be when splitting documents",  # natural_language
        "chunk size token budget retrieval",                      # keyword
    ]
    assert validate_anchor_queries(anchors) == anchors
