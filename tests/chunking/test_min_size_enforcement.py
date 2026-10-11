"""Tests for ``enforce_min_tokens`` in the GMM packer and the embedding-boundary chunker."""

from __future__ import annotations

from typing import Any

import pytest

from src.chunking.llm_chunker import llm_chunk_documents
from src.chunking.semantic_chunker import _count_tokens, form_semantic_physical_chunks
from src.data.dataset_paths import (
    METHOD_COLLECTION_KEYS,
    MIN_SIZE_METHOD_COLLECTION_KEYS,
    method_collections,
)
from src.pipeline.run_comparison import (
    DEFAULT_METHODS,
    METHODS,
    _n_anchor_queries_for_method,
    _raw_chunk_method,
)

MIN_T = 60
MAX_T = 150


def _sentence(i: int, n_words: int = 18) -> str:
    return f"Sentence {i} " + " ".join(["data"] * n_words) + "."


def _doc(doc_id: str, n_sents: int) -> tuple[dict[str, Any], list[str]]:
    sents = [_sentence(i) for i in range(n_sents)]
    return {"doc_id": doc_id, "title": "", "text": " ".join(sents)}, sents


def _alternating_topics(n: int) -> list[int]:
    return [i % 2 for i in range(n)]


# ---------------------------------------------------------------------------
# GMM physical packer
# ---------------------------------------------------------------------------
def test_gmm_default_behaviour_splits_on_every_topic_change() -> None:
    doc, sents = _doc("d1", 6)
    chunks = form_semantic_physical_chunks(
        [doc], [sents], [_alternating_topics(6)], min_tokens=MIN_T, max_tokens=MAX_T,
    )
    assert len(chunks) == 6
    assert all(c.token_count < MIN_T for c in chunks)


def test_gmm_enforced_chunks_respect_min_and_max() -> None:
    doc, sents = _doc("d1", 20)
    chunks = form_semantic_physical_chunks(
        [doc], [sents], [_alternating_topics(20)],
        min_tokens=MIN_T, max_tokens=MAX_T, enforce_min_tokens=True,
    )
    assert len(chunks) > 1
    assert all(MIN_T <= c.token_count <= MAX_T for c in chunks)
    assert all(c.token_count == _count_tokens(c.text) for c in chunks)


def test_gmm_enforced_short_document_stays_one_chunk() -> None:
    doc, sents = _doc("d1", 2)
    assert _count_tokens("\n\n".join(sents)) < MIN_T
    chunks = form_semantic_physical_chunks(
        [doc], [sents], [[0, 1]],
        min_tokens=MIN_T, max_tokens=MAX_T, enforce_min_tokens=True,
    )
    assert len(chunks) == 1


def test_gmm_enforced_preserves_text_and_contiguous_ids() -> None:
    docs, sents_per_doc, topics_per_doc = [], [], []
    for d, n in (("a", 11), ("b", 3), ("c", 17)):
        doc, sents = _doc(d, n)
        docs.append(doc)
        sents_per_doc.append(sents)
        topics_per_doc.append(_alternating_topics(n))
    chunks = form_semantic_physical_chunks(
        docs, sents_per_doc, topics_per_doc,
        min_tokens=MIN_T, max_tokens=MAX_T, enforce_min_tokens=True,
    )
    assert [c.chunk_id for c in chunks] == [f"chunk-{i:05d}" for i in range(len(chunks))]
    for doc, sents in zip(docs, sents_per_doc):
        doc_text = "\n\n".join(c.text for c in chunks if c.doc_ids == [doc["doc_id"]])
        assert doc_text == "\n\n".join(sents)


# ---------------------------------------------------------------------------
# Embedding-boundary chunker
# ---------------------------------------------------------------------------
class _AlwaysBoundaryJudge:
    """Declares a topic shift before every sentence."""

    stats: dict[str, int] = {}

    def precompute_embeddings(self, sentences: list[str]) -> None:
        del sentences

    def is_boundary(self, window: list[str], sent: str) -> tuple[bool, float]:
        del window, sent
        return True, 0.0


def _llm_chunks(docs: list[dict[str, Any]], enforce: bool) -> list[Any]:
    return llm_chunk_documents(
        docs, judge=_AlwaysBoundaryJudge(),  # type: ignore[arg-type]
        min_tokens=MIN_T, max_tokens=MAX_T, min_lookback_for_llm=1,
        enforce_min_tokens=enforce,
    )


def test_llm_default_behaviour_ignores_min_tokens() -> None:
    doc, _ = _doc("d1", 6)
    chunks = _llm_chunks([doc], enforce=False)
    assert len(chunks) == 6
    assert all(c.token_count < MIN_T for c in chunks)


def test_llm_enforced_chunks_respect_min_and_max() -> None:
    docs = [_doc("a", 20)[0], _doc("b", 13)[0]]
    chunks = _llm_chunks(docs, enforce=True)
    assert len(chunks) > 2
    assert all(MIN_T <= c.token_count <= MAX_T for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"sem-{i:05d}" for i in range(len(chunks))]


def test_llm_enforced_short_document_stays_one_chunk() -> None:
    chunks = _llm_chunks([_doc("d1", 2)[0]], enforce=True)
    assert len(chunks) == 1


# ---------------------------------------------------------------------------
# Registry wiring
# ---------------------------------------------------------------------------
def test_min_size_methods_are_opt_in() -> None:
    assert not set(MIN_SIZE_METHOD_COLLECTION_KEYS) & set(METHOD_COLLECTION_KEYS)
    assert set(method_collections("scifact")) == set(METHOD_COLLECTION_KEYS)
    assert set(DEFAULT_METHODS) == set(METHOD_COLLECTION_KEYS)
    full = method_collections("scifact", include_min_size=True)
    assert set(full) == set(METHOD_COLLECTION_KEYS) | set(MIN_SIZE_METHOD_COLLECTION_KEYS)
    assert set(MIN_SIZE_METHOD_COLLECTION_KEYS) <= set(METHODS)


@pytest.mark.parametrize(
    ("method", "n_anchors"),
    [("semantic_gmm_multi_min256", 3), ("llm_boundary_min256", 1)],
)
def test_min_size_methods_have_own_raw_chunks(method: str, n_anchors: int) -> None:
    assert _raw_chunk_method(method) == method
    assert _n_anchor_queries_for_method(method) == n_anchors
    collection = method_collections("scifact", include_min_size=True)[method]["collection"]
    assert collection.endswith("_min256")
