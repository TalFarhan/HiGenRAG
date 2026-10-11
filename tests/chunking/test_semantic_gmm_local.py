"""Unit tests for the per-document (local) GMM chunking ablation.

The local variant fits PCA→BIC→GMM independently on each document after a
single corpus-wide embedding pass. Downstream enrichment stays global; these
tests cover only the local labelling + pipeline registration contract.
"""

from __future__ import annotations

import numpy as np

from src.data.dataset_paths import (
    COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI,
    COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI_FORCED,
    METHOD_COLLECTION_KEYS,
    method_collections,
)
from src.chunking.semantic_chunker import (
    GMM_PCA_N_COMPONENTS,
    MIN_LOCAL_K,
    compute_global_max_k,
    compute_local_max_k,
    form_semantic_physical_chunks,
    label_document_sentences_local,
    label_sentences_for_corpus_local,
    reduce_embeddings_for_gmm,
)


def test_local_k_bounds_are_not_the_global_bounds() -> None:
    assert MIN_LOCAL_K == 1
    # Local max_k is dynamic per document: floor of 3, ceiling of 20.
    assert compute_local_max_k(1) == 3
    assert compute_local_max_k(40) == 10
    assert compute_local_max_k(1000) == 20
    # The global bound scales far higher, so the two ranges are distinct.
    assert compute_local_max_k(10_000) < compute_global_max_k(10_000)


def test_empty_document_returns_no_labels() -> None:
    labels = label_document_sentences_local(np.zeros((0, 8)))
    assert labels.shape == (0,)
    assert np.issubdtype(labels.dtype, np.integer)


def test_single_sentence_skips_gmm_and_gets_topic_zero() -> None:
    labels = label_document_sentences_local(np.ones((1, 8)))
    assert list(labels) == [0]


def test_short_document_fallback_inside_corpus_alignment() -> None:
    rng = np.random.RandomState(42)
    sentences_per_doc = [["only one."], ["a.", "b.", "c.", "d."], []]
    embeddings = rng.normal(0.0, 1.0, size=(5, 16))
    topics = label_sentences_for_corpus_local(sentences_per_doc, embeddings)
    assert topics[0] == [0]
    assert len(topics[1]) == 4
    assert topics[2] == []
    # Local topic ids are non-negative and never exceed the document's own
    # sentence count (a K-component GMM needs fewer components than samples).
    assert all(0 <= t < len(row) for row in topics for t in row)


def test_pca_components_capped_by_n_sentences_and_dim() -> None:
    rng = np.random.RandomState(42)
    n_sentences, dim = 3, 8
    embeddings = rng.normal(0.0, 1.0, size=(n_sentences, dim))
    expected = min(GMM_PCA_N_COMPONENTS, n_sentences, dim)
    reduced = reduce_embeddings_for_gmm(embeddings, n_components=expected)
    assert reduced.shape == (n_sentences, expected)
    labels = label_document_sentences_local(embeddings)
    assert labels.shape == (n_sentences,)


def test_chosen_k_stays_within_local_bounds() -> None:
    rng = np.random.RandomState(42)
    cluster_a = rng.normal(0.0, 0.05, size=(5, 16))
    cluster_b = rng.normal(8.0, 0.05, size=(5, 16))
    embeddings = np.vstack([cluster_a, cluster_b])
    labels = label_document_sentences_local(embeddings)
    unique = set(int(x) for x in labels)
    assert labels.shape == (10,)
    local_max_k = compute_local_max_k(10)
    assert unique <= set(range(local_max_k))
    assert 1 <= len(unique) <= local_max_k


def test_local_gmm_is_reproducible_with_seed_42() -> None:
    rng = np.random.RandomState(0)
    embeddings = rng.normal(0.0, 1.0, size=(12, 16))
    first = label_document_sentences_local(embeddings)
    second = label_document_sentences_local(embeddings)
    assert list(first) == list(second)


def test_topic_ids_are_local_not_globally_unique() -> None:
    rng = np.random.RandomState(42)
    sentences_per_doc = [["a.", "b.", "c."], ["d.", "e.", "f."]]
    embeddings = rng.normal(0.0, 1.0, size=(6, 16))
    topics = label_sentences_for_corpus_local(sentences_per_doc, embeddings)
    assert len(topics) == 2
    assert len(topics[0]) == 3
    assert len(topics[1]) == 3
    assert all(t >= 0 for row in topics for t in row)


def test_physical_chunks_never_span_documents() -> None:
    documents = [
        {"doc_id": "d1", "text": "ignored"},
        {"doc_id": "d2", "text": "ignored"},
    ]
    sentences_per_doc = [
        ["First document sentence one.", "First document sentence two."],
        ["Second document only."],
    ]
    topics_per_doc = [[0, 1], [0]]
    chunks = form_semantic_physical_chunks(
        documents, sentences_per_doc, topics_per_doc, min_tokens=1, max_tokens=512,
    )
    assert chunks
    for chunk in chunks:
        assert len(chunk.doc_ids) == 1
    assert {c.doc_ids[0] for c in chunks} <= {"d1", "d2"}
    assert all("Second document" not in c.text or c.doc_ids == ["d2"] for c in chunks)


def test_local_multi_keeps_its_own_raw_chunks() -> None:
    from src.pipeline.run_comparison import (
        CHUNKING_DISPATCH,
        _raw_chunk_method,
        chunk_semantic_gmm,
        chunk_semantic_gmm_local,
    )

    assert _raw_chunk_method("semantic_gmm_local_multi") == "semantic_gmm_local_multi"
    assert _raw_chunk_method("semantic_gmm_multi") == "semantic_gmm_multi"
    assert CHUNKING_DISPATCH["semantic_gmm_local_multi"] is chunk_semantic_gmm_local
    assert (
        CHUNKING_DISPATCH["semantic_gmm_local_multi"]
        is not CHUNKING_DISPATCH["semantic_gmm_multi"]
    )
    assert CHUNKING_DISPATCH["semantic_gmm_multi"] is chunk_semantic_gmm


def test_local_multi_forced_reuses_local_raw_chunks_and_forced_enrichment() -> None:
    from src.pipeline.run_comparison import (
        CHUNKING_DISPATCH,
        _force_topic_anchors_for_method,
        _raw_chunk_method,
        chunk_semantic_gmm_local,
    )

    assert (
        _raw_chunk_method("semantic_gmm_local_multi_forced")
        == "semantic_gmm_local_multi"
    )
    assert (
        CHUNKING_DISPATCH["semantic_gmm_local_multi_forced"]
        is chunk_semantic_gmm_local
    )
    assert _force_topic_anchors_for_method("semantic_gmm_local_multi_forced") is True
    assert _force_topic_anchors_for_method("semantic_gmm_multi_forced") is True
    assert _force_topic_anchors_for_method("semantic_gmm_local_multi") is False
    assert _force_topic_anchors_for_method("semantic_gmm_multi") is False


def test_method_registry_includes_local_multi_variant() -> None:
    assert (
        METHOD_COLLECTION_KEYS["semantic_gmm_local_multi"]
        == COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI
    )
    registry = method_collections("scifact")
    assert "semantic_gmm_local_multi" in registry
    spec = registry["semantic_gmm_local_multi"]
    assert spec["collection"] == "scifact_enriched_chunks_local_multi"
    assert spec["queries_only_collection"] == (
        "scifact_enriched_chunks_local_multi_queries_only"
    )
    assert "per-document" in spec["label"].lower() or "local" in spec["label"].lower()


def test_method_registry_includes_local_multi_forced_variant() -> None:
    assert (
        METHOD_COLLECTION_KEYS["semantic_gmm_local_multi_forced"]
        == COLLECTION_ENRICHED_CHUNKS_LOCAL_MULTI_FORCED
    )
    spec = method_collections("scifact")["semantic_gmm_local_multi_forced"]
    assert spec["collection"] == "scifact_enriched_chunks_local_multi_forced"
    assert spec["queries_only_collection"] == (
        "scifact_enriched_chunks_local_multi_forced_queries_only"
    )
    assert "forced" in spec["label"].lower()
