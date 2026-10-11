"""
RAG Ablation Orchestrator – run the active comparison pipeline end-to-end.

This script chains all stages of the ablation study so that one command
produces:

1. Raw chunks for each chunking method. There are three distinct chunkers:
   fixed_token, llm_boundary, and the semantic GMM boundary chunkers (global
   and per-document/local). The seven active methods reuse these raw chunks:
   semantic_gmm_multi / semantic_gmm_multi_forced / semantic_gmm_entities share
   the global GMM raw chunks (raw key ``semantic_gmm_multi``); while
   semantic_gmm_local_multi / semantic_gmm_local_multi_forced share the local
   GMM raw chunks (raw key ``semantic_gmm_local_multi``).
2. Enriched chunks (topic_id, keywords, anchor_queries) for each method by
   running :func:`enrichment_layer.enrich_chunk_set` (selective vs forced anchor
   association for the semantic GMM variants).
3. One Qdrant collection per method with the enriched payload (plus queries_only siblings).
4. The evaluation matrix (dense_only / hybrid / queries_only / dense_fusion) saved as
   ``output/<dataset>/comparison_report.{json,md}``. ``dense_fusion`` fuses the
   chunk-body dense search with the anchor-query dense search via RRF.

Each stage can be skipped with the corresponding ``--skip-*`` flag so a
re-run can pick up where the previous one left off. Skipping a stage
requires the artefacts from that stage to already exist on disk; missing
artefacts produce a clear error rather than a silent failure.

All comments and log messages in this file are in English so the codebase
stays consistent across the ablation suite.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.chunking.semantic_chunker import (
    DOCUMENT_LIMIT,
    EMBEDDING_MODEL_NAME,
    MAX_TOKENS,
    MIN_GLOBAL_K,
    MIN_TOKENS,
    Chunk as SemanticChunk,
    _count_tokens,
    _json_default,
    load_corpus,
    split_document_into_sentences,
)
from src.chunking.fixed_token_chunker import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP_RATIO,
    chunk_documents_fixed_token,
)
from src.chunking.llm_chunker import (
    BOUNDARY_SIMILARITY_THRESHOLD,
    DEFAULT_CACHE_PATH as LLM_CACHE_PATH,
    LLM_MODEL_NAME,
    LOOKBACK_SENTENCES,
    _EmbeddingBoundaryDetector,
    _LLMBoundaryJudge,
    _LLMResponseCache,
    llm_chunk_documents,
)
from src.enrichment.generative_threading import ANCHOR_LLM_MODEL_NAME
from src.chunking.semantic_chunker import (
    GMM_PCA_N_COMPONENTS,
    collect_core_sentences_per_topic,
    compute_global_max_k,
    embed_sentence_texts,
    find_optimal_k_bic,
    fit_global_sentence_gmm,
    flatten_sentences_for_corpus,
    form_semantic_physical_chunks,
    label_sentences_for_corpus_local,
    reduce_embeddings_for_gmm,
)
from src.data.dataset_paths import (
    anchors_dir,
    comparison_report_json,
    comparison_report_md,
    enriched_chunks_dir,
    method_collections,
    qdrant_db_path,
    raw_chunks_dir,
)
from src.enrichment.enrichment_layer import EnrichmentResult, enrich_chunk_set, write_anchors_payload
from src.indexing.indexer import (
    DEFAULT_PAYLOAD_FIELDS,
    VECTOR_SOURCE_ANCHOR_QUERIES,
    VECTOR_SOURCE_TEXT,
    extract_anchor_queries_from_chunk,
    index_chunks_to_qdrant,
)
from src.evaluation.evaluation_framework import (
    MODE_ALL,
    SUPPORTED_MODES,
    default_eval_checkpoint_path,
    default_queries_only_collection_name,
    run_ablation_evaluation,
    write_comparison_json,
    write_comparison_markdown,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------


# Per-dataset layout: ``output/<dataset>/ablation/{raw,enriched,anchors}/``.
_current_dataset: str = "scifact"
METHODS: dict[str, dict[str, str]] = method_collections(_current_dataset, include_min_size=True)
# Default ``--methods``: the seven active methods; ``*_min256`` must be requested explicitly.
DEFAULT_METHODS: list[str] = list(method_collections(_current_dataset))


def _configure_dataset(dataset_name: str) -> None:
    """Point path helpers and the method registry at a dataset-scoped output tree."""
    global _current_dataset, METHODS
    _current_dataset = dataset_name
    METHODS = method_collections(dataset_name, include_min_size=True)


def _raw_path(method: str) -> Path:
    return raw_chunks_dir(_current_dataset) / f"{_raw_chunk_method(method)}.json"


def _enriched_path(method: str) -> Path:
    return enriched_chunks_dir(_current_dataset) / f"{method}.json"


def _anchors_path(method: str) -> Path:
    return anchors_dir(_current_dataset) / f"{method}.json"


def _raw_chunk_method(method: str) -> str:
    """Map ablation methods that share identical chunking to one raw-chunk key.

    Global-GMM methods (``semantic_gmm_multi``, ``semantic_gmm_multi_forced``,
    ``semantic_gmm_entities``) all reuse the single global GMM cut, keyed by
    ``semantic_gmm_multi``. The per-document/local methods
    (``semantic_gmm_local_multi``, ``semantic_gmm_local_multi_forced``) reuse
    the local GMM cut, keyed by ``semantic_gmm_local_multi``. The ``*_forced``
    variants therefore never recompute a GMM; they reuse the selective variant's
    raw chunks and only differ in enrichment (forced topic-anchor coverage).
    """
    if method in (
        "semantic_gmm_multi_forced",
        "semantic_gmm_entities",
    ):
        return "semantic_gmm_multi"
    if method == "semantic_gmm_local_multi_forced":
        return "semantic_gmm_local_multi"
    return method


def _force_topic_anchors_for_method(method: str) -> bool:
    """True when enrichment must guarantee 100% topic-id anchor coverage."""
    return method in (
        "semantic_gmm_multi_forced",
        "semantic_gmm_local_multi_forced",
    )


# Number of anchor queries generated per global topic. The multi-query variants
# request N=3 diverse styles; every other method keeps the single-query default.
MULTI_QUERY_N = 3

# The four N=3 multi-query GMM methods (global/local x selective/forced).
_MULTI_QUERY_METHODS = frozenset(
    {
        "semantic_gmm_multi",
        "semantic_gmm_multi_forced",
        "semantic_gmm_local_multi",
        "semantic_gmm_local_multi_forced",
        "semantic_gmm_multi_min256",
    }
)


def _n_anchor_queries_for_method(method: str) -> int:
    """Anchor queries per topic: 3 for the N=3 multi-query variants, else 1."""
    return MULTI_QUERY_N if method in _MULTI_QUERY_METHODS else 1


def _anchor_strategy_for_method(method: str) -> str:
    """Anchor generation strategy: entity-driven for the entities variant, else style."""
    return "entities" if method == "semantic_gmm_entities" else "style"


# ---------------------------------------------------------------------------
# Stage 1: Corpus loading
# ---------------------------------------------------------------------------


def load_dataset_documents(
    dataset_name: str = "scifact",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load the evidence-filtered SciFact corpus (shared by every chunker)."""
    logger.info("Loading corpus once for every chunker (limit=%s)", limit)
    return load_corpus(dataset_name, limit=limit if limit is not None else DOCUMENT_LIMIT)


# ---------------------------------------------------------------------------
# Stage 2: Chunking
# ---------------------------------------------------------------------------


def _chunk_to_dict(chunk: Any) -> dict[str, Any]:
    """Normalise a chunk into a JSON-serialisable dict."""
    if isinstance(chunk, dict):
        return dict(chunk)
    return asdict(chunk)


def _save_chunks(path: Path, chunks: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=2, default=_json_default)
    logger.info("Saved %d chunks to %s", len(chunks), path)


def chunk_fixed_token(
    documents: list[dict[str, Any]],
    out_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> list[dict[str, Any]]:
    """Fixed-size token baseline (tiktoken, default 512 tokens, 10% overlap)."""
    out = chunk_documents_fixed_token(
        documents,
        chunk_size=chunk_size,
        overlap_ratio=overlap_ratio,
    )
    _save_chunks(out_path, out)
    return out


def chunk_llm_boundary(
    documents: list[dict[str, Any]],
    out_path: Path,
    min_tokens: int = MIN_TOKENS,
    max_tokens: int = MAX_TOKENS,
    lookback: int = LOOKBACK_SENTENCES,
    cache_path: Path = LLM_CACHE_PATH,
    model_name: str = LLM_MODEL_NAME,
    threshold: float = BOUNDARY_SIMILARITY_THRESHOLD,
    embedding_model: Optional[SentenceTransformer] = None,
    enforce_min_tokens: bool = False,
) -> list[dict[str, Any]]:
    """Method B: embedding-based semantic boundary chunker.

    The previous implementation called the Groq LLM after every sentence;
    it has been replaced with a fully local detector that computes the
    cosine similarity between each candidate sentence and a lookback
    context vector built from the running chunk buffer. A boundary is
    declared when the similarity falls below ``threshold``. The Groq API
    is therefore no longer touched during chunking. ``cache_path`` is
    accepted for CLI compatibility but is no longer used.
    """
    del cache_path  # legacy parameter, no LLM cache is required any more
    detector = _EmbeddingBoundaryDetector(
        model=embedding_model,
        model_name=model_name,
        threshold=threshold,
    )
    chunks = llm_chunk_documents(
        documents,
        judge=detector,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        lookback=lookback,
        enforce_min_tokens=enforce_min_tokens,
    )
    out = [_chunk_to_dict(c) for c in chunks]
    _save_chunks(out_path, out)
    return out


def chunk_semantic_gmm(
    documents: list[dict[str, Any]],
    out_path: Path,
    min_tokens: int = MIN_TOKENS,
    max_tokens: int = MAX_TOKENS,
    embedding_model: Optional[SentenceTransformer] = None,
    enforce_min_tokens: bool = False,
) -> list[dict[str, Any]]:
    """Method C: our custom semantic-GMM chunker (sentence-level boundaries).

    Runs the same sentence-level GMM that ``semantic_chunker.run_pipeline``
    uses, then materialises chunks via ``form_semantic_physical_chunks``.
    No anchor enrichment is performed here -- that happens uniformly in
    the next stage so every method passes through the same enrichment.
    """
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    flat_sentences, _flat_doc_ids, sentences_per_doc = flatten_sentences_for_corpus(documents)
    embeddings = embed_sentence_texts(flat_sentences, model=embedding_model)
    if embeddings.shape[0] == 0:
        _save_chunks(out_path, [])
        return []
    reduced = reduce_embeddings_for_gmm(embeddings, n_components=GMM_PCA_N_COMPONENTS)
    global_max_k = compute_global_max_k(int(reduced.shape[0]))
    optimal_k = find_optimal_k_bic(reduced, max_k=global_max_k, min_k=MIN_GLOBAL_K)
    _gmm, labels = fit_global_sentence_gmm(reduced, optimal_k)
    topics_per_doc: list[list[int]] = []
    cursor = 0
    for sents in sentences_per_doc:
        topics_per_doc.append([int(labels[cursor + i]) for i in range(len(sents))])
        cursor += len(sents)
    chunks = form_semantic_physical_chunks(
        documents,
        sentences_per_doc,
        topics_per_doc,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        enforce_min_tokens=enforce_min_tokens,
    )
    out = [_chunk_to_dict(c) for c in chunks]
    _save_chunks(out_path, out)
    return out


def chunk_semantic_gmm_local(
    documents: list[dict[str, Any]],
    out_path: Path,
    min_tokens: int = MIN_TOKENS,
    max_tokens: int = MAX_TOKENS,
    embedding_model: Optional[SentenceTransformer] = None,
) -> list[dict[str, Any]]:
    """Method C-local: per-document GMM boundaries, then the same physical packer.

    Embeds every corpus sentence once, then fits an independent PCA→BIC→GMM
    on each document's slice. Downstream enrichment stays global (hybrid
    ablation): this function only changes *chunk boundaries*.
    """
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    flat_sentences, _flat_doc_ids, sentences_per_doc = flatten_sentences_for_corpus(documents)
    embeddings = embed_sentence_texts(flat_sentences, model=embedding_model)
    if embeddings.shape[0] == 0:
        topics_per_doc = [[] for _ in sentences_per_doc]
    else:
        topics_per_doc = label_sentences_for_corpus_local(sentences_per_doc, embeddings)
    chunks = form_semantic_physical_chunks(
        documents,
        sentences_per_doc,
        topics_per_doc,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )
    out = [_chunk_to_dict(c) for c in chunks]
    _save_chunks(out_path, out)
    return out


# Routing for the seven active methods only. The base chunkers
# (``chunk_semantic_gmm`` / ``chunk_semantic_gmm_local``) stay intact because the
# multi-query variants depend on them; the archived N=1 methods are gone.
CHUNKING_DISPATCH = {
    "fixed_token": chunk_fixed_token,
    "llm_boundary": chunk_llm_boundary,
    "semantic_gmm_multi": chunk_semantic_gmm,
    "semantic_gmm_multi_forced": chunk_semantic_gmm,
    "semantic_gmm_entities": chunk_semantic_gmm,
    "semantic_gmm_local_multi": chunk_semantic_gmm_local,
    "semantic_gmm_local_multi_forced": chunk_semantic_gmm_local,
}


def run_chunking_stage(
    documents: list[dict[str, Any]],
    methods: list[str],
    embedding_model: Optional[SentenceTransformer] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Produce raw chunk JSON for every requested method."""
    chunks_by_method: dict[str, list[dict[str, Any]]] = {}
    # Deduplicate chunking work when multiple methods share the same raw chunks.
    chunk_methods = list(dict.fromkeys(_raw_chunk_method(m) for m in methods))
    raw_by_key: dict[str, list[dict[str, Any]]] = {}

    for chunk_method in chunk_methods:
        path = raw_chunks_dir(_current_dataset) / f"{chunk_method}.json"
        logger.info("== Chunking stage: %s -> %s ==", chunk_method, path)
        if chunk_method == "fixed_token":
            raw_by_key[chunk_method] = chunk_fixed_token(documents, path)
        elif chunk_method == "llm_boundary":
            raw_by_key[chunk_method] = chunk_llm_boundary(
                documents, path, embedding_model=embedding_model,
            )
        elif chunk_method == "semantic_gmm_multi":
            raw_by_key[chunk_method] = chunk_semantic_gmm(
                documents, path, embedding_model=embedding_model,
            )
        elif chunk_method == "semantic_gmm_local_multi":
            raw_by_key[chunk_method] = chunk_semantic_gmm_local(
                documents, path, embedding_model=embedding_model,
            )
        elif chunk_method == "llm_boundary_min256":
            raw_by_key[chunk_method] = chunk_llm_boundary(
                documents, path, embedding_model=embedding_model, enforce_min_tokens=True,
            )
        elif chunk_method == "semantic_gmm_multi_min256":
            raw_by_key[chunk_method] = chunk_semantic_gmm(
                documents, path, embedding_model=embedding_model, enforce_min_tokens=True,
            )
        else:
            raise ValueError(f"Unknown chunking method: {chunk_method!r}")

    for method in methods:
        chunks_by_method[method] = raw_by_key[_raw_chunk_method(method)]
    return chunks_by_method


def load_existing_raw_chunks(methods: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Read pre-computed raw chunks from disk (used when --skip-chunking is set)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for method in methods:
        path = _raw_path(method)
        if not path.is_file():
            raise FileNotFoundError(
                f"--skip-chunking requested but {path} is missing; "
                f"re-run without the flag to regenerate."
            )
        with open(path, encoding="utf-8") as fh:
            out[method] = json.load(fh)
        logger.info("Loaded %d raw chunks for %s from %s", len(out[method]), method, path)
    return out


# ---------------------------------------------------------------------------
# Stage 3: Enrichment
# ---------------------------------------------------------------------------


def run_enrichment_stage(
    raw_chunks_by_method: dict[str, list[dict[str, Any]]],
    embedding_model: Optional[SentenceTransformer] = None,
    use_llm: bool = True,
    k_min: int = MIN_GLOBAL_K,
    k_max: int | None = None,
) -> dict[str, EnrichmentResult]:
    """Apply :func:`enrich_chunk_set` to each method's raw chunks.

    ``k_max=None`` defers to :func:`enrich_chunk_set`, which derives the BIC
    upper bound dynamically from the number of chunk sentences.
    """
    enriched_by_method: dict[str, EnrichmentResult] = {}
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    for method, raw_chunks in raw_chunks_by_method.items():
        force_topic_anchors = _force_topic_anchors_for_method(method)
        n_anchor_queries = _n_anchor_queries_for_method(method)
        anchor_query_strategy = _anchor_strategy_for_method(method)
        logger.info(
            "== Enrichment stage: %s (%d chunks, force_topic_anchors=%s, "
            "n_anchor_queries=%d, anchor_query_strategy=%s) ==",
            method,
            len(raw_chunks),
            force_topic_anchors,
            n_anchor_queries,
            anchor_query_strategy,
        )
        result = enrich_chunk_set(
            raw_chunks,
            k_min=k_min,
            k_max=k_max,
            embedding_model=embedding_model,
            use_llm=use_llm,
            dataset_name=_current_dataset,
            force_topic_anchors=force_topic_anchors,
            n_anchor_queries=n_anchor_queries,
            anchor_query_strategy=anchor_query_strategy,
        )
        enriched_path = _enriched_path(method)
        anchors_path = _anchors_path(method)

        _save_chunks(enriched_path, result.chunks)
        write_anchors_payload(
            anchors_path, result.optimal_k, result.topics_payload,
        )

        enriched_by_method[method] = result
    return enriched_by_method


def load_existing_enriched_chunks(
    methods: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Read pre-computed enriched chunks from disk (used when --skip-enrichment)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for method in methods:
        path = _enriched_path(method)
        if not path.is_file():
            raise FileNotFoundError(
                f"--skip-enrichment requested but {path} is missing; "
                f"re-run without the flag to regenerate."
            )
        with open(path, encoding="utf-8") as fh:
            out[method] = json.load(fh)
        logger.info(
            "Loaded %d enriched chunks for %s from %s",
            len(out[method]),
            method,
            path,
        )
    return out


def load_existing_anchors_K(methods: list[str]) -> dict[str, int]:
    """Look up the BIC-selected K saved on disk for each method (for the report)."""
    out: dict[str, int] = {}
    for method in methods:
        path = _anchors_path(method)
        if not path.is_file():
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            out[method] = int(data.get("k", 0))
        except (OSError, json.JSONDecodeError):
            continue
    return out


# ---------------------------------------------------------------------------
# Stage 4: Indexing
# ---------------------------------------------------------------------------


def run_indexing_stage(
    chunks_by_method: dict[str, list[dict[str, Any]]],
    db_path: str,
    embedding_model: Optional[SentenceTransformer] = None,
    payload_fields: Optional[list[str]] = None,
    index_queries_only: bool = True,
) -> dict[str, dict[str, int]]:
    """Index every method's enriched chunks into its dedicated collections.

    Two collections are written per method when ``index_queries_only`` is
    True: the canonical chunk-text collection (used by ``dense_only`` and
    ``hybrid`` modes) and the ``_queries_only`` sibling whose dense
    vectors come from the joined anchor queries (used by the
    ``queries_only`` mode). The sibling is skipped if no chunk in the
    method has anchor queries.

    A single ``QdrantClient`` is shared across all collections because the
    local on-disk Qdrant only allows one writer per process at a time.
    Returns a per-method dict mapping ``{collection_name: point_count}``.
    """
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    fields = payload_fields or list(DEFAULT_PAYLOAD_FIELDS)

    client = QdrantClient(path=db_path)
    counts: dict[str, dict[str, int]] = {}
    try:
        for method, chunks in chunks_by_method.items():
            # Prefer on-disk enriched artefacts so indexing stays aligned with the
            # latest enrichment output (avoids stale in-memory dicts when stages
            # are resumed with different --skip-* combinations).
            enriched_path = _enriched_path(method)
            if enriched_path.is_file():
                with open(enriched_path, encoding="utf-8") as fh:
                    chunks = json.load(fh)
                logger.info(
                    "Indexing %s from enriched file %s (%d chunks)",
                    method,
                    enriched_path,
                    len(chunks),
                )
            spec = METHODS[method]
            collection = spec["collection"]
            method_counts: dict[str, int] = {}
            logger.info(
                "== Indexing stage (text): %s -> Qdrant collection %r (%d chunks) ==",
                method,
                collection,
                len(chunks),
            )
            method_counts[collection] = index_chunks_to_qdrant(
                chunks=chunks,
                collection_name=collection,
                with_payload_fields=fields,
                db_path=db_path,
                embedding_model=embedding_model,
                client=client,
                recreate=True,
                vector_source=VECTOR_SOURCE_TEXT,
            )

            if index_queries_only:
                qo_collection = spec.get(
                    "queries_only_collection",
                    default_queries_only_collection_name(collection),
                )
                n_with_anchors = sum(
                    1 for c in chunks if extract_anchor_queries_from_chunk(c)
                )
                if n_with_anchors == 0:
                    logger.warning(
                        "Skipping queries_only collection for %s: no chunk in "
                        "this method carries anchor_queries.",
                        method,
                    )
                    method_counts[qo_collection] = 0
                else:
                    logger.info(
                        "== Indexing stage (queries_only): %s -> Qdrant collection "
                        "%r (%d/%d chunks have anchor queries) ==",
                        method,
                        qo_collection,
                        n_with_anchors,
                        len(chunks),
                    )
                    method_counts[qo_collection] = index_chunks_to_qdrant(
                        chunks=chunks,
                        collection_name=qo_collection,
                        with_payload_fields=fields,
                        db_path=db_path,
                        embedding_model=embedding_model,
                        client=client,
                        recreate=True,
                        vector_source=VECTOR_SOURCE_ANCHOR_QUERIES,
                    )

            counts[method] = method_counts
    finally:
        client.close()
    return counts


# ---------------------------------------------------------------------------
# Stage 5: Evaluation
# ---------------------------------------------------------------------------


def run_evaluation_stage(
    methods: list[str],
    dataset_name: str,
    db_path: str,
    document_limit: int | None = None,
    sample_size: int | None = None,
    top_k: int = 3,
    mode: str = MODE_ALL,
    random_seed: int = 42,
    rerank_model: str | None = None,
    rerank_candidates: int = 40,
    checkpoint_path: str | None = None,
    report_json_path: str | None = None,
    report_md_path: str | None = None,
    report_metadata: dict | None = None,
    reset_checkpoint: bool = False,
    max_claims_per_cell: int | None = None,
) -> list:
    """Run the ablation matrix (dense_only / hybrid / queries_only) for the methods."""
    collections = [METHODS[m]["collection"] for m in methods]
    queries_only_map = {
        METHODS[m]["collection"]: METHODS[m].get(
            "queries_only_collection",
            default_queries_only_collection_name(METHODS[m]["collection"]),
        )
        for m in methods
    }
    summaries = run_ablation_evaluation(
        collections=collections,
        mode=mode,
        db_path=db_path,
        dataset_name=dataset_name,
        document_limit=document_limit,
        sample_size=sample_size,
        top_k=top_k,
        random_seed=random_seed,
        rerank_model=rerank_model,
        rerank_candidates=rerank_candidates,
        queries_only_collection_map=queries_only_map,
        checkpoint_path=checkpoint_path,
        report_json_path=report_json_path,
        report_md_path=report_md_path,
        report_metadata=report_metadata,
        reset_checkpoint=reset_checkpoint,
        max_claims_per_cell=max_claims_per_cell,
    )
    return summaries


# ---------------------------------------------------------------------------
# Stage 6: Auxiliary statistics for the final report
# ---------------------------------------------------------------------------


def build_auxiliary_stats(
    methods: list[str],
    enriched_chunks_by_method: dict[str, list[dict[str, Any]]],
    chosen_k_by_method: dict[str, int],
) -> dict[str, dict[str, Any]]:
    """Per-method chunk statistics shown in the final report.

    Returns a dict keyed by Qdrant collection name (matching the matrix
    rows in the Markdown report) so the report writer can join on the
    same key.
    """
    out: dict[str, dict[str, Any]] = {}
    for method in methods:
        chunks = enriched_chunks_by_method.get(method, [])
        token_counts = [
            int(c.get("token_count") or _count_tokens(str(c.get("text", ""))))
            for c in chunks
        ]
        if token_counts:
            avg_tokens = round(sum(token_counts) / len(token_counts), 1)
            median_tokens = int(statistics.median(token_counts))
        else:
            avg_tokens = 0.0
            median_tokens = 0
        spec = METHODS[method]
        out[spec["collection"]] = {
            "num_chunks": len(chunks),
            "avg_tokens": avg_tokens,
            "median_tokens": median_tokens,
            "chosen_k": chosen_k_by_method.get(method, "-"),
        }
    return out


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def _validate_methods(methods: list[str]) -> list[str]:
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(
            f"Unknown method(s): {unknown}; valid options: {list(METHODS.keys())}",
        )
    return list(methods)


def main() -> None:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description=(
            "End-to-end orchestrator for the RAG ablation study: chunk -> "
            "enrich -> index -> evaluate (3x3 matrix)."
        ),
    )
    parser.add_argument(
        "--dataset",
        default="scifact",
        help="Dataset slug: BEIR name (e.g. scifact) or topiocqa (default: scifact)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evidence-document cap (omit for the full evidence-filtered corpus)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
        help=(
            "Methods to include (default: all seven active methods; the "
            "*_min256 variants must be listed explicitly)"
        ),
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Qdrant on-disk path (default: output/<dataset>/qdrant_db)",
    )
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        default=MODE_ALL,
        help=(
            f"Evaluation mode (default: {MODE_ALL}). 'all' runs dense_only, "
            "hybrid, queries_only, and dense_fusion back-to-back; 'both' runs "
            "only dense_only and hybrid (legacy); dense_fusion fuses the "
            "chunk-body and anchor-query dense searches via RRF; the individual "
            "modes run a single cell per method."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Top-K retrieval cutoff (default: 3)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Sample N claims for evaluation (default: all eligible)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for claim sampling (default: 42)",
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        help="Optional CrossEncoder model id for hybrid mode re-ranking",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=40,
        help="Candidate pool size before cross-encoder re-rank (default: 40)",
    )
    parser.add_argument(
        "--comparison-json",
        default=None,
        help="Output JSON report path (default: output/<dataset>/comparison_report.json)",
    )
    parser.add_argument(
        "--comparison-md",
        default=None,
        help="Output Markdown report path (default: output/<dataset>/comparison_report.md)",
    )

    parser.add_argument("--skip-corpus", action="store_true",
                        help="Skip corpus load (only valid with --skip-chunking).")
    parser.add_argument("--skip-chunking", action="store_true",
                        help="Reuse existing raw_chunks/<method>.json.")
    parser.add_argument("--skip-enrichment", action="store_true",
                        help="Reuse existing enriched_chunks/<method>.json.")
    parser.add_argument("--skip-indexing", action="store_true",
                        help="Reuse existing Qdrant collections.")
    parser.add_argument(
        "--skip-queries-only-indexing",
        action="store_true",
        help=(
            "When indexing, build only the canonical text collections and "
            "skip the queries_only siblings (useful if you already have them)."
        ),
    )
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="Stop before the evaluation stage.")
    parser.add_argument(
        "--reset-eval-checkpoint",
        action="store_true",
        help=(
            "Delete output/<dataset>/eval_checkpoint.json and re-run every "
            "eval cell instead of resuming."
        ),
    )
    parser.add_argument(
        "--max-claims-per-cell",
        type=int,
        default=None,
        help=(
            "Evaluate pending cells on only the first N claims, keeping cells "
            "already completed in the checkpoint (compare them on the same prefix)."
        ),
    )

    args = parser.parse_args()
    methods = _validate_methods(args.methods)
    _configure_dataset(args.dataset)

    if args.db_path is None:
        args.db_path = str(qdrant_db_path(args.dataset))
    if args.comparison_json is None:
        args.comparison_json = str(comparison_report_json(args.dataset))
    if args.comparison_md is None:
        args.comparison_md = str(comparison_report_md(args.dataset))

    if args.skip_corpus and not args.skip_chunking:
        parser.error("--skip-corpus requires --skip-chunking")

    # Shared resources -- loaded lazily so unrelated --skip-* flags do not
    # incur an embedding-model download.
    embedding_model: Optional[SentenceTransformer] = None

    def _get_embedding_model() -> SentenceTransformer:
        nonlocal embedding_model
        if embedding_model is None:
            embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return embedding_model

    # ----- Stage 1+2: corpus + chunking ----------------------------------
    if args.skip_chunking:
        raw_chunks_by_method = load_existing_raw_chunks(methods)
    else:
        documents = load_dataset_documents(args.dataset, limit=args.limit)
        raw_chunks_by_method = run_chunking_stage(
            documents, methods, embedding_model=_get_embedding_model(),
        )

    # ----- Stage 3: enrichment -------------------------------------------
    if args.skip_enrichment:
        enriched_chunks_by_method = load_existing_enriched_chunks(methods)
        chosen_k_by_method = load_existing_anchors_K(methods)
    else:
        results_by_method = run_enrichment_stage(
            raw_chunks_by_method,
            embedding_model=_get_embedding_model(),
            use_llm=True,
        )
        enriched_chunks_by_method = {
            m: r.chunks for m, r in results_by_method.items()
        }
        chosen_k_by_method = {
            m: int(r.optimal_k) for m, r in results_by_method.items()
        }

    # ----- Stage 4: indexing ---------------------------------------------
    if args.skip_indexing:
        logger.info("Skipping Qdrant indexing per --skip-indexing")
    else:
        run_indexing_stage(
            enriched_chunks_by_method,
            db_path=args.db_path,
            embedding_model=_get_embedding_model(),
            index_queries_only=not args.skip_queries_only_indexing,
        )

    # ----- Stage 5: evaluation -------------------------------------------
    if args.skip_evaluation:
        logger.info("Skipping 3x3 evaluation per --skip-evaluation; pipeline done.")
        return

    metadata = {
        "dataset": args.dataset,
        "methods": methods,
        "mode": args.mode,
        "top_k": args.top_k,
        "sample_size": args.sample_size,
        "rerank_model": args.rerank_model,
        "rerank_candidates": args.rerank_candidates if args.rerank_model else None,
        "boundary_chunker_model": LLM_MODEL_NAME,
        "boundary_similarity_threshold": BOUNDARY_SIMILARITY_THRESHOLD,
        "anchor_llm_model": ANCHOR_LLM_MODEL_NAME,
        "max_claims_per_cell": args.max_claims_per_cell,
    }
    summaries = run_evaluation_stage(
        methods=methods,
        dataset_name=args.dataset,
        db_path=args.db_path,
        document_limit=args.limit,
        sample_size=args.sample_size,
        top_k=args.top_k,
        mode=args.mode,
        random_seed=args.seed,
        rerank_model=args.rerank_model,
        rerank_candidates=args.rerank_candidates,
        checkpoint_path=str(default_eval_checkpoint_path(args.comparison_json)),
        report_json_path=args.comparison_json,
        report_md_path=args.comparison_md,
        report_metadata=metadata,
        reset_checkpoint=args.reset_eval_checkpoint,
        max_claims_per_cell=args.max_claims_per_cell,
    )
    if not summaries:
        print("Ablation evaluation produced no results.")
        return

    auxiliary = build_auxiliary_stats(methods, enriched_chunks_by_method, chosen_k_by_method)

    write_comparison_json(summaries, args.comparison_json, extra_metadata=metadata)
    write_comparison_markdown(
        summaries,
        args.comparison_md,
        extra_metadata=metadata,
        auxiliary_stats=auxiliary,
    )

    print()
    print("=" * 72)
    print("  ABLATION COMPLETE")
    print("=" * 72)
    for s in summaries:
        suffix = ""
        if s.fell_back_to_dense_only:
            suffix = "  (hybrid -> dense_only)"
        elif s.effective_collection and s.effective_collection != s.collection:
            suffix = f"  (search={s.effective_collection})"
        print(
            f"  {s.collection:<28} mode={s.mode:<12} "
            f"Hit@{s.top_k}={s.hit_at_k * 100:6.1f}%  "
            f"MRR={s.mrr:6.3f}  "
            f"P@{s.top_k}={s.precision_at_k * 100:6.1f}%"
            + suffix
        )
    print("=" * 72)
    print(f"  JSON report: {Path(args.comparison_json).resolve()}")
    print(f"  Markdown   : {Path(args.comparison_md).resolve()}")


if __name__ == "__main__":
    main()
