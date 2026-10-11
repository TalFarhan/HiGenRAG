"""
Generative threading – one anchor query per global GMM topic, topic-id baseline
association, and flexible top-K cosine similarity for cross-topic links.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from dotenv import load_dotenv

load_dotenv()

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.enrichment.anchor_query_utils import (
    FALLBACK_ANCHOR_QUERY,
    clean_anchor_query,
    extract_llm_response_text,
)
from src.data.dataset_paths import normalize_dataset_name
from src.chunking.semantic_chunker import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

BASE_K = 3
# SciFact-calibrated fixed thresholds (high-similarity scientific prose).
SCIFACT_MIN_SIMILARITY = 0.45
SCIFACT_TOLERANCE = 0.05
# Open-domain Wikipedia-style corpora (e.g. TopiOCQA) need a lower floor.
OPEN_DOMAIN_MIN_FLOOR = 0.28
OPEN_DOMAIN_TOLERANCE = 0.06
ADAPTIVE_BEST_PERCENTILE = 25.0
ADAPTIVE_BEST_SCALE = 0.90

# Backward-compatible aliases used by diagnostics and older scripts.
MIN_SIMILARITY_THRESHOLD = SCIFACT_MIN_SIMILARITY
SIMILARITY_TOLERANCE = SCIFACT_TOLERANCE

OPEN_DOMAIN_DATASETS = frozenset(
    {"topiocqa", "natural_questions", "nq", "hotpotqa", "wikipedia", "wiki"},
)


@dataclass(frozen=True)
class AssociationThresholdConfig:
    """Resolved cosine-similarity cutoffs for anchor-to-chunk association."""

    min_similarity: float
    tolerance: float
    adaptive: bool
    source: str


def is_open_domain_dataset(dataset_name: str | None) -> bool:
    """True when the dataset slug is known to produce lower anchor-chunk similarities."""
    if not dataset_name:
        return False
    return normalize_dataset_name(dataset_name) in OPEN_DOMAIN_DATASETS


def resolve_association_thresholds(
    sims: np.ndarray | None = None,
    *,
    dataset_name: str | None = None,
    force_adaptive: bool | None = None,
) -> AssociationThresholdConfig:
    """Pick fixed SciFact thresholds or distribution-adaptive cutoffs."""
    use_adaptive = (
        force_adaptive
        if force_adaptive is not None
        else is_open_domain_dataset(dataset_name)
    )
    if not use_adaptive:
        return AssociationThresholdConfig(
            min_similarity=SCIFACT_MIN_SIMILARITY,
            tolerance=SCIFACT_TOLERANCE,
            adaptive=False,
            source="scifact_fixed",
        )
    if sims is None or sims.size == 0:
        return AssociationThresholdConfig(
            min_similarity=0.35,
            tolerance=OPEN_DOMAIN_TOLERANCE,
            adaptive=True,
            source="open_domain_fallback",
        )
    best_per_query = sims.max(axis=1)
    p25 = float(np.percentile(best_per_query, ADAPTIVE_BEST_PERCENTILE))
    p50 = float(np.median(best_per_query))
    candidate = min(p25 * ADAPTIVE_BEST_SCALE, p50 * 0.72)
    min_sim = float(np.clip(candidate, OPEN_DOMAIN_MIN_FLOOR, 0.48))
    return AssociationThresholdConfig(
        min_similarity=min_sim,
        tolerance=OPEN_DOMAIN_TOLERANCE,
        adaptive=True,
        source="adaptive_distribution",
    )


def log_anchor_association_stats(
    chunk_to_queries: dict[int, list[dict[str, Any]]],
    n_chunks: int,
    n_anchors: int,
    thresholds: AssociationThresholdConfig,
    sims: np.ndarray | None = None,
) -> dict[str, Any]:
    """Log and return coverage statistics for cross-chunk anchor association."""
    chunks_with_anchors = sum(1 for rows in chunk_to_queries.values() if rows)
    chunk_rate = (chunks_with_anchors / n_chunks) if n_chunks else 0.0

    anchors_with_chunks = 0
    if sims is not None and sims.shape[0] == n_anchors:
        for q_idx in range(n_anchors):
            if flexible_top_k_chunk_indices(
                sims[q_idx],
                min_threshold=thresholds.min_similarity,
                tolerance=thresholds.tolerance,
            ):
                anchors_with_chunks += 1
    anchor_rate = (anchors_with_chunks / n_anchors) if n_anchors else 0.0

    stats: dict[str, Any] = {
        "n_chunks": n_chunks,
        "n_anchors": n_anchors,
        "chunks_with_anchors": chunks_with_anchors,
        "chunk_association_rate": round(chunk_rate, 4),
        "anchors_with_chunks": anchors_with_chunks,
        "anchor_association_rate": round(anchor_rate, 4),
        "min_similarity": thresholds.min_similarity,
        "tolerance": thresholds.tolerance,
        "adaptive": thresholds.adaptive,
        "threshold_source": thresholds.source,
    }
    if sims is not None and sims.size > 0:
        flat = sims.ravel()
        stats["similarity_p25"] = round(float(np.percentile(flat, 25)), 4)
        stats["similarity_median"] = round(float(np.median(flat)), 4)
        stats["similarity_p75"] = round(float(np.percentile(flat, 75)), 4)

    logger.info(
        "Anchor association: %d/%d chunks (%.1f%%), %d/%d anchors (%.1f%%); "
        "min_sim=%.3f tolerance=%.3f source=%s adaptive=%s",
        chunks_with_anchors,
        n_chunks,
        chunk_rate * 100.0,
        anchors_with_chunks,
        n_anchors,
        anchor_rate * 100.0,
        thresholds.min_similarity,
        thresholds.tolerance,
        thresholds.source,
        thresholds.adaptive,
    )
    return stats


@dataclass
class ThreadedChunk:
    """Enriched chunk with globally associated anchor queries."""

    chunk_id: str
    doc_ids: list[str]
    text: str
    token_count: int
    topic_id: int
    keywords: list[str]
    subtopics: list[dict[str, Any]]
    topic_label: str
    confidence_score: float
    synthetic_queries: list[dict[str, Any]] = field(default_factory=list)
    query_clusters: list[dict[str, Any]] = field(default_factory=list)
    optimal_k: int = 1


# Groq model used for anchor-query generation. This is now the ONLY
# place in the pipeline where the Groq API is invoked – the chunking
# stage was migrated to a fully local embedding-based detector to save
# API tokens. See ``src/llm_chunker.py`` for the new chunker.
# ANCHOR_LLM_MODEL_NAME = "qwen/qwen3-32b"
ANCHOR_LLM_MODEL_NAME = "qwen/qwen3.6-27b"
# Qwen3.6 thinks by default. The Qwen3 ``/no_think`` prompt prefix is ignored
# on 3.6, so Groq must be told ``reasoning_effort="none"`` or the 256-token
# budget is spent on CoT and ``clean_anchor_query`` yields FALLBACK_QUERY.
ANCHOR_LLM_REASONING_EFFORT = "none"

ANCHOR_LLM_MAX_RETRIES = 5
ANCHOR_LLM_RETRY_BASE_DELAY_SEC = 2.0

# Anchor query register styles for the multi-query variant (semantic_gmm_multi).
# Each topic gets one query per style to widen the retrieval surface across
# distinct user intents.
ANCHOR_QUERY_STYLES_MULTI: tuple[str, ...] = (
    "technical",
    "natural_language",
    "keyword",
)
# Default for the legacy single-query variants (one technical-style query/topic).
DEFAULT_ANCHOR_QUERY_STYLES: tuple[str, ...] = ("technical",)

# Generation strategy selector for global anchor queries.
#   "style"    -> register-style behavior (single technical query, or the N
#                 diverse register styles used by semantic_gmm_multi).
#   "entities" -> entity-driven Chain-of-Thought used by semantic_gmm_entities:
#                 first extract core financial/economic entities, then emit one
#                 targeted anchor query per entity.
ANCHOR_STRATEGY_STYLE: str = "style"
ANCHOR_STRATEGY_ENTITIES: str = "entities"

# Entity-count bounds for the entity-driven Chain-of-Thought strategy. The LLM
# decides how many entities to extract within this inclusive range.
ENTITIES_MIN: int = 3
ENTITIES_MAX: int = 5

# Human-readable style definitions injected into the multi-style prompt.
_ANCHOR_STYLE_DEFINITIONS: dict[str, str] = {
    "technical": "precise, domain/jargon-heavy phrasing",
    "natural_language": "a full conversational question a layperson would ask",
    "keyword": "a terse keyword / bag-of-terms search string",
}


def _make_anchor_chat_groq(*, max_tokens: int, temperature: float) -> Any:
    """Build the Groq chat client used by every anchor-query chain."""
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=ANCHOR_LLM_MODEL_NAME,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=ANCHOR_LLM_REASONING_EFFORT,
    )


def _build_anchor_entities_chain():
    """Construct the entity-driven Chain-of-Thought chain (semantic_gmm_entities).

    The chain instructs the model to reason in two explicit steps: first extract
    the core entities/concepts grounded in the source sentences, then write
    exactly one targeted anchor query per extracted entity. It returns a JSON
    array of ``{"entity", "query"}`` objects so the generator can flatten the
    per-topic query list with the same parser used by the multi-style path.

    The prompt is domain-agnostic so it works across datasets (scientific,
    financial, encyclopedic, etc.); entities are whatever salient concepts are
    actually present in the given source sentences.
    """
    from langchain_core.prompts import ChatPromptTemplate

    llm = _make_anchor_chat_groq(max_tokens=512, temperature=0.4)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a search query writer. For a fixed global research topic you "
                "work in two steps: (1) identify the core entities or concepts present "
                "in the given source sentences (e.g. named entities, methods, metrics, "
                "materials, findings, organizations, events — whatever is salient in the "
                "text), and (2) write exactly one precise, retrieval-friendly search "
                "query per entity, each grounded in the source sentences. Return ONLY a "
                'JSON array of objects, each shaped exactly as {{"entity": <entity name>, '
                '"query": <query text>}}. Output no prose, no markdown fences, no '
                "reasoning, and no XML tags.",
            ),
            (
                "human",
                "/no_think\n"
                "Global topic id: {topic_id}\n"
                "Representative sentences from this topic cluster:\n{core_block}\n\n"
                "Step 1: Extract between {entities_min} and {entities_max} core "
                "entities or concepts explicitly grounded in the sentences above.\n"
                "Step 2: For EACH extracted entity, write exactly ONE highly targeted "
                "anchor query focused on that entity within this topic.\n\n"
                "Return ONLY the JSON array:",
            ),
        ]
    )
    return prompt | llm


def _build_anchor_llm_chain(
    multi: bool = False,
    styles: Sequence[str] = DEFAULT_ANCHOR_QUERY_STYLES,
):
    """Construct the LangChain chain for global anchor query generation.

    When ``multi`` is False the chain emits a single plain-text query per topic
    (legacy behavior). When ``multi`` is True the chain is instructed to return a
    JSON array of ``{"style", "query"}`` objects, one per requested style.
    """
    from langchain_core.prompts import ChatPromptTemplate

    if not multi:
        llm = _make_anchor_chat_groq(max_tokens=256, temperature=0.35)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You write one highly representative search query for a fixed global "
                    "research topic. The query must be specific, retrieval-friendly, and "
                    "grounded in the given source sentences. Return ONLY the query text: "
                    "no quotes, numbering, reasoning, XML tags, or explanations.",
                ),
                (
                    "human",
                    "/no_think\n"
                    "Global topic id: {topic_id}\n"
                    "Representative sentences from this topic cluster:\n{core_block}\n\n"
                    "Generate exactly ONE anchor query (plain text only):",
                ),
            ]
        )
        return prompt | llm

    # Multi-style: a single call per topic returning all requested formulations
    # as a structured JSON array (no separate network call per style).
    style_block = "\n".join(
        f"- {style}: {_ANCHOR_STYLE_DEFINITIONS.get(style, 'on-topic search query')}"
        for style in styles
    )
    llm = _make_anchor_chat_groq(max_tokens=512, temperature=0.4)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You write diverse, retrieval-friendly search queries for a fixed global "
                "research topic, each grounded in the given source sentences. You will be "
                "asked for several stylistic variants. Return ONLY a JSON array of objects, "
                'each shaped exactly as {{"style": <style>, "query": <query text>}}. '
                "Output no prose, no markdown fences, no reasoning, and no XML tags.",
            ),
            (
                "human",
                "/no_think\n"
                "Global topic id: {topic_id}\n"
                "Representative sentences from this topic cluster:\n{core_block}\n\n"
                "Produce exactly {n_queries} anchor queries, one for each of these styles "
                "(in this order):\n{style_block}\n\n"
                "Return ONLY the JSON array:",
            ),
        ]
    )
    return prompt | llm


def _normalize_single_line(text: str) -> str:
    t = " ".join(text.split())
    t = re.sub(r"^[\"']|[\"']$", "", t).strip()
    return t


def _build_anchor_llm_chain_with_retry(
    multi: bool = False,
    styles: Sequence[str] = DEFAULT_ANCHOR_QUERY_STYLES,
    *,
    entities: bool = False,
) -> Any:
    """Construct the anchor LLM chain, retrying transient init failures.

    When ``entities`` is True the entity-driven Chain-of-Thought chain is built
    (semantic_gmm_entities); otherwise the style chain is built with ``multi`` /
    ``styles`` controlling single vs. multi-style behavior.
    """
    last_exc: Exception | None = None
    for attempt in range(1, ANCHOR_LLM_MAX_RETRIES + 1):
        try:
            if entities:
                chain = _build_anchor_entities_chain()
            else:
                chain = _build_anchor_llm_chain(multi=multi, styles=styles)
            logger.info(
                "Groq LLM ready for global anchor queries "
                "(entities=%s, multi=%s, styles=%s)",
                entities,
                multi,
                tuple(styles),
            )
            return chain
        except Exception as exc:
            last_exc = exc
            if attempt >= ANCHOR_LLM_MAX_RETRIES:
                break
            delay = ANCHOR_LLM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
            logger.warning(
                "LLM chain init failed (attempt %d/%d): %s; retrying in %.1fs",
                attempt,
                ANCHOR_LLM_MAX_RETRIES,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError(
        f"Failed to initialize anchor LLM chain after {ANCHOR_LLM_MAX_RETRIES} attempts"
    ) from last_exc


def generate_anchor_query_llm(
    topic_id: int,
    core_sentences: list[str],
    chain: Any,
) -> str:
    """Ask the LLM for one anchor query for this global topic."""
    block = "\n".join(f"- {s}" for s in core_sentences[:12])
    last_exc: Exception | None = None
    for attempt in range(1, ANCHOR_LLM_MAX_RETRIES + 1):
        try:
            result = chain.invoke(
                {
                    "topic_id": topic_id,
                    "core_block": block,
                }
            )
            raw = extract_llm_response_text(result)
            text = clean_anchor_query(raw)
            text = _normalize_single_line(text)
            if not text or text == FALLBACK_ANCHOR_QUERY:
                preview = " ".join((raw or "").split())[:240]
                raise ValueError(
                    f"LLM returned empty or unusable anchor for topic {topic_id}"
                    f" (raw preview={preview!r})"
                )
            return text
        except Exception as exc:
            last_exc = exc
            if attempt >= ANCHOR_LLM_MAX_RETRIES:
                break
            delay = ANCHOR_LLM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
            logger.warning(
                "LLM anchor generation failed for topic %s (attempt %d/%d): %s; "
                "retrying in %.1fs",
                topic_id,
                attempt,
                ANCHOR_LLM_MAX_RETRIES,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError(
        f"Failed to generate anchor query for topic {topic_id} after "
        f"{ANCHOR_LLM_MAX_RETRIES} attempts"
    ) from last_exc


def _extract_json_array(text: str) -> Any:
    """Best-effort recovery of a JSON array from a possibly noisy LLM response.

    Handles raw JSON, JSON wrapped in a ```json ... ``` markdown fence, and JSON
    embedded in surrounding prose (sliced between the first ``[`` and last ``]``).
    Returns the parsed object, or ``None`` when no array can be recovered.
    """
    if not text:
        return None
    candidate = text.strip()

    fence = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        candidate,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence:
        candidate = fence.group(1).strip()

    try:
        return json.loads(candidate)
    except (ValueError, TypeError):
        pass

    start = candidate.find("[")
    end = candidate.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(candidate[start : end + 1])
        except (ValueError, TypeError):
            return None
    return None


def _parse_multi_style_anchor_response(raw: str) -> list[str]:
    """Parse a multi-style anchor response into a clean, de-duplicated list.

    Accepts a JSON array of objects (``{"style", "query"}``) or of bare strings.
    Each query is cleaned and normalized; empty/fallback strings are dropped and
    duplicates collapsed with first-occurrence order preserved.
    """
    data = _extract_json_array(raw)
    if not isinstance(data, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in data:
        if isinstance(item, dict):
            candidate = item.get("query") or item.get("text") or item.get("anchor")
        elif isinstance(item, str):
            candidate = item
        else:
            candidate = None
        if not isinstance(candidate, str):
            continue
        cleaned = _normalize_single_line(clean_anchor_query(candidate))
        if not cleaned or cleaned == FALLBACK_ANCHOR_QUERY:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def generate_anchor_queries_multi_llm(
    topic_id: int,
    core_sentences: list[str],
    chain: Any,
    styles: Sequence[str],
) -> list[str]:
    """Ask the LLM for several styled anchor queries for one topic in a single call."""
    block = "\n".join(f"- {s}" for s in core_sentences[:12])
    style_block = "\n".join(
        f"- {style}: {_ANCHOR_STYLE_DEFINITIONS.get(style, 'on-topic search query')}"
        for style in styles
    )
    last_exc: Exception | None = None
    for attempt in range(1, ANCHOR_LLM_MAX_RETRIES + 1):
        try:
            result = chain.invoke(
                {
                    "topic_id": topic_id,
                    "core_block": block,
                    "n_queries": len(styles),
                    "style_block": style_block,
                }
            )
            raw = extract_llm_response_text(result)
            queries = _parse_multi_style_anchor_response(raw)
            if not queries:
                preview = " ".join((raw or "").split())[:240]
                raise ValueError(
                    f"LLM returned no usable anchor queries for topic {topic_id}"
                    f" (raw preview={preview!r})"
                )
            return queries
        except Exception as exc:
            last_exc = exc
            if attempt >= ANCHOR_LLM_MAX_RETRIES:
                break
            delay = ANCHOR_LLM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
            logger.warning(
                "Multi-style anchor generation failed for topic %s (attempt %d/%d): %s; "
                "retrying in %.1fs",
                topic_id,
                attempt,
                ANCHOR_LLM_MAX_RETRIES,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError(
        f"Failed to generate multi-style anchor queries for topic {topic_id} after "
        f"{ANCHOR_LLM_MAX_RETRIES} attempts"
    ) from last_exc


def generate_anchor_queries_entities_llm(
    topic_id: int,
    core_sentences: list[str],
    chain: Any,
) -> list[str]:
    """Ask the LLM for one targeted anchor query per extracted entity (one call).

    The entity names themselves are discarded: only the ``query`` strings enter
    the ``anchor_queries`` contract, matching the multi-style parser behavior.
    """
    block = "\n".join(f"- {s}" for s in core_sentences[:12])
    last_exc: Exception | None = None
    for attempt in range(1, ANCHOR_LLM_MAX_RETRIES + 1):
        try:
            result = chain.invoke(
                {
                    "topic_id": topic_id,
                    "core_block": block,
                    "entities_min": ENTITIES_MIN,
                    "entities_max": ENTITIES_MAX,
                }
            )
            raw = extract_llm_response_text(result)
            queries = _parse_multi_style_anchor_response(raw)
            if not queries:
                preview = " ".join((raw or "").split())[:240]
                raise ValueError(
                    f"LLM returned no usable entity anchor queries for topic {topic_id}"
                    f" (raw preview={preview!r})"
                )
            return queries
        except Exception as exc:
            last_exc = exc
            if attempt >= ANCHOR_LLM_MAX_RETRIES:
                break
            delay = ANCHOR_LLM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
            logger.warning(
                "Entity anchor generation failed for topic %s (attempt %d/%d): %s; "
                "retrying in %.1fs",
                topic_id,
                attempt,
                ANCHOR_LLM_MAX_RETRIES,
                exc,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError(
        f"Failed to generate entity anchor queries for topic {topic_id} after "
        f"{ANCHOR_LLM_MAX_RETRIES} attempts"
    ) from last_exc


def generate_global_anchor_queries(
    topics_payload: list[dict[str, Any]],
    use_llm: bool = True,
    *,
    n_queries: int = 1,
    styles: Sequence[str] = DEFAULT_ANCHOR_QUERY_STYLES,
    strategy: str = ANCHOR_STRATEGY_STYLE,
) -> tuple[list[str], list[int], int]:
    """Produce anchor strings per global topic as flat parallel lists.

    ``strategy="style"`` (default): with ``n_queries == 1`` this emits exactly one
    plain-text query per topic (legacy single-query behavior); with
    ``n_queries > 1`` it makes a single multi-style call per topic.

    ``strategy="entities"``: makes a single Chain-of-Thought call per topic that
    first extracts core financial/economic entities and then emits one targeted
    anchor query per entity (``n_queries`` is ignored — the entity count is
    LLM-decided within ``[ENTITIES_MIN, ENTITIES_MAX]``).

    In every mode the results are flattened so that each query carries its topic
    id (repeated). The returned ``k`` is always the number of distinct topics in
    ``topics_payload`` (not ``len(texts)``).
    """
    if not use_llm:
        raise ValueError(
            "Anchor generation requires Groq LLM (use_llm=True); mock anchors are disabled."
        )
    if strategy not in (ANCHOR_STRATEGY_STYLE, ANCHOR_STRATEGY_ENTITIES):
        raise ValueError(
            f"strategy must be {ANCHOR_STRATEGY_STYLE!r} or "
            f"{ANCHOR_STRATEGY_ENTITIES!r}, got {strategy!r}"
        )
    if strategy == ANCHOR_STRATEGY_STYLE and n_queries < 1:
        raise ValueError(f"n_queries must be >= 1, got {n_queries}")

    ordered = sorted(topics_payload, key=lambda x: int(x["topic_id"]))
    texts: list[str] = []
    topic_ids: list[int] = []

    if strategy == ANCHOR_STRATEGY_ENTITIES:
        chain = _build_anchor_llm_chain_with_retry(entities=True)
        # The standard single-query fallback chain is built lazily so healthy
        # runs (where entity extraction always succeeds) never pay its init cost.
        fallback_chain: Any | None = None
        for entry in ordered:
            tid = int(entry["topic_id"])
            core = list(entry.get("core_sentences") or [])
            try:
                topic_queries = generate_anchor_queries_entities_llm(tid, core, chain)
            except Exception as entity_exc:
                # A single topic failure (persistent empty output, JSON parse
                # error, or exception) must never abort the whole batch pipeline.
                # Fall back to the standard single-query anchor for this topic.
                logger.warning(
                    "Entity extraction failed for topic %s after %d attempts, "
                    "falling back to standard single-query anchor.",
                    tid,
                    ANCHOR_LLM_MAX_RETRIES,
                )
                logger.debug(
                    "Entity extraction failure detail for topic %s: %s", tid, entity_exc
                )
                try:
                    if fallback_chain is None:
                        fallback_chain = _build_anchor_llm_chain_with_retry()
                    topic_queries = [generate_anchor_query_llm(tid, core, fallback_chain)]
                except Exception as fallback_exc:
                    # Fallback also failed: skip this topic gracefully while
                    # letting the loop continue over the remaining topics.
                    logger.warning(
                        "Fallback single-query anchor also failed for topic %s; "
                        "skipping this topic. Detail: %s",
                        tid,
                        fallback_exc,
                    )
                    topic_queries = []
            for query in topic_queries:
                texts.append(query)
                topic_ids.append(tid)
        return texts, topic_ids, len(ordered)

    if n_queries == 1:
        chain = _build_anchor_llm_chain_with_retry()
        for entry in ordered:
            tid = int(entry["topic_id"])
            core = list(entry.get("core_sentences") or [])
            texts.append(generate_anchor_query_llm(tid, core, chain))
            topic_ids.append(tid)
        return texts, topic_ids, len(ordered)

    effective_styles = tuple(styles)[:n_queries]
    chain = _build_anchor_llm_chain_with_retry(multi=True, styles=effective_styles)
    for entry in ordered:
        tid = int(entry["topic_id"])
        core = list(entry.get("core_sentences") or [])
        for query in generate_anchor_queries_multi_llm(
            tid, core, chain, effective_styles
        ):
            texts.append(query)
            topic_ids.append(tid)
    return texts, topic_ids, len(ordered)


def load_global_topic_anchors(path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Load global_topic_anchors.json from the semantic chunker stage."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    k = int(data.get("k", 0))
    topics = list(data.get("topics") or [])
    logger.info("Loaded global anchors: K=%d from %s", k, path)
    return k, topics


def embed_texts(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode texts with the shared sentence-transformer model."""
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float64)
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )


def flexible_top_k_chunk_indices(
    similarities: np.ndarray,
    *,
    min_threshold: float = SCIFACT_MIN_SIMILARITY,
    tolerance: float = SCIFACT_TOLERANCE,
    base_k: int = BASE_K,
) -> list[int]:
    """Rank chunks by similarity; extend ties past base_k; drop below min_threshold."""
    n = int(similarities.shape[0])
    if n == 0:
        return []
    order = np.argsort(-similarities)
    scores = similarities[order]
    selected_order_idx: list[int] = []
    base = min(base_k, n)
    for i in range(base):
        selected_order_idx.append(int(order[i]))
    j = base
    while j < n and base > 0:
        if float(scores[j]) >= float(scores[base - 1]) - tolerance:
            selected_order_idx.append(int(order[j]))
            j += 1
        else:
            break
    out: list[int] = []
    for idx in selected_order_idx:
        if float(similarities[idx]) >= min_threshold:
            out.append(idx)
    return out


def _append_anchor_association(
    chunk_to_queries: dict[int, list[dict[str, Any]]],
    cidx: int,
    query_text: str,
    topic_id: int,
) -> None:
    """Append one anchor query to a chunk, skipping fallbacks and duplicates."""
    cleaned_query = clean_anchor_query(query_text)
    if cleaned_query == FALLBACK_ANCHOR_QUERY:
        return
    existing = {row["text"] for row in chunk_to_queries[cidx]}
    if cleaned_query in existing:
        return
    chunk_to_queries[cidx].append(
        {
            "text": cleaned_query,
            "typology": "anchor",
            "subtopic_id": int(topic_id),
        }
    )


def associate_queries_to_chunks(
    anchor_queries: list[str],
    anchor_topic_ids: list[int],
    chunk_texts: list[str],
    embedding_model: SentenceTransformer,
    *,
    chunk_topic_ids: list[int] | None = None,
    force_topic_anchors: bool = False,
    dataset_name: str | None = None,
    force_adaptive: bool | None = None,
    log_stats: bool = True,
) -> dict[int, list[dict[str, Any]]]:
    """Map each chunk index to anchor queries via optional topic-id baseline + flexible top-K.

    When ``force_topic_anchors`` is False (selective variants), only the cosine
    flexible top-K pass runs. When True (the ``*_forced`` variants), each chunk
    also receives its GMM majority ``topic_id`` anchor before the top-K extras.
    """
    q_emb = embed_texts(anchor_queries, embedding_model)
    c_emb = embed_texts(chunk_texts, embedding_model)
    if q_emb.shape[0] == 0 or c_emb.shape[0] == 0:
        return {}

    sims = cosine_similarity(q_emb, c_emb)
    thresholds = resolve_association_thresholds(
        sims,
        dataset_name=dataset_name,
        force_adaptive=force_adaptive,
    )
    chunk_to_queries: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(chunk_texts))}

    topic_to_qidx = {
        int(tid): q_idx for q_idx, tid in enumerate(anchor_topic_ids)
    }

    if force_topic_anchors and chunk_topic_ids is not None:
        if len(chunk_topic_ids) != len(chunk_texts):
            raise ValueError(
                f"chunk_topic_ids length ({len(chunk_topic_ids)}) must match "
                f"chunk_texts length ({len(chunk_texts)})"
            )
        for cidx, tid in enumerate(chunk_topic_ids):
            tid = int(tid)
            if tid < 0:
                continue
            q_idx = topic_to_qidx.get(tid)
            if q_idx is None:
                continue
            _append_anchor_association(
                chunk_to_queries,
                cidx,
                anchor_queries[q_idx],
                tid,
            )

    for q_idx, query_text in enumerate(anchor_queries):
        tid = int(anchor_topic_ids[q_idx])
        row = sims[q_idx]
        pick = flexible_top_k_chunk_indices(
            row,
            min_threshold=thresholds.min_similarity,
            tolerance=thresholds.tolerance,
        )
        for cidx in pick:
            _append_anchor_association(
                chunk_to_queries,
                cidx,
                query_text,
                tid,
            )

    if log_stats:
        log_anchor_association_stats(
            chunk_to_queries,
            n_chunks=len(chunk_texts),
            n_anchors=len(anchor_queries),
            thresholds=thresholds,
            sims=sims,
        )
    return chunk_to_queries


def load_enriched_chunks(path: Path) -> list[dict[str, Any]]:
    """Deserialize enriched chunks produced by the granular topic modeler."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    logger.info("Loaded %d enriched chunks from %s", len(data), path)
    return data


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def default_anchors_path(enriched_path: Path) -> Path:
    """Place global_topic_anchors.json next to the enriched chunks directory."""
    return enriched_path.parent / "global_topic_anchors.json"


def run_pipeline(
    input_path: str = "output/enriched_chunks.json",
    output_path: str = "output/threaded_chunks.json",
    anchors_path: Optional[str] = None,
    use_llm: bool = True,
) -> list[ThreadedChunk]:
    """Generate K global anchors, associate them to chunks, and persist JSON."""
    inp = Path(input_path)
    chunks = load_enriched_chunks(inp)

    anchor_file = Path(anchors_path) if anchors_path else default_anchors_path(inp)
    if not anchor_file.is_file():
        raise FileNotFoundError(
            f"Global topic anchors not found: {anchor_file}. "
            "Run semantic_chunker with output so global_topic_anchors.json is created."
        )

    global_k, topics_payload = load_global_topic_anchors(anchor_file)
    anchor_queries, anchor_topic_ids, k = generate_global_anchor_queries(
        topics_payload, use_llm=use_llm
    )
    if k != global_k:
        logger.warning("Anchor count %d differs from file K=%d", k, global_k)

    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    chunk_texts = [str(c.get("text", "")) for c in chunks]
    chunk_topic_ids = [int(c.get("topic_id", -1)) for c in chunks]
    associations = associate_queries_to_chunks(
        anchor_queries,
        anchor_topic_ids,
        chunk_texts,
        embedding_model,
        chunk_topic_ids=chunk_topic_ids,
        force_topic_anchors=True,
    )

    threaded: list[ThreadedChunk] = []
    for idx, chunk in enumerate(chunks):
        extra = associations.get(idx, [])
        existing = list(chunk.get("synthetic_queries") or [])
        merged = existing + extra

        threaded.append(
            ThreadedChunk(
                chunk_id=str(chunk["chunk_id"]),
                doc_ids=list(chunk.get("doc_ids", [])),
                text=str(chunk.get("text", "")),
                token_count=int(chunk.get("token_count", 0)),
                topic_id=int(chunk.get("topic_id", -1)),
                keywords=list(chunk.get("keywords", [])),
                subtopics=list(chunk.get("subtopics", [])),
                topic_label=str(chunk.get("topic_label", "")),
                confidence_score=float(chunk.get("confidence_score", 0.0)),
                synthetic_queries=merged,
                query_clusters=[],
                optimal_k=int(k),
            )
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(
            [asdict(tc) for tc in threaded],
            fh,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
    logger.info("Saved %d threaded chunks to %s", len(threaded), out)
    return threaded


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Global anchor queries and cosine-based chunk association.",
    )
    parser.add_argument(
        "-i",
        "--input",
        default="output/enriched_chunks.json",
        help="Input enriched chunks JSON",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output/threaded_chunks.json",
        help="Output threaded chunks JSON",
    )
    parser.add_argument(
        "--anchors",
        default=None,
        help="Path to global_topic_anchors.json (default: beside enriched input)",
    )
    args = parser.parse_args()
    result = run_pipeline(
        input_path=args.input,
        output_path=args.output,
        anchors_path=args.anchors,
    )
    print(f"Pipeline complete – {len(result)} threaded chunks produced.")


if __name__ == "__main__":
    main()
