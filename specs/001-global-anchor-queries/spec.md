# Feature Specification: Global Anchor Query Generation

**Feature Branch**: `001-global-anchor-queries`  
**Created**: 2026-05-26  
**Status**: Implemented  
**Source modules**: `src/generative_threading.py`, `src/anchor_query_utils.py`

## Summary

The pipeline produces exactly **one synthetic anchor search query per global GMM topic** (K queries total), then associates those queries to chunks via cosine similarity. Anchor text must be retrieval-ready plain text with **no chain-of-thought (CoT) or reasoning artifacts** from the LLM.

## CoT tag reference (matches `anchor_query_utils.py`)

| Constant | Literal value |
|----------|----------------|
| `_COT_OPEN_TAG` | `"<" + "redacted_thinking>"` |
| `_COT_CLOSE_TAG` | `"</" + "redacted_thinking>"` |
| Think blocks | Regex on `think` element open/close (see `_THINK_OPEN_RE`, `_THINK_CLOSE_RE`) |

## User Scenarios & Testing

### User Story 1 – Clean anchor queries in ablation outputs (Priority: P1)

When the enrichment pipeline writes `anchor_queries` on enriched chunks, every string is plain text suitable for embedding and indexing—never containing Qwen/Groq reasoning wrappers (`redacted_thinking` or `think` XML).

**Independent Test**: Run enrichment on a small TopiOCQA slice; inspect `output/*/ablation/enriched_chunks/*.json` and confirm zero occurrences of the substring `redacted_thinking` or `think>` inside `anchor_queries` values.

**Acceptance Scenarios**:

1. **Given** a raw LLM response where reasoning appears before `_COT_CLOSE_TAG` and the query appears after it, **When** `clean_anchor_query` runs, **Then** only the post-close-tag query text remains.
2. **Given** `_COT_OPEN_TAG` present without `_COT_CLOSE_TAG`, **When** `clean_anchor_query` runs, **Then** `_COT_OPEN_TO_END_RE` removes from the open tag through end-of-string.
3. **Given** whitespace-only output after cleaning, **When** `clean_anchor_query` runs, **Then** the sentinel `FALLBACK_QUERY` is returned and the query is dropped from association/indexing paths.

### User Story 2 – Suppress reasoning at generation time (Priority: P1)

The Groq anchor chain is configured so Qwen3 does not emit long reasoning traces in the first place.

**Independent Test**: Invoke `_build_anchor_llm_chain()` with a single topic; verify the human message begins with `/no_think` and `max_tokens` is 256.

**Acceptance Scenarios**:

1. **Given** a configured anchor LLM chain, **When** a topic is processed, **Then** the model is `qwen/qwen3-32b`, `temperature=0.35`, and `max_tokens=256`.
2. **Given** the system prompt, **When** read by an operator, **Then** it explicitly forbids quotes, numbering, reasoning, XML tags, and explanations.

### User Story 3 – Defense in depth across pipeline stages (Priority: P2)

Even if legacy JSON contains dirty anchors, read paths re-sanitize before Qdrant indexing.

**Independent Test**: Feed a chunk dict with a poisoned `anchor_queries` entry into `extract_anchor_queries_from_chunk`; output must be clean.

**Acceptance Scenarios**:

1. **Given** `enrichment_layer` association output, **When** `anchor_queries` is written, **Then** `sanitize_anchor_query_list` deduplicates and cleans each string.
2. **Given** a chunk loaded in `indexer.py`, **When** anchors are extracted, **Then** `clean_anchor_query` runs on every candidate string.

## Requirements

### Functional Requirements

- **FR-001**: The system MUST generate exactly one anchor query per global topic in `global_topic_anchors.json` when the LLM chain is available.
- **FR-002**: The anchor LLM chain MUST use Groq model `qwen/qwen3-32b` with `max_tokens=256` and `temperature=0.35`.
- **FR-003**: The human prompt MUST prefix the user message with `/no_think` to disable Qwen3 thinking mode where supported.
- **FR-004**: The system prompt MUST require plain query text only (no reasoning, XML, or explanations).
- **FR-005**: Every LLM response MUST pass through `extract_llm_response_text` then `clean_anchor_query` before persistence or association.
- **FR-006**: `clean_anchor_query` MUST strip `_COT_*` and `_THINK_*` blocks via case-insensitive regex, keeping text after the **last** `_COT_CLOSE_TAG` or `</think>` close match when present.
- **FR-007**: `clean_anchor_query` MUST run `_strip_thinking_blocks` in a loop (up to 8 iterations) until the string stabilizes.
- **FR-008**: `extract_llm_response_text` MUST skip LangChain content blocks whose `type` is `reasoning` or `thinking`.
- **FR-009**: Association MUST skip anchors that sanitize to `FALLBACK_QUERY`.
- **FR-010**: On LLM failure, the system MUST fall back to deterministic mock anchors (`_mock_anchor_query`).

### Key Entities

- **Global topic anchor**: One of K entries in `global_topic_anchors.json` with `topic_id` and `core_sentences`.
- **Anchor query**: Single-line search string tied to `subtopic_id` / global `topic_id`.
- **FALLBACK_QUERY**: Sentinel (`FALLBACK_ANCHOR_QUERY` in code) returned when cleaning yields empty text.

## Success Criteria

- **SC-001**: 0% of `anchor_queries` values in newly generated ablation JSON contain the substring `redacted_thinking`.
- **SC-002**: Anchor LLM calls use `max_tokens=256` on the ChatGroq client.
- **SC-003**: Indexer and enrichment write paths apply the same sanitization rules as `generative_threading.generate_anchor_query_llm`.

## Assumptions

- Groq serves `qwen/qwen3-32b` with optional `/no_think` support in the prompt.
- Legacy chunks may still carry `synthetic_queries` with `typology: "anchor"`; indexer normalizes both shapes.
- CoT leakage may still occur sporadically; post-processing in `anchor_query_utils.py` is mandatory even when `/no_think` is set.
