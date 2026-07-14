# Implementation Plan: Global Anchor Query Generation

**Branch**: `001-global-anchor-queries` | **Date**: 2026-05-26 | **Spec**: [spec.md](./spec.md)

## Summary

Implement global 1:1 anchor query generation via LangChain + Groq (`qwen/qwen3-32b`), associate queries to chunks with cosine flexible top-K, and **guarantee CoT-free anchor strings** through `/no_think` prompting, a 256-token cap, and shared sanitization in `anchor_query_utils.py`.

## Technical Context

**Language/Version**: Python 3.11+  
**Primary Dependencies**: `langchain-groq`, `langchain-core`, `sentence-transformers`, `scikit-learn`, `numpy`  
**Storage**: JSON artifacts (`global_topic_anchors.json`, `enriched_chunks.json`, `threaded_chunks.json`)  
**Testing**: Manual inspection of ablation JSON; optional unit tests on `clean_anchor_query` fixtures  
**Target Platform**: Local / batch pipeline (`python -m src.generative_threading`, enrichment layer)

## Project Structure

```text
src/
├── generative_threading.py   # LLM chain, association, CLI
├── anchor_query_utils.py     # CoT cleaning, response extraction, list sanitize
├── enrichment_layer.py       # Calls generate_global_anchor_queries + sanitize on write
└── indexer.py                # clean_anchor_query on read for Qdrant

specs/001-global-anchor-queries/
├── spec.md
├── plan.md                   # This file
└── research.md
```

## Component Design

### 1. Anchor LLM chain (`_build_anchor_llm_chain`)

```python
ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0.35,
    max_tokens=256,
)
```

Messages:

1. **System** – retrieval-oriented instructions; output = query text only.
2. **Human** – starts with `/no_think\n`, then `topic_id` and bulleted `core_sentences` (max 12 in `generate_anchor_query_llm`).

Returns `prompt | llm` LangChain runnable.

### 2. Generation path (`generate_anchor_query_llm`)

1. `chain.invoke({topic_id, core_block})`
2. `extract_llm_response_text(result)` – string or filtered list blocks
3. `clean_anchor_query(text)` – CoT strip + whitespace normalize
4. `_normalize_single_line(text)` – collapse whitespace, trim surrounding quotes
5. On exception → `_mock_anchor_query`

**Note**: Groq is the **only** remaining API stage in the default pipeline; chunking is local (`llm_chunker.py` embedding boundaries).

### 3. Sanitization module (`anchor_query_utils.py`)

**Public API**:

| Function | Purpose |
|----------|---------|
| `clean_anchor_query(raw)` | Strip thinking XML; return `FALLBACK_ANCHOR_QUERY` if empty |
| `extract_llm_response_text(result)` | Plain text from LangChain message; skip reasoning blocks |
| `sanitize_anchor_query_list(queries)` | Clean, dedupe, drop fallbacks |

**Private helper**: `_strip_thinking_blocks` – one pass of regex rules; `clean_anchor_query` loops up to 8 times until stable.

### 4. Association (`associate_queries_to_chunks`)

- Embed anchors and chunks with `sentence-transformers/all-mpnet-base-v2`
- `flexible_top_k_chunk_indices` per anchor (base K=3, tolerance, min similarity)
- Thresholds: SciFact fixed (0.45 / 0.05) or open-domain adaptive (TopiOCQA, NQ, etc.)
- Re-run `clean_anchor_query` on each associated query; omit `FALLBACK_QUERY`
- Append to chunk as `synthetic_queries` entries: `{text, typology: "anchor", subtopic_id}`

### 5. Downstream consumers

- **`enrichment_layer`**: sets `chunk["anchor_queries"]` via `sanitize_anchor_query_list` after association.
- **`indexer`**: `_normalize_anchor_query_strings` / `extract_anchor_queries_from_chunk` re-clean on ingest.

## Configuration Reference

| Constant | Value | Location |
|----------|-------|----------|
| `ANCHOR_LLM_MODEL_NAME` | `qwen/qwen3-32b` | `generative_threading.py` |
| `max_tokens` | `256` | `_build_anchor_llm_chain` |
| `temperature` | `0.35` | `_build_anchor_llm_chain` |
| Human prefix | `/no_think\n` | ChatPromptTemplate human message |
| `FALLBACK_ANCHOR_QUERY` | `"FALLBACK_QUERY"` | `anchor_query_utils.py` |
| `BASE_K` | `3` | flexible top-K association |
| `SCIFACT_MIN_SIMILARITY` | `0.45` | fixed-threshold datasets |
| `SCIFACT_TOLERANCE` | `0.05` | fixed-threshold datasets |

## Verification Checklist

- [ ] `_build_anchor_llm_chain` uses `max_tokens=256` and human template includes `/no_think`
- [ ] `generate_anchor_query_llm` calls both `extract_llm_response_text` and `clean_anchor_query`
- [ ] Sample ablation JSON: no `redacted_thinking` substring inside `anchor_queries`
- [ ] `associate_queries_to_chunks` skips `FALLBACK_QUERY` anchors
- [ ] `indexer.extract_anchor_queries_from_chunk` cleans legacy dirty payloads

## Related Documentation

- Pipeline overview (Hebrew): `docs/architecture.md` §3.1–3.2
- CoT decisions: [research.md](./research.md)
- Functional requirements: [spec.md](./spec.md)
