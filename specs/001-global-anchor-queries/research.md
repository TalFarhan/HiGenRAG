# Research: Anchor Query CoT Sanitization & LLM Configuration

**Feature**: `001-global-anchor-queries`  
**Date**: 2026-05-26  
**Status**: Accepted (implemented)

## Problem

Groq `qwen/qwen3-32b` is a reasoning-capable model. Even when asked for a single search query, it often emits chain-of-thought inside `_COT_OPEN_TAG` … `_COT_CLOSE_TAG` wrappers (Qwen “redacted thinking”) or `think` elements before the final answer. Those wrappers were persisted verbatim in `anchor_queries`, polluting embeddings, Qdrant payloads, and ablation metrics.

## Decision 1: Post-process with aggressive regex cleaning

**Decision**: Centralize sanitization in `src/anchor_query_utils.py` with `clean_anchor_query()` and apply it at every write and read boundary.

**Rationale**:

- Prompt-only mitigation is insufficient; Qwen3 may still emit thinking blocks.
- A single module avoids drift between `generative_threading`, `enrichment_layer`, and `indexer`.
- Iterative stripping (up to 8 passes) handles nested or repeated wrappers.

**Implementation details** (must match `anchor_query_utils.py`):

| Step | Function / regex | Behavior |
|------|------------------|----------|
| 1 | `_COT_CLOSE_RE` on full text | If any close tag matches, keep only text **after the last** `_COT_CLOSE_TAG` |
| 2 | `_THINK_CLOSE_RE` | Think-element close tag (`think` + closing bracket); keep text **after the last** match |
| 3a | `_COT_OPEN_RE` + no close in remainder | `_COT_OPEN_TO_END_RE`: delete open tag through EOS (`DOTALL`) |
| 3b | Otherwise | `_COT_OPEN_RE.sub("", text)` — strip orphan open tags |
| 4 | `_THINK_OPEN_RE` | Remove `think` open elements through matching close or EOS |
| 5 | `clean_anchor_query` loop | Repeat `_strip_thinking_blocks` up to 8 times until unchanged |
| 6 | Normalize | Collapse whitespace; empty → `FALLBACK_ANCHOR_QUERY` |

Tag strings are built with concatenation (`"</" + "redacted_thinking>"`) so Python source never embeds a literal carriage return inside `"redacted"`.

**Alternatives considered**:

- *Prompt-only “do not reason”*: rejected; observed leakage in production JSON.
- *Truncate at first newline*: rejected; destroys valid multi-word queries.
- *Drop entire chunk on dirty anchor*: rejected; too destructive for retrieval coverage.

## Decision 2: Disable reasoning in the prompt (`/no_think`)

**Decision**: Prefix the human message with `/no_think\n` and tighten the system message to forbid reasoning and XML.

**Rationale**: Qwen3 documents `/no_think` as the user-facing switch to skip thinking mode on compatible endpoints; combined with cleaning, this minimizes token waste and leakage.

**Prompt contract** (`_build_anchor_llm_chain` in `generative_threading.py`):

- **System**: “Return ONLY the query text: no quotes, numbering, reasoning, XML tags, or explanations.”
- **Human**: `/no_think` + `Global topic id` + bulleted `core_block` (up to 12 sentences) + “Generate exactly ONE anchor query (plain text only):”.

## Decision 3: Cap completion length at 256 tokens

**Decision**: Set `ChatGroq(..., max_tokens=256)` on the anchor chain only.

**Rationale**:

- A single retrieval query rarely needs more than ~30–40 tokens; 256 leaves headroom while bounding cost, latency, and CoT length.
- Previously higher limits encouraged long reasoning dumps before the final line.

**Not changed**: `temperature=0.35` (slight diversity across topics while staying mostly deterministic).

## Decision 4: Structured response filtering

**Decision**: `extract_llm_response_text` drops list items whose block `type` is `reasoning` or `thinking` before concatenation.

**Rationale**: LangChain/Groq may return multimodal `content` arrays; reasoning blocks must not be joined into the anchor string even if XML tags are absent.

## Decision 5: Pipeline integration points

| Stage | Module | Sanitization |
|-------|--------|----------------|
| LLM invoke | `generative_threading.generate_anchor_query_llm` | `extract_llm_response_text` → `clean_anchor_query` → `_normalize_single_line` |
| Chunk association | `generative_threading.associate_queries_to_chunks` | `clean_anchor_query`; skip `FALLBACK_ANCHOR_QUERY` |
| Enrichment write | `enrichment_layer` | `sanitize_anchor_query_list` on `anchor_queries` |
| Index / search | `indexer` | `clean_anchor_query` in `_normalize_anchor_query_strings` |

## Risks & mitigations

| Risk | Mitigation |
|------|------------|
| `/no_think` ignored by API version | Regex cleaning + `FALLBACK_ANCHOR_QUERY` sentinel |
| Over-stripping valid queries containing “think” as a word | Patterns are tag-anchored (`think` element, `redacted_thinking`), not bare substrings |
| Legacy JSON still dirty | Re-run enrichment or batch `sanitize_anchor_query_list` on stored files |
