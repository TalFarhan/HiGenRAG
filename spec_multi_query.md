# Spec: Multi-Query Global Anchors (`semantic_gmm_multi`)

**Status:** DRAFT — awaiting approval. No implementation until sign-off.
**Author:** Senior AI/Data Engineer (SDD)
**Variant slug:** `semantic_gmm_multi`
**Date:** 2026-06-30

---

## 1. Overview

Today the enrichment pipeline generates **one** global anchor query per GMM
topic. Each chunk's `anchor_queries` list is populated by associating those
single-per-topic queries to chunks via cosine similarity (selective in
`semantic_gmm`, topic-id forced in `semantic_gmm_forced`).

This creates a **coverage bottleneck**: a single phrasing per topic only
matches the slice of real user queries that share that phrasing. A
technical-jargon anchor will miss natural-language questions, and vice versa.

This spec defines a new ablation variant, **`semantic_gmm_multi`**, that
generates **N = 3 diverse, on-topic anchor queries per topic** spanning three
deliberately distinct *register styles*:

1. **`technical`** — precise, domain/jargon-heavy phrasing.
2. **`natural_language`** — a full conversational question a layperson would ask.
3. **`keyword`** — a terse keyword/bag-of-terms search string.

The goal is to widen the anchor surface so that a topic is retrievable across
multiple query intents, without re-running chunking or topic discovery.

### 1.1 Goals

- Generate 3 stylistically diverse anchor queries per global topic.
- Carry the full list end-to-end (generator → metadata → indexer payload).
- For the `queries_only` embedding mode, merge a chunk's anchor queries into a
  **single dense vector** via `"\n".join(chunk_anchors)`.
- Add `semantic_gmm_multi` as a first-class ablation variant alongside
  `semantic_gmm` and `semantic_gmm_forced`, reusing the same raw chunks.

### 1.2 Non-Goals

- No change to chunking, sentence embedding, PCA/BIC/GMM topic discovery, or
  core-sentence extraction.
- No change to the `dense_only` or `hybrid` retrieval math.
- No change to the existing single-query variants' on-disk outputs.
- No new heavyweight dependencies.

### 1.3 Affected Modules (reconciliation with current code)

The task framing uses illustrative paths (`src/generator.py`, `src/indexer.py`).
The concrete code lives here:

| Task-framing name | Actual location |
| --- | --- |
| `generate_global_anchor_queries` | `src/generative_threading.py` |
| `associate_queries_to_chunks` | `src/generative_threading.py` |
| `chunk_metadata` / anchor schema | enrichment in `src/enrichment_layer.py`; payload in `src/indexer.py` |
| Indexer / `queries_only` join | `src/indexer.py` (`_anchor_query_text`, `index_chunks_to_qdrant`) |
| Variant registration / orchestration | `src/run_comparison.py` |

---

## 2. Variant Definition

| Property | `semantic_gmm` | `semantic_gmm_forced` | **`semantic_gmm_multi`** (new) |
| --- | --- | --- | --- |
| Raw chunks | own | shares `semantic_gmm` | **shares `semantic_gmm`** |
| Queries per topic | 1 | 1 | **3 (technical / NL / keyword)** |
| Anchor→chunk association | selective top-K | forced topic-id + top-K | **selective top-K (same as `semantic_gmm`)** |
| `queries_only` collection | yes | yes | **yes** |

`semantic_gmm_multi` is **orthogonal** to the forced/selective axis. This spec
scopes it to **selective** association (the `semantic_gmm` baseline behavior),
so the *only* variable under test is queries-per-topic (1 → 3). A
forced-multi combination is explicitly out of scope (see Open Questions).

---

## 3. Contract 1 — Generator (`generate_global_anchor_queries`)

**File:** `src/generative_threading.py`

### 3.1 Current behavior (baseline, unchanged for existing variants)

```python
def generate_global_anchor_queries(
    topics_payload: list[dict[str, Any]],
    use_llm: bool = True,
) -> tuple[list[str], list[int], int]:
    """One anchor string per global topic (length K)."""
```

Conceptually this is a `topic_id -> str` mapping (one query per topic),
emitted as parallel lists `(texts, topic_ids, k)` so downstream association can
consume them positionally.

### 3.2 New behavior (`semantic_gmm_multi`)

The generator MUST be able to produce **N queries per topic**. The canonical
generator output contract changes from one-query-per-topic to
**many-queries-per-topic**:

> **Conceptual contract:** `Dict[str, str]` → `Dict[str, List[str]]`
> (i.e. `topic_id -> query` becomes `topic_id -> [q_technical, q_nl, q_keyword]`).

#### 3.2.1 Public signature

A new keyword-only parameter selects the number/style of queries. Default
preserves today's behavior exactly (`n_queries=1`), so existing variants are
byte-for-byte unaffected.

```python
ANCHOR_QUERY_STYLES_MULTI: tuple[str, ...] = ("technical", "natural_language", "keyword")
DEFAULT_ANCHOR_QUERY_STYLES: tuple[str, ...] = ("technical",)  # single-query default

def generate_global_anchor_queries(
    topics_payload: list[dict[str, Any]],
    use_llm: bool = True,
    *,
    n_queries: int = 1,
    styles: Sequence[str] = DEFAULT_ANCHOR_QUERY_STYLES,
) -> tuple[list[str], list[int], int]:
    """Produce `n_queries` anchor strings per global topic.

    Returns FLAT parallel lists so the existing
    `associate_queries_to_chunks` API is unchanged:
      - texts:      [t0_q1, t0_q2, t0_q3, t1_q1, ...]   (len = K * n_queries)
      - topic_ids:  [0,     0,     0,     1,     ...]   (topic id repeated per query)
      - k:          number of distinct topics (K), NOT len(texts)
    """
```

> **Design note — why flat lists, not a literal `Dict`.** The downstream
> consumer `associate_queries_to_chunks(anchor_queries, anchor_topic_ids, ...)`
> already accepts flat parallel lists with a repeated `topic_id`. Emitting the
> per-topic list **flattened with the topic id repeated per query** satisfies
> the `Dict[str, List[str]]` *intent* (every topic owns a list of queries)
> while keeping the association API untouched. A pure-dict helper
> `generate_global_anchor_queries_grouped(...) -> dict[int, list[str]]` MAY be
> added for callers/tests that want the grouped view; the flat tuple remains
> the pipeline contract.

#### 3.2.2 Generation rules

- For each topic in `topics_payload` (sorted by `topic_id`), invoke the LLM
  once **per style** in `styles[:n_queries]` (or run a single call that returns
  all N — see 3.2.4), producing exactly `n_queries` strings.
- Each style uses a style-specific prompt instruction (technical / NL / keyword)
  but the SAME `core_sentences` block as today.
- Every returned string passes through the existing
  `clean_anchor_query` + `_normalize_single_line` cleaners.
- **Per-topic dedup:** if two styles collapse to identical text after cleaning,
  drop the duplicate for that topic (a topic may end up with `< n_queries`
  queries). The fleet-wide `sanitize_anchor_query_list` dedup downstream still
  applies.
- **Fallback:** a topic that yields zero usable queries after cleaning is
  emitted with no rows (it contributes nothing to `texts`/`topic_ids`). This
  matches today's behavior where a `FALLBACK_ANCHOR_QUERY` is discarded.

#### 3.2.3 Invariants (post-conditions)

- `len(texts) == len(topic_ids)`.
- `len(texts) <= K * n_queries` (≤ because of per-topic dedup/fallbacks).
- Returned `k == number of distinct topics in topics_payload` (unchanged
  meaning; callers compare against the GMM's K).
- With `n_queries=1`, output is identical to the current implementation.

#### 3.2.4 LLM call shape (implementation choice, non-binding)

Either approach is acceptable; the contract only fixes the *output*:

- **(A) One call per style** — reuses `_build_anchor_llm_chain` with a
  style-parameterized prompt; simplest, 3× the API calls.
- **(B) One call returning 3 lines** — a multi-style prompt that returns three
  newline-separated queries, split + cleaned client-side. Fewer API calls;
  requires robust parsing (must tolerate < 3 lines).

The implementation phase will pick one; both must satisfy 3.2.2–3.2.3.

---

## 4. Contract 2 — Metadata / `chunk_metadata` Schema

**Files:** `src/enrichment_layer.py` (producer), `src/indexer.py` (payload).

### 4.1 Schema

`anchor_queries` MUST be schema-validated as **`List[str]`** on every chunk:

```text
anchor_queries: List[str]
  - type: list
  - element type: str (non-empty after strip)
  - order-preserving
  - de-duplicated (no two identical strings)
  - MAY be empty ([]) when a chunk has no associated topic queries
  - MUST NOT contain None, nested lists, or non-string scalars
```

This is the **same type** as the existing single-query variants
(`chunk["anchor_queries"]` is already a `List[str]` set via
`sanitize_anchor_query_list(...)` in `enrich_chunk_set`). The multi-query
change increases the *number of elements* per chunk, not the type. The
contribution of this spec is to make the `List[str]` constraint **explicit and
validated** rather than implicit.

### 4.2 Validation rule

A single validation helper MUST be the authority and be applied at the
enrichment boundary (where `chunk["anchor_queries"]` is assigned) and reused by
the indexer's payload builder:

```python
def validate_anchor_queries(value: Any) -> list[str]:
    """Coerce/validate a chunk's anchor_queries into a clean List[str].

    - None            -> []
    - list[str]       -> cleaned, de-duped, order-preserved
    - any str element that is empty/whitespace/FALLBACK_ANCHOR_QUERY -> dropped
    - non-list / non-str element -> ValueError (fail fast; no silent coercion)
    """
```

Behavioral notes:
- Reuse the existing normalizers (`sanitize_anchor_query_list`,
  `_normalize_anchor_query_strings`) rather than introducing new cleaning logic.
- The indexer's `_build_payload` MUST continue to route
  `anchor_queries` through `extract_anchor_queries_from_chunk` (already does),
  which now simply carries a longer validated list.
- The full-text payload index on `anchor_queries` (lexical/hybrid path) is
  unchanged and benefits from the extra phrasings automatically.

### 4.3 Persisted shape

Per-method enriched JSON
(`output/<dataset>/ablation/enriched_chunks/semantic_gmm_multi.json`) and the
anchors payload (`ablation/anchors/semantic_gmm_multi.json`) keep their current
schema; only the `anchor_queries` arrays grow. No schema migration of existing
files is required.

---

## 5. Contract 3 — Indexer (`associate_queries_to_chunks` + `queries_only` join)

**File:** `src/indexer.py` (vectorization/payload) and
`src/generative_threading.py` (`associate_queries_to_chunks`).

### 5.1 Association

`associate_queries_to_chunks(anchor_queries, anchor_topic_ids, chunk_texts, ...)`
already accepts flat parallel lists and assigns matching queries to chunks. With
the multi-query generator it will receive **K × N** anchor entries (topic id
repeated per query, per Contract 1).

Required behavior for `semantic_gmm_multi`:

- The indexer/associator MUST assign the **full list** of matching queries to
  each chunk — every query (across all styles) whose cosine similarity clears
  the resolved threshold is appended, not just one per topic.
- Existing per-chunk dedup in `_append_anchor_association` (skips
  `FALLBACK_ANCHOR_QUERY` and duplicate text) is retained, so a chunk never
  carries the same string twice even if two styles match.
- Association mode is **selective** (`force_topic_anchors=False`), identical to
  `semantic_gmm`. Thresholds resolve via the existing
  `resolve_association_thresholds(...)` (dataset-adaptive for open-domain sets).

> **Coverage expectation:** because three phrasings now compete for the top-K
> association per topic, more chunks should clear the threshold for at least one
> phrasing → higher `chunk_association_rate`. This is the metric the variant is
> designed to move.

### 5.2 `queries_only` embedding mode — single merged vector

For the `queries_only` indexing path (`vector_source="anchor_queries"`), the
indexer MUST embed a **single dense vector per chunk** built by joining the
chunk's anchor queries with a newline:

```python
embedding_input = "\n".join(chunk_anchors)   # chunk_anchors == chunk["anchor_queries"]
```

This is already implemented by `_anchor_query_text(chunk)` in `src/indexer.py`:

```text
def _anchor_query_text(chunk) -> str:
    pieces = extract_anchor_queries_from_chunk(chunk)
    return "\n".join(pieces)
```

Contract requirements:
- The join order MUST follow the chunk's `anchor_queries` order
  (order-preserving from association).
- The merged string is what gets embedded (one 768-d `all-mpnet-base-v2`
  vector); the per-query strings are NOT embedded separately and NOT averaged.
- Chunks whose joined anchor text is empty are **skipped** for the
  `queries_only` collection (existing `skipped_no_anchors` path), and the chunk
  body still lives in the payload for `dense_only`/`hybrid`.
- `vector_source` provenance continues to be recorded in the payload
  (`payload["vector_source"] = "anchor_queries"`).

> **Net effect of multi-query here:** the merged vector now summarizes 3×
> more (and more stylistically varied) phrasings per topic the chunk belongs
> to, producing a denser, more intent-diverse anchor representation — the
> central hypothesis of the `queries_only` evaluation for this variant.

### 5.3 Collections

- Canonical text collection: `<dataset>_semantic_gmm_multi`.
- `queries_only` sibling: `<dataset>_semantic_gmm_multi_queries_only`
  (via `default_queries_only_collection_name`).
- Both created with `recreate=True` like the other variants.

---

## 6. Orchestration Wiring (`src/run_comparison.py`)

Required, minimal additions (no behavior change for existing variants):

- Register `"semantic_gmm_multi"` in the method registry / `method_collections`
  so it gets `collection` + `queries_only_collection` names.
- `CHUNKERS["semantic_gmm_multi"] = chunk_semantic_gmm` and extend
  `_raw_chunk_method` so `semantic_gmm_multi` **shares `semantic_gmm` raw
  chunks** (no extra chunking pass).
- Enrichment stage: for `semantic_gmm_multi`, call `enrich_chunk_set(...)` with
  `force_topic_anchors=False` and a new pass-through flag selecting multi-query
  generation, e.g. `enrich_chunk_set(..., n_anchor_queries=3,
  anchor_query_styles=("technical","natural_language","keyword"))`, which
  forwards to `generate_global_anchor_queries(..., n_queries=3, styles=...)`.
- Indexing/eval stages already iterate the method registry generically; the new
  variant flows through `dense_only` / `hybrid` / `queries_only` with no further
  changes.

`enrich_chunk_set` MUST default the new params to single-query
(`n_anchor_queries=1`) so `semantic_gmm` and `semantic_gmm_forced` are
unaffected.

---

## 7. Backward Compatibility

- All new parameters are keyword-only with single-query defaults; existing call
  sites compile and produce identical output.
- No existing on-disk artifact is mutated or migrated.
- `anchor_queries` type (`List[str]`) is unchanged; only element count grows.
- Existing tests that assert one-query-per-topic for `semantic_gmm` must keep
  passing untouched.

---

## 8. Acceptance Criteria

1. `generate_global_anchor_queries(..., n_queries=3, styles=ANCHOR_QUERY_STYLES_MULTI)`
   returns flat lists with up to `3 × K` entries, `topic_id` repeated per query,
   `len(texts) == len(topic_ids)`, and `n_queries=1` reproduces current output.
2. Every chunk produced for `semantic_gmm_multi` has `anchor_queries: List[str]`
   passing `validate_anchor_queries` (no `None`, no nested lists, deduped).
3. `semantic_gmm_multi` chunk-association rate ≥ `semantic_gmm` on the same
   corpus (coverage does not regress; expected to improve).
4. The `queries_only` collection for `semantic_gmm_multi` embeds one vector per
   chunk equal to `embed("\n".join(chunk["anchor_queries"]))`.
5. `dense_only` / `hybrid` / `queries_only` evaluation runs end-to-end for the
   new variant and appears in `comparison_report.{json,md}` next to the others.
6. No change to outputs/metrics of `semantic_gmm` and `semantic_gmm_forced`.

---

## 9. Open Questions (resolve before implementation)

1. **LLM call strategy:** one call per style (3× calls, simpler) vs. one
   multi-style call (cheaper, harder to parse)? — *Recommendation: start with
   one-call-per-style for determinism; revisit if API cost is an issue.*
2. **Forced + multi combination:** is a `semantic_gmm_multi_forced` variant in
   scope later, or is multi strictly selective? — *This spec: selective only.*
3. **Styles config:** are the three styles fixed, or should they be
   configurable per dataset (e.g. drop `keyword` for prose-heavy SciFact)?
4. **`n_queries` value:** locked at 3, or expose as a tunable for an N-sweep
   ablation (1 / 3 / 5)?

---

## 10. Out of Scope / Deferred

- Reranker prompt or candidate-count changes.
- Per-query (un-merged) `queries_only` vectors or multi-vector points.
- Dashboard/plotting updates for the new variant (separate spec if needed).
