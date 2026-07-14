# Spec: Entity-Driven Global Anchors (`semantic_gmm_entities`)

**Status:** DRAFT — awaiting approval. No implementation until sign-off.
**Author:** Senior AI/Data Engineer (SDD)
**Variant slug:** `semantic_gmm_entities`
**Date:** 2026-06-30

---

## 1. Overview

The previous ablation `semantic_gmm_multi` widened anchor coverage by emitting
**3 register-style variants** (technical / natural-language / keyword) of the
*same* underlying question per GMM topic. That moved Hit@3 recall on FiQA by
diversifying *phrasing*.

This spec defines a complementary, **content-driven** variant,
**`semantic_gmm_entities`**, tuned for financial corpora (FiQA). Instead of
re-phrasing one topic-level question in three registers, it decomposes a topic
into its **core financial/economic entities** and generates **one highly
targeted anchor query per entity**. The hypothesis: financial relevance is
entity-anchored (instruments, institutions, metrics, regulations), so per-entity
queries align better with real user queries than a single topic-level
formulation.

The variant changes **only the generator's prompt/chain strategy**. Every other
piece of infrastructure built for `semantic_gmm_multi` is reused verbatim
(schema validation, the `"\n".join` dense-vector merge, selective association,
shared raw chunks).

### 1.1 Goals

- Add a new `strategy="entities"` generation path to
  `generate_global_anchor_queries` that uses a **Chain-of-Thought (CoT)** flow:
  1. **Extract** 3–5 core financial/economic entities from the topic's
     representative sentences.
  2. **Generate** exactly **one** targeted anchor query per extracted entity.
- Preserve the canonical generator output contract: conceptually
  `Dict[str, List[str]]` (`topic_id -> list of queries`), emitted as the same
  flat parallel lists the pipeline already consumes.
- Register `semantic_gmm_entities` as a first-class ablation variant alongside
  `semantic_gmm`, `semantic_gmm_forced`, and `semantic_gmm_multi`, **sharing the
  same raw chunks as `semantic_gmm`**.

### 1.2 Non-Goals

- No change to chunking, sentence embedding, PCA/BIC/GMM topic discovery, or
  core-sentence extraction.
- No change to `validate_anchor_queries` (schema authority) — reused as-is.
- No change to the indexer's `queries_only` merge (`"\n".join`) — reused as-is.
- No change to the association math (`associate_queries_to_chunks`,
  `resolve_association_thresholds`, `flexible_top_k_chunk_indices`).
- No change to existing variants' on-disk outputs or metrics.
- No new heavyweight dependencies.

### 1.3 Affected Modules (reconciliation with current code)

| Concern | Actual location | Change |
| --- | --- | --- |
| Generator prompt/chain strategy | `src/generative_threading.py` | **new entity CoT chain + parser** |
| Anchor schema authority | `src/anchor_query_utils.py` (`validate_anchor_queries`) | **reuse, no change** |
| `queries_only` dense vector merge | `src/indexer.py` (`_anchor_query_text` → `"\n".join`) | **reuse, no change** |
| Anchor→chunk association | `src/generative_threading.py` (`associate_queries_to_chunks`) | **reuse, no change** |
| Enrichment boundary | `src/enrichment_layer.py` (`enrich_chunk_set`) | **forward a strategy flag** |
| Variant registry / collections | `src/dataset_paths.py` (`METHOD_COLLECTION_KEYS`, `method_collections`) | **register slug** |
| Orchestration | `src/run_comparison.py` (`CHUNKING_DISPATCH`, `_raw_chunk_method`, enrichment stage) | **register + share raw chunks** |

---

## 2. Variant Definition

| Property | `semantic_gmm` | `semantic_gmm_forced` | `semantic_gmm_multi` | **`semantic_gmm_entities`** (new) |
| --- | --- | --- | --- | --- |
| Raw chunks | own | shares `semantic_gmm` | shares `semantic_gmm` | **shares `semantic_gmm`** |
| Queries per topic | 1 | 1 | 3 (fixed styles) | **3–5 (one per extracted entity)** |
| Decomposition axis | — | — | phrasing/register | **financial entities** |
| Generation flow | single call | single call | one multi-style call | **one CoT call (extract → query)** |
| Anchor→chunk association | selective top-K | forced topic-id + top-K | selective top-K | **selective top-K (same as `semantic_gmm`)** |
| `queries_only` collection | yes | yes | yes | **yes** |

`semantic_gmm_entities` is **orthogonal** to the forced/selective axis. This
spec scopes it to **selective** association (the `semantic_gmm` baseline
behavior), so the only variable under test versus `semantic_gmm_multi` is the
*decomposition strategy* (register-style → entity-driven). A forced + entities
combination is explicitly out of scope (see Open Questions).

---

## 3. Contract 1 — Generator (`generate_global_anchor_queries`) — THE CORE CHANGE

**File:** `src/generative_threading.py`

### 3.1 Current behavior (reused, unchanged for existing variants)

The function already supports two paths via keyword-only params:

```python
def generate_global_anchor_queries(
    topics_payload: list[dict[str, Any]],
    use_llm: bool = True,
    *,
    n_queries: int = 1,
    styles: Sequence[str] = DEFAULT_ANCHOR_QUERY_STYLES,
) -> tuple[list[str], list[int], int]:
    """Flat parallel lists: (texts, topic_ids, k=number_of_topics)."""
```

- `n_queries == 1` → one technical query/topic (`semantic_gmm`, `_forced`).
- `n_queries > 1` → one multi-style call/topic (`semantic_gmm_multi`).

### 3.2 New behavior (`semantic_gmm_entities`)

Introduce a **third generation strategy** selected by a new keyword-only
parameter. The default keeps today's behavior byte-for-byte.

#### 3.2.1 Public signature

```python
# Generation strategy selector for global anchor queries.
#   "style"    -> existing single/multi register-style behavior (default)
#   "entities" -> entity-driven Chain-of-Thought (semantic_gmm_entities)
ANCHOR_STRATEGY_STYLE: str = "style"
ANCHOR_STRATEGY_ENTITIES: str = "entities"

# Entity extraction bounds for the CoT entity strategy.
ENTITIES_MIN: int = 3
ENTITIES_MAX: int = 5

def generate_global_anchor_queries(
    topics_payload: list[dict[str, Any]],
    use_llm: bool = True,
    *,
    n_queries: int = 1,
    styles: Sequence[str] = DEFAULT_ANCHOR_QUERY_STYLES,
    strategy: str = ANCHOR_STRATEGY_STYLE,
) -> tuple[list[str], list[int], int]:
    """Produce anchor strings per global topic as flat parallel lists.

    strategy == "style"    -> existing behavior (single or multi register style).
    strategy == "entities" -> one CoT call per topic that first extracts 3-5
                              core financial/economic entities and then emits one
                              targeted anchor query per entity.

    Returns FLAT parallel lists so the existing associate_queries_to_chunks API
    is unchanged:
      - texts:     [t0_q1, t0_q2, ..., t1_q1, ...]   (variable count per topic)
      - topic_ids: [0,     0,     ..., 1,     ...]   (topic id repeated per query)
      - k:         number of distinct topics (K), NOT len(texts).
    """
```

> **Design note — why flat lists, not a literal `Dict`.** The downstream
> consumer `associate_queries_to_chunks(anchor_queries, anchor_topic_ids, ...)`
> already accepts flat parallel lists with a repeated `topic_id`. Emitting each
> topic's per-entity query list **flattened with the topic id repeated per
> query** satisfies the `Dict[str, List[str]]` *intent* (every topic owns a list
> of queries) while keeping the association API untouched — identical to how
> `semantic_gmm_multi` already flattens. The conceptual contract is and remains
> `Dict[str, List[str]]` (`topic_id -> [q_entity_1, q_entity_2, ...]`).

#### 3.2.2 Chain-of-Thought prompt strategy

A new chain builder (e.g. `_build_anchor_entities_chain`) mirrors the existing
`_build_anchor_llm_chain(multi=True, ...)` structure and reuses
`_build_anchor_llm_chain_with_retry` for resilient init. It instructs the LLM to
reason in two explicit steps and return a **single structured JSON array** so we
avoid 3–5 separate network calls per topic:

- **System role:** the model is a financial-domain query writer. It must
  (a) identify the core financial/economic entities present in the source
  sentences, then (b) write exactly one precise, retrieval-friendly search query
  per entity, each grounded in the source sentences. It must return ONLY a JSON
  array — no prose, markdown fences, reasoning, or XML tags.
- **Human role (CoT instruction):**
  1. **Step 1 — Extract entities:** "Identify between `{ENTITIES_MIN}` and
     `{ENTITIES_MAX}` core financial or economic entities (e.g. instruments,
     institutions, metrics, regulations, market events) explicitly grounded in
     the representative sentences below."
  2. **Step 2 — Generate queries:** "For EACH extracted entity, write exactly
     ONE highly targeted anchor query focused on that entity within this topic."
- **Output schema:** a JSON array of objects shaped exactly as
  `{"entity": <entity name>, "query": <query text>}`, one object per entity.

The same `core_sentences` block (top-12 representative sentences) used by the
existing chains is injected verbatim — no new context-building logic.

#### 3.2.3 Parsing & cleaning (reuse)

- The response is parsed with the **existing** `_extract_json_array` helper
  (handles raw JSON, fenced JSON, and JSON embedded in prose).
- A parser analogous to the existing `_parse_multi_style_anchor_response` reads
  the `query` field from each object (falling back to `text`/`anchor`, or a bare
  string element), then runs each through the **existing**
  `clean_anchor_query` + `_normalize_single_line` cleaners.
- Empty / whitespace / `FALLBACK_ANCHOR_QUERY` results are dropped; duplicates
  are collapsed with first-occurrence order preserved (same dedup rule as the
  multi path).

#### 3.2.4 Generation rules

- For each topic in `topics_payload` (sorted by `topic_id`), make **one** CoT
  call producing between `ENTITIES_MIN` and `ENTITIES_MAX` queries.
- Per-topic dedup: if two entities collapse to identical query text after
  cleaning, drop the duplicate (a topic may end up with `< 3` queries).
- **Fallback:** a topic that yields zero usable queries after cleaning is
  emitted with no rows (contributes nothing to `texts`/`topic_ids`), matching
  the existing fallback behavior of both other strategies.
- Retries reuse the existing `ANCHOR_LLM_MAX_RETRIES` / exponential-backoff
  pattern (`generate_anchor_queries_multi_llm` is the structural template).

#### 3.2.5 Invariants (post-conditions)

- `len(texts) == len(topic_ids)`.
- For each topic that produced output: `ENTITIES_MIN <= count <= ENTITIES_MAX`
  before dedup; `<= ENTITIES_MAX` after dedup.
- Returned `k == number of distinct topics in topics_payload` (unchanged
  meaning; callers compare against the GMM's K).
- `strategy="style"` (and `n_queries=1`) reproduces current output exactly;
  existing variants are unaffected.

---

## 4. Contract 2 — Metadata / `validate_anchor_queries` (REUSE, NO CHANGE)

**File:** `src/anchor_query_utils.py` (producer authority),
`src/enrichment_layer.py` + `src/indexer.py` (consumers).

This variant introduces **no new schema logic**. The existing
`validate_anchor_queries(value: Any) -> list[str]` remains the single schema
authority for every chunk's `anchor_queries` field and is reused verbatim:

```python
def validate_anchor_queries(value: Any) -> list[str]:
    """Validate/normalize a chunk's anchor_queries into a clean List[str].

    - None              -> []
    - list[str]         -> cleaned, de-duped, order-preserved
    - empty/whitespace/FALLBACK_ANCHOR_QUERY element -> dropped
    - non-list / non-str element -> TypeError (fail fast; no silent coercion)
    """
```

- `anchor_queries` stays a `List[str]` on every chunk. The entity strategy only
  changes the *origin* of the strings (per-entity vs. per-style), not the type
  or count semantics — element count remains 0..N.
- The enrichment boundary and the indexer's payload builder
  (`extract_anchor_queries_from_chunk` → `validate_anchor_queries`) are
  unchanged and simply carry the entity-derived list.
- The full-text payload index on `anchor_queries` (lexical/hybrid path) is
  unchanged and benefits from the entity-specific phrasings automatically.

**Persisted shape:** per-method enriched JSON
(`output/<dataset>/ablation/enriched_chunks/semantic_gmm_entities.json`) and the
anchors payload (`ablation/anchors/semantic_gmm_entities.json`) keep the current
schema; only the `anchor_queries` array contents differ. No migration of
existing files is required.

---

## 5. Contract 3 — Indexer / `queries_only` Merge (REUSE, NO CHANGE)

**File:** `src/indexer.py` (vectorization/payload) +
`src/generative_threading.py` (`associate_queries_to_chunks`).

### 5.1 Association (reuse)

`associate_queries_to_chunks(...)` already accepts the flat parallel lists from
Contract 1 (topic id repeated per query) and assigns matching queries to chunks
via the selective flexible top-K cosine pass. For `semantic_gmm_entities`:

- Association mode is **selective** (`force_topic_anchors=False`), identical to
  `semantic_gmm`.
- Thresholds resolve via the existing `resolve_association_thresholds(...)`.
- The existing per-chunk dedup in `_append_anchor_association` (skips
  `FALLBACK_ANCHOR_QUERY` and duplicate text) is retained, so a chunk never
  carries the same string twice even if two entities match.

### 5.2 `queries_only` embedding mode — single merged vector (reuse)

For the `queries_only` indexing path, the indexer embeds **one dense vector per
chunk** built by joining the chunk's anchor queries with a newline — the
existing `_anchor_query_text(chunk)` in `src/indexer.py`:

```text
def _anchor_query_text(chunk) -> str:
    pieces = extract_anchor_queries_from_chunk(chunk)
    return "\n".join(pieces)
```

- The merged string (one 768-d `all-mpnet-base-v2` vector) is what gets
  embedded; per-entity queries are NOT embedded separately and NOT averaged.
- Chunks with empty joined anchor text are skipped for the `queries_only`
  collection (existing `skipped_no_anchors` path); the chunk body still serves
  `dense_only` / `hybrid`.
- No code change here — the only difference is that the merged vector now
  summarizes per-entity (financially decomposed) phrasings instead of register
  variants.

### 5.3 Collections

- Canonical text collection: `<dataset>_semantic_gmm_entities`.
- `queries_only` sibling: `<dataset>_semantic_gmm_entities_queries_only`
  (via `queries_only_collection_name`).
- Both created with `recreate=True` like the other variants.

---

## 6. Orchestration Wiring

Two files register the variant; both changes are additive and leave existing
variants untouched.

### 6.1 `src/dataset_paths.py` (registry + collection names)

- Add a base collection constant, e.g.
  `COLLECTION_ENRICHED_CHUNKS_ENTITIES = "enriched_chunks_entities"`.
- Register it in `METHOD_COLLECTION_KEYS`:
  `"semantic_gmm_entities": COLLECTION_ENRICHED_CHUNKS_ENTITIES`.
- Add a human-readable label in `method_collections(...)`, e.g.
  `"semantic_gmm_entities": "Global semantic GMM (entity-driven anchors)"`.
- `queries_only` naming flows automatically through
  `queries_only_collection_name(...)`.

### 6.2 `src/run_comparison.py` (raw-chunk sharing + enrichment routing)

- **Share `semantic_gmm` raw chunks:** extend `_raw_chunk_method` so the new
  slug maps onto the `semantic_gmm` raw-chunk key (no extra chunking pass):

  ```python
  if method in ("semantic_gmm_forced", "semantic_gmm_multi", "semantic_gmm_entities"):
      return "semantic_gmm"
  ```

- **Chunking dispatch:** `CHUNKING_DISPATCH["semantic_gmm_entities"] = chunk_semantic_gmm`
  (consistency; the shared-key mapping above already prevents a redundant pass).
- **Enrichment routing:** the enrichment stage selects the generation strategy
  per method. Add a small selector (mirroring `_n_anchor_queries_for_method`),
  e.g. `_anchor_strategy_for_method(method)` returning `"entities"` for
  `semantic_gmm_entities` and `"style"` otherwise. When entities, the stage
  calls `enrich_chunk_set(..., force_topic_anchors=False,
  anchor_query_strategy="entities")`.
- Indexing/eval stages iterate the method registry generically; the new variant
  flows through `dense_only` / `hybrid` / `queries_only` and appears in
  `comparison_report.{json,md}` with no further changes.

### 6.3 `src/enrichment_layer.py` (pass-through flag)

- Add a keyword-only `anchor_query_strategy: str = "style"` parameter to
  `enrich_chunk_set` that forwards to
  `generate_global_anchor_queries(..., strategy=anchor_query_strategy)`.
- Default `"style"` keeps `semantic_gmm` / `_forced` / `_multi` unchanged. For
  the entities variant, `n_anchor_queries` is ignored (entity count is
  LLM-decided within `[ENTITIES_MIN, ENTITIES_MAX]`).

---

## 7. Backward Compatibility

- All new parameters are keyword-only with defaults that reproduce current
  behavior (`strategy="style"`, `anchor_query_strategy="style"`).
- No existing on-disk artifact is mutated or migrated.
- `anchor_queries` type (`List[str]`) is unchanged.
- Existing tests asserting single/multi behavior for the other variants must
  keep passing untouched.

---

## 8. Acceptance Criteria

1. `generate_global_anchor_queries(..., strategy="entities")` returns flat lists
   where each producing topic contributes 3–5 entity-derived queries (≤ 5 after
   dedup), `topic_id` repeated per query, `len(texts) == len(topic_ids)`, and
   `strategy="style"` reproduces current output.
2. The entity CoT chain returns a parseable JSON array of
   `{"entity", "query"}` objects that survives `_extract_json_array` +
   `clean_anchor_query` cleaning.
3. Every chunk produced for `semantic_gmm_entities` has
   `anchor_queries: List[str]` passing `validate_anchor_queries` (no `None`,
   no nested lists, deduped) — using the existing helper unchanged.
4. The `queries_only` collection for `semantic_gmm_entities` embeds one vector
   per chunk equal to `embed("\n".join(chunk["anchor_queries"]))`.
5. `dense_only` / `hybrid` / `queries_only` evaluation runs end-to-end for the
   new variant and appears in `comparison_report.{json,md}` alongside the others.
6. No change to outputs/metrics of `semantic_gmm`, `semantic_gmm_forced`, or
   `semantic_gmm_multi`.

---

## 9. Open Questions (resolve before implementation)

1. **Entity count bounds:** fixed `[3, 5]`, or expose as tunable for a sweep?
   *Recommendation: lock `[3, 5]` for the first ablation.*
2. **Forced + entities combination:** in scope later as
   `semantic_gmm_entities_forced`, or strictly selective? *This spec: selective
   only.*
3. **Cross-dataset applicability:** the entity prompt is financial-domain
   specific (FiQA). Should a generic-entity prompt be derived for non-financial
   datasets, or is this variant FiQA-scoped? *This spec: FiQA-scoped; generalize
   only if results warrant.*
4. **Entity provenance in payload:** do we persist the extracted `entity` label
   alongside each query (richer debugging), or discard it after generating the
   query? *This spec: discard — only the `query` strings enter the
   `anchor_queries` contract; the existing schema is unchanged.*

---

## 10. Out of Scope / Deferred

- Reranker prompt or candidate-count changes.
- Per-query (un-merged) `queries_only` vectors or multi-vector points.
- Persisting entity labels as a new metadata field.
- Dashboard/plotting updates for the new variant (separate spec if needed).
