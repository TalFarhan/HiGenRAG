# Research Setup

This dashboard visualizes the **RAG architecture ablation study**: the same evaluation
protocol is applied to every chunking method and retrieval mode so results can be
compared fairly across datasets.

## Datasets

The study evaluates **four** benchmarks. Reports are discovered automatically from
each subfolder of `output/` (`fiqa`, `topiocqa`, `scifact`, `hotpotqa`):

- **FIQA** — Financial domain Q&A, focusing on professional financial terminology.
- **TopiOCQA** — Conversational and context-dependent Q&A, where queries often lack explicit context.
- **SciFact** — Scientific claims verification and evidence retrieval from academic papers.
- **HotpotQA** — Multi-hop reasoning and Q&A requiring information extraction across multiple distinct documents.

New dataset folders that contain a `comparison_report.json` (or markdown fallback)
appear in the dashboard without code changes.

## Evaluation metrics

All cells report **top-3** retrieval quality:

| Metric | Meaning |
|--------|---------|
| **Hit@3** | Fraction of queries for which at least one relevant document appears in the top 3. |
| **MRR** | Mean Reciprocal Rank of the first relevant document. |
| **P@3** | Precision@3 — fraction of the top-3 results that are relevant. |

## Search modes

Each method is evaluated under four retrieval modes:

- **`dense_only`** — Dense vector search over chunk-body embeddings.
- **`hybrid`** — Reciprocal Rank Fusion of dense search with lexical / metadata signals
  (anchor queries and keywords).
- **`queries_only`** — Dense search over a sibling collection built from **anchor-query**
  embeddings only (no chunk-body vectors).
- **`dense_fusion`** — Two parallel dense searches (chunk body **and** anchor queries)
  fused with equal-weight RRF.

## Chunking methods

### `fixed_token` — baseline

The standard **fixed-size token window** (default 512 tokens with overlap). There is
no semantic decision at a boundary: this is the structural baseline every other
method is compared against.

### `llm_boundary` — LLM semantic boundaries

**Semantic boundaries explicitly identified by an LLM** (local semantic-change
detection with a hard max-token cap). Unlike `fixed_token`, a new chunk starts when
the model/encoder judges that the incoming sentence is no longer about the same
unit of meaning.

### `semantic_gmm_multi` — global GMM

**Global semantic segmentation** using a Gaussian Mixture Model over sentence
embeddings of the **entire corpus**. Topic labels from the GMM drive physically
contiguous packing into chunks. This is the primary GMM pipeline (global structure).

### `semantic_gmm_local_multi` — per-document GMM (additional ablation)

The same GMM idea, but a **separate GMM is fit per document**. This is an **additional ablation variant** to test **local vs. global** structure. It is **not** a replacement
for the global GMM pipeline: both run in parallel so we can measure whether
document-local topic structure helps or hurts retrieval relative to a corpus-level
model. Local GMM changes **chunk boundaries only**; anchor generation and topic
association remain global.

### `entities` / `forced` — metadata enrichment constraints

These are **not** extra chunkers. They reuse a GMM chunking run and change how
chunks are **enriched**:

- **`forced`** (`semantic_gmm_multi_forced`, `semantic_gmm_local_multi_forced`) —
  forces 100% topic-anchor coverage (`force_topic_anchors=True`) so every chunk is
  guaranteed an anchor for its GMM topic. Forced variants reuse the raw chunks of
  the matching non-forced run (no second GMM fit).
- **`entities`** (`semantic_gmm_entities`) — metadata enrichment constrained to
  **entity-style** anchors rather than free-form query styles, on top of the global
  GMM chunks.

Together they isolate the effect of **enrichment policy** from the effect of
**chunk boundaries**.
