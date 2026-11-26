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

### `llm_boundary` — semantic boundaries

The report name of this method is **semantic**. The code id `llm_boundary` is
historical: the measured chunker does not call a language model. A new chunk
starts when the cosine similarity between the incoming sentence and the mean of
up to four previous sentences drops below 0.55, with a hard 512-token cap.
The language model is used only later, to write anchor queries.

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
