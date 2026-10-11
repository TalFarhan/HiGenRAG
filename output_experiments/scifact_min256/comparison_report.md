# RAG Ablation Study - Comparison Report

## Run metadata

- **dataset**: scifact
- **methods**: ['semantic_gmm_multi_min256', 'llm_boundary_min256']
- **mode**: all
- **top_k**: 3
- **sample_size**: None
- **rerank_model**: None
- **rerank_candidates**: None
- **boundary_chunker_model**: sentence-transformers/all-mpnet-base-v2
- **boundary_similarity_threshold**: 0.55
- **anchor_llm_model**: qwen/qwen3.6-27b

## 4 x 4 metric matrix (Hit@3 / MRR / P@3)

| Collection | dense_only Hit@3 | dense_only MRR | dense_only P@3 | hybrid Hit@3 | hybrid MRR | hybrid P@3 | queries_only Hit@3 | queries_only MRR | queries_only P@3 | dense_fusion Hit@3 | dense_fusion MRR | dense_fusion P@3 | hybrid fallback? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `scifact_enriched_chunks_multi_min256` | 90.0% | 0.845 | 37.4% | 71.7% | 0.559 | 28.6% | 28.3% | 0.206 | 13.7% | 38.3% | 0.328 | 15.3% | no |
| `scifact_llm_chunks_min256` | 89.3% | 0.841 | 37.1% | 76.0% | 0.632 | 30.0% | 21.3% | 0.157 | 10.7% | 30.3% | 0.267 | 12.2% | no |

## Auxiliary chunk statistics per method

| Collection | Chunks | Avg tokens | Median tokens | Chosen K (BIC) |
|---|---|---|---|---|
| `scifact_enriched_chunks_multi_min256` | 332 | 299.9 | 279 | 41 |
| `scifact_llm_chunks_min256` | 334 | 298.1 | 280 | 41 |

## Per-cell summary

### `scifact_enriched_chunks_multi_min256` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 300
- Hits: 270
- Hit@3: 90.0%
- MRR: 0.845
- P@3: 37.4%

### `scifact_enriched_chunks_multi_min256` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 300
- Hits: 215
- Hit@3: 71.7%
- MRR: 0.559
- P@3: 28.6%

### `scifact_enriched_chunks_multi_min256` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 300
- Hits: 85
- Hit@3: 28.3%
- MRR: 0.206
- P@3: 13.7%
- Searched collection: `scifact_enriched_chunks_multi_min256_queries_only` (anchor-query vectors)

### `scifact_enriched_chunks_multi_min256` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 300
- Hits: 115
- Hit@3: 38.3%
- MRR: 0.328
- P@3: 15.3%

### `scifact_llm_chunks_min256` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 300
- Hits: 268
- Hit@3: 89.3%
- MRR: 0.841
- P@3: 37.1%

### `scifact_llm_chunks_min256` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 300
- Hits: 228
- Hit@3: 76.0%
- MRR: 0.632
- P@3: 30.0%

### `scifact_llm_chunks_min256` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 300
- Hits: 64
- Hit@3: 21.3%
- MRR: 0.157
- P@3: 10.7%
- Searched collection: `scifact_llm_chunks_min256_queries_only` (anchor-query vectors)

### `scifact_llm_chunks_min256` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 300
- Hits: 91
- Hit@3: 30.3%
- MRR: 0.267
- P@3: 12.2%
