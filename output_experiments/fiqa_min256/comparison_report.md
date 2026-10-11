# RAG Ablation Study - Comparison Report

## Run metadata

- **dataset**: fiqa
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
| `fiqa_enriched_chunks_multi_min256` | 88.9% | 0.832 | 50.9% | 81.6% | 0.633 | 41.5% | 14.4% | 0.102 | 6.4% | 31.0% | 0.256 | 14.1% | no |
| `fiqa_llm_chunks_min256` | 88.9% | 0.833 | 50.7% | 81.2% | 0.621 | 42.4% | 10.3% | 0.073 | 4.8% | 23.5% | 0.199 | 11.0% | no |

## Auxiliary chunk statistics per method

| Collection | Chunks | Avg tokens | Median tokens | Chosen K (BIC) |
|---|---|---|---|---|
| `fiqa_enriched_chunks_multi_min256` | 1873 | 204.8 | 187 | 58 |
| `fiqa_llm_chunks_min256` | 1869 | 205.3 | 187 | 58 |

## Per-cell summary

### `fiqa_enriched_chunks_multi_min256` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 648
- Hits: 576
- Hit@3: 88.9%
- MRR: 0.832
- P@3: 50.9%

### `fiqa_enriched_chunks_multi_min256` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 648
- Hits: 529
- Hit@3: 81.6%
- MRR: 0.633
- P@3: 41.5%

### `fiqa_enriched_chunks_multi_min256` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 648
- Hits: 93
- Hit@3: 14.4%
- MRR: 0.102
- P@3: 6.4%
- Searched collection: `fiqa_enriched_chunks_multi_min256_queries_only` (anchor-query vectors)

### `fiqa_enriched_chunks_multi_min256` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 648
- Hits: 201
- Hit@3: 31.0%
- MRR: 0.256
- P@3: 14.1%

### `fiqa_llm_chunks_min256` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 648
- Hits: 576
- Hit@3: 88.9%
- MRR: 0.833
- P@3: 50.7%

### `fiqa_llm_chunks_min256` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 648
- Hits: 526
- Hit@3: 81.2%
- MRR: 0.621
- P@3: 42.4%

### `fiqa_llm_chunks_min256` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 648
- Hits: 67
- Hit@3: 10.3%
- MRR: 0.073
- P@3: 4.8%
- Searched collection: `fiqa_llm_chunks_min256_queries_only` (anchor-query vectors)

### `fiqa_llm_chunks_min256` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 648
- Hits: 152
- Hit@3: 23.5%
- MRR: 0.199
- P@3: 11.0%
