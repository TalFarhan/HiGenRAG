# RAG Ablation Study - Comparison Report

## Run metadata

- **dataset**: scifact
- **methods**: ['fixed_token', 'llm_boundary', 'semantic_gmm', 'semantic_gmm_forced']
- **mode**: all
- **top_k**: 3
- **sample_size**: None
- **rerank_model**: None
- **rerank_candidates**: None
- **boundary_chunker_model**: sentence-transformers/all-mpnet-base-v2
- **boundary_similarity_threshold**: 0.55
- **anchor_llm_model**: qwen/qwen3-32b

## 4 x 3 metric matrix (Hit@3 / MRR / P@3)

| Collection | dense_only Hit@3 | dense_only MRR | dense_only P@3 | hybrid Hit@3 | hybrid MRR | hybrid P@3 | queries_only Hit@3 | queries_only MRR | queries_only P@3 | hybrid fallback? |
|---|---|---|---|---|---|---|---|---|---|---|
| `scifact_fixed_token` | 92.5% | 0.876 | 35.0% | 87.5% | 0.771 | 33.3% | 33.3% | 0.269 | 13.6% | no |
| `scifact_llm_chunks` | 91.7% | 0.868 | 53.1% | 83.3% | 0.731 | 46.9% | 27.5% | 0.206 | 15.0% | no |
| `scifact_enriched_chunks` | 88.3% | 0.847 | 61.9% | 87.5% | 0.812 | 54.2% | 29.2% | 0.243 | 14.2% | no |
| `scifact_enriched_chunks_forced` | 88.3% | 0.847 | 61.9% | 86.7% | 0.804 | 52.5% | 15.0% | 0.104 | 6.4% | no |

## Auxiliary chunk statistics per method

| Collection | Chunks | Avg tokens | Median tokens | Chosen K (BIC) |
|---|---|---|---|---|
| `scifact_fixed_token` | 110 | 304.2 | 278 | 19 |
| `scifact_llm_chunks` | 263 | 125.6 | 95 | 18 |
| `scifact_enriched_chunks` | 372 | 88.8 | 49 | 18 |
| `scifact_enriched_chunks_forced` | 372 | 88.8 | 49 | 18 |

## Per-cell summary

### `scifact_fixed_token` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 111
- Hit@3: 92.5%
- MRR: 0.876
- P@3: 35.0%

### `scifact_fixed_token` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 105
- Hit@3: 87.5%
- MRR: 0.771
- P@3: 33.3%

### `scifact_fixed_token` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 40
- Hit@3: 33.3%
- MRR: 0.269
- P@3: 13.6%
- Searched collection: `scifact_fixed_token_queries_only` (anchor-query vectors)

### `scifact_llm_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 110
- Hit@3: 91.7%
- MRR: 0.868
- P@3: 53.1%

### `scifact_llm_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 100
- Hit@3: 83.3%
- MRR: 0.731
- P@3: 46.9%

### `scifact_llm_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 33
- Hit@3: 27.5%
- MRR: 0.206
- P@3: 15.0%
- Searched collection: `scifact_llm_chunks_queries_only` (anchor-query vectors)

### `scifact_enriched_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 106
- Hit@3: 88.3%
- MRR: 0.847
- P@3: 61.9%

### `scifact_enriched_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 105
- Hit@3: 87.5%
- MRR: 0.812
- P@3: 54.2%

### `scifact_enriched_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 35
- Hit@3: 29.2%
- MRR: 0.243
- P@3: 14.2%
- Searched collection: `scifact_enriched_chunks_queries_only` (anchor-query vectors)

### `scifact_enriched_chunks_forced` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 106
- Hit@3: 88.3%
- MRR: 0.847
- P@3: 61.9%

### `scifact_enriched_chunks_forced` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 104
- Hit@3: 86.7%
- MRR: 0.804
- P@3: 52.5%

### `scifact_enriched_chunks_forced` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 18
- Hit@3: 15.0%
- MRR: 0.104
- P@3: 6.4%
- Searched collection: `scifact_enriched_chunks_forced_queries_only` (anchor-query vectors)
