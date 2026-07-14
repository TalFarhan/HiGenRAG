# RAG Ablation Study - Comparison Report

## Run metadata

- **dataset**: topiocqa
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
| `topiocqa_fixed_token` | 35.7% | 0.224 | 11.9% | 37.9% | 0.236 | 12.6% | 22.1% | 0.139 | 7.4% | no |
| `topiocqa_llm_chunks` | 32.9% | 0.212 | 12.4% | 32.1% | 0.211 | 12.9% | 25.0% | 0.136 | 8.3% | no |
| `topiocqa_enriched_chunks` | 35.7% | 0.223 | 12.4% | 37.9% | 0.226 | 12.9% | 21.4% | 0.121 | 7.4% | no |
| `topiocqa_enriched_chunks_forced` | 35.7% | 0.223 | 12.4% | 39.3% | 0.229 | 13.3% | 14.3% | 0.094 | 5.5% | no |

## Auxiliary chunk statistics per method

| Collection | Chunks | Avg tokens | Median tokens | Chosen K (BIC) |
|---|---|---|---|---|
| `topiocqa_fixed_token` | 100 | 143.5 | 148 | 14 |
| `topiocqa_llm_chunks` | 224 | 64.3 | 57 | 14 |
| `topiocqa_enriched_chunks` | 204 | 70.6 | 50 | 14 |
| `topiocqa_enriched_chunks_forced` | 204 | 70.6 | 50 | 14 |

## Per-cell summary

### `topiocqa_fixed_token` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 140
- Hits: 50
- Hit@3: 35.7%
- MRR: 0.224
- P@3: 11.9%

### `topiocqa_fixed_token` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 140
- Hits: 53
- Hit@3: 37.9%
- MRR: 0.236
- P@3: 12.6%

### `topiocqa_fixed_token` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 140
- Hits: 31
- Hit@3: 22.1%
- MRR: 0.139
- P@3: 7.4%
- Searched collection: `topiocqa_fixed_token_queries_only` (anchor-query vectors)

### `topiocqa_llm_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 140
- Hits: 46
- Hit@3: 32.9%
- MRR: 0.212
- P@3: 12.4%

### `topiocqa_llm_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 140
- Hits: 45
- Hit@3: 32.1%
- MRR: 0.211
- P@3: 12.9%

### `topiocqa_llm_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 140
- Hits: 35
- Hit@3: 25.0%
- MRR: 0.136
- P@3: 8.3%
- Searched collection: `topiocqa_llm_chunks_queries_only` (anchor-query vectors)

### `topiocqa_enriched_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 140
- Hits: 50
- Hit@3: 35.7%
- MRR: 0.223
- P@3: 12.4%

### `topiocqa_enriched_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 140
- Hits: 53
- Hit@3: 37.9%
- MRR: 0.226
- P@3: 12.9%

### `topiocqa_enriched_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 140
- Hits: 30
- Hit@3: 21.4%
- MRR: 0.121
- P@3: 7.4%
- Searched collection: `topiocqa_enriched_chunks_queries_only` (anchor-query vectors)

### `topiocqa_enriched_chunks_forced` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 140
- Hits: 50
- Hit@3: 35.7%
- MRR: 0.223
- P@3: 12.4%

### `topiocqa_enriched_chunks_forced` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 140
- Hits: 55
- Hit@3: 39.3%
- MRR: 0.229
- P@3: 13.3%

### `topiocqa_enriched_chunks_forced` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 140
- Hits: 20
- Hit@3: 14.3%
- MRR: 0.094
- P@3: 5.5%
- Searched collection: `topiocqa_enriched_chunks_forced_queries_only` (anchor-query vectors)
