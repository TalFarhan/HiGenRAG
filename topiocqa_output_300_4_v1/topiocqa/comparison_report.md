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
| `topiocqa_fixed_token` | 37.7% | 0.240 | 12.6% | 37.4% | 0.238 | 12.5% | 13.0% | 0.075 | 4.3% | no |
| `topiocqa_llm_chunks` | 35.1% | 0.233 | 13.8% | 36.4% | 0.240 | 14.3% | 12.2% | 0.077 | 4.7% | no |
| `topiocqa_enriched_chunks` | 33.3% | 0.220 | 13.0% | 34.6% | 0.230 | 13.0% | 13.0% | 0.084 | 4.6% | no |
| `topiocqa_enriched_chunks_forced` | 33.3% | 0.220 | 13.0% | 33.1% | 0.218 | 12.6% | 3.6% | 0.025 | 1.2% | no |

## Auxiliary chunk statistics per method

| Collection | Chunks | Avg tokens | Median tokens | Chosen K (BIC) |
|---|---|---|---|---|
| `topiocqa_fixed_token` | 300 | 143.8 | 148 | 17 |
| `topiocqa_llm_chunks` | 646 | 66.9 | 61 | 17 |
| `topiocqa_enriched_chunks` | 697 | 62.0 | 44 | 17 |
| `topiocqa_enriched_chunks_forced` | 697 | 62.0 | 44 | 17 |

## Per-cell summary

### `topiocqa_fixed_token` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 393
- Hits: 148
- Hit@3: 37.7%
- MRR: 0.240
- P@3: 12.6%

### `topiocqa_fixed_token` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 393
- Hits: 147
- Hit@3: 37.4%
- MRR: 0.238
- P@3: 12.5%

### `topiocqa_fixed_token` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 393
- Hits: 51
- Hit@3: 13.0%
- MRR: 0.075
- P@3: 4.3%
- Searched collection: `topiocqa_fixed_token_queries_only` (anchor-query vectors)

### `topiocqa_llm_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 393
- Hits: 138
- Hit@3: 35.1%
- MRR: 0.233
- P@3: 13.8%

### `topiocqa_llm_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 393
- Hits: 143
- Hit@3: 36.4%
- MRR: 0.240
- P@3: 14.3%

### `topiocqa_llm_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 393
- Hits: 48
- Hit@3: 12.2%
- MRR: 0.077
- P@3: 4.7%
- Searched collection: `topiocqa_llm_chunks_queries_only` (anchor-query vectors)

### `topiocqa_enriched_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 393
- Hits: 131
- Hit@3: 33.3%
- MRR: 0.220
- P@3: 13.0%

### `topiocqa_enriched_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 393
- Hits: 136
- Hit@3: 34.6%
- MRR: 0.230
- P@3: 13.0%

### `topiocqa_enriched_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 393
- Hits: 51
- Hit@3: 13.0%
- MRR: 0.084
- P@3: 4.6%
- Searched collection: `topiocqa_enriched_chunks_queries_only` (anchor-query vectors)

### `topiocqa_enriched_chunks_forced` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 393
- Hits: 131
- Hit@3: 33.3%
- MRR: 0.220
- P@3: 13.0%

### `topiocqa_enriched_chunks_forced` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 393
- Hits: 130
- Hit@3: 33.1%
- MRR: 0.218
- P@3: 12.6%

### `topiocqa_enriched_chunks_forced` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 393
- Hits: 14
- Hit@3: 3.6%
- MRR: 0.025
- P@3: 1.2%
- Searched collection: `topiocqa_enriched_chunks_forced_queries_only` (anchor-query vectors)
