# RAG Ablation Study - Comparison Report

## Run metadata

- **dataset**: hotpotqa
- **methods**: ['fixed_token', 'llm_boundary', 'semantic_gmm', 'semantic_gmm_forced']
- **mode**: all
- **top_k**: 3
- **sample_size**: None
- **rerank_model**: None
- **rerank_candidates**: None

## 4 x 4 metric matrix (Hit@3 / MRR / P@3)

| Collection | dense_only Hit@3 | dense_only MRR | dense_only P@3 | hybrid Hit@3 | hybrid MRR | hybrid P@3 | queries_only Hit@3 | queries_only MRR | queries_only P@3 | dense_fusion Hit@3 | dense_fusion MRR | dense_fusion P@3 | hybrid fallback? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hotpotqa_fixed_token` | 93.3% | 0.882 | 31.4% | 85.8% | 0.744 | 28.9% | 18.3% | 0.151 | 6.4% | 18.3% | 0.174 | 6.4% | no |
| `hotpotqa_llm_chunks` | 90.8% | 0.846 | 42.2% | 80.8% | 0.710 | 37.8% | 19.2% | 0.163 | 9.4% | 20.0% | 0.163 | 6.9% | no |
| `hotpotqa_enriched_chunks` | 89.2% | 0.822 | 39.2% | 80.8% | 0.688 | 33.9% | 14.2% | 0.117 | 5.8% | 18.3% | 0.138 | 6.4% | no |
| `hotpotqa_enriched_chunks_forced` | 89.2% | 0.822 | 39.2% | 80.8% | 0.706 | 33.3% | 11.7% | 0.087 | 4.2% | 50.8% | 0.371 | 17.2% | no |

## Per-cell summary

### `hotpotqa_fixed_token` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 112
- Hit@3: 93.3%
- MRR: 0.882
- P@3: 31.4%

### `hotpotqa_fixed_token` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 103
- Hit@3: 85.8%
- MRR: 0.744
- P@3: 28.9%

### `hotpotqa_fixed_token` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 22
- Hit@3: 18.3%
- MRR: 0.151
- P@3: 6.4%
- Searched collection: `hotpotqa_fixed_token_queries_only` (anchor-query vectors)

### `hotpotqa_fixed_token` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 120
- Hits: 22
- Hit@3: 18.3%
- MRR: 0.174
- P@3: 6.4%

### `hotpotqa_llm_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 109
- Hit@3: 90.8%
- MRR: 0.846
- P@3: 42.2%

### `hotpotqa_llm_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 97
- Hit@3: 80.8%
- MRR: 0.710
- P@3: 37.8%

### `hotpotqa_llm_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 23
- Hit@3: 19.2%
- MRR: 0.163
- P@3: 9.4%
- Searched collection: `hotpotqa_llm_chunks_queries_only` (anchor-query vectors)

### `hotpotqa_llm_chunks` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 120
- Hits: 24
- Hit@3: 20.0%
- MRR: 0.163
- P@3: 6.9%

### `hotpotqa_enriched_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 107
- Hit@3: 89.2%
- MRR: 0.822
- P@3: 39.2%

### `hotpotqa_enriched_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 97
- Hit@3: 80.8%
- MRR: 0.688
- P@3: 33.9%

### `hotpotqa_enriched_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 17
- Hit@3: 14.2%
- MRR: 0.117
- P@3: 5.8%
- Searched collection: `hotpotqa_enriched_chunks_queries_only` (anchor-query vectors)

### `hotpotqa_enriched_chunks` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 120
- Hits: 22
- Hit@3: 18.3%
- MRR: 0.138
- P@3: 6.4%

### `hotpotqa_enriched_chunks_forced` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 120
- Hits: 107
- Hit@3: 89.2%
- MRR: 0.822
- P@3: 39.2%

### `hotpotqa_enriched_chunks_forced` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 120
- Hits: 97
- Hit@3: 80.8%
- MRR: 0.706
- P@3: 33.3%

### `hotpotqa_enriched_chunks_forced` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 120
- Hits: 14
- Hit@3: 11.7%
- MRR: 0.087
- P@3: 4.2%
- Searched collection: `hotpotqa_enriched_chunks_forced_queries_only` (anchor-query vectors)

### `hotpotqa_enriched_chunks_forced` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 120
- Hits: 61
- Hit@3: 50.8%
- MRR: 0.371
- P@3: 17.2%
