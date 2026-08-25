# RAG Ablation Study - Comparison Report

## Run metadata

- **dataset**: fiqa
- **methods**: ['fixed_token', 'llm_boundary', 'semantic_gmm', 'semantic_gmm_forced']
- **mode**: all
- **top_k**: 3
- **sample_size**: None
- **rerank_model**: None
- **rerank_candidates**: None

## 4 x 4 metric matrix (Hit@3 / MRR / P@3)

| Collection | dense_only Hit@3 | dense_only MRR | dense_only P@3 | hybrid Hit@3 | hybrid MRR | hybrid P@3 | queries_only Hit@3 | queries_only MRR | queries_only P@3 | dense_fusion Hit@3 | dense_fusion MRR | dense_fusion P@3 | hybrid fallback? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fiqa_fixed_token` | 84.2% | 0.800 | 30.5% | 69.5% | 0.596 | 24.6% | 11.6% | 0.074 | 3.9% | 12.6% | 0.116 | 4.2% | no |
| `fiqa_llm_chunks` | 81.1% | 0.742 | 51.6% | 77.9% | 0.661 | 45.6% | 11.6% | 0.086 | 5.3% | 15.8% | 0.128 | 5.6% | no |
| `fiqa_enriched_chunks` | 78.9% | 0.716 | 47.4% | 73.7% | 0.626 | 40.4% | 13.7% | 0.109 | 6.7% | 24.2% | 0.186 | 8.1% | no |
| `fiqa_enriched_chunks_forced` | 78.9% | 0.716 | 47.4% | 71.6% | 0.612 | 40.0% | 5.3% | 0.035 | 2.5% | 45.3% | 0.296 | 15.1% | no |

## Per-cell summary

### `fiqa_fixed_token` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 95
- Hits: 80
- Hit@3: 84.2%
- MRR: 0.800
- P@3: 30.5%

### `fiqa_fixed_token` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 95
- Hits: 66
- Hit@3: 69.5%
- MRR: 0.596
- P@3: 24.6%

### `fiqa_fixed_token` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 95
- Hits: 11
- Hit@3: 11.6%
- MRR: 0.074
- P@3: 3.9%
- Searched collection: `fiqa_fixed_token_queries_only` (anchor-query vectors)

### `fiqa_fixed_token` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 95
- Hits: 12
- Hit@3: 12.6%
- MRR: 0.116
- P@3: 4.2%

### `fiqa_llm_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 95
- Hits: 77
- Hit@3: 81.1%
- MRR: 0.742
- P@3: 51.6%

### `fiqa_llm_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 95
- Hits: 74
- Hit@3: 77.9%
- MRR: 0.661
- P@3: 45.6%

### `fiqa_llm_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 95
- Hits: 11
- Hit@3: 11.6%
- MRR: 0.086
- P@3: 5.3%
- Searched collection: `fiqa_llm_chunks_queries_only` (anchor-query vectors)

### `fiqa_llm_chunks` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 95
- Hits: 15
- Hit@3: 15.8%
- MRR: 0.128
- P@3: 5.6%

### `fiqa_enriched_chunks` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 95
- Hits: 75
- Hit@3: 78.9%
- MRR: 0.716
- P@3: 47.4%

### `fiqa_enriched_chunks` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 95
- Hits: 70
- Hit@3: 73.7%
- MRR: 0.626
- P@3: 40.4%

### `fiqa_enriched_chunks` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 95
- Hits: 13
- Hit@3: 13.7%
- MRR: 0.109
- P@3: 6.7%
- Searched collection: `fiqa_enriched_chunks_queries_only` (anchor-query vectors)

### `fiqa_enriched_chunks` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 95
- Hits: 23
- Hit@3: 24.2%
- MRR: 0.186
- P@3: 8.1%

### `fiqa_enriched_chunks_forced` - mode=`dense_only` (requested=`dense_only`)

- Total claims: 95
- Hits: 75
- Hit@3: 78.9%
- MRR: 0.716
- P@3: 47.4%

### `fiqa_enriched_chunks_forced` - mode=`hybrid` (requested=`hybrid`)

- Total claims: 95
- Hits: 68
- Hit@3: 71.6%
- MRR: 0.612
- P@3: 40.0%

### `fiqa_enriched_chunks_forced` - mode=`queries_only` (requested=`queries_only`)

- Total claims: 95
- Hits: 5
- Hit@3: 5.3%
- MRR: 0.035
- P@3: 2.5%
- Searched collection: `fiqa_enriched_chunks_forced_queries_only` (anchor-query vectors)

### `fiqa_enriched_chunks_forced` - mode=`dense_fusion` (requested=`dense_fusion`)

- Total claims: 95
- Hits: 43
- Hit@3: 45.3%
- MRR: 0.296
- P@3: 15.1%
