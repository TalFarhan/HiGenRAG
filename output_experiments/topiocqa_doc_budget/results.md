# Doc-dedup and token-budget evaluation - topiocqa

- claims: 2514, ranking depth: 50
- `*` = significantly different from `fixed_token` (paired randomization test on the per-claim value, p < 0.05)
- `chunk_*`: production view (top-3 chunks). `doc_*`: chunks collapsed to documents. `budget_*@B`: chunks taken in rank order while total tokens <= B; `budget_docs@B` = distinct documents that fit.

## Retriever: `dense`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 37.3% | 0.245 | 15.0% | 37.3% | 74.2% | 0.311 | 37.3% | 74.2% |
| `llm_boundary` | 34.0% * | 0.232 * | 15.3% | 36.3% | 71.4% * | 0.304 * | 36.3% | 71.4% * |
| `semantic_gmm_multi` | 32.7% * | 0.228 * | 15.3% | 37.0% | 71.1% * | 0.306 | 37.0% | 71.1% * |
| `semantic_gmm_multi_forced` | 32.7% * | 0.228 * | 15.3% | 37.0% | 71.1% * | 0.306 | 37.0% | 71.1% * |
| `semantic_gmm_local_multi` | 32.2% * | 0.226 * | 15.4% | 36.8% | 71.0% * | 0.305 | 36.8% | 71.0% * |
| `semantic_gmm_local_multi_forced` | 32.2% * | 0.226 * | 15.4% | 36.8% | 71.0% * | 0.305 | 36.8% | 71.0% * |
| `semantic_gmm_entities` | 32.7% * | 0.228 * | 15.3% | 37.0% | 71.1% * | 0.306 | 37.0% | 71.1% * |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 16.4% | 37.9% | 63.0% | 80.0% |
| `llm_boundary` | 30.0% * | 49.4% * | 70.1% * | 81.6% * |
| `semantic_gmm_multi` | 34.5% * | 54.0% * | 72.6% * | 82.9% * |
| `semantic_gmm_multi_forced` | 34.5% * | 54.0% * | 72.6% * | 82.9% * |
| `semantic_gmm_local_multi` | 38.5% * | 57.1% * | 73.5% * | 82.8% * |
| `semantic_gmm_local_multi_forced` | 38.5% * | 57.1% * | 73.5% * | 82.8% * |
| `semantic_gmm_entities` | 34.5% * | 54.0% * | 72.6% * | 82.9% * |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 16.4% | 37.9% | 63.0% | 80.0% |
| `llm_boundary` | 30.0% * | 49.4% * | 70.1% * | 81.6% * |
| `semantic_gmm_multi` | 34.5% * | 54.0% * | 72.6% * | 82.9% * |
| `semantic_gmm_multi_forced` | 34.5% * | 54.0% * | 72.6% * | 82.9% * |
| `semantic_gmm_local_multi` | 38.5% * | 57.1% * | 73.5% * | 82.8% * |
| `semantic_gmm_local_multi_forced` | 38.5% * | 57.1% * | 73.5% * | 82.8% * |
| `semantic_gmm_entities` | 34.5% * | 54.0% * | 72.6% * | 82.9% * |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 1.14 | 3.05 | 6.64 | 13.90 |
| `llm_boundary` | 2.40 | 4.90 | 10.50 | 23.01 |
| `semantic_gmm_multi` | 2.91 | 5.93 | 12.91 | 28.19 |
| `semantic_gmm_multi_forced` | 2.91 | 5.93 | 12.91 | 28.19 |
| `semantic_gmm_local_multi` | 3.29 | 6.31 | 13.00 | 27.89 |
| `semantic_gmm_local_multi_forced` | 3.29 | 6.31 | 13.00 | 27.89 |
| `semantic_gmm_entities` | 2.91 | 5.93 | 12.91 | 28.19 |

## Retriever: `hybrid_bm25`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 44.2% | 0.341 | 26.1% | 44.2% | 65.7% | 0.376 | 44.2% | 65.7% |
| `llm_boundary` | 40.8% * | 0.313 * | 24.0% * | 41.3% * | 64.0% * | 0.355 * | 41.3% * | 64.0% * |
| `semantic_gmm_multi` | 38.9% * | 0.300 * | 23.2% * | 39.8% * | 62.8% * | 0.343 * | 39.8% * | 62.8% * |
| `semantic_gmm_multi_forced` | 38.9% * | 0.300 * | 23.2% * | 39.8% * | 62.8% * | 0.343 * | 39.8% * | 62.8% * |
| `semantic_gmm_local_multi` | 39.1% * | 0.309 * | 24.5% * | 40.3% * | 63.4% * | 0.354 * | 40.3% * | 63.4% * |
| `semantic_gmm_local_multi_forced` | 39.1% * | 0.309 * | 24.5% * | 40.3% * | 63.4% * | 0.354 * | 40.3% * | 63.4% * |
| `semantic_gmm_entities` | 38.9% * | 0.300 * | 23.2% * | 39.8% * | 62.8% * | 0.343 * | 39.8% * | 62.8% * |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 28.4% | 44.6% | 55.8% | 74.7% |
| `llm_boundary` | 40.3% * | 54.9% * | 69.0% * | 82.0% * |
| `semantic_gmm_multi` | 44.2% * | 58.7% * | 73.3% * | 83.9% * |
| `semantic_gmm_multi_forced` | 44.2% * | 58.7% * | 73.3% * | 83.9% * |
| `semantic_gmm_local_multi` | 47.3% * | 61.2% * | 74.5% * | 84.4% * |
| `semantic_gmm_local_multi_forced` | 47.3% * | 61.2% * | 74.5% * | 84.4% * |
| `semantic_gmm_entities` | 44.2% * | 58.7% * | 73.3% * | 83.9% * |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 28.4% | 44.6% | 55.8% | 74.7% |
| `llm_boundary` | 40.3% * | 54.9% * | 69.0% * | 82.0% * |
| `semantic_gmm_multi` | 44.2% * | 58.7% * | 73.3% * | 83.9% * |
| `semantic_gmm_multi_forced` | 44.2% * | 58.7% * | 73.3% * | 83.9% * |
| `semantic_gmm_local_multi` | 47.3% * | 61.2% * | 74.5% * | 84.4% * |
| `semantic_gmm_local_multi_forced` | 47.3% * | 61.2% * | 74.5% * | 84.4% * |
| `semantic_gmm_entities` | 44.2% * | 58.7% * | 73.3% * | 83.9% * |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 1.25 | 3.14 | 6.69 | 13.96 |
| `llm_boundary` | 3.10 | 6.29 | 12.50 | 25.50 |
| `semantic_gmm_multi` | 4.31 | 8.44 | 16.82 | 33.43 |
| `semantic_gmm_multi_forced` | 4.31 | 8.44 | 16.82 | 33.43 |
| `semantic_gmm_local_multi` | 4.63 | 8.93 | 17.28 | 33.81 |
| `semantic_gmm_local_multi_forced` | 4.63 | 8.93 | 17.28 | 33.81 |
| `semantic_gmm_entities` | 4.31 | 8.44 | 16.82 | 33.43 |

