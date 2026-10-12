# Doc-dedup and token-budget evaluation - hotpotqa

- claims: 500, ranking depth: 50
- `*` = significantly different from `fixed_token` (paired randomization test on the per-claim value, p < 0.05)
- `chunk_*`: production view (top-3 chunks). `doc_*`: chunks collapsed to documents. `budget_*@B`: chunks taken in rank order while total tokens <= B; `budget_docs@B` = distinct documents that fit.

## Retriever: `dense`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 91.8% | 0.869 | 83.2% | 91.8% | 95.2% | 0.877 | 69.3% | 80.6% |
| `llm_boundary` | 86.2% * | 0.813 * | 77.2% * | 86.4% * | 92.0% * | 0.823 * | 62.8% * | 74.2% * |
| `semantic_gmm_multi` | 86.8% * | 0.816 * | 77.4% * | 87.2% * | 93.6% | 0.829 * | 63.0% * | 76.8% * |
| `semantic_gmm_multi_forced` | 86.8% * | 0.816 * | 77.4% * | 87.2% * | 93.6% | 0.829 * | 63.0% * | 76.8% * |
| `semantic_gmm_local_multi` | 87.2% * | 0.819 * | 77.4% * | 87.4% * | 93.4% | 0.831 * | 63.0% * | 76.7% * |
| `semantic_gmm_local_multi_forced` | 87.2% * | 0.819 * | 77.4% * | 87.4% * | 93.4% | 0.831 * | 63.0% * | 76.7% * |
| `semantic_gmm_entities` | 86.8% * | 0.816 * | 77.4% * | 87.2% * | 93.6% | 0.829 * | 63.0% * | 76.8% * |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 88.6% | 94.6% | 95.8% | 97.6% |
| `llm_boundary` | 88.0% | 92.4% * | 95.4% | 97.0% |
| `semantic_gmm_multi` | 92.4% * | 95.4% | 96.8% | 97.4% |
| `semantic_gmm_multi_forced` | 92.4% * | 95.4% | 96.8% | 97.4% |
| `semantic_gmm_local_multi` | 90.6% | 94.2% | 96.2% | 96.8% |
| `semantic_gmm_local_multi_forced` | 90.6% | 94.2% | 96.2% | 96.8% |
| `semantic_gmm_entities` | 92.4% * | 95.4% | 96.8% | 97.4% |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 60.4% | 75.4% | 81.1% | 85.5% |
| `llm_boundary` | 64.5% * | 73.2% * | 80.2% | 85.5% |
| `semantic_gmm_multi` | 71.9% * | 79.4% * | 84.5% * | 87.3% |
| `semantic_gmm_multi_forced` | 71.9% * | 79.4% * | 84.5% * | 87.3% |
| `semantic_gmm_local_multi` | 69.1% * | 77.4% | 82.7% | 86.0% |
| `semantic_gmm_local_multi_forced` | 69.1% * | 77.4% | 82.7% | 86.0% |
| `semantic_gmm_entities` | 71.9% * | 79.4% * | 84.5% * | 87.3% |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 2.51 | 5.55 | 11.56 | 23.33 |
| `llm_boundary` | 4.67 | 9.88 | 20.01 | 38.33 |
| `semantic_gmm_multi` | 6.90 | 14.24 | 28.32 | 42.94 |
| `semantic_gmm_multi_forced` | 6.90 | 14.24 | 28.32 | 42.94 |
| `semantic_gmm_local_multi` | 5.96 | 12.46 | 24.80 | 41.80 |
| `semantic_gmm_local_multi_forced` | 5.96 | 12.46 | 24.80 | 41.80 |
| `semantic_gmm_entities` | 6.90 | 14.24 | 28.32 | 42.94 |

## Retriever: `hybrid_bm25`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 98.4% | 0.947 | 91.6% | 98.4% | 99.4% | 0.949 | 82.7% | 91.1% |
| `llm_boundary` | 96.0% * | 0.923 * | 89.2% | 96.0% * | 98.6% | 0.928 * | 78.4% * | 90.3% |
| `semantic_gmm_multi` | 95.4% * | 0.915 * | 88.0% * | 95.4% * | 98.6% | 0.921 * | 77.2% * | 89.5% |
| `semantic_gmm_multi_forced` | 95.4% * | 0.915 * | 88.0% * | 95.4% * | 98.6% | 0.921 * | 77.2% * | 89.5% |
| `semantic_gmm_local_multi` | 95.8% * | 0.917 * | 88.2% * | 95.8% * | 98.6% | 0.921 * | 78.5% * | 89.5% |
| `semantic_gmm_local_multi_forced` | 95.8% * | 0.917 * | 88.2% * | 95.8% * | 98.6% | 0.921 * | 78.5% * | 89.5% |
| `semantic_gmm_entities` | 95.4% * | 0.915 * | 88.0% * | 95.4% * | 98.6% | 0.921 * | 77.2% * | 89.5% |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 96.2% | 98.8% | 99.2% | 99.6% |
| `llm_boundary` | 97.0% | 98.8% | 99.6% | 99.6% |
| `semantic_gmm_multi` | 97.8% | 99.0% | 99.4% | 99.4% |
| `semantic_gmm_multi_forced` | 97.8% | 99.0% | 99.4% | 99.4% |
| `semantic_gmm_local_multi` | 97.8% | 98.8% | 99.4% | 99.6% |
| `semantic_gmm_local_multi_forced` | 97.8% | 98.8% | 99.4% | 99.6% |
| `semantic_gmm_entities` | 97.8% | 99.0% | 99.4% | 99.4% |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 69.8% | 86.4% | 90.7% | 94.4% |
| `llm_boundary` | 79.1% * | 89.1% * | 92.5% * | 94.3% |
| `semantic_gmm_multi` | 84.7% * | 90.7% * | 93.0% * | 94.2% |
| `semantic_gmm_multi_forced` | 84.7% * | 90.7% * | 93.0% * | 94.2% |
| `semantic_gmm_local_multi` | 83.5% * | 90.3% * | 92.8% * | 94.4% |
| `semantic_gmm_local_multi_forced` | 83.5% * | 90.3% * | 92.8% * | 94.4% |
| `semantic_gmm_entities` | 84.7% * | 90.7% * | 93.0% * | 94.2% |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 2.19 | 4.92 | 10.41 | 21.43 |
| `llm_boundary` | 3.87 | 8.46 | 17.74 | 36.05 |
| `semantic_gmm_multi` | 6.40 | 13.71 | 28.28 | 44.22 |
| `semantic_gmm_multi_forced` | 6.40 | 13.71 | 28.28 | 44.22 |
| `semantic_gmm_local_multi` | 5.36 | 11.58 | 24.28 | 43.18 |
| `semantic_gmm_local_multi_forced` | 5.36 | 11.58 | 24.28 | 43.18 |
| `semantic_gmm_entities` | 6.40 | 13.71 | 28.28 | 44.22 |

