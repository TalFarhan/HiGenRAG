# Doc-dedup and token-budget evaluation - fiqa

- claims: 648, ranking depth: 50
- `*` = significantly different from `fixed_token` (paired randomization test on the per-claim value, p < 0.05)
- `chunk_*`: production view (top-3 chunks). `doc_*`: chunks collapsed to documents. `budget_*@B`: chunks taken in rank order while total tokens <= B; `budget_docs@B` = distinct documents that fit.

## Retriever: `dense`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 89.2% | 0.835 | 79.2% | 89.2% | 94.6% | 0.845 | 67.9% | 84.2% |
| `llm_boundary` | 82.3% * | 0.745 * | 68.5% * | 83.0% * | 90.7% * | 0.763 * | 60.4% * | 76.0% * |
| `llm_boundary_min256` | 88.9% | 0.833 | 78.9% | 88.9% | 94.3% | 0.843 | 67.7% | 84.0% |
| `semantic_gmm_multi` | 77.0% * | 0.672 * | 59.3% * | 77.8% * | 88.4% * | 0.695 * | 53.6% * | 71.5% * |
| `semantic_gmm_multi_min256` | 88.9% | 0.832 | 78.7% | 88.9% | 94.3% | 0.842 | 67.8% | 83.9% |
| `semantic_gmm_multi_forced` | 77.0% * | 0.672 * | 59.3% * | 77.8% * | 88.4% * | 0.695 * | 53.6% * | 71.5% * |
| `semantic_gmm_local_multi` | 82.4% * | 0.750 * | 68.8% * | 82.9% * | 91.8% * | 0.768 * | 61.2% * | 77.8% * |
| `semantic_gmm_local_multi_forced` | 82.4% * | 0.750 * | 68.8% * | 82.9% * | 91.8% * | 0.768 * | 61.2% * | 77.8% * |
| `semantic_gmm_entities` | 77.0% * | 0.672 * | 59.3% * | 77.8% * | 88.4% * | 0.695 * | 53.6% * | 71.5% * |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 54.2% | 85.6% | 90.7% | 94.0% |
| `llm_boundary` | 85.0% * | 88.9% * | 92.7% | 95.8% |
| `llm_boundary_min256` | 54.2% | 85.2% | 90.7% | 94.0% |
| `semantic_gmm_multi` | 83.6% * | 90.3% * | 94.3% * | 95.7% |
| `semantic_gmm_multi_min256` | 54.2% | 85.2% | 90.9% | 94.0% |
| `semantic_gmm_multi_forced` | 83.6% * | 90.3% * | 94.3% * | 95.7% |
| `semantic_gmm_local_multi` | 61.0% * | 86.6% | 91.0% | 95.7% * |
| `semantic_gmm_local_multi_forced` | 61.0% * | 86.6% | 91.0% | 95.7% * |
| `semantic_gmm_entities` | 83.6% * | 90.3% * | 94.3% * | 95.7% |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 32.1% | 58.2% | 72.8% | 82.7% |
| `llm_boundary` | 61.4% * | 71.9% * | 80.2% * | 87.2% * |
| `llm_boundary_min256` | 32.0% | 58.5% | 73.5% | 82.9% |
| `semantic_gmm_multi` | 61.8% * | 73.3% * | 81.6% * | 86.1% * |
| `semantic_gmm_multi_min256` | 32.0% | 58.3% | 73.6% * | 82.9% |
| `semantic_gmm_multi_forced` | 61.8% * | 73.3% * | 81.6% * | 86.1% * |
| `semantic_gmm_local_multi` | 40.4% * | 63.0% * | 75.5% * | 85.0% * |
| `semantic_gmm_local_multi_forced` | 40.4% * | 63.0% * | 75.5% * | 85.0% * |
| `semantic_gmm_entities` | 61.8% * | 73.3% * | 81.6% * | 86.1% * |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 1.00 | 2.25 | 4.61 | 9.36 |
| `llm_boundary` | 3.62 | 7.38 | 14.94 | 29.28 |
| `llm_boundary_min256` | 0.97 | 2.27 | 4.76 | 9.59 |
| `semantic_gmm_multi` | 5.83 | 11.85 | 23.72 | 35.94 |
| `semantic_gmm_multi_min256` | 0.97 | 2.25 | 4.74 | 9.58 |
| `semantic_gmm_multi_forced` | 5.83 | 11.85 | 23.72 | 35.94 |
| `semantic_gmm_local_multi` | 2.54 | 5.24 | 10.67 | 21.71 |
| `semantic_gmm_local_multi_forced` | 2.54 | 5.24 | 10.67 | 21.71 |
| `semantic_gmm_entities` | 5.83 | 11.85 | 23.72 | 35.94 |

## Retriever: `hybrid_bm25`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 79.0% | 0.723 | 66.8% | 79.0% | 90.1% | 0.742 | 55.8% | 74.4% |
| `llm_boundary` | 71.9% * | 0.625 * | 54.6% * | 72.7% * | 89.0% | 0.658 * | 49.2% * | 72.0% * |
| `llm_boundary_min256` | 79.3% | 0.724 | 66.7% | 79.3% | 90.0% | 0.742 | 55.9% | 74.3% |
| `semantic_gmm_multi` | 67.7% * | 0.582 * | 50.8% * | 68.5% * | 86.1% * | 0.616 * | 44.8% * | 67.4% * |
| `semantic_gmm_multi_min256` | 79.5% | 0.725 | 66.7% | 79.5% | 90.1% | 0.743 | 56.1% | 74.4% |
| `semantic_gmm_multi_forced` | 67.7% * | 0.582 * | 50.8% * | 68.5% * | 86.1% * | 0.616 * | 44.8% * | 67.4% * |
| `semantic_gmm_local_multi` | 73.8% * | 0.651 * | 58.0% * | 74.2% * | 89.0% | 0.678 * | 50.3% * | 71.8% * |
| `semantic_gmm_local_multi_forced` | 73.8% * | 0.651 * | 58.0% * | 74.2% * | 89.0% | 0.678 * | 50.3% * | 71.8% * |
| `semantic_gmm_entities` | 67.7% * | 0.582 * | 50.8% * | 68.5% * | 86.1% * | 0.616 * | 44.8% * | 67.4% * |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 42.4% | 72.7% | 82.1% | 88.0% |
| `llm_boundary` | 76.2% * | 86.9% * | 92.6% * | 95.5% * |
| `llm_boundary_min256` | 43.1% | 73.3% | 82.7% | 89.0% |
| `semantic_gmm_multi` | 81.2% * | 89.8% * | 94.0% * | 96.0% * |
| `semantic_gmm_multi_min256` | 42.9% | 73.5% | 82.9% | 88.7% |
| `semantic_gmm_multi_forced` | 81.2% * | 89.8% * | 94.0% * | 96.0% * |
| `semantic_gmm_local_multi` | 54.5% * | 79.0% * | 88.4% * | 93.5% * |
| `semantic_gmm_local_multi_forced` | 54.5% * | 79.0% * | 88.4% * | 93.5% * |
| `semantic_gmm_entities` | 81.2% * | 89.8% * | 94.0% * | 96.0% * |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 24.2% | 46.1% | 61.2% | 70.8% |
| `llm_boundary` | 51.3% * | 67.2% * | 78.1% * | 86.4% * |
| `llm_boundary_min256` | 24.6% | 46.8% | 61.4% | 72.3% * |
| `semantic_gmm_multi` | 58.0% * | 71.6% * | 81.3% * | 86.2% * |
| `semantic_gmm_multi_min256` | 24.7% | 47.0% | 61.3% | 72.3% * |
| `semantic_gmm_multi_forced` | 58.0% * | 71.6% * | 81.3% * | 86.2% * |
| `semantic_gmm_local_multi` | 34.9% * | 55.2% * | 70.6% * | 81.0% * |
| `semantic_gmm_local_multi_forced` | 34.9% * | 55.2% * | 70.6% * | 81.0% * |
| `semantic_gmm_entities` | 58.0% * | 71.6% * | 81.3% * | 86.2% * |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 0.81 | 1.94 | 4.03 | 8.16 |
| `llm_boundary` | 3.66 | 7.49 | 15.08 | 30.39 |
| `llm_boundary_min256` | 0.81 | 1.99 | 4.17 | 8.58 |
| `semantic_gmm_multi` | 6.77 | 13.23 | 26.42 | 38.41 |
| `semantic_gmm_multi_min256` | 0.81 | 1.99 | 4.19 | 8.58 |
| `semantic_gmm_multi_forced` | 6.77 | 13.23 | 26.42 | 38.41 |
| `semantic_gmm_local_multi` | 2.65 | 5.25 | 10.58 | 21.48 |
| `semantic_gmm_local_multi_forced` | 2.65 | 5.25 | 10.58 | 21.48 |
| `semantic_gmm_entities` | 6.77 | 13.23 | 26.42 | 38.41 |

