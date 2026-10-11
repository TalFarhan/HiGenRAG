# Doc-dedup and token-budget evaluation - scifact

- claims: 300, ranking depth: 50
- `*` = significantly different from `fixed_token` (paired randomization test on the per-claim value, p < 0.05)
- `chunk_*`: production view (top-3 chunks). `doc_*`: chunks collapsed to documents. `budget_*@B`: chunks taken in rank order while total tokens <= B; `budget_docs@B` = distinct documents that fit.

## Retriever: `dense`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 90.3% | 0.851 | 81.0% | 90.7% | 97.3% | 0.864 | 89.5% | 97.3% |
| `llm_boundary` | 90.0% | 0.856 | 82.0% | 91.0% | 96.3% | 0.870 | 90.1% | 96.3% |
| `llm_boundary_min256` | 89.3% | 0.841 | 79.7% | 90.0% | 97.0% | 0.856 | 89.1% | 97.0% |
| `semantic_gmm_multi` | 90.0% | 0.848 | 80.7% | 90.3% | 96.7% | 0.861 | 89.3% | 96.5% |
| `semantic_gmm_multi_min256` | 90.0% | 0.845 | 80.0% | 90.3% | 97.3% | 0.859 | 89.6% | 97.3% |
| `semantic_gmm_multi_forced` | 90.0% | 0.848 | 80.7% | 90.3% | 96.7% | 0.861 | 89.3% | 96.5% |
| `semantic_gmm_local_multi` | 88.3% | 0.837 | 80.0% | 90.3% | 94.3% * | 0.852 | 89.6% | 94.3% * |
| `semantic_gmm_local_multi_forced` | 88.3% | 0.837 | 80.0% | 90.3% | 94.3% * | 0.852 | 89.6% | 94.3% * |
| `semantic_gmm_entities` | 90.0% | 0.848 | 80.7% | 90.3% | 96.7% | 0.861 | 89.3% | 96.5% |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 32.3% | 82.7% | 89.7% | 94.0% |
| `llm_boundary` | 64.7% * | 88.0% * | 92.7% * | 97.0% * |
| `llm_boundary_min256` | 29.7% | 81.7% | 89.3% | 94.0% |
| `semantic_gmm_multi` | 79.3% * | 93.7% * | 95.3% * | 97.7% * |
| `semantic_gmm_multi_min256` | 29.7% * | 82.0% | 90.0% | 94.3% |
| `semantic_gmm_multi_forced` | 79.3% * | 93.7% * | 95.3% * | 97.7% * |
| `semantic_gmm_local_multi` | 66.0% * | 90.0% * | 92.7% * | 95.7% |
| `semantic_gmm_local_multi_forced` | 66.0% * | 90.0% * | 92.7% * | 95.7% |
| `semantic_gmm_entities` | 79.3% * | 93.7% * | 95.3% * | 97.7% * |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 31.3% | 78.9% | 88.6% | 93.6% |
| `llm_boundary` | 61.7% * | 86.2% * | 92.3% * | 96.8% * |
| `llm_boundary_min256` | 28.2% * | 78.0% | 88.1% | 93.6% |
| `semantic_gmm_multi` | 76.2% * | 92.2% * | 94.9% * | 97.7% * |
| `semantic_gmm_multi_min256` | 28.2% * | 78.4% | 89.0% | 94.0% |
| `semantic_gmm_multi_forced` | 76.2% * | 92.2% * | 94.9% * | 97.7% * |
| `semantic_gmm_local_multi` | 63.8% * | 88.5% * | 91.9% * | 95.6% |
| `semantic_gmm_local_multi_forced` | 63.8% * | 88.5% * | 91.9% * | 95.6% |
| `semantic_gmm_entities` | 76.2% * | 92.2% * | 94.9% * | 97.7% * |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 0.41 | 1.30 | 2.83 | 6.11 |
| `llm_boundary` | 1.03 | 2.42 | 5.11 | 10.46 |
| `llm_boundary_min256` | 0.38 | 1.29 | 2.86 | 6.14 |
| `semantic_gmm_multi` | 1.80 | 4.19 | 8.84 | 17.70 |
| `semantic_gmm_multi_min256` | 0.37 | 1.29 | 2.87 | 6.19 |
| `semantic_gmm_multi_forced` | 1.80 | 4.19 | 8.84 | 17.70 |
| `semantic_gmm_local_multi` | 1.53 | 3.43 | 7.18 | 14.04 |
| `semantic_gmm_local_multi_forced` | 1.53 | 3.43 | 7.18 | 14.04 |
| `semantic_gmm_entities` | 1.80 | 4.19 | 8.84 | 17.70 |

## Retriever: `hybrid_bm25`

### Production view and doc-dedup

| method | chunk_hit@3 | chunk_rr@3 | doc_hit@1 | doc_hit@3 | doc_hit@10 | doc_rr@10 | doc_recall@3 | doc_recall@10 |
|---|---|---|---|---|---|---|---|---|
| `fixed_token` | 92.0% | 0.886 | 85.3% | 92.0% | 96.0% | 0.892 | 90.9% | 95.7% |
| `llm_boundary` | 90.7% | 0.849 * | 80.0% * | 90.7% | 96.0% | 0.862 * | 89.6% | 96.0% |
| `llm_boundary_min256` | 92.0% | 0.879 | 84.3% | 92.0% | 96.3% | 0.886 | 90.8% | 96.1% |
| `semantic_gmm_multi` | 90.0% | 0.844 * | 79.3% * | 90.7% | 96.3% | 0.859 * | 89.4% | 96.2% |
| `semantic_gmm_multi_min256` | 92.0% | 0.885 | 85.3% | 92.0% | 96.0% | 0.892 | 90.8% | 95.7% |
| `semantic_gmm_multi_forced` | 90.0% | 0.844 * | 79.3% * | 90.7% | 96.3% | 0.859 * | 89.4% | 96.2% |
| `semantic_gmm_local_multi` | 86.7% * | 0.828 * | 79.7% * | 88.3% * | 96.3% | 0.850 * | 87.3% * | 96.2% |
| `semantic_gmm_local_multi_forced` | 86.7% * | 0.828 * | 79.7% * | 88.3% * | 96.3% | 0.850 * | 87.3% * | 96.2% |
| `semantic_gmm_entities` | 90.0% | 0.844 * | 79.3% * | 90.7% | 96.3% | 0.859 * | 89.4% | 96.2% |

### Token budget - Hit

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 32.0% | 87.0% | 92.0% | 93.0% |
| `llm_boundary` | 62.7% * | 89.7% | 94.3% * | 97.3% * |
| `llm_boundary_min256` | 29.7% | 86.3% | 91.7% | 94.3% |
| `semantic_gmm_multi` | 81.3% * | 93.3% * | 97.0% * | 98.3% * |
| `semantic_gmm_multi_min256` | 29.7% * | 87.0% | 92.0% | 94.0% |
| `semantic_gmm_multi_forced` | 81.3% * | 93.3% * | 97.0% * | 98.3% * |
| `semantic_gmm_local_multi` | 63.0% * | 89.7% | 94.7% | 97.7% * |
| `semantic_gmm_local_multi_forced` | 63.0% * | 89.7% | 94.7% | 97.7% * |
| `semantic_gmm_entities` | 81.3% * | 93.3% * | 97.0% * | 98.3% * |

### Token budget - Recall of ground-truth docs

| method | budget_recall@256 | budget_recall@512 | budget_recall@1024 | budget_recall@2048 |
|---|---|---|---|---|
| `fixed_token` | 30.7% | 82.7% | 90.7% | 92.4% |
| `llm_boundary` | 60.1% * | 88.0% * | 93.7% * | 97.3% * |
| `llm_boundary_min256` | 28.6% | 82.7% | 90.3% | 93.7% |
| `semantic_gmm_multi` | 78.3% * | 91.9% * | 96.7% * | 98.3% * |
| `semantic_gmm_multi_min256` | 28.5% * | 82.9% | 90.8% | 93.4% |
| `semantic_gmm_multi_forced` | 78.3% * | 91.9% * | 96.7% * | 98.3% * |
| `semantic_gmm_local_multi` | 60.8% * | 88.0% * | 93.8% * | 97.7% * |
| `semantic_gmm_local_multi_forced` | 60.8% * | 88.0% * | 93.8% * | 97.7% * |
| `semantic_gmm_entities` | 78.3% * | 91.9% * | 96.7% * | 98.3% * |

### Token budget - distinct documents that fit

| method | budget_docs@256 | budget_docs@512 | budget_docs@1024 | budget_docs@2048 |
|---|---|---|---|---|
| `fixed_token` | 0.37 | 1.30 | 2.86 | 6.01 |
| `llm_boundary` | 0.92 | 2.24 | 4.87 | 10.13 |
| `llm_boundary_min256` | 0.35 | 1.31 | 2.88 | 6.23 |
| `semantic_gmm_multi` | 1.86 | 4.12 | 9.04 | 18.96 |
| `semantic_gmm_multi_min256` | 0.35 | 1.31 | 2.87 | 6.23 |
| `semantic_gmm_multi_forced` | 1.86 | 4.12 | 9.04 | 18.96 |
| `semantic_gmm_local_multi` | 1.44 | 3.29 | 6.98 | 14.56 |
| `semantic_gmm_local_multi_forced` | 1.44 | 3.29 | 6.98 | 14.56 |
| `semantic_gmm_entities` | 1.86 | 4.12 | 9.04 | 18.96 |

