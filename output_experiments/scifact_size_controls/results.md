# Size-matched controls under equal token budget - scifact

- claims: 300, random-control seed: 42
- `budget_hit@B`: chunks taken in rank order while total tokens <= B; hit if a ground-truth document is among them.
- `*` = significant vs `fixed_token`, `†` = significant vs `semantic_gmm_multi` (paired randomization, p < 0.05).

## Chunk sizes

| method | chunks | mean tokens | median tokens |
|---|---|---|---|
| `fixed_128` | 974 | 111 | 128 |
| `random_like_gmm` | 1,541 | 65 | 43 |
| `fixed_token` | 329 | 309 | 280 |
| `semantic_gmm_multi` | 1,541 | 65 | 42 |

## Parity of in-memory search with the indexed (Qdrant) rankings

Share of claims whose metric value is identical.

- `fixed_token`: dense/budget_hit@512 100.0%, dense/budget_hit@1024 100.0%, hybrid_bm25/budget_hit@512 99.0%, hybrid_bm25/budget_hit@1024 100.0%
- `semantic_gmm_multi`: dense/budget_hit@512 100.0%, dense/budget_hit@1024 100.0%, hybrid_bm25/budget_hit@512 99.7%, hybrid_bm25/budget_hit@1024 99.7%

## Retriever: `dense`

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 32.3% † | 82.7% † | 89.7% † | 94.0% † |
| `fixed_128` | 85.3% * † | 90.7% * † | 93.7% * | 97.7% * |
| `llm_boundary` | 64.7% * † | 88.0% * † | 92.7% * † | 97.0% * |
| `semantic_gmm_multi` | 79.3% * | 93.7% * | 95.3% * | 97.7% * |
| `random_like_gmm` | 81.7% * | 91.3% * † | 96.3% * | 98.0% * |
| `semantic_gmm_local_multi` | 66.0% * † | 90.0% * † | 92.7% * † | 95.7% † |
| `semantic_gmm_entities` | 79.3% * | 93.7% * | 95.3% * | 97.7% * |
| `semantic_gmm_local_multi_forced` | 66.0% * † | 90.0% * † | 92.7% * † | 95.7% † |
| `semantic_gmm_multi_forced` | 79.3% * | 93.7% * | 95.3% * | 97.7% * |
| `semantic_gmm_multi_min256` | 29.7% * † | 82.0% † | 90.0% † | 94.3% † |
| `llm_boundary_min256` | 29.7% † | 81.7% † | 89.3% † | 94.0% † |

### `semantic_gmm_multi` minus control (dense)

| control | budget | GMM - control | 95% CI | p |
|---|---|---|---|---|
| `fixed_128` | 256 | -6.0% | [-10.7%, -1.7%] | 0.0150 |
| `fixed_128` | 512 | +3.0% | [+0.3%, +5.7%] | 0.0479 |
| `fixed_128` | 1024 | +1.7% | [-0.3%, +4.0%] | 0.2237 |
| `fixed_128` | 2048 | -0.0% | [-1.7%, +1.7%] | 1.0000 |
| `random_like_gmm` | 256 | -2.3% | [-5.3%, +0.7%] | 0.1889 |
| `random_like_gmm` | 512 | +2.3% | [+0.7%, +4.3%] | 0.0405 |
| `random_like_gmm` | 1024 | -1.0% | [-2.7%, +0.7%] | 0.4502 |
| `random_like_gmm` | 2048 | -0.3% | [-1.7%, +0.7%] | 1.0000 |

## Retriever: `hybrid_bm25`

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 32.0% † | 87.0% † | 92.0% † | 93.0% † |
| `fixed_128` | 86.3% * † | 90.7% * | 95.3% * | 98.3% * |
| `llm_boundary` | 62.7% * † | 89.7% † | 94.3% * † | 97.3% * |
| `semantic_gmm_multi` | 81.3% * | 93.3% * | 97.0% * | 98.3% * |
| `random_like_gmm` | 81.0% * | 94.0% * | 97.0% * | 98.3% * |
| `semantic_gmm_local_multi` | 63.0% * † | 89.7% † | 94.7% | 97.7% * |
| `semantic_gmm_entities` | 81.3% * | 93.3% * | 97.0% * | 98.3% * |
| `semantic_gmm_local_multi_forced` | 63.0% * † | 89.7% † | 94.7% | 97.7% * |
| `semantic_gmm_multi_forced` | 81.3% * | 93.3% * | 97.0% * | 98.3% * |
| `semantic_gmm_multi_min256` | 29.7% * † | 87.0% † | 92.0% † | 94.0% † |
| `llm_boundary_min256` | 29.7% † | 86.3% † | 91.7% † | 94.3% † |

### `semantic_gmm_multi` minus control (hybrid_bm25)

| control | budget | GMM - control | 95% CI | p |
|---|---|---|---|---|
| `fixed_128` | 256 | -5.0% | [-9.0%, -1.0%] | 0.0244 |
| `fixed_128` | 512 | +2.7% | [+0.3%, +5.3%] | 0.0558 |
| `fixed_128` | 1024 | +1.7% | [-0.0%, +3.3%] | 0.1287 |
| `fixed_128` | 2048 | -0.0% | [-1.0%, +1.0%] | 1.0000 |
| `random_like_gmm` | 256 | +0.3% | [-2.3%, +3.0%] | 1.0000 |
| `random_like_gmm` | 512 | -0.7% | [-2.7%, +1.3%] | 0.7580 |
| `random_like_gmm` | 1024 | -0.0% | [-1.3%, +1.3%] | 1.0000 |
| `random_like_gmm` | 2048 | -0.0% | [-0.0%, -0.0%] | 1.0000 |
