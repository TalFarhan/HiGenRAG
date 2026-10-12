# Size-matched controls under equal token budget - fiqa

- claims: 648, random-control seed: 42
- `budget_hit@B`: chunks taken in rank order while total tokens <= B; hit if a ground-truth document is among them.
- `*` = significant vs `fixed_token`, `†` = significant vs `semantic_gmm_multi` (paired randomization, p < 0.05).

## Chunk sizes

| method | chunks | mean tokens | median tokens |
|---|---|---|---|
| `fixed_token` | 1,850 | 214 | 174 |
| `semantic_gmm_multi` | 13,169 | 29 | 22 |
| `fixed_128` | 4,053 | 103 | 128 |
| `random_like_gmm` | 13,169 | 29 | 23 |

## Parity of in-memory search with the indexed (Qdrant) rankings

Share of claims whose metric value is identical.


## Retriever: `dense`

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 54.2% † | 85.6% † | 90.7% † | 94.0% |
| `fixed_128` | 82.9% * | 88.9% * | 92.3% † | 95.1% |
| `llm_boundary` | 85.0% * | 88.9% * | 92.7% | 95.8% |
| `semantic_gmm_multi` | 83.6% * | 90.3% * | 94.3% * | 95.7% |
| `random_like_gmm` | 84.0% * | 89.2% * | 93.8% * | 95.7% |
| `semantic_gmm_local_multi` | 61.0% * † | 86.6% † | 91.0% † | 95.7% * |
| `semantic_gmm_entities` | 83.6% * | 90.3% * | 94.3% * | 95.7% |
| `semantic_gmm_local_multi_forced` | 61.0% * † | 86.6% † | 91.0% † | 95.7% * |
| `semantic_gmm_multi_forced` | 83.6% * | 90.3% * | 94.3% * | 95.7% |
| `semantic_gmm_multi_min256` | 54.2% † | 85.2% † | 90.9% † | 94.0% |
| `llm_boundary_min256` | 54.2% † | 85.2% † | 90.7% † | 94.0% |

### `semantic_gmm_multi` minus control (dense)

| control | budget | GMM - control | 95% CI | p |
|---|---|---|---|---|
| `fixed_128` | 256 | +0.8% | [-1.9%, +3.4%] | 0.6308 |
| `fixed_128` | 512 | +1.4% | [-0.8%, +3.5%] | 0.2709 |
| `fixed_128` | 1024 | +2.0% | [+0.2%, +3.9%] | 0.0376 |
| `fixed_128` | 2048 | +0.6% | [-0.8%, +2.0%] | 0.5170 |
| `random_like_gmm` | 256 | -0.3% | [-2.3%, +1.7%] | 0.8751 |
| `random_like_gmm` | 512 | +1.1% | [-0.3%, +2.6%] | 0.2129 |
| `random_like_gmm` | 1024 | +0.5% | [-0.6%, +1.7%] | 0.5995 |
| `random_like_gmm` | 2048 | -0.0% | [-0.9%, +0.9%] | 1.0000 |

## Retriever: `hybrid_bm25`

| method | budget_hit@256 | budget_hit@512 | budget_hit@1024 | budget_hit@2048 |
|---|---|---|---|---|
| `fixed_token` | 42.4% † | 72.7% † | 82.1% † | 88.0% † |
| `fixed_128` | 72.7% * † | 80.1% * † | 89.2% * † | 94.0% * † |
| `llm_boundary` | 76.2% * † | 86.9% * † | 92.6% * | 95.5% * |
| `semantic_gmm_multi` | 81.2% * | 89.8% * | 94.0% * | 96.0% * |
| `random_like_gmm` | 81.6% * | 89.0% * | 93.4% * | 95.5% * |
| `semantic_gmm_local_multi` | 54.5% * † | 79.0% * † | 88.4% * † | 93.5% * † |
| `semantic_gmm_entities` | 81.2% * | 89.8% * | 94.0% * | 96.0% * |
| `semantic_gmm_local_multi_forced` | 54.5% * † | 79.0% * † | 88.4% * † | 93.5% * † |
| `semantic_gmm_multi_forced` | 81.2% * | 89.8% * | 94.0% * | 96.0% * |
| `semantic_gmm_multi_min256` | 42.9% † | 73.5% † | 82.9% † | 88.7% † |
| `llm_boundary_min256` | 43.1% † | 73.3% † | 82.7% † | 89.0% † |

### `semantic_gmm_multi` minus control (hybrid_bm25)

| control | budget | GMM - control | 95% CI | p |
|---|---|---|---|---|
| `fixed_128` | 256 | +8.5% | [+5.4%, +11.6%] | 0.0000 |
| `fixed_128` | 512 | +9.7% | [+6.9%, +12.5%] | 0.0000 |
| `fixed_128` | 1024 | +4.8% | [+2.8%, +6.8%] | 0.0000 |
| `fixed_128` | 2048 | +2.0% | [+0.5%, +3.7%] | 0.0244 |
| `random_like_gmm` | 256 | -0.5% | [-2.6%, +1.7%] | 0.7735 |
| `random_like_gmm` | 512 | +0.8% | [-0.8%, +2.5%] | 0.4384 |
| `random_like_gmm` | 1024 | +0.6% | [-0.5%, +1.9%] | 0.4261 |
| `random_like_gmm` | 2048 | +0.5% | [-0.2%, +1.2%] | 0.3614 |
