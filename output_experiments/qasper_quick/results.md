# QASPER evidence-level chunking comparison

- papers: 60, questions: 170 (dev split, seed 42)
- retrieval: dense (all-mpnet-base-v2), within the question's own paper
- `*` = significant vs `fixed_512`, `+` = significant vs `fixed_128` (paired randomization test, p < 0.05)
- `para_hit`: a gold evidence paragraph >= 50% covered; `para_recall`: share of gold evidence text covered; `sent_hit`: a highlighted sentence >= 90% covered
- `@k`: top-k chunks; `@B`: chunks in rank order while total tokens <= B

## Chunk statistics

| method | chunks | per paper | avg tokens | median tokens | unlocated |
|---|---|---|---|---|---|
| `fixed_512` | 667 | 11.1 | 490 | 512 | 0 |
| `gmm_global` | 7472 | 124.5 | 40 | 29 | 0 |
| `fixed_128` | 2594 | 43.2 | 127 | 128 | 0 |
| `random_like_gmm_global` | 7470 | 124.5 | 40 | 30 | 0 |
| `gmm_global_min256` | 1002 | 16.7 | 296 | 279 | 0 |
| `fixed_256` | 1305 | 21.8 | 252 | 256 | 0 |
| `llm_boundary` | 3734 | 62.2 | 79 | 62 | 1 |
| `gmm_local` | 2470 | 41.2 | 120 | 50 | 0 |
| `random_like_gmm_local` | 2470 | 41.2 | 120 | 49 | 0 |
| `llm_boundary_min256` | 964 | 16.1 | 307 | 287 | 1 |
| `gmm_local_min256` | 774 | 12.9 | 383 | 372 | 0 |

## Equal token budget - paragraph hit

| method | para_hit@B128 | para_hit@B256 | para_hit@B512 | para_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.6% + | 25.3% + | 41.2% + |
| `gmm_global` | 7.1% * + | 20.0% * | 35.9% * | 58.2% * |
| `fixed_128` | 15.9% * | 25.3% * | 38.2% * | 58.2% * |
| `random_like_gmm_global` | 6.5% * + | 21.2% * | 35.3% * | 59.4% * |
| `gmm_global_min256` | 0.0% + | 0.6% + | 23.5% + | 48.8% + |
| `fixed_256` | 0.0% + | 15.9% * + | 30.6% | 49.4% * + |
| `llm_boundary` | 10.0% * | 21.2% * | 34.7% * | 54.1% * |
| `gmm_local` | 5.9% * + | 8.8% * + | 32.4% | 51.8% * |
| `random_like_gmm_local` | 2.9% + | 7.6% * + | 30.6% | 54.1% * |
| `llm_boundary_min256` | 0.0% + | 0.6% + | 18.8% + | 48.2% + |
| `gmm_local_min256` | 0.0% + | 0.6% + | 29.4% + | 46.5% + |

## Equal token budget - evidence recall

| method | para_recall@B128 | para_recall@B256 | para_recall@B512 | para_recall@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.8% + | 17.9% + | 31.5% + |
| `gmm_global` | 9.6% * | 16.3% * | 26.8% * | 43.2% * |
| `fixed_128` | 8.8% * | 15.4% * | 24.9% * | 40.9% * |
| `random_like_gmm_global` | 10.7% * | 17.8% * | 29.2% * | 46.7% * + |
| `gmm_global_min256` | 0.0% + | 0.5% + | 14.4% + | 35.8% |
| `fixed_256` | 0.0% + | 10.3% * + | 19.1% + | 35.4% + |
| `llm_boundary` | 8.4% * | 17.6% * | 26.1% * | 42.5% * |
| `gmm_local` | 5.2% * + | 7.3% * + | 23.1% | 39.4% * |
| `random_like_gmm_local` | 4.4% * + | 6.4% * + | 20.5% | 41.7% * |
| `llm_boundary_min256` | 0.0% + | 0.3% + | 13.1% + | 37.1% |
| `gmm_local_min256` | 0.0% + | 0.3% + | 20.6% | 36.1% |

## Equal token budget - highlighted sentence hit

| method | sent_hit@B128 | sent_hit@B256 | sent_hit@B512 | sent_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 1.2% + | 23.5% + | 41.0% |
| `gmm_global` | 16.3% * | 27.1% * | 39.2% * | 60.8% * + |
| `fixed_128` | 15.1% * | 25.3% * | 34.9% * | 50.0% |
| `random_like_gmm_global` | 16.9% * | 28.9% * | 43.4% * | 65.7% * + |
| `gmm_global_min256` | 0.0% + | 0.6% + | 21.1% + | 46.4% |
| `fixed_256` | 0.0% + | 14.5% * + | 28.3% | 48.2% |
| `llm_boundary` | 13.3% * | 27.1% * | 39.2% * | 56.6% * |
| `gmm_local` | 7.8% * + | 10.2% * + | 31.9% | 51.2% * |
| `random_like_gmm_local` | 5.4% * + | 9.0% * + | 27.1% | 54.8% * |
| `llm_boundary_min256` | 0.0% + | 0.0% + | 17.5% + | 47.0% |
| `gmm_local_min256` | 0.0% + | 0.6% + | 27.1% | 45.8% |

## Top-k chunks (cost differs per method)

| method | para_hit@1 | para_hit@3 | para_hit@5 | sent_hit@1 | sent_hit@3 | sent_hit@5 | tokens@1 | tokens@3 | tokens@5 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_512` | 29.4% + | 61.2% + | 76.5% + | 27.7% + | 60.2% + | 73.5% + | 493 | 1490 | 2461 |
| `gmm_global` | 1.8% * + | 7.6% * + | 15.3% * + | 6.6% * + | 16.9% * + | 23.5% * + | 29 | 94 | 171 |
| `fixed_128` | 17.1% * | 32.4% * | 46.5% * | 17.5% * | 31.3% * | 41.0% * | 125 | 376 | 630 |
| `random_like_gmm_global` | 1.8% * + | 7.6% * + | 15.3% * + | 7.8% * + | 15.1% * + | 22.9% * + | 29 | 92 | 165 |
| `gmm_global_min256` | 23.5% | 50.0% * + | 65.3% * + | 21.1% | 47.6% * + | 62.7% * + | 291 | 879 | 1462 |
| `fixed_256` | 18.2% * | 44.1% * + | 58.8% * + | 16.3% * | 42.2% * + | 57.2% * + | 249 | 758 | 1264 |
| `llm_boundary` | 6.5% * + | 16.5% * + | 26.5% * + | 11.4% * | 23.5% * | 30.1% * + | 64 | 191 | 338 |
| `gmm_local` | 18.2% * | 38.2% * | 51.2% * | 19.9% | 39.8% * | 51.2% * + | 246 | 757 | 1277 |
| `random_like_gmm_local` | 17.1% * | 40.0% * | 49.4% * | 17.5% * | 39.2% * | 53.6% * + | 227 | 743 | 1260 |
| `llm_boundary_min256` | 18.8% * | 49.4% * + | 67.6% * + | 17.5% * | 48.2% * + | 63.9% * + | 298 | 907 | 1514 |
| `gmm_local_min256` | 29.4% + | 57.1% + | 74.7% + | 27.1% + | 56.6% + | 72.9% + | 407 | 1213 | 2016 |

