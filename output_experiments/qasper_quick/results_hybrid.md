# QASPER evidence-level chunking comparison

- papers: 60, questions: 170 (dev split, seed 42)
- retrieval: RRF 1:1 of dense (all-mpnet-base-v2) and BM25, within the question's own paper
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
| `fixed_512` | 0.0% + | 0.0% + | 28.2% + | 48.2% + |
| `gmm_global` | 8.2% * + | 16.5% * + | 35.3% + | 62.9% * |
| `fixed_128` | 16.5% * | 28.2% * | 45.9% * | 62.9% * |
| `random_like_gmm_global` | 9.4% * + | 18.8% * + | 37.6% * | 62.9% * |
| `gmm_global_min256` | 0.0% + | 0.6% + | 29.4% + | 49.4% + |
| `fixed_256` | 0.0% + | 26.5% * | 38.2% * | 61.8% * |
| `llm_boundary` | 8.2% * + | 20.6% * + | 35.9% + | 61.2% * |
| `gmm_local` | 5.3% * + | 9.4% * + | 36.5% * + | 58.2% * |
| `random_like_gmm_local` | 4.7% * + | 8.8% * + | 26.5% + | 55.9% |
| `llm_boundary_min256` | 0.0% + | 1.2% + | 32.4% + | 54.1% + |
| `gmm_local_min256` | 0.0% + | 1.2% + | 32.4% + | 52.9% + |

## Equal token budget - evidence recall

| method | para_recall@B128 | para_recall@B256 | para_recall@B512 | para_recall@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.0% + | 21.3% + | 35.6% + |
| `gmm_global` | 8.2% * | 14.7% * | 27.7% * | 45.5% * |
| `fixed_128` | 10.9% * | 16.9% * | 28.9% * | 44.9% * |
| `random_like_gmm_global` | 9.8% * | 17.1% * | 28.7% * | 46.0% * |
| `gmm_global_min256` | 0.0% + | 0.4% + | 20.7% + | 36.3% + |
| `fixed_256` | 0.0% + | 17.6% * | 27.0% * | 42.7% * |
| `llm_boundary` | 8.0% * | 16.6% * | 27.8% * | 43.7% * |
| `gmm_local` | 3.4% * + | 6.5% * + | 23.5% + | 42.7% * |
| `random_like_gmm_local` | 3.2% * + | 6.0% * + | 17.3% + | 40.8% |
| `llm_boundary_min256` | 0.0% + | 0.2% + | 22.0% + | 38.9% + |
| `gmm_local_min256` | 0.0% + | 0.5% + | 22.2% + | 39.5% |

## Equal token budget - highlighted sentence hit

| method | sent_hit@B128 | sent_hit@B256 | sent_hit@B512 | sent_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.0% + | 27.7% + | 47.6% + |
| `gmm_global` | 18.1% * | 27.1% * | 49.4% * | 66.9% * |
| `fixed_128` | 18.7% * | 25.9% * | 43.4% * | 60.8% * |
| `random_like_gmm_global` | 19.9% * | 32.5% * | 48.8% * | 67.5% * |
| `gmm_global_min256` | 0.0% + | 0.6% + | 28.9% + | 49.4% + |
| `fixed_256` | 0.0% + | 24.7% * | 35.5% * + | 62.0% * |
| `llm_boundary` | 12.7% * | 27.1% * | 47.0% * | 66.3% * |
| `gmm_local` | 6.6% * + | 11.4% * + | 34.3% + | 56.0% * |
| `random_like_gmm_local` | 7.2% * + | 11.4% * + | 28.9% + | 55.4% |
| `llm_boundary_min256` | 0.0% + | 0.6% + | 30.1% + | 54.2% |
| `gmm_local_min256` | 0.0% + | 1.2% + | 30.1% + | 53.6% |

## Top-k chunks (cost differs per method)

| method | para_hit@1 | para_hit@3 | para_hit@5 | sent_hit@1 | sent_hit@3 | sent_hit@5 | tokens@1 | tokens@3 | tokens@5 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_512` | 32.9% + | 68.8% + | 82.9% + | 31.9% + | 68.7% + | 81.3% + | 500 | 1480 | 2473 |
| `gmm_global` | 2.4% * + | 8.8% * + | 17.1% * + | 7.2% * + | 18.1% * + | 28.3% * + | 33 | 117 | 208 |
| `fixed_128` | 18.8% * | 40.0% * | 52.4% * | 21.7% * | 38.6% * | 50.6% * | 127 | 382 | 635 |
| `random_like_gmm_global` | 2.4% * + | 10.0% * + | 14.7% * + | 9.6% * + | 19.9% * + | 27.1% * + | 31 | 108 | 190 |
| `gmm_global_min256` | 29.4% + | 51.8% * + | 68.2% * + | 28.3% | 51.8% * + | 66.9% * + | 296 | 891 | 1481 |
| `fixed_256` | 29.4% + | 50.6% * + | 70.0% * + | 26.5% | 51.2% * + | 69.9% * + | 254 | 756 | 1262 |
| `llm_boundary` | 8.8% * + | 21.2% * + | 31.2% * + | 11.4% * + | 29.5% * + | 45.2% * | 73 | 242 | 425 |
| `gmm_local` | 21.2% * | 41.8% * | 58.2% * | 21.1% * | 44.6% * | 59.6% * | 256 | 804 | 1363 |
| `random_like_gmm_local` | 23.5% * | 43.5% * | 58.8% * | 22.9% * | 45.8% * | 60.8% * + | 262 | 803 | 1374 |
| `llm_boundary_min256` | 32.4% + | 55.3% * + | 71.2% * + | 30.1% + | 56.0% * + | 69.9% * + | 301 | 922 | 1544 |
| `gmm_local_min256` | 32.4% + | 61.2% * + | 78.8% + | 30.1% + | 62.0% + | 80.1% + | 404 | 1227 | 2031 |

