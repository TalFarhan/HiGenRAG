# QASPER evidence-level chunking comparison

- papers: 60, questions: 170 (dev split, seed 42)
- retrieval: Okapi BM25 over chunk text, within the question's own paper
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
| `fixed_512` | 0.0% + | 0.0% + | 24.7% + | 42.9% + |
| `gmm_global` | 4.7% * + | 13.5% * + | 29.4% | 61.2% * |
| `fixed_128` | 13.5% * | 24.1% * | 36.5% * | 61.8% * |
| `random_like_gmm_global` | 4.1% * + | 15.3% * + | 32.9% | 59.4% * |
| `gmm_global_min256` | 0.0% + | 0.0% + | 21.2% + | 44.1% + |
| `fixed_256` | 0.0% + | 21.8% * | 34.1% * | 56.5% * |
| `llm_boundary` | 5.3% * + | 14.1% * + | 37.1% * | 60.0% * |
| `gmm_local` | 2.9% + | 7.6% * + | 24.7% + | 50.6% + |
| `random_like_gmm_local` | 2.4% + | 6.5% * + | 20.6% + | 48.2% + |
| `llm_boundary_min256` | 0.0% + | 1.2% + | 22.4% + | 50.6% + |
| `gmm_local_min256` | 0.0% + | 0.0% + | 21.8% + | 41.8% + |

## Equal token budget - evidence recall

| method | para_recall@B128 | para_recall@B256 | para_recall@B512 | para_recall@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.0% + | 17.6% + | 30.4% + |
| `gmm_global` | 6.7% * | 15.1% * | 24.9% * | 44.8% * |
| `fixed_128` | 9.1% * | 16.5% * | 25.9% * | 43.2% * |
| `random_like_gmm_global` | 6.5% * | 14.5% * | 27.5% * | 43.6% * |
| `gmm_global_min256` | 0.0% + | 0.0% + | 14.7% + | 32.1% + |
| `fixed_256` | 0.0% + | 14.7% * | 23.8% * | 40.9% * |
| `llm_boundary` | 5.2% * + | 12.4% * + | 27.9% * | 42.4% * |
| `gmm_local` | 1.8% * + | 5.1% * + | 17.8% + | 36.9% * + |
| `random_like_gmm_local` | 2.5% * + | 5.6% * + | 12.8% + | 35.5% + |
| `llm_boundary_min256` | 0.0% + | 0.2% + | 16.6% + | 36.8% * + |
| `gmm_local_min256` | 0.0% + | 0.0% + | 14.4% + | 31.5% + |

## Equal token budget - highlighted sentence hit

| method | sent_hit@B128 | sent_hit@B256 | sent_hit@B512 | sent_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.0% + | 24.7% + | 39.8% + |
| `gmm_global` | 14.5% * | 28.9% * | 42.8% * | 65.7% * |
| `fixed_128` | 13.9% * | 24.7% * | 38.0% * | 60.2% * |
| `random_like_gmm_global` | 12.0% * | 30.1% * | 43.4% * | 63.9% * |
| `gmm_global_min256` | 0.0% + | 0.0% + | 22.9% + | 47.0% + |
| `fixed_256` | 0.0% + | 19.9% * | 31.9% | 54.8% * |
| `llm_boundary` | 9.0% * | 24.1% * | 46.4% * + | 63.9% * |
| `gmm_local` | 3.0% + | 10.2% * + | 30.1% | 50.0% * + |
| `random_like_gmm_local` | 7.2% * + | 11.4% * + | 24.1% + | 51.2% * + |
| `llm_boundary_min256` | 0.0% + | 0.6% + | 21.7% + | 50.0% * + |
| `gmm_local_min256` | 0.0% + | 0.0% + | 21.7% + | 44.0% + |

## Top-k chunks (cost differs per method)

| method | para_hit@1 | para_hit@3 | para_hit@5 | sent_hit@1 | sent_hit@3 | sent_hit@5 | tokens@1 | tokens@3 | tokens@5 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_512` | 30.0% + | 61.2% + | 80.0% + | 28.9% + | 58.4% + | 77.1% + | 500 | 1483 | 2473 |
| `gmm_global` | 2.9% * + | 7.1% * + | 13.5% * + | 5.4% * + | 17.5% * + | 25.9% * + | 34 | 115 | 197 |
| `fixed_128` | 15.9% * | 31.2% * | 44.7% * | 17.5% * | 30.7% * | 46.4% * | 128 | 382 | 636 |
| `random_like_gmm_global` | 2.4% * + | 4.7% * + | 11.2% * + | 5.4% * + | 16.3% * + | 26.5% * + | 36 | 110 | 185 |
| `gmm_global_min256` | 21.2% * | 44.1% * + | 59.4% * + | 22.9% | 47.6% * + | 60.8% * + | 295 | 894 | 1488 |
| `fixed_256` | 22.9% * + | 47.6% * + | 62.9% * + | 21.1% * | 44.6% * + | 63.9% * + | 255 | 759 | 1262 |
| `llm_boundary` | 7.6% * + | 17.1% * + | 32.9% * + | 9.0% * + | 27.1% * | 42.8% * | 88 | 261 | 438 |
| `gmm_local` | 15.9% * | 39.4% * | 57.6% * + | 15.1% * | 42.2% * + | 60.2% * + | 275 | 823 | 1372 |
| `random_like_gmm_local` | 17.1% * | 38.8% * | 57.1% * + | 19.9% * | 42.2% * + | 58.4% * + | 268 | 839 | 1408 |
| `llm_boundary_min256` | 22.4% * | 53.5% + | 67.6% * + | 21.7% * | 52.4% + | 66.9% * + | 307 | 925 | 1546 |
| `gmm_local_min256` | 21.8% * | 55.9% + | 79.4% + | 21.7% * | 57.2% + | 79.5% + | 408 | 1226 | 2031 |

