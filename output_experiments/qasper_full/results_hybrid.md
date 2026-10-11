# QASPER evidence-level chunking comparison

- papers: 281, questions: 888 (dev split, seed 42)
- retrieval: RRF 1:1 of dense (all-mpnet-base-v2) and BM25, within the question's own paper
- `*` = significant vs `fixed_512`, `+` = significant vs `fixed_128` (paired randomization test, p < 0.05)
- `para_hit`: a gold evidence paragraph >= 50% covered; `para_recall`: share of gold evidence text covered; `sent_hit`: a highlighted sentence >= 90% covered
- `@k`: top-k chunks; `@B`: chunks in rank order while total tokens <= B

## Chunk statistics

| method | chunks | per paper | avg tokens | median tokens | unlocated |
|---|---|---|---|---|---|
| `fixed_512` | 3071 | 10.9 | 491 | 512 | 0 |
| `gmm_global` | 41714 | 148.4 | 33 | 27 | 7 |
| `fixed_128` | 11982 | 42.6 | 127 | 128 | 0 |
| `random_like_gmm_global` | 41712 | 148.4 | 33 | 27 | 9 |
| `gmm_global_min256` | 4775 | 17.0 | 286 | 274 | 0 |
| `fixed_256` | 6040 | 21.5 | 251 | 256 | 0 |
| `llm_boundary` | 18391 | 65.4 | 74 | 59 | 2 |
| `gmm_local` | 12568 | 44.7 | 109 | 45 | 6 |
| `random_like_gmm_local` | 12567 | 44.7 | 109 | 45 | 3 |
| `llm_boundary_min256` | 4444 | 15.8 | 308 | 285 | 1 |
| `gmm_local_min256` | 3621 | 12.9 | 378 | 358 | 0 |

## Equal token budget - paragraph hit

| method | para_hit@B128 | para_hit@B256 | para_hit@B512 | para_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.2% + | 32.0% + | 52.7% + |
| `gmm_global` | 10.0% * + | 21.2% * + | 37.8% * + | 62.6% * + |
| `fixed_128` | 19.3% * | 31.2% * | 47.1% * | 66.7% * |
| `random_like_gmm_global` | 10.1% * + | 19.4% * + | 37.3% * + | 64.8% * |
| `gmm_global_min256` | 0.0% + | 1.0% + | 30.2% + | 56.8% * + |
| `fixed_256` | 0.0% + | 27.0% * + | 43.5% * + | 63.2% * + |
| `llm_boundary` | 9.6% * + | 24.4% * + | 41.0% * + | 64.6% * |
| `gmm_local` | 4.2% * + | 10.0% * + | 36.1% * + | 57.9% * + |
| `random_like_gmm_local` | 3.0% * + | 9.2% * + | 29.8% + | 55.1% + |
| `llm_boundary_min256` | 0.0% + | 0.8% + | 31.3% + | 60.1% * + |
| `gmm_local_min256` | 0.0% + | 0.6% + | 33.2% + | 53.9% + |

## Equal token budget - evidence recall

| method | para_recall@B128 | para_recall@B256 | para_recall@B512 | para_recall@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.1% + | 24.4% + | 41.7% + |
| `gmm_global` | 11.1% * | 19.3% * | 32.0% * | 49.8% * |
| `fixed_128` | 12.2% * | 20.2% * | 32.8% * | 50.2% * |
| `random_like_gmm_global` | 10.9% * | 18.6% * + | 31.1% * | 50.4% * |
| `gmm_global_min256` | 0.0% + | 0.8% * + | 22.1% + | 44.9% * + |
| `fixed_256` | 0.0% + | 19.4% * | 32.2% * | 49.1% * |
| `llm_boundary` | 8.6% * + | 18.6% * | 31.6% * | 49.8% * |
| `gmm_local` | 3.2% * + | 7.6% * + | 27.2% * + | 46.1% * + |
| `random_like_gmm_local` | 3.0% * + | 7.5% * + | 22.2% + | 42.4% + |
| `llm_boundary_min256` | 0.0% + | 0.6% * + | 23.2% + | 47.8% * + |
| `gmm_local_min256` | 0.0% + | 0.5% + | 25.3% + | 43.4% + |

## Equal token budget - highlighted sentence hit

| method | sent_hit@B128 | sent_hit@B256 | sent_hit@B512 | sent_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.2% + | 29.7% + | 49.8% + |
| `gmm_global` | 21.8% * + | 34.1% * + | 49.5% * + | 67.0% * + |
| `fixed_128` | 16.2% * | 26.7% * | 42.2% * | 61.8% * |
| `random_like_gmm_global` | 21.2% * + | 32.6% * + | 47.6% * + | 66.7% * + |
| `gmm_global_min256` | 0.0% + | 1.3% * + | 28.6% + | 56.3% * + |
| `fixed_256` | 0.0% + | 25.5% * | 40.6% * | 59.7% * |
| `llm_boundary` | 14.7% * | 30.7% * + | 48.5% * + | 67.5% * + |
| `gmm_local` | 5.4% * + | 11.6% * + | 36.4% * + | 56.3% * + |
| `random_like_gmm_local` | 5.2% * + | 12.3% * + | 31.4% + | 53.7% * + |
| `llm_boundary_min256` | 0.0% + | 0.8% + | 29.7% + | 59.7% * |
| `gmm_local_min256` | 0.0% + | 0.7% + | 32.5% + | 52.5% + |

## Top-k chunks (cost differs per method)

| method | para_hit@1 | para_hit@3 | para_hit@5 | sent_hit@1 | sent_hit@3 | sent_hit@5 | tokens@1 | tokens@3 | tokens@5 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_512` | 34.9% + | 70.9% + | 85.6% + | 32.5% + | 67.3% + | 82.2% + | 497 | 1488 | 2456 |
| `gmm_global` | 2.4% * + | 8.6% * + | 15.7% * + | 6.9% * + | 18.8% * + | 27.6% * + | 28 | 92 | 162 |
| `fixed_128` | 21.3% * | 41.3% * | 54.6% * | 17.9% * | 36.2% * | 49.8% * | 127 | 382 | 635 |
| `random_like_gmm_global` | 2.1% * + | 8.2% * + | 14.4% * + | 7.2% * + | 18.8% * + | 26.9% * + | 27 | 91 | 161 |
| `gmm_global_min256` | 30.2% * + | 57.1% * + | 73.8% * + | 28.6% * + | 56.4% * + | 72.2% * + | 284 | 858 | 1436 |
| `fixed_256` | 29.8% * + | 56.9% * + | 71.3% * + | 27.5% * + | 53.9% * + | 67.7% * + | 253 | 756 | 1259 |
| `llm_boundary` | 9.0% * + | 25.1% * + | 37.4% * + | 13.2% * + | 31.4% * + | 44.3% * + | 70 | 226 | 394 |
| `gmm_local` | 21.7% * | 48.9% * + | 63.1% * + | 22.7% * + | 49.7% * + | 63.9% * + | 278 | 853 | 1416 |
| `random_like_gmm_local` | 21.3% * | 47.6% * + | 62.8% * + | 23.1% * + | 48.4% * + | 63.8% * + | 276 | 853 | 1421 |
| `llm_boundary_min256` | 31.2% * + | 61.6% * + | 76.4% * + | 29.5% + | 61.2% * + | 75.6% * + | 307 | 927 | 1546 |
| `gmm_local_min256` | 33.1% + | 65.0% * + | 81.9% * + | 32.3% + | 63.9% * + | 81.2% + | 410 | 1224 | 2020 |

