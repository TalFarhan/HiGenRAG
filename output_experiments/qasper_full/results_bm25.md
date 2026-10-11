# QASPER evidence-level chunking comparison

- papers: 281, questions: 888 (dev split, seed 42)
- retrieval: Okapi BM25 over chunk text, within the question's own paper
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
| `fixed_512` | 0.0% + | 0.1% + | 30.6% + | 50.7% + |
| `gmm_global` | 7.0% * + | 16.4% * + | 35.4% * + | 61.1% * |
| `fixed_128` | 14.4% * | 24.4% * | 39.9% * | 64.1% * |
| `random_like_gmm_global` | 7.1% * + | 16.8% * + | 34.5% + | 61.1% * |
| `gmm_global_min256` | 0.0% + | 0.8% + | 25.7% * + | 51.9% + |
| `fixed_256` | 0.1% + | 21.8% * | 37.6% * | 59.3% * + |
| `llm_boundary` | 7.9% * + | 19.8% * + | 39.1% * | 62.8% * |
| `gmm_local` | 3.6% * + | 9.5% * + | 32.0% + | 54.7% * + |
| `random_like_gmm_local` | 2.3% * + | 8.3% * + | 24.4% * + | 49.2% + |
| `llm_boundary_min256` | 0.0% + | 0.9% * + | 27.3% * + | 52.4% + |
| `gmm_local_min256` | 0.0% + | 0.6% + | 27.3% * + | 50.6% + |

## Equal token budget - evidence recall

| method | para_recall@B128 | para_recall@B256 | para_recall@B512 | para_recall@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.1% + | 23.7% + | 40.3% + |
| `gmm_global` | 9.1% * | 17.0% * | 29.8% * | 48.7% * |
| `fixed_128` | 9.7% * | 17.2% * | 28.6% * | 47.9% * |
| `random_like_gmm_global` | 8.7% * | 17.2% * | 29.4% * | 48.7% * |
| `gmm_global_min256` | 0.0% + | 0.6% + | 18.6% * + | 40.2% + |
| `fixed_256` | 0.1% + | 15.7% * | 27.9% * | 45.6% * + |
| `llm_boundary` | 7.1% * + | 15.9% * | 29.9% * | 48.2% * |
| `gmm_local` | 2.7% * + | 7.1% * + | 25.1% + | 43.7% * + |
| `random_like_gmm_local` | 2.5% * + | 7.1% * + | 18.5% * + | 38.6% + |
| `llm_boundary_min256` | 0.0% + | 0.7% * + | 20.5% * + | 41.7% + |
| `gmm_local_min256` | 0.0% + | 0.5% + | 21.5% * + | 40.3% + |

## Equal token budget - highlighted sentence hit

| method | sent_hit@B128 | sent_hit@B256 | sent_hit@B512 | sent_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.1% + | 29.2% + | 48.1% + |
| `gmm_global` | 18.6% * + | 30.6% * + | 46.9% * + | 65.7% * + |
| `fixed_128` | 13.0% * | 22.9% * | 37.8% * | 59.5% * |
| `random_like_gmm_global` | 18.0% * + | 31.3% * + | 45.5% * + | 64.6% * + |
| `gmm_global_min256` | 0.0% + | 0.8% + | 24.3% * + | 51.4% + |
| `fixed_256` | 0.0% + | 20.3% * | 35.1% * | 55.6% * + |
| `llm_boundary` | 12.5% * | 27.2% * + | 45.1% * + | 65.7% * + |
| `gmm_local` | 5.2% * + | 12.0% * + | 35.8% * | 55.5% * + |
| `random_like_gmm_local` | 4.4% * + | 11.5% * + | 26.6% + | 49.3% + |
| `llm_boundary_min256` | 0.0% + | 0.9% * + | 27.1% + | 52.2% * + |
| `gmm_local_min256` | 0.0% + | 0.6% + | 28.3% + | 50.3% + |

## Top-k chunks (cost differs per method)

| method | para_hit@1 | para_hit@3 | para_hit@5 | sent_hit@1 | sent_hit@3 | sent_hit@5 | tokens@1 | tokens@3 | tokens@5 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_512` | 34.0% + | 67.9% + | 84.6% + | 32.1% + | 65.3% + | 81.7% + | 497 | 1488 | 2457 |
| `gmm_global` | 1.6% * + | 6.1% * + | 11.3% * + | 6.2% * + | 16.7% * + | 24.8% * + | 30 | 93 | 160 |
| `fixed_128` | 16.4% * | 33.4% * | 49.2% * | 15.3% * | 31.8% * | 46.7% * | 127 | 382 | 635 |
| `random_like_gmm_global` | 2.0% * + | 6.6% * + | 12.6% * + | 6.3% * + | 17.2% * + | 24.7% * + | 29 | 92 | 159 |
| `gmm_global_min256` | 25.6% * + | 52.4% * + | 71.4% * + | 24.2% * + | 51.7% * + | 69.2% * + | 286 | 867 | 1443 |
| `fixed_256` | 24.4% * + | 51.5% * + | 68.7% * + | 22.7% * + | 47.5% * + | 65.5% * + | 252 | 756 | 1259 |
| `llm_boundary` | 8.7% * + | 22.6% * + | 34.6% * + | 12.2% * + | 29.2% * | 41.2% * + | 79 | 247 | 417 |
| `gmm_local` | 19.0% * | 47.3% * + | 63.1% * + | 20.6% * + | 49.8% * + | 64.8% * + | 282 | 867 | 1431 |
| `random_like_gmm_local` | 18.1% * | 43.6% * + | 61.4% * + | 19.0% * + | 45.1% * + | 63.1% * + | 285 | 876 | 1461 |
| `llm_boundary_min256` | 27.0% * + | 55.2% * + | 73.9% * + | 26.8% * + | 54.9% * + | 73.5% * + | 310 | 939 | 1555 |
| `gmm_local_min256` | 27.1% * + | 63.1% * + | 81.3% * + | 28.2% * + | 61.6% * + | 80.8% + | 411 | 1229 | 2021 |

