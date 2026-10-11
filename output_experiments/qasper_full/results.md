# QASPER evidence-level chunking comparison

- papers: 281, questions: 888 (dev split, seed 42)
- retrieval: dense (all-mpnet-base-v2), within the question's own paper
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
| `fixed_512` | 0.1% + | 0.2% + | 29.5% + | 46.3% + |
| `gmm_global` | 8.8% * + | 20.7% * + | 37.5% * | 61.5% * |
| `fixed_128` | 14.9% * | 25.6% * | 40.4% * | 60.2% * |
| `random_like_gmm_global` | 9.3% * + | 22.1% * + | 38.3% * | 61.9% * |
| `gmm_global_min256` | 0.0% + | 0.8% + | 24.9% * + | 51.6% * + |
| `fixed_256` | 0.0% + | 20.2% * + | 36.6% * + | 54.4% * + |
| `llm_boundary` | 10.2% * + | 23.1% * | 39.6% * | 60.7% * |
| `gmm_local` | 4.4% * + | 8.6% * + | 30.4% + | 50.5% * + |
| `random_like_gmm_local` | 3.4% * + | 8.9% * + | 26.2% + | 50.5% * + |
| `llm_boundary_min256` | 0.0% + | 0.8% + | 27.7% + | 53.5% * + |
| `gmm_local_min256` | 0.0% + | 0.5% + | 28.0% + | 47.5% + |

## Equal token budget - evidence recall

| method | para_recall@B128 | para_recall@B256 | para_recall@B512 | para_recall@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.1% + | 0.2% + | 22.3% + | 35.8% + |
| `gmm_global` | 11.4% * + | 20.1% * + | 32.1% * + | 49.2% * + |
| `fixed_128` | 9.7% * | 16.8% * | 28.4% * | 45.4% * |
| `random_like_gmm_global` | 11.4% * + | 20.2% * + | 31.6% * + | 49.2% * + |
| `gmm_global_min256` | 0.0% + | 0.3% + | 16.9% * + | 39.7% * + |
| `fixed_256` | 0.0% + | 13.7% * + | 26.0% * + | 42.5% * + |
| `llm_boundary` | 9.3% * | 18.2% * | 30.6% * + | 48.3% * + |
| `gmm_local` | 3.9% * + | 7.4% * + | 23.4% + | 40.5% * + |
| `random_like_gmm_local` | 3.4% * + | 7.2% * + | 19.5% * + | 39.5% * + |
| `llm_boundary_min256` | 0.0% + | 0.5% + | 19.5% * + | 42.6% * + |
| `gmm_local_min256` | 0.0% + | 0.3% + | 20.9% + | 38.0% + |

## Equal token budget - highlighted sentence hit

| method | sent_hit@B128 | sent_hit@B256 | sent_hit@B512 | sent_hit@B1024 |
|---|---|---|---|---|
| `fixed_512` | 0.0% + | 0.2% + | 26.8% + | 42.9% + |
| `gmm_global` | 20.3% * + | 32.0% * + | 46.7% * + | 65.0% * + |
| `fixed_128` | 12.7% * | 22.0% * | 34.9% * | 52.4% * |
| `random_like_gmm_global` | 20.3% * + | 30.8% * + | 44.8% * + | 64.0% * + |
| `gmm_global_min256` | 0.0% + | 0.7% + | 22.1% * + | 48.5% * + |
| `fixed_256` | 0.0% + | 17.7% * + | 32.5% * | 49.9% * |
| `llm_boundary` | 14.7% * | 27.2% * + | 43.1% * + | 61.2% * + |
| `gmm_local` | 5.2% * + | 9.6% * + | 29.8% + | 48.4% * + |
| `random_like_gmm_local` | 5.7% * + | 11.2% * + | 26.3% + | 48.4% * + |
| `llm_boundary_min256` | 0.0% + | 0.7% + | 25.0% + | 50.9% * |
| `gmm_local_min256` | 0.0% + | 0.5% + | 25.7% + | 46.0% + |

## Top-k chunks (cost differs per method)

| method | para_hit@1 | para_hit@3 | para_hit@5 | sent_hit@1 | sent_hit@3 | sent_hit@5 | tokens@1 | tokens@3 | tokens@5 |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_512` | 31.9% + | 63.6% + | 80.9% + | 29.2% + | 59.4% + | 77.4% + | 488 | 1476 | 2437 |
| `gmm_global` | 2.1% * + | 7.9% * + | 13.3% * + | 7.5% * + | 18.9% * + | 25.2% * + | 27 | 86 | 149 |
| `fixed_128` | 16.2% * | 35.8% * | 48.5% * | 14.0% * | 31.3% * | 42.0% * | 125 | 377 | 630 |
| `random_like_gmm_global` | 1.6% * + | 7.0% * + | 12.7% * + | 6.9% * + | 17.3% * + | 23.9% * + | 26 | 84 | 147 |
| `gmm_global_min256` | 24.9% * + | 52.0% * + | 67.9% * + | 22.1% * + | 48.7% * + | 65.6% * + | 282 | 848 | 1420 |
| `fixed_256` | 22.2% * + | 48.1% * + | 63.0% * + | 19.4% * + | 44.5% * + | 57.7% * + | 247 | 748 | 1251 |
| `llm_boundary` | 8.1% * + | 20.3% * + | 31.4% * + | 11.7% * | 25.2% * + | 35.4% * + | 60 | 189 | 332 |
| `gmm_local` | 17.5% * | 39.6% * | 54.6% * + | 17.8% * + | 39.8% * + | 54.0% * + | 259 | 795 | 1331 |
| `random_like_gmm_local` | 17.0% * | 40.8% * + | 53.4% * + | 17.8% * + | 41.3% * + | 54.5% * + | 254 | 779 | 1303 |
| `llm_boundary_min256` | 27.7% * + | 54.8% * + | 71.1% * + | 25.0% * + | 52.1% * + | 69.6% * + | 303 | 916 | 1525 |
| `gmm_local_min256` | 27.8% * + | 56.5% * + | 75.8% * + | 25.5% * + | 54.6% * + | 74.2% * + | 401 | 1211 | 2001 |

