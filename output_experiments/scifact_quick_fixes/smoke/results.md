# Quick-fix experiment - scifact

- claims: 300, top_k: 3, candidates per list: 60
- rerank: None over top-30
- significance: paired randomization test on per-claim RR, exact McNemar on Hit@K, vs `dense_only`

## MRR

| config | fixed_token |
|---|---|
| `dense_only` | 0.851 |
| `hybrid_original` | 0.624 * |
| `fusion_original_0.6` | 0.218 * |
| `fusion_0.6_0.4` | 0.218 * |
| `fusion_0.7_0.3` | 0.224 * |
| `fusion_0.8_0.2` | 0.246 * |
| `fusion_0.9_0.1` | 0.432 * |
| `bm25_text_only` | 0.823 |
| `hybrid_bm25_text` | 0.886 |
| `hybrid_bm25_text+anchors` | 0.884 |

`*` = significantly different from `dense_only` (p < 0.05).

## Hit@3

| config | fixed_token |
|---|---|
| `dense_only` | 90.3% |
| `hybrid_original` | 73.0% * |
| `fusion_original_0.6` | 23.3% * |
| `fusion_0.6_0.4` | 23.3% * |
| `fusion_0.7_0.3` | 23.7% * |
| `fusion_0.8_0.2` | 28.3% * |
| `fusion_0.9_0.1` | 65.3% * |
| `bm25_text_only` | 86.7% |
| `hybrid_bm25_text` | 92.0% |
| `hybrid_bm25_text+anchors` | 92.3% |

`*` = significantly different from `dense_only` (p < 0.05).

## Delta MRR vs dense_only (95% bootstrap CI)

| config | fixed_token |
|---|---|
| `hybrid_original` | -0.227 [-0.270, -0.184] |
| `fusion_original_0.6` | -0.633 [-0.687, -0.578] |
| `fusion_0.6_0.4` | -0.633 [-0.687, -0.578] |
| `fusion_0.7_0.3` | -0.627 [-0.681, -0.571] |
| `fusion_0.8_0.2` | -0.605 [-0.659, -0.550] |
| `fusion_0.9_0.1` | -0.419 [-0.466, -0.373] |
| `bm25_text_only` | -0.028 [-0.071, +0.013] |
| `hybrid_bm25_text` | +0.034 [-0.002, +0.070] |
| `hybrid_bm25_text+anchors` | +0.033 [-0.002, +0.068] |
