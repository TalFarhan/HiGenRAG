# QASPER anchor-enrichment ablation (within-paper retrieval)

- papers: 20, questions: 62 (seed 42), enrichment dataset slug: `qasper`
- enrichment: main pipeline `run_enrichment_stage` unchanged (corpus-wide topics and association)
- retrieval: per-paper in-memory Qdrant, engine search functions per mode, whole paper ranked
- `*` = significant vs the same method's `dense_only` (paired randomization test, p < 0.05)

## Anchor coverage

| method | chunks | anchored chunks | mean per-paper coverage | papers with no anchors | questions whose evidence chunk has anchors |
|---|---|---|---|---|---|
| `fixed_token` | 239 | 45.2% | 44.6% | 5.0% | 66.1% |
| `llm_boundary` | 1423 | 11.0% | 12.4% | 5.0% | 40.3% |
| `semantic_gmm_multi` | 3170 | 10.4% | 11.1% | 0.0% | 51.6% |
| `semantic_gmm_multi_forced` | 3170 | 100.0% | 100.0% | 0.0% | 100.0% |
| `semantic_gmm_entities` | 3170 | 14.2% | 14.8% | 0.0% | 69.4% |
| `semantic_gmm_local_multi` | 943 | 21.5% | 36.9% | 0.0% | 56.5% |
| `semantic_gmm_local_multi_forced` | 943 | 100.0% | 100.0% | 0.0% | 100.0% |

## dense_only parity with `experiment_qasper.evaluate` (para_hit@3)

| method | engine path | experiment_qasper |
|---|---|---|
| `fixed_token` | 64.5% | 64.5% |
| `llm_boundary` | 14.5% | 14.5% |
| `semantic_gmm_multi` | 9.7% | 9.7% |
| `semantic_gmm_multi_forced` | 9.7% | 9.7% |
| `semantic_gmm_entities` | 9.7% | 9.7% |
| `semantic_gmm_local_multi` | 50.0% | 50.0% |
| `semantic_gmm_local_multi_forced` | 50.0% | 50.0% |

## para_hit@1

| method | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| `fixed_token` | 29.0% | 22.6% | 22.6% | 22.6% |
| `llm_boundary` | 4.8% | 3.2% | 1.6% | 6.5% |
| `semantic_gmm_multi` | 1.6% | 0.0% | 0.0% | 0.0% |
| `semantic_gmm_multi_forced` | 1.6% | 0.0% | 1.6% | 0.0% |
| `semantic_gmm_entities` | 1.6% | 0.0% | 1.6% | 1.6% |
| `semantic_gmm_local_multi` | 22.6% | 29.0% | 4.8% * | 9.7% * |
| `semantic_gmm_local_multi_forced` | 22.6% | 24.2% | 6.5% * | 16.1% |

## para_hit@3

| method | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| `fixed_token` | 64.5% | 54.8% | 35.5% * | 51.6% |
| `llm_boundary` | 14.5% | 9.7% | 11.3% | 12.9% |
| `semantic_gmm_multi` | 9.7% | 4.8% | 1.6% | 1.6% |
| `semantic_gmm_multi_forced` | 9.7% | 6.5% | 6.5% | 3.2% |
| `semantic_gmm_entities` | 9.7% | 8.1% | 3.2% | 3.2% |
| `semantic_gmm_local_multi` | 50.0% | 46.8% | 25.8% * | 40.3% |
| `semantic_gmm_local_multi_forced` | 50.0% | 50.0% | 29.0% * | 38.7% * |

## para_hit@B256

| method | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| `fixed_token` | 0.0% | 0.0% | 0.0% | 0.0% |
| `llm_boundary` | 25.8% | 19.4% | 1.6% * | 8.1% * |
| `semantic_gmm_multi` | 27.4% | 22.6% | 4.8% * | 11.3% * |
| `semantic_gmm_multi_forced` | 27.4% | 22.6% | 6.5% * | 17.7% |
| `semantic_gmm_entities` | 27.4% | 21.0% | 4.8% * | 6.5% * |
| `semantic_gmm_local_multi` | 11.3% | 6.5% | 1.6% * | 1.6% * |
| `semantic_gmm_local_multi_forced` | 11.3% | 6.5% | 0.0% * | 3.2% |

## para_hit@B512

| method | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| `fixed_token` | 24.2% | 17.7% | 22.6% | 21.0% |
| `llm_boundary` | 33.9% | 32.3% | 9.7% * | 21.0% |
| `semantic_gmm_multi` | 45.2% | 45.2% | 6.5% * | 27.4% * |
| `semantic_gmm_multi_forced` | 45.2% | 41.9% | 19.4% * | 37.1% |
| `semantic_gmm_entities` | 45.2% | 45.2% | 11.3% * | 25.8% * |
| `semantic_gmm_local_multi` | 37.1% | 43.5% | 16.1% * | 24.2% |
| `semantic_gmm_local_multi_forced` | 37.1% | 37.1% | 12.9% * | 29.0% |

## para_recall@B512

| method | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| `fixed_token` | 15.2% | 9.6% | 10.2% | 14.6% |
| `llm_boundary` | 23.8% | 23.9% | 6.3% * | 15.1% * |
| `semantic_gmm_multi` | 29.9% | 31.8% | 7.6% * | 20.9% * |
| `semantic_gmm_multi_forced` | 29.9% | 31.1% | 13.4% * | 27.0% |
| `semantic_gmm_entities` | 29.9% | 31.6% | 13.3% * | 23.6% |
| `semantic_gmm_local_multi` | 23.8% | 27.8% | 9.6% * | 17.6% |
| `semantic_gmm_local_multi_forced` | 23.8% | 25.3% | 10.0% * | 20.4% * |

## sent_hit@B512

| method | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| `fixed_token` | 22.0% | 13.6% | 18.6% | 18.6% |
| `llm_boundary` | 37.3% | 37.3% | 8.5% * | 16.9% * |
| `semantic_gmm_multi` | 39.0% | 40.7% | 5.1% * | 15.3% * |
| `semantic_gmm_multi_forced` | 39.0% | 40.7% | 15.3% * | 33.9% |
| `semantic_gmm_entities` | 39.0% | 42.4% | 6.8% * | 18.6% * |
| `semantic_gmm_local_multi` | 28.8% | 37.3% | 13.6% | 22.0% |
| `semantic_gmm_local_multi_forced` | 28.8% | 30.5% | 13.6% * | 23.7% |

## Forced vs selective (forced - selective, para_hit@B512)

| pair | dense_only | hybrid | queries_only | dense_fusion |
|---|---|---|---|---|
| semantic_gmm_multi->semantic_gmm_multi_forced | +0.0% (p=1.000) | -3.2% (p=0.502) | +12.9% (p=0.037) | +9.7% (p=0.145) |
| semantic_gmm_local_multi->semantic_gmm_local_multi_forced | +0.0% (p=1.000) | -6.5% (p=0.130) | -3.2% (p=0.793) | +4.8% (p=0.682) |
