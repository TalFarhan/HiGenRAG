# Anchor-query association / fusion ablation - fiqa (648 queries, top-3)

Cells: Hit@3 | MRR (delta MRR vs dense_only on the same chunks). `*` = paired randomization p < 0.05 vs dense_only. `stored/concat` with `queries_only` and `rrf` reproduces the production `queries_only` and `dense_fusion` cells.

## `fixed_token`

1850 chunks, 48 topics, 144 regenerated topic queries. dense_only: Hit@3 89.2%, MRR 0.835.

| association | repr | coverage | queries/chunk | queries_only | rrf (production fusion) | max fusion |
|---|---|---|---|---|---|---|
| stored | concat | 12% | 0.12 | 9.3% | 0.064* (-0.772) | 21.8% | 0.169* (-0.667) | 87.7% | 0.825* (-0.010) |
| stored | multi | 12% | 0.12 | 8.2% | 0.060* (-0.775) | 21.9% | 0.167* (-0.668) | 87.8% | 0.826* (-0.009) |
| selective | multi | 25% | 0.42 | 12.2% | 0.087* (-0.748) | 28.7% | 0.239* (-0.597) | 87.0% | 0.822* (-0.014) |
| forced_orig | multi | 100% | 1.35 | 11.1% | 0.075* (-0.760) | 40.9% | 0.316* (-0.520) | 86.9% | 0.821* (-0.014) |
| forced_all | multi | 100% | 3.21 | 4.8% | 0.030* (-0.806) | 41.5% | 0.307* (-0.528) | 86.6% | 0.820* (-0.016) |
| chunk_top1 | multi | 100% | 1.00 | 8.5% | 0.055* (-0.781) | 47.1% | 0.375* (-0.460) | 86.9% | 0.821* (-0.015) |
| chunk_top2 | multi | 100% | 2.00 | 5.7% | 0.039* (-0.797) | 43.7% | 0.337* (-0.498) | 86.9% | 0.820* (-0.015) |

## `llm_boundary`

7386 chunks, 58 topics, 174 regenerated topic queries. dense_only: Hit@3 82.3%, MRR 0.745.

| association | repr | coverage | queries/chunk | queries_only | rrf (production fusion) | max fusion |
|---|---|---|---|---|---|---|
| stored | concat | 5% | 0.06 | 8.3% | 0.063* (-0.682) | 24.1% | 0.182* (-0.563) | 81.8% | 0.742 (-0.004) |
| stored | multi | 5% | 0.06 | 8.0% | 0.059* (-0.686) | 23.6% | 0.176* (-0.569) | 81.6% | 0.742 (-0.004) |
| selective | multi | 13% | 0.20 | 8.2% | 0.057* (-0.689) | 31.9% | 0.258* (-0.487) | 81.0% | 0.736* (-0.009) |
| forced_orig | multi | 100% | 1.16 | 6.5% | 0.044* (-0.701) | 35.5% | 0.273* (-0.472) | 81.2% | 0.738* (-0.008) |
| forced_all | multi | 100% | 3.11 | 2.8% | 0.016* (-0.729) | 39.4% | 0.288* (-0.458) | 80.7% | 0.735* (-0.011) |
| chunk_top1 | multi | 100% | 1.00 | 4.2% | 0.024* (-0.721) | 40.6% | 0.300* (-0.445) | 80.7% | 0.734* (-0.012) |
| chunk_top2 | multi | 100% | 2.00 | 5.1% | 0.029* (-0.717) | 39.8% | 0.291* (-0.455) | 81.0% | 0.736* (-0.009) |

## `semantic_gmm_multi`

13169 chunks, 58 topics, 174 regenerated topic queries. dense_only: Hit@3 77.0%, MRR 0.672.

| association | repr | coverage | queries/chunk | queries_only | rrf (production fusion) | max fusion |
|---|---|---|---|---|---|---|
| stored | concat | 8% | 0.11 | 8.2% | 0.056* (-0.617) | 29.3% | 0.223* (-0.449) | 76.4% | 0.668 (-0.004) |
| stored | multi | 8% | 0.11 | 9.3% | 0.064* (-0.608) | 29.6% | 0.221* (-0.451) | 76.5% | 0.667 (-0.005) |
| selective | multi | 8% | 0.12 | 7.1% | 0.046* (-0.627) | 30.1% | 0.227* (-0.445) | 76.5% | 0.667 (-0.005) |
| forced_orig | multi | 100% | 1.09 | 7.6% | 0.049* (-0.623) | 32.9% | 0.243* (-0.429) | 76.4% | 0.666 (-0.006) |
| forced_all | multi | 100% | 3.04 | 3.1% | 0.023* (-0.649) | 32.4% | 0.233* (-0.439) | 76.4% | 0.666 (-0.006) |
| chunk_top1 | multi | 100% | 1.00 | 5.6% | 0.040* (-0.632) | 37.8% | 0.289* (-0.383) | 76.4% | 0.666 (-0.006) |
| chunk_top2 | multi | 100% | 2.00 | 4.2% | 0.028* (-0.644) | 37.0% | 0.271* (-0.401) | 76.4% | 0.665* (-0.007) |

## `semantic_gmm_local_multi`

5253 chunks, 58 topics, 174 regenerated topic queries. dense_only: Hit@3 82.4%, MRR 0.750.

| association | repr | coverage | queries/chunk | queries_only | rrf (production fusion) | max fusion |
|---|---|---|---|---|---|---|
| stored | concat | 14% | 0.22 | 10.6% | 0.077* (-0.673) | 28.7% | 0.232* (-0.518) | 82.1% | 0.746 (-0.004) |
| stored | multi | 14% | 0.22 | 9.6% | 0.064* (-0.686) | 28.7% | 0.231* (-0.519) | 81.6% | 0.745 (-0.005) |
| selective | multi | 14% | 0.23 | 7.9% | 0.055* (-0.694) | 32.9% | 0.252* (-0.497) | 81.8% | 0.744* (-0.006) |
| forced_orig | multi | 100% | 1.19 | 6.8% | 0.045* (-0.705) | 36.9% | 0.275* (-0.475) | 81.8% | 0.744 (-0.006) |
| forced_all | multi | 100% | 3.10 | 3.2% | 0.021* (-0.729) | 38.0% | 0.272* (-0.477) | 80.9% | 0.738* (-0.012) |
| chunk_top1 | multi | 100% | 1.00 | 8.5% | 0.055* (-0.695) | 45.1% | 0.355* (-0.395) | 81.3% | 0.742* (-0.008) |
| chunk_top2 | multi | 100% | 2.00 | 4.5% | 0.028* (-0.721) | 42.0% | 0.296* (-0.454) | 80.9% | 0.739* (-0.011) |
