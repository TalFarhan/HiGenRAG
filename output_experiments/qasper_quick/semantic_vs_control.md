# Semantic boundaries vs size-matched controls (QASPER, 60 papers)

| comparison | metric | control | semantic | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| gmm_global vs random_like_gmm_global | para_hit@B512 | 35.3% | 35.9% | +0.6% | [-5.9%, +7.1%] | 1.000 |
| gmm_global vs random_like_gmm_global | para_hit@B1024 | 59.4% | 58.2% | -1.2% | [-7.1%, +4.7%] | 0.845 |
| gmm_global vs random_like_gmm_global | para_recall@B1024 | 46.7% | 43.2% | -3.5% | [-6.8%, -0.4%] | 0.040 |
| gmm_global vs random_like_gmm_global | sent_hit@B512 | 43.4% | 39.2% | -4.2% | [-10.2%, +1.8%] | 0.249 |
| gmm_global vs random_like_gmm_global | sent_hit@B1024 | 65.7% | 60.8% | -4.8% | [-10.8%, +1.2%] | 0.170 |
| gmm_local vs random_like_gmm_local | para_hit@B512 | 30.6% | 32.4% | +1.8% | [-5.3%, +9.4%] | 0.750 |
| gmm_local vs random_like_gmm_local | para_hit@B1024 | 54.1% | 51.8% | -2.4% | [-10.0%, +5.9%] | 0.664 |
| gmm_local vs random_like_gmm_local | para_recall@B1024 | 41.7% | 39.4% | -2.3% | [-8.3%, +3.6%] | 0.453 |
| gmm_local vs random_like_gmm_local | sent_hit@B512 | 27.1% | 31.9% | +4.8% | [-3.6%, +12.7%] | 0.302 |
| gmm_local vs random_like_gmm_local | sent_hit@B1024 | 54.8% | 51.2% | -3.6% | [-12.0%, +4.2%] | 0.481 |
| gmm_global_min256 vs fixed_256 | para_hit@B512 | 30.6% | 23.5% | -7.1% | [-13.5%, -0.6%] | 0.052 |
| gmm_global_min256 vs fixed_256 | para_hit@B1024 | 49.4% | 48.8% | -0.6% | [-7.1%, +5.9%] | 1.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B1024 | 35.4% | 35.8% | +0.4% | [-4.8%, +5.4%] | 0.878 |
| gmm_global_min256 vs fixed_256 | sent_hit@B512 | 28.3% | 21.1% | -7.2% | [-13.9%, -0.6%] | 0.051 |
| gmm_global_min256 vs fixed_256 | sent_hit@B1024 | 48.2% | 46.4% | -1.8% | [-8.4%, +4.8%] | 0.717 |
| gmm_local_min256 vs fixed_512 | para_hit@B512 | 25.3% | 29.4% | +4.1% | [-3.5%, +11.8%] | 0.362 |
| gmm_local_min256 vs fixed_512 | para_hit@B1024 | 41.2% | 46.5% | +5.3% | [-1.8%, +12.4%] | 0.211 |
| gmm_local_min256 vs fixed_512 | para_recall@B1024 | 31.5% | 36.1% | +4.7% | [-1.3%, +10.8%] | 0.137 |
| gmm_local_min256 vs fixed_512 | sent_hit@B512 | 23.5% | 27.1% | +3.6% | [-4.2%, +11.4%] | 0.467 |
| gmm_local_min256 vs fixed_512 | sent_hit@B1024 | 41.0% | 45.8% | +4.8% | [-2.4%, +12.0%] | 0.268 |
