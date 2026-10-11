# Semantic boundaries vs size-matched controls (QASPER, 60 papers, retriever: bm25)

| comparison | metric | control | semantic | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| gmm_global vs random_like_gmm_global | para_hit@B512 | 32.9% | 29.4% | -3.5% | [-10.0%, +3.5%] | 0.393 |
| gmm_global vs random_like_gmm_global | para_hit@B1024 | 59.4% | 61.2% | +1.8% | [-4.7%, +8.2%] | 0.711 |
| gmm_global vs random_like_gmm_global | para_recall@B1024 | 43.6% | 44.8% | +1.2% | [-2.0%, +4.4%] | 0.436 |
| gmm_global vs random_like_gmm_global | sent_hit@B512 | 43.4% | 42.8% | -0.6% | [-6.6%, +5.4%] | 1.000 |
| gmm_global vs random_like_gmm_global | sent_hit@B1024 | 63.9% | 65.7% | +1.8% | [-3.6%, +7.2%] | 0.668 |
| gmm_local vs random_like_gmm_local | para_hit@B512 | 20.6% | 24.7% | +4.1% | [-2.9%, +11.2%] | 0.340 |
| gmm_local vs random_like_gmm_local | para_hit@B1024 | 48.2% | 50.6% | +2.4% | [-4.7%, +8.8%] | 0.620 |
| gmm_local vs random_like_gmm_local | para_recall@B1024 | 35.5% | 36.9% | +1.4% | [-3.1%, +5.9%] | 0.550 |
| gmm_local vs random_like_gmm_local | sent_hit@B512 | 24.1% | 30.1% | +6.0% | [-1.8%, +13.9%] | 0.160 |
| gmm_local vs random_like_gmm_local | sent_hit@B1024 | 51.2% | 50.0% | -1.2% | [-7.8%, +5.4%] | 0.865 |
| gmm_global_min256 vs fixed_256 | para_hit@B512 | 34.1% | 21.2% | -12.9% | [-19.4%, -6.5%] | 0.001 |
| gmm_global_min256 vs fixed_256 | para_hit@B1024 | 56.5% | 44.1% | -12.4% | [-18.8%, -5.9%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B1024 | 40.9% | 32.1% | -8.7% | [-13.1%, -4.5%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B512 | 31.9% | 22.9% | -9.0% | [-16.3%, -2.4%] | 0.020 |
| gmm_global_min256 vs fixed_256 | sent_hit@B1024 | 54.8% | 47.0% | -7.8% | [-14.5%, -1.2%] | 0.027 |
| gmm_local_min256 vs fixed_512 | para_hit@B512 | 24.7% | 21.8% | -2.9% | [-8.8%, +2.9%] | 0.441 |
| gmm_local_min256 vs fixed_512 | para_hit@B1024 | 42.9% | 41.8% | -1.2% | [-8.2%, +5.9%] | 0.866 |
| gmm_local_min256 vs fixed_512 | para_recall@B1024 | 30.4% | 31.5% | +1.2% | [-3.9%, +6.3%] | 0.657 |
| gmm_local_min256 vs fixed_512 | sent_hit@B512 | 24.7% | 21.7% | -3.0% | [-9.6%, +3.6%] | 0.451 |
| gmm_local_min256 vs fixed_512 | sent_hit@B1024 | 39.8% | 44.0% | +4.2% | [-2.4%, +10.8%] | 0.298 |
