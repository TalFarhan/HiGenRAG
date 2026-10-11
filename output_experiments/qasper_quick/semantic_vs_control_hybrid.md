# Semantic boundaries vs size-matched controls (QASPER, 60 papers, retriever: hybrid)

| comparison | metric | control | semantic | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| gmm_global vs random_like_gmm_global | para_hit@B512 | 37.6% | 35.3% | -2.4% | [-9.4%, +4.7%] | 0.639 |
| gmm_global vs random_like_gmm_global | para_hit@B1024 | 62.9% | 62.9% | +0.0% | [-5.9%, +5.9%] | 1.000 |
| gmm_global vs random_like_gmm_global | para_recall@B1024 | 46.0% | 45.5% | -0.5% | [-3.6%, +2.4%] | 0.723 |
| gmm_global vs random_like_gmm_global | sent_hit@B512 | 48.8% | 49.4% | +0.6% | [-4.8%, +6.0%] | 1.000 |
| gmm_global vs random_like_gmm_global | sent_hit@B1024 | 67.5% | 66.9% | -0.6% | [-6.0%, +4.8%] | 1.000 |
| gmm_local vs random_like_gmm_local | para_hit@B512 | 26.5% | 36.5% | +10.0% | [+2.4%, +18.2%] | 0.019 |
| gmm_local vs random_like_gmm_local | para_hit@B1024 | 55.9% | 58.2% | +2.4% | [-4.7%, +9.4%] | 0.606 |
| gmm_local vs random_like_gmm_local | para_recall@B1024 | 40.8% | 42.7% | +1.9% | [-3.6%, +7.2%] | 0.487 |
| gmm_local vs random_like_gmm_local | sent_hit@B512 | 28.9% | 34.3% | +5.4% | [-2.4%, +13.3%] | 0.245 |
| gmm_local vs random_like_gmm_local | sent_hit@B1024 | 55.4% | 56.0% | +0.6% | [-6.6%, +7.8%] | 1.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B512 | 38.2% | 29.4% | -8.8% | [-15.3%, -2.9%] | 0.008 |
| gmm_global_min256 vs fixed_256 | para_hit@B1024 | 61.8% | 49.4% | -12.4% | [-18.8%, -5.9%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B1024 | 42.7% | 36.3% | -6.4% | [-10.9%, -2.0%] | 0.006 |
| gmm_global_min256 vs fixed_256 | sent_hit@B512 | 35.5% | 28.9% | -6.6% | [-12.7%, -0.6%] | 0.054 |
| gmm_global_min256 vs fixed_256 | sent_hit@B1024 | 62.0% | 49.4% | -12.7% | [-19.3%, -6.0%] | 0.001 |
| gmm_local_min256 vs fixed_512 | para_hit@B512 | 28.2% | 32.4% | +4.1% | [-2.9%, +11.2%] | 0.309 |
| gmm_local_min256 vs fixed_512 | para_hit@B1024 | 48.2% | 52.9% | +4.7% | [-2.4%, +11.8%] | 0.263 |
| gmm_local_min256 vs fixed_512 | para_recall@B1024 | 35.6% | 39.5% | +3.9% | [-1.9%, +9.7%] | 0.197 |
| gmm_local_min256 vs fixed_512 | sent_hit@B512 | 27.7% | 30.1% | +2.4% | [-4.8%, +9.6%] | 0.629 |
| gmm_local_min256 vs fixed_512 | sent_hit@B1024 | 47.6% | 53.6% | +6.0% | [-1.2%, +13.3%] | 0.141 |
