# Semantic boundaries vs size-matched controls (QASPER, 281 papers, retriever: dense)

| comparison | metric | control | semantic | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| gmm_global vs random_like_gmm_global | para_hit@B128 | 9.3% | 8.8% | -0.6% | [-1.8%, +0.7%] | 0.490 |
| gmm_global vs random_like_gmm_global | para_hit@B256 | 22.1% | 20.7% | -1.4% | [-3.2%, +0.5%] | 0.173 |
| gmm_global vs random_like_gmm_global | para_hit@B512 | 38.3% | 37.5% | -0.8% | [-2.7%, +1.2%] | 0.502 |
| gmm_global vs random_like_gmm_global | para_hit@B1024 | 61.9% | 61.5% | -0.5% | [-2.6%, +1.6%] | 0.752 |
| gmm_global vs random_like_gmm_global | para_recall@B256 | 20.2% | 20.1% | -0.1% | [-1.0%, +0.8%] | 0.853 |
| gmm_global vs random_like_gmm_global | para_recall@B1024 | 49.2% | 49.2% | +0.1% | [-1.1%, +1.1%] | 0.913 |
| gmm_global vs random_like_gmm_global | sent_hit@B128 | 20.3% | 20.3% | +0.0% | [-1.7%, +1.7%] | 1.000 |
| gmm_global vs random_like_gmm_global | sent_hit@B256 | 30.8% | 32.0% | +1.1% | [-0.9%, +3.2%] | 0.332 |
| gmm_global vs random_like_gmm_global | sent_hit@B512 | 44.8% | 46.7% | +1.8% | [-0.1%, +3.9%] | 0.091 |
| gmm_global vs random_like_gmm_global | sent_hit@B1024 | 64.0% | 65.0% | +1.0% | [-0.8%, +3.0%] | 0.351 |
| gmm_local vs random_like_gmm_local | para_hit@B128 | 3.4% | 4.4% | +1.0% | [-0.6%, +2.6%] | 0.260 |
| gmm_local vs random_like_gmm_local | para_hit@B256 | 8.9% | 8.6% | -0.3% | [-2.5%, +1.8%] | 0.841 |
| gmm_local vs random_like_gmm_local | para_hit@B512 | 26.2% | 30.4% | +4.2% | [+0.7%, +7.8%] | 0.026 |
| gmm_local vs random_like_gmm_local | para_hit@B1024 | 50.5% | 50.5% | +0.0% | [-3.6%, +3.6%] | 1.000 |
| gmm_local vs random_like_gmm_local | para_recall@B256 | 7.2% | 7.4% | +0.2% | [-1.0%, +1.4%] | 0.711 |
| gmm_local vs random_like_gmm_local | para_recall@B1024 | 39.5% | 40.5% | +0.9% | [-1.9%, +3.6%] | 0.507 |
| gmm_local vs random_like_gmm_local | sent_hit@B128 | 5.7% | 5.2% | -0.6% | [-2.4%, +1.4%] | 0.638 |
| gmm_local vs random_like_gmm_local | sent_hit@B256 | 11.2% | 9.6% | -1.6% | [-3.9%, +0.7%] | 0.207 |
| gmm_local vs random_like_gmm_local | sent_hit@B512 | 26.3% | 29.8% | +3.6% | [+0.1%, +7.0%] | 0.047 |
| gmm_local vs random_like_gmm_local | sent_hit@B1024 | 48.4% | 48.4% | +0.0% | [-3.6%, +3.7%] | 1.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B256 | 20.2% | 0.8% | -19.4% | [-22.1%, -16.8%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B512 | 36.6% | 24.9% | -11.7% | [-15.0%, -8.4%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B1024 | 54.4% | 51.6% | -2.8% | [-5.9%, +0.2%] | 0.079 |
| gmm_global_min256 vs fixed_256 | para_recall@B256 | 13.7% | 0.3% | -13.3% | [-15.2%, -11.6%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B1024 | 42.5% | 39.7% | -2.8% | [-5.1%, -0.4%] | 0.018 |
| gmm_global_min256 vs fixed_256 | sent_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B256 | 17.7% | 0.7% | -17.0% | [-19.6%, -14.4%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B512 | 32.5% | 22.1% | -10.3% | [-13.5%, -7.1%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B1024 | 49.9% | 48.5% | -1.4% | [-4.6%, +1.7%] | 0.425 |
| gmm_local_min256 vs fixed_512 | para_hit@B128 | 0.1% | 0.0% | -0.1% | [-0.3%, +0.0%] | 1.000 |
| gmm_local_min256 vs fixed_512 | para_hit@B256 | 0.2% | 0.5% | +0.2% | [-0.2%, +0.7%] | 0.624 |
| gmm_local_min256 vs fixed_512 | para_hit@B512 | 29.5% | 28.0% | -1.5% | [-4.8%, +1.8%] | 0.418 |
| gmm_local_min256 vs fixed_512 | para_hit@B1024 | 46.3% | 47.5% | +1.2% | [-2.1%, +4.6%] | 0.511 |
| gmm_local_min256 vs fixed_512 | para_recall@B256 | 0.2% | 0.3% | +0.1% | [-0.3%, +0.4%] | 0.703 |
| gmm_local_min256 vs fixed_512 | para_recall@B1024 | 35.8% | 38.0% | +2.2% | [-0.7%, +5.0%] | 0.134 |
| gmm_local_min256 vs fixed_512 | sent_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_local_min256 vs fixed_512 | sent_hit@B256 | 0.2% | 0.5% | +0.2% | [-0.3%, +0.8%] | 0.682 |
| gmm_local_min256 vs fixed_512 | sent_hit@B512 | 26.8% | 25.7% | -1.1% | [-4.4%, +2.1%] | 0.530 |
| gmm_local_min256 vs fixed_512 | sent_hit@B1024 | 42.9% | 46.0% | +3.1% | [-0.3%, +6.5%] | 0.092 |
