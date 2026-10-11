# Semantic boundaries vs size-matched controls (QASPER, 281 papers, retriever: hybrid)

| comparison | metric | control | semantic | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| gmm_global vs random_like_gmm_global | para_hit@B128 | 10.1% | 10.0% | -0.1% | [-1.5%, +1.2%] | 1.000 |
| gmm_global vs random_like_gmm_global | para_hit@B256 | 19.4% | 21.2% | +1.8% | [+0.0%, +3.7%] | 0.077 |
| gmm_global vs random_like_gmm_global | para_hit@B512 | 37.3% | 37.8% | +0.6% | [-1.6%, +2.7%] | 0.683 |
| gmm_global vs random_like_gmm_global | para_hit@B1024 | 64.8% | 62.6% | -2.1% | [-4.1%, -0.2%] | 0.042 |
| gmm_global vs random_like_gmm_global | para_recall@B256 | 18.6% | 19.3% | +0.8% | [-0.1%, +1.6%] | 0.086 |
| gmm_global vs random_like_gmm_global | para_recall@B1024 | 50.4% | 49.8% | -0.6% | [-1.6%, +0.3%] | 0.170 |
| gmm_global vs random_like_gmm_global | sent_hit@B128 | 21.2% | 21.8% | +0.6% | [-1.3%, +2.4%] | 0.634 |
| gmm_global vs random_like_gmm_global | sent_hit@B256 | 32.6% | 34.1% | +1.5% | [-0.3%, +3.4%] | 0.154 |
| gmm_global vs random_like_gmm_global | sent_hit@B512 | 47.6% | 49.5% | +1.9% | [+0.1%, +3.8%] | 0.046 |
| gmm_global vs random_like_gmm_global | sent_hit@B1024 | 66.7% | 67.0% | +0.2% | [-1.4%, +1.9%] | 0.894 |
| gmm_local vs random_like_gmm_local | para_hit@B128 | 3.0% | 4.2% | +1.1% | [-0.5%, +2.7%] | 0.209 |
| gmm_local vs random_like_gmm_local | para_hit@B256 | 9.2% | 10.0% | +0.8% | [-1.4%, +2.9%] | 0.545 |
| gmm_local vs random_like_gmm_local | para_hit@B512 | 29.8% | 36.1% | +6.3% | [+3.0%, +9.7%] | 0.000 |
| gmm_local vs random_like_gmm_local | para_hit@B1024 | 55.1% | 57.9% | +2.8% | [-0.6%, +6.2%] | 0.122 |
| gmm_local vs random_like_gmm_local | para_recall@B256 | 7.5% | 7.6% | +0.1% | [-1.2%, +1.4%] | 0.853 |
| gmm_local vs random_like_gmm_local | para_recall@B1024 | 42.4% | 46.1% | +3.6% | [+1.1%, +6.2%] | 0.004 |
| gmm_local vs random_like_gmm_local | sent_hit@B128 | 5.2% | 5.4% | +0.2% | [-1.6%, +1.9%] | 0.894 |
| gmm_local vs random_like_gmm_local | sent_hit@B256 | 12.3% | 11.6% | -0.7% | [-3.0%, +1.7%] | 0.629 |
| gmm_local vs random_like_gmm_local | sent_hit@B512 | 31.4% | 36.4% | +4.9% | [+1.6%, +8.5%] | 0.007 |
| gmm_local vs random_like_gmm_local | sent_hit@B1024 | 53.7% | 56.3% | +2.6% | [-0.8%, +5.8%] | 0.137 |
| gmm_global_min256 vs fixed_256 | para_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B256 | 27.0% | 1.0% | -26.0% | [-28.9%, -23.1%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B512 | 43.5% | 30.2% | -13.3% | [-16.3%, -10.1%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B1024 | 63.2% | 56.8% | -6.4% | [-9.3%, -3.4%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B256 | 19.4% | 0.8% | -18.7% | [-20.9%, -16.5%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B1024 | 49.1% | 44.9% | -4.3% | [-6.5%, -2.0%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B256 | 25.5% | 1.3% | -24.2% | [-27.1%, -21.3%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B512 | 40.6% | 28.6% | -12.0% | [-15.1%, -8.9%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B1024 | 59.7% | 56.3% | -3.4% | [-6.4%, -0.3%] | 0.035 |
| gmm_local_min256 vs fixed_512 | para_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_local_min256 vs fixed_512 | para_hit@B256 | 0.2% | 0.6% | +0.3% | [-0.2%, +0.9%] | 0.452 |
| gmm_local_min256 vs fixed_512 | para_hit@B512 | 32.0% | 33.2% | +1.2% | [-2.0%, +4.4%] | 0.483 |
| gmm_local_min256 vs fixed_512 | para_hit@B1024 | 52.7% | 53.9% | +1.2% | [-2.0%, +4.5%] | 0.494 |
| gmm_local_min256 vs fixed_512 | para_recall@B256 | 0.1% | 0.5% | +0.4% | [+0.0%, +0.9%] | 0.056 |
| gmm_local_min256 vs fixed_512 | para_recall@B1024 | 41.7% | 43.4% | +1.7% | [-0.9%, +4.4%] | 0.208 |
| gmm_local_min256 vs fixed_512 | sent_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_local_min256 vs fixed_512 | sent_hit@B256 | 0.2% | 0.7% | +0.5% | [-0.1%, +1.1%] | 0.285 |
| gmm_local_min256 vs fixed_512 | sent_hit@B512 | 29.7% | 32.5% | +2.8% | [-0.5%, +5.8%] | 0.101 |
| gmm_local_min256 vs fixed_512 | sent_hit@B1024 | 49.8% | 52.5% | +2.8% | [-0.6%, +6.1%] | 0.117 |
