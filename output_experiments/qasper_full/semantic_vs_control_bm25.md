# Semantic boundaries vs size-matched controls (QASPER, 281 papers, retriever: bm25)

| comparison | metric | control | semantic | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| gmm_global vs random_like_gmm_global | para_hit@B128 | 7.1% | 7.0% | -0.1% | [-1.1%, +0.9%] | 1.000 |
| gmm_global vs random_like_gmm_global | para_hit@B256 | 16.8% | 16.4% | -0.3% | [-2.1%, +1.4%] | 0.807 |
| gmm_global vs random_like_gmm_global | para_hit@B512 | 34.5% | 35.4% | +0.9% | [-1.1%, +2.9%] | 0.445 |
| gmm_global vs random_like_gmm_global | para_hit@B1024 | 61.1% | 61.1% | +0.0% | [-1.9%, +2.0%] | 1.000 |
| gmm_global vs random_like_gmm_global | para_recall@B256 | 17.2% | 17.0% | -0.2% | [-1.1%, +0.7%] | 0.666 |
| gmm_global vs random_like_gmm_global | para_recall@B1024 | 48.7% | 48.7% | +0.0% | [-0.9%, +0.9%] | 0.981 |
| gmm_global vs random_like_gmm_global | sent_hit@B128 | 18.0% | 18.6% | +0.6% | [-1.0%, +2.2%] | 0.596 |
| gmm_global vs random_like_gmm_global | sent_hit@B256 | 31.3% | 30.6% | -0.7% | [-2.6%, +1.3%] | 0.551 |
| gmm_global vs random_like_gmm_global | sent_hit@B512 | 45.5% | 46.9% | +1.4% | [-0.5%, +3.2%] | 0.197 |
| gmm_global vs random_like_gmm_global | sent_hit@B1024 | 64.6% | 65.7% | +1.1% | [-0.7%, +3.0%] | 0.262 |
| gmm_local vs random_like_gmm_local | para_hit@B128 | 2.3% | 3.6% | +1.4% | [+0.0%, +2.7%] | 0.088 |
| gmm_local vs random_like_gmm_local | para_hit@B256 | 8.3% | 9.5% | +1.1% | [-1.0%, +3.3%] | 0.336 |
| gmm_local vs random_like_gmm_local | para_hit@B512 | 24.4% | 32.0% | +7.5% | [+4.5%, +10.6%] | 0.000 |
| gmm_local vs random_like_gmm_local | para_hit@B1024 | 49.2% | 54.7% | +5.5% | [+2.4%, +8.7%] | 0.001 |
| gmm_local vs random_like_gmm_local | para_recall@B256 | 7.1% | 7.1% | -0.1% | [-1.4%, +1.2%] | 0.925 |
| gmm_local vs random_like_gmm_local | para_recall@B1024 | 38.6% | 43.7% | +5.1% | [+2.9%, +7.3%] | 0.000 |
| gmm_local vs random_like_gmm_local | sent_hit@B128 | 4.4% | 5.2% | +0.8% | [-0.9%, +2.5%] | 0.428 |
| gmm_local vs random_like_gmm_local | sent_hit@B256 | 11.5% | 12.0% | +0.6% | [-1.7%, +2.9%] | 0.694 |
| gmm_local vs random_like_gmm_local | sent_hit@B512 | 26.6% | 35.8% | +9.2% | [+6.1%, +12.4%] | 0.000 |
| gmm_local vs random_like_gmm_local | sent_hit@B1024 | 49.3% | 55.5% | +6.2% | [+3.1%, +9.3%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B128 | 0.1% | 0.0% | -0.1% | [-0.3%, +0.0%] | 1.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B256 | 21.8% | 0.8% | -21.1% | [-23.8%, -18.4%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B512 | 37.6% | 25.7% | -11.9% | [-14.9%, -8.9%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_hit@B1024 | 59.3% | 51.9% | -7.4% | [-10.5%, -4.4%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B256 | 15.7% | 0.6% | -15.1% | [-17.1%, -13.1%] | 0.000 |
| gmm_global_min256 vs fixed_256 | para_recall@B1024 | 45.6% | 40.2% | -5.4% | [-7.6%, -3.2%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B256 | 20.3% | 0.8% | -19.5% | [-22.2%, -16.9%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B512 | 35.1% | 24.3% | -10.8% | [-13.9%, -7.8%] | 0.000 |
| gmm_global_min256 vs fixed_256 | sent_hit@B1024 | 55.6% | 51.4% | -4.2% | [-7.3%, -1.0%] | 0.011 |
| gmm_local_min256 vs fixed_512 | para_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_local_min256 vs fixed_512 | para_hit@B256 | 0.1% | 0.6% | +0.5% | [+0.1%, +0.9%] | 0.123 |
| gmm_local_min256 vs fixed_512 | para_hit@B512 | 30.6% | 27.3% | -3.4% | [-6.1%, -0.7%] | 0.019 |
| gmm_local_min256 vs fixed_512 | para_hit@B1024 | 50.7% | 50.6% | -0.1% | [-3.0%, +2.8%] | 1.000 |
| gmm_local_min256 vs fixed_512 | para_recall@B256 | 0.1% | 0.5% | +0.4% | [+0.0%, +0.8%] | 0.123 |
| gmm_local_min256 vs fixed_512 | para_recall@B1024 | 40.3% | 40.3% | -0.0% | [-2.4%, +2.4%] | 0.991 |
| gmm_local_min256 vs fixed_512 | sent_hit@B128 | 0.0% | 0.0% | +0.0% | [+0.0%, +0.0%] | 1.000 |
| gmm_local_min256 vs fixed_512 | sent_hit@B256 | 0.1% | 0.6% | +0.5% | [+0.1%, +0.9%] | 0.120 |
| gmm_local_min256 vs fixed_512 | sent_hit@B512 | 29.2% | 28.3% | -0.9% | [-3.7%, +1.8%] | 0.559 |
| gmm_local_min256 vs fixed_512 | sent_hit@B1024 | 48.1% | 50.3% | +2.3% | [-0.7%, +5.3%] | 0.153 |
