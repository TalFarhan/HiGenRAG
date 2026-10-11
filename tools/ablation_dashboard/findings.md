### Key findings so far

1. **With plain dense top-3 retrieval, `fixed_token` is the baseline to beat, and no semantic chunker beats it.** It ties on SciFact and wins on FiQA, TopiOCQA and HotpotQA.
2. **The gap comes from chunk size.** With a 256-token minimum (`*_min256`), the semantic chunkers match `fixed_token` on SciFact and FiQA.
3. **Anchor queries never helped.** Production `hybrid`, `queries_only` and `dense_fusion` all fall below `dense_only`. The anchor-fusion ablation tried 6 association x 2 representation x 3 fusion variants, and none beat dense. The best variant, `max` fusion, only stays close to dense.
4. **A real BM25 branch is the only retrieval fix that helped** (SciFact, about +0.035 to +0.04 MRR, borderline to significant).
5. **Small chunks win under an equal token budget** (doc-budget). On QASPER, global GMM is the best method on evidence-sentence hit at every budget (B512: 46.7% vs 34.9% for `fixed_128` and 26.8% for `fixed_512`, p < 0.001). Random boundaries with the same chunk sizes come close (44.8%), so most of the gain comes from size. Local GMM shows a small significant gain only at B=512.

**HotpotQA** has all 28 cells. 21 cells were evaluated on all 7,405 questions and 7 cells (`local_multi_forced` without dense_only, plus `entities`) on the first 500. The dashboard shows every cell on the same first 500 questions so the comparison is paired.

**Open gaps:** min256 and anchor fusion ran only on SciFact and FiQA, and quick fixes only on SciFact. Cross-encoder re-ranking was never run. QASPER covers the dev split only, and the anchor-mode run on QASPER is a 20-paper pilot so far.
