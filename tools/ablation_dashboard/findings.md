### The four chunkers

This view keeps only the cuts that were run on all five datasets: Fixed Token (512 tokens, 10% overlap), Semantic (split when similarity drops below 0.55; code id `llm_boundary`), Semantic GMM Global (one clustering of the whole corpus), and Semantic GMM Local (a separate clustering per document).

1. **On a fixed token budget, the shorter cuts beat the 512-token window** where documents are long. At 512 tokens, dense paragraph-hit on QASPER is 39.6% for Semantic, 37.5% for global GMM, 30.4% for local GMM, and 29.5% for the fixed window. Document hit on SciFact is 93.7% global GMM, 90.0% local GMM, 88.0% boundary, and 82.7% fixed window. On FiQA it is 90.3%, 86.6%, 88.9%, and 85.6%.
2. **Where the source text is already short, the fixed window leads the top-3.** HotpotQA dense Hit@3 is 91.8% for the fixed window and 86.2–87.2% for the other three. TopiOCQA chunk Hit@3 is 37.3% versus 32.2–34.0%.
3. **HotpotQA in this view is the first 500 questions**, so the comparison stays paired. QASPER search stays inside the question's own paper; the Hit@3 column there is the evidence-sentence hit inside a 512-token budget, not a top-3 of differently sized chunks.
