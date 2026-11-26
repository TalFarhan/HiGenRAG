# Semantic chunking and anchor queries for retrieval

Final project. The system cuts documents into retrieval units, writes one anchor query per topic, and measures whether the cut and the anchor improve retrieval beyond a fixed token window and beyond the chunk-body embedding.

This repository is the runnable pipeline. Run outputs are written under `output/` and are not part of the repository.

## Method names

In the report the local method is called **semantic**. In the code its identifier is `llm_boundary`. That name is left over from an older version. The measured chunker does not call a language model: a sentence opens a new chunk when its cosine similarity to the mean of the previous four sentences drops below 0.55, with a hard cap of 512 tokens. A language model is used only afterwards, to write the anchor queries.

| Report name | Code id | What runs |
|---|---|---|
| fixed window | `fixed_token` | 512-token window with 10% overlap |
| semantic | `llm_boundary` | Boundary when cosine similarity drops below 0.55 |
| GMM global | `semantic_gmm_multi` | Gaussian mixture over the whole corpus, then a run of same-topic sentences packed into a chunk |
| GMM local | `semantic_gmm_local_multi` | The same mixture, fit separately on each document |
| random, same size | `random_like_gmm` | The same chunk lengths, with the order of lengths shuffled inside the document |

`forced` does not move the boundary. It assigns every chunk the query of its majority topic.

## Setup

Python 3.11 is required.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Put a key from [Groq](https://console.groq.com/keys) in `.env`:

```text
GROQ_API_KEY=...
```

The key is required for writing anchors (`qwen/qwen3.6-27b`). Chunking itself runs locally with [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). The model is downloaded automatically on the first run.

## Run

`run_project.py` is the entry point. It downloads the dataset, chunks, enriches, indexes in a local Qdrant store, and writes a report.

A short check, on a few documents and a few questions:

```bash
python run_project.py --dataset scifact --limit 15 --sample-size 20 --methods fixed_token llm_boundary
```

A full run on one dataset. Without `--limit`, every evidence document is loaded.

```bash
python run_project.py --dataset scifact
python run_project.py --dataset fiqa
python run_project.py --dataset hotpotqa
python run_project.py --dataset topiocqa
```

The report is written to `output/<dataset>/comparison_report.json` and `comparison_report.md`. The report portal reads the JSON:

```bash
python run_project.py --dashboard
```

Unit tests:

```bash
pip install pytest
python -m pytest tests
```

## Pipeline stages

1. **Load.** Only documents with positive relevance in the qrels are kept.
2. **Chunk.** `fixed_token`, `llm_boundary` (semantic), and global or local GMM.
3. **Enrich.** A GMM over sentence embeddings, c-TF-IDF keywords, and an anchor query that Qwen writes for the topic centroid.
4. **Index.** One Qdrant collection for the chunk body, and a sibling collection for the anchor vectors.
5. **Evaluate.** Four modes on the same chunks:
   - `dense_only` — cosine similarity on the body
   - `hybrid` — cosine similarity on the body at weight 0.85, and a word match on anchors and keywords at weight 0.15
   - `queries_only` — cosine similarity on the anchor text alone
   - `dense_fusion` — two cosine searches, body and anchor, fused with RRF at weights 0.6 and 0.4

## Datasets

The main pipeline downloads each dataset through `ir_datasets` or Hugging Face. No files have to be placed by hand, except for QASPER.

| Dataset | What is measured | Active link | How the code loads it |
|---|---|---|---|
| SciFact | Document hit, 300 claims | [ir_datasets: beir/scifact](https://ir-datasets.com/beir.html#beir/scifact), [source](https://github.com/allenai/scifact) | `ir_datasets`, id `beir/scifact/test` |
| FiQA | Document hit, 648 questions | [ir_datasets: beir/fiqa](https://ir-datasets.com/beir.html#beir/fiqa), [BEIR](https://github.com/beir-cellar/beir) | `ir_datasets`, id `beir/fiqa/test` |
| HotpotQA | Hit@3, the first 500 questions in the report | [ir_datasets: beir/hotpotqa](https://ir-datasets.com/beir.html#beir/hotpotqa), [site](https://hotpotqa.github.io/) | `ir_datasets`, id `beir/hotpotqa/test` |
| TopiOCQA | Chunk hit, 2,514 questions | [mteb/TopiOCQA](https://huggingface.co/datasets/mteb/TopiOCQA), [gold passages on Zenodo](https://zenodo.org/records/6151011), [source](https://github.com/McGill-NLP/topiocqa) | qrels from Hugging Face, passage text from Zenodo |
| QASPER | Evidence-paragraph coverage, dev | [official page](https://allenai.org/data/qasper), [code](https://github.com/allenai/qasper), [train+dev archive](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) | A local JSON file extracted from the archive; see below |

Encoder: [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2).

### QASPER

QASPER is not part of BEIR. Download the dev file and place it under `data/`:

```bash
mkdir data
curl -L -o data/qasper-train-dev-v0.3.tgz https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
tar -xzf data/qasper-train-dev-v0.3.tgz -C data
python run_project.py --qasper --data data/qasper-dev-v0.3.json --n-papers 5 --out-dir output_experiments/qasper_quick
```

`--n-papers 5` is a check sample. The run reported in the write-up uses a larger sample (`--n-papers 60` is the script default, and the full run has no paper cap). Each question is ranked only against chunks from its own paper. The main score is `para_hit`: 1 when at least one evidence paragraph is at least 50% covered.

The random length control is in `scripts/experiment_qasper.py` (`build_random_control`) and in `scripts/experiment_size_controls.py` for SciFact and FiQA. It copies the sentence count of each GMM chunk and shuffles only the order of those lengths inside the document, with seed 42.

## Layout

```text
run_project.py                 entry point
src/data/dataset_loader.py     BEIR and TopiOCQA loading
src/chunking/                  fixed_token, semantic (llm_chunker.py), GMM
src/enrichment/                topics, keywords, anchor queries
src/indexing/                  Qdrant
src/evaluation/                the four search modes and the report
src/pipeline/run_comparison.py full pipeline
scripts/                       QASPER, token budget, length control
tools/ablation_dashboard/      report portal
tests/                         tests
```

`output/` is created at run time and is not committed: chunks, the Qdrant index, and `comparison_report.json`.
