# Quickstart: RAG Ablation Study Dashboard

A Streamlit analytical dashboard that scans `output/{dataset}/` for ablation comparison
reports, loads summarized metrics into Pandas DataFrames, and presents an interactive
Plotly comparison chart plus a sortable table (with winners highlighted).

## Prerequisites

- Python 3.11
- Dependencies from the project root:

```bash
pip install -r requirements.txt
```

(`streamlit`, `pandas`, and `plotly` are required.)

## Run the dashboard

From the repository root:

```bash
streamlit run tools/ablation_dashboard/app.py
```

The app opens in your browser.

## Data discovery

On launch the data-processing module scans `output` for folders matching
`output/{dataset}/` and loads metrics from:

1. `comparison_report.json` (preferred)
2. `comparison_report.md` (fallback when JSON is missing or unreadable)

Expected datasets: `fiqa`, `hotpotqa`, `scifact`, `topiocqa`. New datasets following
the same pattern are picked up automatically.

Collection names in the reports (e.g. `fiqa_llm_chunks`, `fiqa_enriched_chunks_multi`)
are mapped to research method ids (`llm_boundary`, `semantic_gmm_multi`, …).

## Use it

1. Review any status banners for skipped datasets or markdown fallbacks.
2. Open **Results Comparison**. Use the **sidebar** to filter by dataset, one or more
   metrics (Hit@3, MRR, P@3 — each selected metric gets its own chart), and search mode
   (including `queries_only` and `dense_fusion`).
3. Inspect the grouped bar charts, then the table — the highest value in each metric
   column is highlighted.
4. Open **Methodology & Info** for dataset and chunking-method documentation.

## Run the tests

```bash
pytest tests/tools/test_ablation_data_processing.py tests/tools/test_ablation_visualization.py
```

## Module overview

| Module | Role |
|--------|------|
| `data_processing.py` | Discovery, JSON/MD parsing, DataFrame build, filters |
| `visualization.py` | Plotly chart builders and table highlighting |
| `app.py` | Streamlit UI shell and widget wiring |
| `config.py` | Labels, colors, path defaults |
| `methodology.md` | Research-setup copy for the documentation tab |
