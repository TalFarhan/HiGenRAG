# Quickstart: RAG Ablation Study Dashboard

A Streamlit analytical dashboard that scans `output_100` for ablation comparison reports, loads
summarized metrics into Pandas DataFrames, and presents interactive charts and a sortable table
comparing chunking/retrieval approaches across FiQA, HotpotQA, SciFact, and TopiOCQA.

## Prerequisites

- Python 3.11
- Dependencies from the project root:

```bash
pip install -r requirements.txt
```

(`streamlit`, `pandas`, and `altair` are required; `altair` is typically installed with Streamlit.)

## Run the dashboard

From the repository root:

```bash
streamlit run tools/ablation_dashboard/app.py
```

The app opens in your browser.

## Data discovery

On launch the data-processing module scans `output_100` for folders matching
`output_100/{dataset}_output_100/{dataset}/` and loads metrics from:

1. `comparison_report.json` (preferred)
2. `comparison_report.md` (fallback when JSON is missing or unreadable)

Expected datasets: `fiqa`, `hotpotqa`, `scifact`, `topiocqa`. New datasets following the same
pattern are picked up automatically.

## Use it

1. Review any status banners for skipped datasets or markdown fallbacks.
2. Use the **sidebar** to select metrics (Hit@3, MRR, P@3) and retrieval modes (including
   `queries_only`).
3. Choose **All datasets** for the cross-dataset overview, or pick a single dataset for the 4×3
   drill-down charts.
4. Scroll to the **summary table** to read exact values and sort by any column.

## Run the tests

```bash
pytest tests/tools/test_ablation_data_processing.py tests/tools/test_ablation_visualization.py
```

## Module overview

| Module | Role |
|--------|------|
| `data_processing.py` | Discovery, JSON/MD parsing, DataFrame build, filters |
| `visualization.py` | Altair chart builders |
| `app.py` | Streamlit UI shell and widget wiring |
| `config.py` | Labels, colors, path defaults |
