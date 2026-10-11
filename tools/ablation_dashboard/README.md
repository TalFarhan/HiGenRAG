# RAG Ablation Study Dashboard

Streamlit analytical dashboard for comparing RAG ablation study results across datasets.

## Run

From the repository root:

```bash
pip install -r requirements.txt
streamlit run tools/ablation_dashboard/app.py
```

Override the data directory (optional):

```bash
set ABLATION_OUTPUT_DIR=output
streamlit run tools/ablation_dashboard/app.py
```

## Features

- **Results Comparison** — Plotly grouped bar chart of Hit@3 / MRR / P@3 across methods
- **Sidebar filters** — dataset, one or more metrics, and search mode (`dense_only`, `hybrid`, `queries_only`, `dense_fusion`)
- **Summary table** — sortable table with the highest value in each metric column highlighted
- **Methodology & Info** — research-setup documentation (datasets, chunkers, enrichment constraints)

## Data discovery

On launch the app scans `output/{dataset}/` for `comparison_report.json` (markdown fallback).
Collection names such as `fiqa_llm_chunks` are mapped to research method ids
(`llm_boundary`, `semantic_gmm_multi`, …).

## Modules

| Module | Responsibility |
|--------|----------------|
| `config.py` | Labels, colors, path defaults, collection→method aliases |
| `data_processing.py` | Discovery, JSON/MD parsing, DataFrame build, filters |
| `visualization.py` | Plotly grouped-bar builders and table highlighting |
| `app.py` | Streamlit UI shell (sidebar + tabs) |
| `experiments_data.py` | Read-only loaders for `output_experiments/` (min256, quick fixes, doc budget, QASPER, anchor fusion, run log) |
| `experiments_tabs.py` | Streamlit tabs for the follow-up experiments |
| `findings.md` | Key findings shown at the top of the Overview tab |
| `methodology.md` | Documentation shown in the Methodology tab |

## Tests

```bash
pytest tests/tools/test_ablation_data_processing.py tests/tools/test_ablation_visualization.py
```

## Troubleshooting

- **No data found** — ensure `output/{dataset}/comparison_report.json` exists
- **Missing plotly** — run `pip install plotly>=5.18.0`
