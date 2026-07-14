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
set ABLATION_OUTPUT_DIR=output_100
streamlit run tools/ablation_dashboard/app.py
```

## Features

- **Comparative overview** — grouped bar charts comparing all approaches across FiQA, HotpotQA, SciFact, and TopiOCQA
- **Sidebar filters** — metrics, retrieval modes (`dense_only`, `hybrid`, `queries_only`, `dense_fusion`), and approaches
- **Dataset drill-down** — single-dataset matrix charts (mode × approach), covering up to four retrieval modes
- **Summary table** — sortable table reflecting the same filter slice as the charts

## Modules

| Module | Responsibility |
|--------|----------------|
| `config.py` | Labels, colors, path defaults |
| `data_processing.py` | Discovery, JSON/MD parsing, DataFrame build, filters |
| `visualization.py` | Altair chart builders (non-stacked bars, y-axis capped at 1.0) |
| `app.py` | Streamlit UI shell |

## Tests

```bash
pytest tests/tools/test_ablation_data_processing.py tests/tools/test_ablation_visualization.py
```

## Troubleshooting

- **No data found** — ensure `output_100/{dataset}_output_100/{dataset}/comparison_report.json` exists
- **Charts look summed** — select a single retrieval mode, or use the per-mode facet columns when multiple modes are active
- **Missing altair** — run `pip install altair>=5.0.0`
