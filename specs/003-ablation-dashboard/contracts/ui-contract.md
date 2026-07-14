# UI Contract: RAG Ablation Study Dashboard

Interactive Streamlit application (no network API). The contract defines the screen layout,
sidebar controls, and guaranteed behavior of charts and tables.

## Screen Layout

```text
┌─────────────────────────────────────────────────────────────────┐
│  Title: RAG Ablation Study Dashboard                            │
├──────────────┬──────────────────────────────────────────────────┤
│   SIDEBAR    │  MAIN AREA                                       │
│              │                                                  │
│  Data status │  [Scope: All Datasets | Single Dataset ▼]        │
│  warnings    │                                                  │
│              │  ── Overview / Dataset Charts ──                 │
│  Metrics □   │  [Altair grouped bar chart per selected metric]  │
│  Hit@3       │                                                  │
│  MRR         │  ── Summary Table ──                             │
│  P@3         │  [Sortable st.dataframe]                         │
│              │                                                  │
│  Modes □     │                                                  │
│  dense_only  │                                                  │
│  hybrid      │                                                  │
│  queries_only│                                                  │
│              │                                                  │
│  (optional   │                                                  │
│   approach   │                                                  │
│   filter)    │                                                  │
└──────────────┴──────────────────────────────────────────────────┘
```

### Section 1 — Header
- Title identifying the tool as the RAG Ablation Study Dashboard.
- Subtitle or caption noting data is loaded read-only from `output_100`.

### Section 2 — Sidebar filters
- **Metric multiselect**: Hit@3, MRR, Precision@3 (at least one must be selected; default: all three).
- **Mode multiselect**: dense_only, hybrid, queries_only (default: all three).
- **Scope control**: toggle or selectbox — "All datasets (combined)" vs a specific dataset name.
  - When a single dataset is selected, main charts switch to the dataset-level 4×3 layout.
  - Switching back to "All datasets" restores the cross-dataset overview (≤2 interactions, SC-002).
- Optional **approach filter** multiselect (all four approaches selected by default).

### Section 3 — Status banners
- Non-blocking warnings for:
  - No reports found under `output_100`.
  - Individual datasets skipped (malformed JSON, both reports missing).
  - Markdown fallback used for a dataset.
- Banners MUST NOT prevent the rest of the dashboard from rendering when partial data exists.

### Section 4 — Charts
- **All-datasets scope**: one grouped bar chart per selected metric.
  - x-axis: approach (labeled)
  - color: dataset
  - y-axis: metric value (Hit@3 / P@3 as %, MRR as decimal)
  - Interactive tooltips showing exact values.
- **Single-dataset scope**: one grouped bar chart per selected metric.
  - x-axis: retrieval mode (labeled)
  - color: approach (labeled)
  - y-axis: metric value
- When no metric is selected or filters yield empty data: charts replaced by an info message.

### Section 5 — Summary table
- `st.dataframe` showing filtered rows.
- Columns: Dataset, Approach, Mode, Hit@3, MRR, P@3, Total Claims, Hits, Source.
- User can sort by clicking column headers.
- Table rows MUST match the same `filtered_df` driving the charts (FR-009).

## Interaction Contract

| User action | Expected result |
|-------------|-----------------|
| Launch app with valid reports | Overview charts and table populate without manual setup (SC-001) |
| Select only `queries_only` mode | Charts and table show only queries_only rows (SC-004) |
| Deselect all metrics | Warning + no charts; table may still show or prompt to select a metric |
| Select single dataset | Charts switch to dataset-level layout; table filters to that dataset |
| Apply filters matching no rows | Empty-state message in chart and table areas (FR-013) |
| Sort table by MRR column | Rows reorder by MRR descending/ascending (SC-006) |

## Robustness Guarantees

- App loads even when `output_100` is missing, empty, or partially populated.
- No user interaction causes an unhandled exception.
- `output_100` files are never modified (FR-012).
- All function comments in source modules are English only (FR-014).

## Metric Display Format

| Metric | Display format | Example |
|--------|----------------|---------|
| Hit@3 | Percentage, 1 decimal | `84.2%` |
| Precision@3 | Percentage, 1 decimal | `30.5%` |
| MRR | Decimal, 3 places | `0.800` |
