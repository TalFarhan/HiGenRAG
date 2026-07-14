# Phase 1 Data Model: RAG Ablation Study Dashboard

The dashboard is read-only and persists nothing. "Data" means in-memory values and the canonical
Pandas DataFrame that flows from the data-processing module through filters to charts and tables.

## Entity: DatasetReportPaths

Represents one dataset discovered under the scan root.

| Field       | Type            | Description |
|-------------|-----------------|-------------|
| `name`      | `str`           | Dataset slug (e.g., `fiqa`) derived from folder pattern |
| `json_path` | `Path \| None`  | Resolved path to `comparison_report.json` if present |
| `md_path`   | `Path \| None`  | Resolved path to `comparison_report.md` if present |
| `base_dir`  | `Path`          | Parent dataset directory (`.../fiqa/`) |

**Discovery rule**: `discover_dataset_reports("output_100")` matches
`output_100/{name}_output_100/{name}/` and records both report paths. Sorted by `name`. Never raises.

## Entity: ReportLoadStatus (enumeration)

| Value       | Meaning |
|-------------|---------|
| `OK`        | Report parsed successfully; rows extracted |
| `MISSING`   | Neither JSON nor MD report exists |
| `MALFORMED` | File exists but structure could not be parsed |
| `ERROR`     | OS/permission/read failure |

## Entity: ReportLoadResult

Returned by `load_json_report` / `load_markdown_report`.

| Field      | Type                 | Description |
|------------|----------------------|-------------|
| `status`   | `ReportLoadStatus`   | Outcome of the load attempt |
| `dataset`  | `str`                | Dataset name |
| `source`   | `str`                | `"json"` or `"markdown"` |
| `rows`     | `list[MetricRow]`    | Normalized metric rows (empty unless `OK`) |
| `metadata` | `dict[str, Any]`     | Run metadata from JSON `metadata` block (optional) |
| `message`  | `str`                | Human-readable status for UI banners |

## Entity: MetricRow

One summarized ablation cell: a unique `(dataset, collection, mode)` combination.

| Field            | Type    | JSON source field | Description |
|------------------|---------|-------------------|-------------|
| `dataset`        | `str`   | derived           | Dataset slug |
| `collection`     | `str`   | `cell.collection` | Full collection name (e.g., `fiqa_fixed_token`) |
| `approach`       | `str`   | derived           | Suffix after dataset prefix (e.g., `fixed_token`) |
| `mode`           | `str`   | `cell.mode`       | `dense_only`, `hybrid`, or `queries_only` |
| `hit_at_3`       | `float` | `summary_metrics.hit_at_k` | Hit@3 as fraction 0–1 |
| `mrr`            | `float` | `summary_metrics.mrr` | Mean reciprocal rank |
| `precision_at_3` | `float` | `summary_metrics.precision_at_k` | Precision@3 as fraction 0–1 |
| `total_claims`   | `int`   | `summary_metrics.total_claims` | Optional supporting count |
| `hits`           | `int`   | `summary_metrics.hits` | Optional supporting count |
| `source`         | `str`   | —                 | `"json"` or `"markdown"` |

**Derived label fields** (added during DataFrame build, not stored in source files):

| Field            | Type  | Source |
|------------------|-------|--------|
| `approach_label` | `str` | `config.SUFFIX_LABELS[approach]` |
| `mode_label`     | `str` | `config.MODE_LABELS[mode]` |
| `dataset_label`  | `str` | Title-cased dataset name |

**Validation / invariants**:
- `approach` is the collection name with the `{dataset}_` prefix stripped.
- Core metrics may be `NaN` if absent in source; row is still included.
- `detailed_results` per claim are never loaded into the dashboard model (out of scope).

## Entity: metrics_df (Pandas DataFrame)

The canonical tabular model consumed by filters, charts, and table.

| Column           | Dtype   | Required | Notes |
|------------------|---------|----------|-------|
| `dataset`        | string  | yes      | Sort key for overview |
| `collection`     | string  | yes      | Raw collection name |
| `approach`       | string  | yes      | Method suffix |
| `approach_label` | string  | yes      | Display label |
| `mode`           | string  | yes      | Retrieval mode slug |
| `mode_label`     | string  | yes      | Display label |
| `hit_at_3`       | float   | yes      | May be NaN |
| `mrr`            | float   | yes      | May be NaN |
| `precision_at_3` | float   | yes      | May be NaN |
| `total_claims`   | Int64   | no       | Nullable integer |
| `hits`           | Int64   | no       | Nullable integer |
| `source`         | string  | yes      | `json` or `markdown` |

**Row grain**: one row per `(dataset, collection, mode)` — typically 4 approaches × 3 modes × N datasets.

## Entity: FilterState

Sidebar selections applied by `apply_filters`.

| Field        | Type              | Default | Description |
|--------------|-------------------|---------|-------------|
| `metrics`    | `list[str]`       | all three | Subset of `hit_at_3`, `mrr`, `precision_at_3` |
| `modes`      | `list[str]`       | all three | Subset of retrieval modes |
| `datasets`   | `list[str] \| None` | all   | Restrict to specific datasets (used in overview) |
| `approaches` | `list[str] \| None` | all   | Optional approach filter |
| `scope`      | `str`             | `"all"` | `"all"` or `"dataset"` |
| `active_dataset` | `str \| None` | `None`  | Required when `scope == "dataset"` |

## Entity: DashboardLoadResult

Returned to the UI on startup.

| Field       | Type              | Description |
|-------------|-------------------|-------------|
| `metrics_df`| `pd.DataFrame`    | Combined DataFrame (may be empty) |
| `warnings`  | `list[str]`       | Non-blocking messages for skipped/malformed datasets |
| `datasets`  | `list[str]`       | Successfully loaded dataset names |

## State Transitions

```text
App launch
  → discover_dataset_reports()
  → for each dataset: load_dataset_metrics() [JSON prefer → MD fallback]
  → build_metrics_dataframe() → metrics_df + warnings
  → [cached until file mtime changes]

User changes sidebar filter
  → apply_filters(metrics_df, FilterState) → filtered_df
  → visualization.build_*_chart(filtered_df) → st.altair_chart
  → st.dataframe(filtered_df)

User switches scope to single dataset
  → FilterState.scope = "dataset", active_dataset set
  → dataset charts use rows where dataset == active_dataset

Empty filtered_df
  → skip charts; show empty-state message (FR-013)
```
