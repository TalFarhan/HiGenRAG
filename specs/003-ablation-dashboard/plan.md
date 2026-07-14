# Implementation Plan: RAG Ablation Study Dashboard

**Branch**: `003-ablation-dashboard` | **Date**: 2026-06-08 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/003-ablation-dashboard/spec.md`

## Summary

Build a standalone Streamlit analytical dashboard under `tools/ablation_dashboard/` that scans
`output_100` for per-dataset ablation reports, prefers `comparison_report.json` for structured
extraction (with markdown fallback), transforms summarized metrics into Pandas DataFrames, and
presents an interactive comparative overview, dataset-level drill-down, sidebar filtering, and a
sortable summary table. The architecture enforces a strict separation of concerns: a pure
**data-processing module** owns discovery, parsing, normalization, and filtering; a pure
**visualization module** owns chart specifications; a thin **Streamlit app** owns layout, session
state, and widget wiring only. Charting uses **Altair** grouped bar charts rendered via
`st.altair_chart` for consistent, interactive comparisons across approaches, datasets, and retrieval
modes.

## Technical Context

**Language/Version**: Python 3.11 (matches existing project tooling)
**Primary Dependencies**: `streamlit` (UI shell), `pandas` (tabular model), `altair` (chart specs;
bundled/transitive with Streamlit — no new heavyweight deps). Python standard library (`pathlib`,
`json`, `dataclasses`, `re`) for discovery and parsing.
**Storage**: Local filesystem read-only access to `output_100/{dataset}_output_100/{dataset}/comparison_report.json`
(preferred) and `comparison_report.md` (fallback). No database, no writes.
**Testing**: `pytest` for the data-processing module (discovery, JSON parsing, markdown fallback,
DataFrame shaping, filter logic). Visualization tested via snapshot/smoke tests on chart-spec
generation (no browser). UI verified manually via `streamlit run`.
**Target Platform**: Local desktop (Windows/macOS/Linux), browser-based Streamlit session.
**Project Type**: Single-project internal analytical tool, separate from `src/` research pipeline and
existing `tools/speckit_prompt_builder/`.
**Performance Goals**: Full scan + parse of four JSON reports and chart render perceived as
instantaneous (<2s) on a typical dev machine; suitable for local single-user exploration.
**Constraints**: Read-only access to `output_100`; must not crash on missing/malformed/partial
reports; all internal function comments in English only (FR-014); charts and table must reflect
identical sidebar filter state (FR-009).
**Scale/Scope**: Four benchmark datasets (fiqa, hotpotqa, scifact, topiocqa) with four approaches ×
three retrieval modes × three core metrics; extensible to new datasets following the same folder
pattern.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

The project constitution (`.specify/memory/constitution.md`) is an unfilled template with no
ratified principles. We adopt the template's implied spirit:

- **Simplicity / YAGNI**: PASS — three focused modules under one tool directory; reuses existing
  `pandas`/`streamlit` deps; no database or service layer.
- **Testability**: PASS — data processing and chart builders are pure/testable without Streamlit.
- **Library/Tool separation**: PASS — lives under `tools/`, does not couple to `src/` pipeline except
  optionally mirroring label constants from `plot_ablation_results.py` patterns.

No violations; Complexity Tracking section intentionally omitted.

## Project Structure

### Documentation (this feature)

```text
specs/003-ablation-dashboard/
├── plan.md              # This file (/speckit.plan command output)
├── spec.md              # Feature specification
├── research.md          # Phase 0: technology & charting decisions
├── data-model.md        # Phase 1: entities and DataFrame schema
├── quickstart.md        # Phase 1: how to run and test
├── contracts/
│   └── ui-contract.md   # Phase 1: screen layout and interaction contract
└── checklists/
    └── requirements.md  # Spec quality checklist (from /speckit.specify)
```

### Source Code (repository root)

```text
tools/
└── ablation_dashboard/
    ├── __init__.py
    ├── app.py                 # Streamlit UI shell ONLY: layout, sidebar widgets, session state, wiring
    ├── data_processing.py     # Pure data layer: discovery, JSON/MD parsing, DataFrame build & filter
    ├── visualization.py     # Pure chart layer: Altair chart builders from filtered DataFrames
    ├── config.py              # Shared constants: paths, metric/mode/approach labels, color palette
    └── README.md              # Run instructions and module overview

tests/
└── tools/
    └── test_ablation_data_processing.py   # Unit tests for discovery, parsing, transforms, filters
    └── test_ablation_visualization.py     # Smoke tests: chart specs build without error on fixture data
```

**Structure Decision**: Three-module separation inside `tools/ablation_dashboard/`:

| Module | Responsibility | Must NOT contain |
|--------|----------------|------------------|
| `data_processing.py` | Scan `output_100`, load JSON (preferred) or MD (fallback), normalize cells into a canonical `metrics_df`, apply programmatic filters, return load warnings | Streamlit imports, chart code |
| `visualization.py` | Build Altair `Chart` objects for overview and dataset views from a filtered DataFrame | File I/O, Streamlit imports |
| `app.py` | Page layout, sidebar controls, dataset scope selector, call data layer → filter → viz → `st.altair_chart` / `st.dataframe` | Parsing logic, raw JSON handling |

`config.py` holds display labels and ordering reused by both `data_processing.py` (normalization) and
`visualization.py` (axis/legend labels), mirroring the established naming in
`src/plot_ablation_results.py` without importing from `src/` (keeps the tool self-contained).

## Logical Function Breakdown

### `data_processing.py` (pure data layer)

1. **`resolve_output_dir(base_dir: str | Path = "output_100") -> Path`**
   - Resolve scan root relative to repo root; overridable for tests.

2. **`discover_dataset_reports(base_dir) -> list[DatasetReportPaths]`**
   - Scan for `base_dir/{dataset}_output_100/{dataset}/`.
   - For each match, record `name`, `json_path`, `md_path` (paths may be missing).
   - Never raises; missing base dir → empty list.

3. **`load_json_report(json_path) -> ReportLoadResult`**
   - Parse `comparison_report.json`; extract `metadata` and `cells[]`.
   - Map each cell's `summary_metrics` (`hit_at_k`, `mrr`, `precision_at_k`, `total_claims`, `hits`)
     into flat rows. Never reads `detailed_results` (out of scope per spec).
   - Returns `OK` / `MISSING` / `MALFORMED` / `ERROR` with message; never raises.

4. **`load_markdown_report(md_path) -> ReportLoadResult`**
   - Fallback parser for the `4 x 3 metric matrix` table in `comparison_report.md`.
   - Regex/table parser extracts collection, mode columns, and the three core metrics.
   - Same `ReportLoadResult` contract as JSON loader.

5. **`load_dataset_metrics(dataset_entry) -> DatasetLoadResult`**
   - Prefer JSON; fall back to MD only when JSON is missing or unreadable (FR-003, FR-004).
   - Returns normalized rows + per-dataset warnings.

6. **`build_metrics_dataframe(load_results) -> tuple[pd.DataFrame, list[str]]`**
   - Concatenate all successful dataset loads into one canonical DataFrame.
   - Derive columns: `dataset`, `collection`, `approach` (suffix), `mode`, `hit_at_3`, `mrr`,
     `precision_at_3`, `total_claims`, `hits`, `source` (`json`|`markdown`).
   - Attach human-readable label columns (`approach_label`, `mode_label`, `metric_label` helpers).
   - Return aggregate warnings list for the UI banner.

7. **`apply_filters(df, *, metrics, modes, datasets, approaches) -> pd.DataFrame`**
   - Pure slice of `metrics_df` by sidebar selections; shared by charts and table (FR-009).

### `visualization.py` (pure chart layer)

1. **`build_overview_chart(df, metric: str) -> alt.Chart`**
   - Grouped bar chart: x = `approach_label`, y = metric value, color = `dataset` (or facet by dataset).
   - Used when scope = "All datasets (combined)".

2. **`build_dataset_chart(df, metric: str) -> alt.Chart`**
   - Grouped bar chart: x = `mode_label`, y = metric value, color = `approach_label`.
   - Mirrors the 4×3 matrix layout from the markdown reports.

3. **`build_metric_facets(df, metrics: list[str]) -> alt.Chart`**
   - Optional horizontal facet row per metric when multiple metrics selected.

4. **`format_metric_value(metric, value) -> str`**
   - Hit@3 and P@3 as percentages; MRR as 3-decimal float (consistent with reports).

### `app.py` (Streamlit shell)

1. **`render_sidebar(filters) -> FilterState`**
   - Metric multiselect (Hit@3, MRR, P@3), mode multiselect, optional approach filter.
   - Dataset scope: "All datasets" radio/tab vs single-dataset selectbox.

2. **`render_status_banner(warnings)`**
   - Non-blocking `st.warning` / `st.info` for skipped/malformed datasets.

3. **`render_overview_section(filtered_df, selected_metrics)`**
   - One `st.altair_chart` per selected metric (or faceted chart).

4. **`render_dataset_section(filtered_df, selected_metrics, dataset_name)`**
   - Dataset header + per-metric charts.

5. **`render_table_section(filtered_df)`**
   - `st.dataframe` with column config for sortable numeric display.

6. **`main()`**
   - `@st.cache_data` wrapper around `build_metrics_dataframe(load_all())` for fast reruns.
   - Wire sidebar → `apply_filters` → overview/dataset/table sections.
   - Empty-state message when filtered df is empty (FR-013).

## Charting Strategy

| View | Library | Chart type | Rationale |
|------|---------|------------|-----------|
| Overview (all datasets) | **Altair** via `st.altair_chart` | Grouped bar: approach × dataset, one chart per metric | Compare approaches across datasets at a glance; Altair handles categorical grouping and tooltips natively |
| Dataset drill-down | **Altair** via `st.altair_chart` | Grouped bar: mode × approach (4×3 matrix) | Matches the report's mental model and `plot_ablation_results.py` layout |
| Summary table | **Streamlit** `st.dataframe` | Sortable interactive table | Built-in column sorting; no extra dependency |
| Empty / error states | **Streamlit** `st.info` / `st.warning` | Text banners | No chart rendered when data absent |

**Why Altair over alternatives**:
- `st.bar_chart` / `st.line_chart`: too limited for multi-series grouped comparisons (no hue/facet control).
- **Plotly**: richer interactivity but adds a new dependency; overkill for local static ablation reports.
- **Matplotlib/Seaborn**: already used in `src/plot_ablation_results.py` for PNG export, but requires
  `st.pyplot` and is less interactive; better suited to batch figure generation than a live dashboard.

**Color palette**: Reuse the approach colors from `plot_ablation_results.py` (teal emphasis on
enriched variants, neutral grays for baselines) defined in `config.py` for visual consistency with
existing project figures.

## State Management (Streamlit)

- **Cached data load**: `build_metrics_dataframe` cached on file mtime or explicit cache key so
  sidebar filter changes rerun instantly without re-parsing JSON.
- **Session state keys**: `scope` (`all` | `dataset`), `active_dataset`, filter multiselects.
- **Filter propagation**: Single `apply_filters()` call produces `filtered_df` consumed by both
  chart and table sections in the same run (guarantees FR-009).
- **Refresh**: Re-run / browser refresh re-scans `output_100` (no file-watching).

## Edge-Case Handling Strategy

| Scenario | Data layer behavior | UI behavior |
|----------|---------------------|-------------|
| `output_100` missing | `discover_dataset_reports` → `[]` | "No ablation results found" info banner; empty charts replaced by message |
| JSON missing, MD present | `load_dataset_metrics` uses MD fallback | Warning noting fallback source |
| JSON malformed | Skip dataset, add warning | Overview uses remaining datasets; banner lists skipped set |
| Partial metrics in cell | Row included with `NaN` for missing fields | Chart omits/bar shows gap; table shows blank |
| Filters match nothing | `apply_filters` → empty df | Explicit empty-state: "No data matches the current filters" |
| New dataset folder added | Auto-discovered if pattern matches | Appears in overview without code change (FR-015) |

## Implementation Roadmap

### M1 — Scaffold & config
- Create `tools/ablation_dashboard/` package skeleton (`__init__.py`, `config.py`, `README.md`).
- Define constants: `RETRIEVAL_MODES`, `COLLECTION_SUFFIXES`, label maps, color palette, default
  `OUTPUT_DIR`.
- Add `tests/tools/` fixture directory with a minimal synthetic `comparison_report.json`.

### M2 — Data processing: discovery & JSON parsing (test-first)
- Implement `discover_dataset_reports`, `load_json_report`, `build_metrics_dataframe` (single dataset).
- Unit tests: all four datasets discovered from fixture tree; JSON cells map to expected rows;
  malformed JSON → warning not exception; missing file → skipped.

### M3 — Data processing: multi-dataset concat & markdown fallback
- Implement `load_markdown_report`, `load_dataset_metrics` (JSON-prefer, MD-fallback).
- Implement `apply_filters`.
- Unit tests: fallback path, partial availability, filter combinations, empty filter result.

### M4 — Visualization module
- Implement `build_overview_chart`, `build_dataset_chart`, `build_metric_facets` in `visualization.py`.
- Smoke tests: charts build from fixture DataFrame without error; correct encodings for metric columns.

### M5 — Streamlit shell & sidebar (P1 + P2 filters)
- Implement `app.py` with sidebar widgets (metric multiselect, mode filter including `queries_only`).
- Wire cached data load, status banners, and filter pipeline.
- Manual smoke: app launches with real `output_100` data.

### M6 — Overview view (P1)
- Render comparative overview charts for all datasets combined.
- Verify Hit@3, MRR, P@3 visible; skipped datasets reported (SC-001, SC-003).

### M7 — Dataset drill-down (P2)
- Add scope selector (All vs single dataset); dataset section with local 4×3 charts.
- Verify ≤2 interactions to switch views (SC-002).

### M8 — Sortable table & empty states (P3 + edge cases)
- Add summary table section with `st.dataframe` (sortable columns).
- Empty-state messages for no data / no filter matches.
- Verify table matches chart filters (SC-004, SC-006).

### M9 — Verification & documentation
- Run `pytest tests/tools/test_ablation_*.py`.
- Manual walkthrough: all four datasets, `queries_only` filter, missing JSON fallback, empty filters.
- Finalize `README.md` and `quickstart.md` alignment.

## Complexity Tracking

No constitution violations; section intentionally omitted.
