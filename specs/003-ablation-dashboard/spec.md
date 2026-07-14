# Feature Specification: RAG Ablation Study Dashboard

**Feature Branch**: `003-ablation-dashboard`  
**Created**: 2026-06-08  
**Status**: Draft  
**Input**: User description: "Define a NEW Streamlit application that will serve as an analytical and visual dashboard to analyze the ablation study results of the RAG engine. Created in a separate directory (e.g., tools/ablation_dashboard). Data source: scan output_100 and extract data from report files (preferring comparison_report.json over markdown) across FiQA, HotpotQA, SciFact, and TopiOCQA. Provide a comparative overview, dataset-level resolution, sidebar filtering/slicing, and a sortable tabular data display. All internal function comments MUST be written in English only."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Compare all approaches across all datasets (Priority: P1)

A researcher opens the dashboard and immediately sees a comparative overview that aggregates results from every available dataset. They can visually compare how each chunking/retrieval approach (e.g., fixed-token, LLM boundary, semantic GMM, semantic GMM forced) performs on core retrieval metrics (Hit@3, MRR, Precision@3) so they can identify which approach is strongest overall.

**Why this priority**: This is the primary reason the tool exists — giving a single, at-a-glance comparison of all approaches is the core value proposition and constitutes a usable MVP on its own.

**Independent Test**: Launch the dashboard with the existing `output_100` reports present. Confirm the overview renders charts comparing every approach across the combined datasets for Hit@3, MRR, and Precision@3 without requiring any further navigation.

**Acceptance Scenarios**:

1. **Given** valid `comparison_report.json` files exist for all four datasets, **When** the user opens the dashboard, **Then** the overview displays charts comparing each approach across all datasets for Hit@3, MRR, and Precision@3.
2. **Given** the overview is displayed, **When** the user inspects a chart, **Then** each approach is clearly labeled and distinguishable, and the metric being shown is clearly identified.
3. **Given** a dataset is missing or its report is unreadable, **When** the user opens the dashboard, **Then** the overview renders using the available datasets and clearly indicates which datasets were skipped.

---

### User Story 2 - Drill into a single dataset (Priority: P2)

A researcher wants to focus on one dataset (e.g., FiQA) to see its dedicated score breakdown and local charts, so they can understand approach behaviour specific to that dataset rather than the aggregate.

**Why this priority**: After the overview reveals an interesting pattern, users need to drill down to validate it per dataset. It builds directly on P1 but is not required for the first usable slice.

**Independent Test**: Select a specific dataset from the selector and confirm the view updates to show only that dataset's metrics and charts.

**Acceptance Scenarios**:

1. **Given** the dashboard is open, **When** the user selects a specific dataset, **Then** the view shows that dataset's per-approach metric breakdown and local charts.
2. **Given** a dataset is selected, **When** the user switches back to the combined/overview view, **Then** the comparative all-dataset view is restored.

---

### User Story 3 - Filter and slice the charted data (Priority: P2)

A researcher uses sidebar widgets to narrow what is charted — for example selecting only specific metrics to display, or filtering to the `queries_only` retrieval mode — so they can isolate the comparison they care about and reduce visual clutter.

**Why this priority**: Filtering greatly increases analytical usefulness and is expected for an exploratory dashboard, but the dashboard is still usable for comparison without it.

**Independent Test**: Toggle sidebar filters (metric selection and retrieval-mode selection) and confirm the charts update to reflect only the selected metrics/mode.

**Acceptance Scenarios**:

1. **Given** the dashboard is open, **When** the user selects a subset of metrics in the sidebar, **Then** only the selected metrics are charted.
2. **Given** the dashboard is open, **When** the user filters to the `queries_only` mode, **Then** the charts and tables show data only for that retrieval mode.
3. **Given** filters are applied, **When** filters result in no matching data, **Then** the dashboard shows a clear empty-state message instead of a broken or blank chart.

---

### User Story 4 - View summarized data as a sortable table (Priority: P3)

A researcher views a clean, sortable table of the summarized metrics so they can read exact numeric values, sort by any metric, and copy/export the underlying numbers for reporting.

**Why this priority**: Tabular precision complements the charts but is secondary to the visual comparison and drill-down flows.

**Independent Test**: Open the table section, sort by a metric column, and confirm rows reorder according to the selected column.

**Acceptance Scenarios**:

1. **Given** report data is loaded, **When** the user opens the table section, **Then** a table shows one row per (dataset, approach, mode) with the summarized metrics.
2. **Given** the table is displayed, **When** the user sorts by a metric column, **Then** rows reorder by that column's values.
3. **Given** sidebar filters are active, **When** the user views the table, **Then** the table reflects the same filtered slice as the charts.

---

### Edge Cases

- **No reports found**: When `output_100` contains no readable report files, the dashboard shows a clear, friendly message explaining that no ablation results were found and where they are expected.
- **Partial datasets**: When only some of the four datasets have reports, the dashboard works with whatever is available and indicates which datasets are missing.
- **Malformed/unreadable JSON**: When a `comparison_report.json` is malformed, the dashboard skips that dataset gracefully (without crashing) and surfaces a non-blocking warning.
- **JSON missing but markdown present**: When `comparison_report.json` is absent for a dataset but `comparison_report.md` exists, the dashboard falls back to the markdown report for that dataset.
- **Missing metric in a cell**: When a particular metric is absent for an approach/mode, the dashboard omits or marks that point rather than failing.
- **Empty filter result**: When applied filters match no data, an explicit empty-state message replaces charts/tables.
- **New dataset added later**: When a new dataset directory appears under `output_100` following the same structure, it is automatically picked up without code changes.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The dashboard MUST be a standalone application housed in its own directory (e.g., `tools/ablation_dashboard`), separate from existing tools and pipeline code.
- **FR-002**: The dashboard MUST automatically discover datasets by scanning the `output_100` directory for report files, supporting at least FiQA, HotpotQA, SciFact, and TopiOCQA.
- **FR-003**: The dashboard MUST extract metric data from `comparison_report.json` as the preferred source for reliable, structured extraction.
- **FR-004**: The dashboard MUST fall back to the markdown report (`comparison_report.md`) for a dataset only when its JSON report is missing or unreadable.
- **FR-005**: The dashboard MUST present a comparative overview that compares every approach across all available datasets combined, visualizing Hit@3, MRR, and Precision@3.
- **FR-006**: The dashboard MUST allow the user to select a specific dataset and view a dedicated per-approach score breakdown and local charts for that dataset.
- **FR-007**: The dashboard MUST provide sidebar controls to filter/slice the charted data, including (a) selecting which metrics to display and (b) filtering by retrieval mode (including a `queries_only` filter).
- **FR-008**: The dashboard MUST provide a section displaying the summarized data in a clean, sortable table, where the user can sort by any metric column.
- **FR-009**: Charts and tables MUST consistently reflect the currently active sidebar filters (a filter applied in the sidebar applies to both charts and the table).
- **FR-010**: The dashboard MUST handle missing, partial, or malformed reports gracefully — skipping unreadable datasets, continuing with available data, and surfacing clear, non-blocking messages.
- **FR-011**: The dashboard MUST clearly label all approaches, datasets, metrics, and retrieval modes shown in charts and tables so results are unambiguous.
- **FR-012**: The dashboard MUST NOT modify, write to, or delete any files under `output_100` (read-only access to source data).
- **FR-013**: The dashboard MUST present an explicit empty-state message when active filters or missing data result in no chartable/tabular content.
- **FR-014**: All internal function comments in the dashboard's source code MUST be written in English only.
- **FR-015**: The dashboard MUST automatically include any newly added dataset that follows the existing `output_100` directory and report-file structure, without requiring code changes.

### Key Entities *(include if feature involves data)*

- **Dataset**: A benchmark corpus for which ablation results exist (FiQA, HotpotQA, SciFact, TopiOCQA). Identified by name; maps to a report location under `output_100`.
- **Approach (Collection/Method)**: A chunking/retrieval configuration evaluated in the ablation study (e.g., fixed-token, LLM boundary/chunks, enriched/semantic-GMM chunks, enriched forced). Belongs to a dataset.
- **Retrieval Mode**: The query mode under which an approach was evaluated (e.g., `dense_only`, `hybrid`, `queries_only`).
- **Metric Result Cell**: The combination of (dataset, approach, retrieval mode) holding summarized metrics — Hit@3, MRR, Precision@3, plus supporting counts such as total claims, hits, and misses.
- **Report**: The per-dataset source artifact (`comparison_report.json` preferred, `comparison_report.md` fallback) from which metric cells are extracted, including run metadata (methods, top_k, models used).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: With the existing `output_100` reports present, a user can open the dashboard and see a complete cross-dataset comparison of all approaches for Hit@3, MRR, and Precision@3 without any manual data preparation.
- **SC-002**: A user can switch from the combined overview to any single dataset's detailed view in no more than two interactions.
- **SC-003**: 100% of datasets that have a valid report under `output_100` are represented in the overview; datasets without valid reports are clearly reported as skipped.
- **SC-004**: Applying any sidebar filter (metric subset or `queries_only` mode) updates both charts and the table to reflect only the selected slice.
- **SC-005**: The dashboard never crashes due to a missing or malformed report; in all such cases it continues running and shows an informative message.
- **SC-006**: A user can sort the summary table by any metric column and read exact numeric values for every (dataset, approach, mode) combination.

## Assumptions

- The dashboard is built with Streamlit, consistent with the existing `tools/` conventions in this project (e.g., the SpecKit prompt builder tool).
- The `output_100` directory follows the structure `output_100/{dataset}_output_100/{dataset}/comparison_report.json` (with a markdown counterpart `comparison_report.md`), as observed in the current repository.
- "Approaches" correspond to the per-collection rows in each report (e.g., `*_fixed_token`, `*_llm_chunks`, `*_enriched_chunks`, `*_enriched_chunks_forced`).
- "Core metrics" refers to Hit@3, MRR, and Precision@3 (P@3) as found in each report's summary metrics; additional supporting metrics (total claims, hits) may be shown but are not required.
- Retrieval modes include `dense_only`, `hybrid`, and `queries_only`, matching the modes present in the reports.
- The dashboard is read-only with respect to the source data and is intended for local/single-user analytical use; multi-user scale and authentication are out of scope.
- Detailed per-claim retrieval results in the JSON are out of scope for charting in this version; the focus is on summarized metrics. (They may be used internally if helpful but are not a primary view.)
- The four named datasets are the current set; the discovery mechanism should accommodate additional datasets that follow the same structure.
