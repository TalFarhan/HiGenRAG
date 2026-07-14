# Tasks: RAG Ablation Study Dashboard

**Input**: Design documents from `/specs/003-ablation-dashboard/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/ui-contract.md, quickstart.md

**Tests**: Included for the data-processing and visualization modules per plan.md (M2–M4 test-first / smoke-test strategy). UI verified manually via `streamlit run`.

**Organization**: Tasks are grouped by implementation milestone (M1–M9) and mapped to user stories (US1–US4) for independent delivery.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (US1–US4) for story-phase tasks only
- All descriptions include exact file paths

## Path Conventions

- **Tool package**: `tools/ablation_dashboard/`
- **Tests**: `tests/tools/`
- **Fixtures**: `tests/tools/fixtures/ablation_dashboard/`

---

## Phase 1: Setup — M1 Scaffold & Config

**Purpose**: Create package skeleton, shared constants, test fixtures, and documentation stub.

**Milestone goal (M1)**: `tools/ablation_dashboard/` exists with `config.py` constants and a minimal synthetic JSON fixture for unit tests.

- [x] T001 Create package skeleton with `tools/ablation_dashboard/__init__.py`
- [x] T002 [P] Define `RETRIEVAL_MODES`, `COLLECTION_SUFFIXES`, label maps, color palette, and `OUTPUT_DIR` in `tools/ablation_dashboard/config.py`
- [x] T003 [P] Create documentation stub describing module layout and run command in `tools/ablation_dashboard/README.md`
- [x] T004 [P] Add minimal synthetic `comparison_report.json` fixture (metadata + cells with summary_metrics) under `tests/tools/fixtures/ablation_dashboard/fiqa_output_100/fiqa/comparison_report.json`

---

## Phase 2: Foundational — M2 Data Discovery & JSON Parsing, M3 Multi-Dataset & Fallback, M4 Visualization

**Purpose**: Pure data-processing and visualization modules that MUST be complete before any Streamlit UI work.

**⚠️ CRITICAL**: No user story UI work can begin until this phase is complete.

**Milestone goals**:
- **M2**: `discover_dataset_reports`, `load_json_report`, `build_metrics_dataframe` with unit tests
- **M3**: Markdown fallback, `load_dataset_metrics`, `apply_filters` with unit tests
- **M4**: Altair chart builders with smoke tests

### M2 — Discovery & JSON parsing (test-first)

- [x] T005 Define `DatasetReportPaths`, `ReportLoadStatus`, `ReportLoadResult`, and `MetricRow` dataclasses in `tools/ablation_dashboard/data_processing.py`
- [x] T006 Implement `resolve_output_dir()` in `tools/ablation_dashboard/data_processing.py`
- [x] T007 [P] Write unit tests for `discover_dataset_reports` (found, missing base dir, partial availability) in `tests/tools/test_ablation_data_processing.py`
- [x] T008 Implement `discover_dataset_reports()` in `tools/ablation_dashboard/data_processing.py`
- [x] T009 [P] Write unit tests for `load_json_report` (valid cells, malformed JSON, missing file) in `tests/tools/test_ablation_data_processing.py`
- [x] T010 Implement `load_json_report()` in `tools/ablation_dashboard/data_processing.py`
- [x] T011 [P] Write unit tests for `build_metrics_dataframe` single-dataset row shape and label columns in `tests/tools/test_ablation_data_processing.py`
- [x] T012 Implement `build_metrics_dataframe()` with derived `approach`, `approach_label`, `mode_label` columns in `tools/ablation_dashboard/data_processing.py`

### M3 — Multi-dataset concat, markdown fallback & filters

- [x] T013 [P] Write unit tests for `load_markdown_report` parsing the 4×3 metric matrix table in `tests/tools/test_ablation_data_processing.py`
- [x] T014 Implement `load_markdown_report()` in `tools/ablation_dashboard/data_processing.py`
- [x] T015 [P] Write unit tests for `load_dataset_metrics` JSON-prefer and MD-fallback paths in `tests/tools/test_ablation_data_processing.py`
- [x] T016 Implement `load_dataset_metrics()` and `load_all_datasets()` returning `DashboardLoadResult` in `tools/ablation_dashboard/data_processing.py`
- [x] T017 [P] Write unit tests for `apply_filters` (metric subset, `queries_only` mode, empty result) in `tests/tools/test_ablation_data_processing.py`
- [x] T018 Implement `apply_filters()` and `FilterState` dataclass in `tools/ablation_dashboard/data_processing.py`

### M4 — Visualization module

- [x] T019 [P] Write smoke tests verifying chart specs build from fixture DataFrame without error in `tests/tools/test_ablation_visualization.py`
- [x] T020 [P] Implement `format_metric_value()` in `tools/ablation_dashboard/visualization.py`
- [x] T021 Implement `build_overview_chart()` (grouped bar: approach × dataset) in `tools/ablation_dashboard/visualization.py`
- [x] T022 Implement `build_dataset_chart()` (grouped bar: mode × approach) in `tools/ablation_dashboard/visualization.py`
- [x] T023 [P] Implement `build_metric_facets()` optional multi-metric facet helper in `tools/ablation_dashboard/visualization.py`

**Checkpoint**: `pytest tests/tools/test_ablation_data_processing.py tests/tools/test_ablation_visualization.py` passes; data and chart modules usable without Streamlit.

---

## Phase 3: User Story 1 — Comparative Overview (Priority: P1) 🎯 MVP

**Goal**: Researcher opens the dashboard and immediately sees cross-dataset comparison charts for Hit@3, MRR, and Precision@3.

**Maps to**: M5 (app bootstrap) + M6 (overview view)

**Independent Test**: Launch with `output_100` reports present; overview renders all approaches across all datasets for all three metrics without further navigation (SC-001).

### Implementation for User Story 1

- [x] T024 [US1] Create `main()` entry point with page config, title, and repo-root `sys.path` bootstrap in `tools/ablation_dashboard/app.py`
- [x] T025 [US1] Implement `@st.cache_data` wrapper around `load_all_datasets()` + `build_metrics_dataframe()` in `tools/ablation_dashboard/app.py`
- [x] T026 [US1] Implement `render_status_banner()` for per-dataset load warnings in `tools/ablation_dashboard/app.py`
- [x] T027 [US1] Implement `render_overview_section()` calling `build_overview_chart()` per metric via `st.altair_chart` in `tools/ablation_dashboard/app.py`
- [x] T028 [US1] Wire default "All datasets" scope to show overview charts on launch in `tools/ablation_dashboard/app.py`

**Checkpoint**: MVP demo — `streamlit run tools/ablation_dashboard/app.py` shows cross-dataset overview with real `output_100` data.

---

## Phase 4: User Story 3 — Filter and Slice Data (Priority: P2)

**Goal**: Sidebar widgets filter metrics and retrieval modes; charts reflect the active filter slice.

**Maps to**: M5 (sidebar widgets) + empty-state handling shared with M8

**Independent Test**: Select only `queries_only` mode and a subset of metrics; charts update accordingly (SC-004).

### Implementation for User Story 3

- [x] T029 [US3] Implement `render_sidebar()` with metric multiselect and mode multiselect returning `FilterState` in `tools/ablation_dashboard/app.py`
- [x] T030 [US3] Wire single `apply_filters()` call feeding both overview and future table/chart sections in `tools/ablation_dashboard/app.py`
- [x] T031 [US3] Implement `render_empty_state()` info message when `filtered_df` is empty in `tools/ablation_dashboard/app.py`
- [x] T032 [US3] Add optional approach multiselect filter in `render_sidebar()` in `tools/ablation_dashboard/app.py`

**Checkpoint**: Sidebar metric/mode filters update overview charts in real time; empty filters show clear message (FR-013).

---

## Phase 5: User Story 2 — Dataset Drill-Down (Priority: P2)

**Goal**: User selects a single dataset and sees dedicated 4×3 local charts; can switch back to overview in ≤2 interactions.

**Maps to**: M7

**Independent Test**: Select FiQA from scope selector; view shows per-approach breakdown for that dataset only; switch back to All datasets restores overview (SC-002).

### Implementation for User Story 2

- [x] T033 [US2] Add scope selector ("All datasets" vs single dataset) with `st.session_state` in `tools/ablation_dashboard/app.py`
- [x] T034 [US2] Implement `render_dataset_section()` calling `build_dataset_chart()` per metric in `tools/ablation_dashboard/app.py`
- [x] T035 [US2] Filter `metrics_df` to `active_dataset` when scope is single-dataset in `tools/ablation_dashboard/app.py`
- [x] T036 [US2] Conditionally render overview vs dataset section based on scope in `tools/ablation_dashboard/app.py`

**Checkpoint**: Dataset drill-down and overview toggle work independently; both respect active sidebar filters.

---

## Phase 6: User Story 4 — Sortable Summary Table (Priority: P3)

**Goal**: Filtered summarized metrics displayed in a clean, sortable table matching chart data.

**Maps to**: M8

**Independent Test**: Open table section, sort by MRR column; rows reorder; table matches chart filter slice (SC-006, FR-009).

### Implementation for User Story 4

- [x] T037 [US4] Implement `render_table_section()` with `st.dataframe` in `tools/ablation_dashboard/app.py`
- [x] T038 [US4] Add `st.column_config` formatting (Hit@3/P@3 as percent, MRR as 3-decimal) in `tools/ablation_dashboard/app.py`
- [x] T039 [US4] Ensure table consumes the same `filtered_df` instance as chart sections in `tools/ablation_dashboard/app.py`
- [x] T040 [US4] Add global "no ablation results found" banner when `metrics_df` is empty on launch in `tools/ablation_dashboard/app.py`

**Checkpoint**: Table sortable by any metric column; filters apply identically to charts and table.

---

## Phase 7: Polish & Verification — M9

**Purpose**: Final verification, documentation, and cross-cutting quality checks.

**Milestone goal (M9)**: All tests pass; manual walkthrough complete; docs aligned.

- [x] T041 [P] Finalize run instructions, module overview, and troubleshooting notes in `tools/ablation_dashboard/README.md`
- [x] T042 [P] Verify all function comments in `tools/ablation_dashboard/data_processing.py`, `visualization.py`, and `app.py` are English-only (FR-014)
- [x] T043 Run full test suite: `pytest tests/tools/test_ablation_data_processing.py tests/tools/test_ablation_visualization.py`
- [x] T044 Manual walkthrough per `specs/003-ablation-dashboard/quickstart.md` (all four datasets, `queries_only` filter, missing-report edge case)
- [x] T045 [P] Align `specs/003-ablation-dashboard/quickstart.md` with finalized README if any command paths changed

---

## Dependencies & Execution Order

### Phase Dependencies

```text
Phase 1 (M1 Setup)
    ↓
Phase 2 (M2–M4 Foundational) — BLOCKS all UI phases
    ↓
Phase 3 (US1 / M5+M6 Overview) — MVP
    ↓
Phase 4 (US3 / M5 Filters) — can start after US1 bootstrap (T024–T025)
    ↓
Phase 5 (US2 / M7 Drill-down)
    ↓
Phase 6 (US4 / M8 Table)
    ↓
Phase 7 (M9 Polish)
```

### User Story Dependencies

| Story | Depends on | Can test independently after |
|-------|------------|------------------------------|
| **US1** (P1) | Phase 2 complete | Phase 3 checkpoint |
| **US3** (P2) | US1 bootstrap (T024–T025) | Phase 4 checkpoint |
| **US2** (P2) | US1 + US3 (filters wired) | Phase 5 checkpoint |
| **US4** (P3) | US3 (`filtered_df` pipeline) | Phase 6 checkpoint |

### Milestone → Phase Mapping

| Milestone | Phase | Task IDs |
|-----------|-------|----------|
| M1 Scaffold & config | Phase 1 | T001–T004 |
| M2 Discovery & JSON | Phase 2 | T005–T012 |
| M3 Fallback & filters | Phase 2 | T013–T018 |
| M4 Visualization | Phase 2 | T019–T023 |
| M5 Streamlit shell & sidebar | Phase 3 + 4 | T024–T026, T029–T032 |
| M6 Overview view | Phase 3 | T027–T028 |
| M7 Dataset drill-down | Phase 5 | T033–T036 |
| M8 Table & empty states | Phase 4 + 6 | T031, T040, T037–T039 |
| M9 Verification | Phase 7 | T041–T045 |

### Parallel Opportunities

**Phase 1** — run in parallel after T001:
- T002, T003, T004

**Phase 2** — test/impl pairs can be staggered; these have no mutual file conflicts:
- T007+T008, T009+T010, T011+T012 (sequential pairs)
- T019, T020, T023 in parallel once T012 delivers fixture DataFrame helper

**Phase 7** — parallel:
- T041, T042, T045

### Parallel Example: Phase 2 test-first pairs

```bash
# After T005–T006, launch test writing in parallel:
T007  # tests for discover_dataset_reports
T009  # tests for load_json_report
T011  # tests for build_metrics_dataframe

# Then implement matching functions sequentially per pair.
```

### Parallel Example: Phase 1 scaffold

```bash
# After T001 creates __init__.py:
T002  # config.py
T003  # README.md
T004  # fixture JSON
```

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Complete Phase 1: Setup (M1) — T001–T004
2. Complete Phase 2: Foundational (M2–M4) — T005–T023
3. Complete Phase 3: User Story 1 (M5+M6) — T024–T028
4. **STOP and VALIDATE**: `streamlit run tools/ablation_dashboard/app.py` with real `output_100`
5. Demo cross-dataset overview

### Incremental Delivery

1. Setup + Foundational → pure modules tested
2. Add US1 → MVP overview dashboard
3. Add US3 → interactive filtering
4. Add US2 → dataset drill-down
5. Add US4 → sortable table
6. Polish (M9) → full verification

### Suggested commit boundaries

- After T004: `feat(ablation-dashboard): scaffold package and fixtures`
- After T023: `feat(ablation-dashboard): data processing and visualization modules`
- After T028: `feat(ablation-dashboard): overview dashboard MVP`
- After T032: `feat(ablation-dashboard): sidebar filters`
- After T036: `feat(ablation-dashboard): dataset drill-down`
- After T040: `feat(ablation-dashboard): sortable summary table`
- After T045: `chore(ablation-dashboard): verification and docs`

---

## Notes

- `[P]` tasks touch different files and can be assigned in parallel once their prerequisites complete.
- `[USn]` labels map tasks to spec user stories for traceability.
- `data_processing.py` and `visualization.py` MUST NOT import Streamlit.
- `app.py` MUST NOT contain JSON parsing or Altair encoding logic — only wiring.
- Per-claim `detailed_results` in JSON are out of scope; only `summary_metrics` are loaded.
- All internal function comments MUST be written in English only (FR-014).
