# Tasks: Dense Fusion (Multi-Vector) Retrieval Mode

**Input**: User feature request (no prior spec.md/plan.md); tasks derived directly from the existing codebase.
**Feature Dir**: `specs/004-dense-fusion-retrieval/`
**Tests**: Not explicitly requested. No TDD phase is generated. The only test tasks below are *maintenance* tasks required to keep the existing suite green after mode enumeration changes.

## Feature Summary

Add a **4th** retrieval mode `dense_fusion` (Multi-Vector Retrieval) to the ablation evaluation
framework. It performs **two parallel semantic dense vector searches** and fuses their ranked
results with **Reciprocal Rank Fusion (RRF)**:

1. Dense search over the **base chunk-body** collection (same vectors used by `dense_only`).
2. Dense search over the **`_queries_only` sibling** collection (dense vectors built from the
   joined anchor queries — same vectors used by `queries_only`).

Both are semantic dense searches, so they are fused with **plain (equal-weight) RRF** via the
existing `_reciprocal_rank_fusion` helper, fusing on the returned pipe-joined doc-id rows so the
result is independent of any point-id alignment assumptions.

### Hard Constraints (from the request)

- **APPEND-ONLY**: Do NOT modify, replace, or delete the existing modes `dense_only`, `hybrid`,
  or `queries_only`. Every change adds the new mode *alongside* them. Existing branches, weights,
  and behaviours must remain byte-for-byte unchanged.
- **English-only comments**: Any code comment written inside functions MUST be in English only.
- The `both` compound mode stays unchanged (`dense_only` + `hybrid`). Extending `all` to append a
  new cell is additive (existing cells and their output are unchanged).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- File paths are absolute-from-repo-root.

## Path Conventions

- Core retrieval/evaluation: `src/evaluation_framework.py`
- Orchestrator: `src/run_comparison.py`
- Charts: `src/plot_ablation_results.py`
- Dashboard: `tools/ablation_dashboard/`
- Tests: `tests/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Introduce the new mode identifier and fusion constants without touching existing logic.

- [X] T001 Add the mode identifier and fusion constants in `src/evaluation_framework.py`: define `MODE_DENSE_FUSION = "dense_fusion"` immediately after the existing `MODE_ALL` constant (~line 915), and add equal-weight RRF fusion constants for the two dense lists near `RRF_DENSE_WEIGHT`/`RRF_LEXICAL_WEIGHT` (~lines 48-53), e.g. `DENSE_FUSION_PRIMARY_WEIGHT = 0.5` and `DENSE_FUSION_SECONDARY_WEIGHT = 0.5`. Append only; leave all existing constants unchanged.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Register the mode so it can be selected and validated everywhere. MUST complete before US1.

**⚠️ CRITICAL**: The search + evaluation work in US1 depends on the mode being a recognized, supported value.

- [X] T002 Append `MODE_DENSE_FUSION` to the `SUPPORTED_MODES` tuple in `src/evaluation_framework.py` (~lines 916-922) as an additional entry — do NOT remove or reorder existing entries.
- [X] T003 [P] Extend the modes documentation comment block in `src/evaluation_framework.py` (~lines 898-910) with an English-only bullet describing `dense_fusion` (two parallel dense searches over the base + `_queries_only` collections, fused with plain RRF). Comment text only; no logic change.

**Checkpoint**: `dense_fusion` is an accepted `--mode` value and passes the `SUPPORTED_MODES` guard.

---

## Phase 3: User Story 1 - Run dense_fusion retrieval end-to-end (Priority: P1) 🎯 MVP

**Goal**: A user can run `--mode dense_fusion` and get a valid (collection, dense_fusion) evaluation cell with Hit@K / MRR / P@K computed from RRF-fused dual dense searches.

**Independent Test**: With existing Qdrant collections (base + `_queries_only` siblings) present, run `python -m src.evaluation_framework --collections <base_coll> --mode dense_fusion --db-path output/<dataset>/qdrant_db` and confirm one `dense_fusion` cell is produced with non-degenerate metrics, and that a run with `--mode dense_only`/`hybrid`/`queries_only` produces byte-identical results to before this feature.

### Implementation for User Story 1

- [X] T004 [US1] Implement `_search_dense_fusion(client, model, query, top_k, primary_collection_name, secondary_collection_name)` in `src/evaluation_framework.py`, placed after `_search_enriched` (~after line 389). It performs two dense searches by calling the existing `_search_baseline` against `primary_collection_name` (chunk-body vectors) and `secondary_collection_name` (anchor-query vectors) with an over-fetch limit, builds two ranked doc-id lists, fuses them with `_reciprocal_rank_fusion(ranked_lists, k=RRF_K, list_weights=[DENSE_FUSION_PRIMARY_WEIGHT, DENSE_FUSION_SECONDARY_WEIGHT])`, and returns the top-`top_k` `(doc_ids, scores)`. English-only comments; reuse existing helpers, do not modify `_search_baseline`/`_search_enriched`.
- [X] T005 [US1] Extend `_run_collection_search` in `src/evaluation_framework.py` (~lines 1016-1057) to add a new `secondary_collection_name: str | None = None` parameter and a new `elif effective_mode == MODE_DENSE_FUSION:` branch that calls `_search_dense_fusion`. Leave the existing `dense_only`/`queries_only` and `hybrid` branches untouched.
- [X] T006 [US1] Update `run_single_collection_evaluation` in `src/evaluation_framework.py` (~lines 1060-1168): add `MODE_DENSE_FUSION` to the allowed-mode guard (~line 1085), add a `secondary_collection_name: str | None = None` parameter, implement a sibling-missing safe fallback (if `dense_fusion` requested but `secondary_collection_name` is missing/absent from Qdrant, fall back to `dense_only` and set `fell_back_to_dense_only=True`), and forward `secondary_collection_name` into the `_run_collection_search` call. Do not change existing hybrid fallback behaviour.
- [X] T007 [US1] Wire `dense_fusion` into `run_ablation_evaluation` in `src/evaluation_framework.py` (~lines 1249-1287): when `run_mode == MODE_DENSE_FUSION`, keep `coll` as the primary collection and resolve the secondary from `queries_only_map`/`default_queries_only_collection_name(coll)`; if the secondary is missing from `existing`, skip the cell with a clear warning (mirroring the `queries_only` skip), else pass it as `secondary_collection_name` to `run_single_collection_evaluation`. Preserve the existing per-mode branches.
- [X] T008 [US1] Append `MODE_DENSE_FUSION` to the `MODE_ALL` expansion in `_resolve_modes_for_run` in `src/evaluation_framework.py` (~lines 1171-1177) so `--mode all` runs the 4th cell; keep the `both` branch returning only `(dense_only, hybrid)` unchanged.
- [X] T009 [US1] Update the `--mode` argument help text in `src/evaluation_framework.py` `main()` (~lines 1577-1588) to describe `dense_fusion`; the `choices=SUPPORTED_MODES` binding already accepts it, so no choices list is edited.

**Checkpoint**: `dense_fusion` runs as a standalone mode and as part of `--mode all`; existing modes produce unchanged output.

---

## Phase 4: User Story 2 - See dense_fusion in reports, charts, and dashboard (Priority: P2)

**Goal**: The `dense_fusion` cell surfaces in the Markdown matrix, the JSON report, the generated charts, and the Streamlit dashboard alongside the other three modes.

**Independent Test**: Regenerate a comparison report with `--mode all`; confirm the Markdown matrix shows a `dense_fusion` column, the JSON `cells` include `mode="dense_fusion"`, the charts render a Dense Fusion series, and the dashboard lists/filters the Dense Fusion mode.

### Implementation for User Story 2

- [X] T010 [US2] Make the Markdown matrix modes dynamic in `write_comparison_markdown` in `src/evaluation_framework.py` (~lines 1383-1412): detect the presence of `dense_fusion` summaries (like the existing `has_queries_only` check) and append it to `matrix_modes` when present. Additive — when no `dense_fusion` cells exist the table is unchanged. (JSON output via `_summary_to_dict` is already mode-generic and needs no change.)
- [X] T011 [P] [US2] Add `"dense_fusion"` to `RETRIEVAL_MODES` (line 40) and a `"dense_fusion": "Dense Fusion"` entry to `MODE_LABELS` (~lines 51-55) in `src/plot_ablation_results.py`.
- [X] T012 [P] [US2] Add `"dense_fusion"` to `RETRIEVAL_MODES` (line 26) and a `"dense_fusion": "Dense Fusion"` entry to `MODE_LABELS` (~lines 35-39) in `tools/ablation_dashboard/config.py`.
- [X] T013 [US2] Update the Markdown fallback parser in `tools/ablation_dashboard/data_processing.py` (~lines 347-392) to tolerate an optional `dense_fusion` column: extend the header detection and the `mode_metrics` mapping to read the extra triple of columns only when present, so preferred-JSON parsing (already mode-generic) and Markdown parsing both handle the 4th mode without breaking existing 3-mode reports.

**Checkpoint**: All reporting and visualization surfaces display the 4th mode; legacy 3-mode reports still parse.

---

## Phase 5: User Story 3 - Orchestrator + documentation coverage (Priority: P3)

**Goal**: The end-to-end orchestrator advertises `dense_fusion`, and the docs describe the new mode.

**Independent Test**: Run `python -m src.run_comparison --dataset scifact --mode dense_fusion --skip-chunking --skip-enrichment --skip-indexing` and confirm the mode is accepted end-to-end; confirm docs mention the mode.

### Implementation for User Story 3

- [X] T014 [US3] Update the `--mode` help text in `src/run_comparison.py` `main()` (~lines 696-705) to mention `dense_fusion`. The `queries_only`-sibling map is already forwarded to `run_ablation_evaluation` (line 595), so `dense_fusion` reuses it with no signature change.
- [X] T015 [P] [US3] Update the module docstrings in `src/run_comparison.py` (~lines 12-14) and `src/evaluation_framework.py` (~lines 1-9) to note the 4th `dense_fusion` mode. English-only.
- [X] T016 [P] [US3] Document `dense_fusion` in `docs/architecture.md` and `tools/ablation_dashboard/README.md` (what it does: dual dense search over base + anchor-query indexes fused with plain RRF).

**Checkpoint**: Orchestrator and docs fully cover the new mode.

---

## Phase 6: Polish & Cross-Cutting Concerns

- [X] T017 [P] Update mode-enumeration assertions/fixtures in `tests/tools/test_ablation_data_processing.py` and `tests/tools/test_ablation_visualization.py` so they include the new `dense_fusion` mode and keep the suite green (maintenance only, not TDD).
- [X] T018 Run the project checks from the repo `src` dir: `cd src; pytest; ruff check .` and fix any regressions introduced by the append-only changes. (Note: `ruff` is not installed in this environment; `pytest tests/tools` passes 52/52 and all edited modules byte-compile with no linter errors.)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately (T001).
- **Foundational (Phase 2)**: Depends on T001 — BLOCKS all user stories.
- **User Story 1 (Phase 3)**: Depends on Phase 2. This is the MVP.
- **User Story 2 (Phase 4)**: Depends on Phase 2; T010 depends on US1 producing `dense_fusion` summaries, but T011/T012 are pure enumeration edits that can proceed in parallel any time after Phase 2.
- **User Story 3 (Phase 5)**: Depends on Phase 2; independent of US2.
- **Polish (Phase 6)**: T017 depends on T011/T012; T018 runs last.

### User Story Dependencies

- **US1 (P1)**: Independent core — delivers a runnable mode.
- **US2 (P2)**: Independently testable once US1 emits `dense_fusion` cells; enumeration-only edits (T011/T012) need only Phase 2.
- **US3 (P3)**: Independently testable; docs/help only.

### Within Each User Story

- Sequential in `src/evaluation_framework.py`: T004 → T005 → T006 → T007 → T008 → T009 (same file, dependent edits).
- Cross-file enumeration edits (T011, T012, T015, T016, T017) are `[P]`.

---

## Parallel Opportunities

- T003 can run in parallel with T002 (comment vs tuple, same file — coordinate to avoid conflicts; otherwise sequential).
- T011 and T012 are different files → parallelizable.
- T015, T016 are docs in different files → parallelizable.
- T017 covers two test files → parallelizable internally.

## Parallel Example: User Story 2

```bash
# Enumeration edits in different files, run together:
Task: "Add dense_fusion to RETRIEVAL_MODES/MODE_LABELS in src/plot_ablation_results.py"
Task: "Add dense_fusion to RETRIEVAL_MODES/MODE_LABELS in tools/ablation_dashboard/config.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (T001) and Phase 2 (T002-T003).
2. Complete Phase 3 (T004-T009).
3. **STOP and VALIDATE**: run `--mode dense_fusion` on an existing dataset; confirm the three legacy modes are unchanged.

### Incremental Delivery

1. Setup + Foundational → mode recognized.
2. US1 → runnable `dense_fusion` cell (MVP).
3. US2 → reports/charts/dashboard show the mode.
4. US3 → orchestrator + docs coverage.
5. Polish → tests green, lint clean.

---

## Notes

- APPEND-ONLY is enforced by only *adding* branches/constants/entries; every existing `dense_only`,
  `hybrid`, `queries_only` code path is left untouched, so their outputs stay identical.
- `dense_fusion` reuses `_search_baseline` (dense search) and `_reciprocal_rank_fusion` (RRF) — no
  new external dependencies.
- All new in-function comments are written in English only.
- The `dense_fusion` secondary index is the existing `_queries_only` sibling collection; if it is
  absent the mode safely falls back to `dense_only` (US1/T006) or the matrix cell is skipped
  with a warning at the runner level (US1/T007), matching existing conventions.
```

