# Implementation Plan: SpecKit Prompt Builder (Streamlit Utility)

**Branch**: `002-speckit-prompt-builder` | **Date**: 2026-06-08 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/002-speckit-prompt-builder/spec.md`
**Revision**: Updated for dynamic dataset discovery & selection (replaces the single-static-report design).

## Summary

Build a small, single-page Streamlit utility that **discovers multiple per-dataset reports** under
`output_100`, lets the user pick the active dataset from a dropdown, previews the selected report
inside a collapsible Expander, and exposes three tabs (Specify, Plan, Implement). Each tab takes a
free-text task and, on button click, compiles a stage-specific SpecKit prompt into a copyable code
block. The Specify prompt injects the **selected dataset's** full report text as context; the
Implement prompt always appends the hard-coded rule "Write ALL internal function comments in
ENGLISH ONLY". Pure logic (directory scanning + file reading + prompt compilation) is kept separate
from the Streamlit UI so the core is unit-testable, and the app degrades gracefully when
`output_100` is absent/empty or a selected dataset's report is missing/empty/unreadable.

## Technical Context

**Language/Version**: Python 3.11 (matches existing project tooling)
**Primary Dependencies**: `streamlit` (UI); Python standard library (`pathlib`, `dataclasses`, `enum`) for scanning, file reading, and logic. No new heavyweight deps.
**Storage**: Local filesystem read-only access to reports under `output_100/{dataset}_output_100/{dataset}/comparison_report.md` (no database, no writes).
**Testing**: `pytest` for the pure logic module (dataset scanner + file reader + prompt compiler). UI verified manually via `streamlit run`.
**Target Platform**: Local desktop (Windows/macOS/Linux), browser-based Streamlit session.
**Project Type**: Single-project internal desktop/web utility (tool), separate from the existing `src/` research pipeline.
**Performance Goals**: Directory scan and prompt compile perceived as instantaneous (<1s) for the handful of datasets present.
**Constraints**: Must not crash when `output_100` is missing/empty, a dataset report is missing/empty/unreadable/non-UTF-8; copy must preserve content even with backticks/markdown fences; the Implement rule must be non-overridable via user input.
**Scale/Scope**: Single internal user per session; a small number of datasets (e.g. fiqa, hotpotqa, scifact, topiocqa); three stages; one screen.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

The project constitution (`.specify/memory/constitution.md`) is an unfilled template with no
ratified principles, so there are no concrete gates to evaluate. We nonetheless adopt the
template's implied spirit:

- **Simplicity / YAGNI**: PASS — single screen, a few pure functions, stdlib-only scanning, no DB, no new services.
- **Testability**: PASS — scanning + reading + compiling are isolated in a pure module callable from `pytest` without Streamlit.
- **Library/Tool separation**: PASS — the utility lives outside `src/` and does not couple to the research pipeline.

No violations; Complexity Tracking section intentionally omitted.

## Project Structure

### Documentation (this feature)

```text
specs/002-speckit-prompt-builder/
├── plan.md              # This file (/speckit.plan command output)
├── spec.md              # Feature specification (updated: dataset selection)
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/
│   └── ui-contract.md   # Phase 1 output: UI surface + prompt-output contract
└── checklists/
    └── requirements.md  # Spec quality checklist (from /speckit.specify)
```

### Source Code (repository root)

```text
tools/
└── speckit_prompt_builder/
    ├── __init__.py
    ├── app.py               # Streamlit UI: dataset dropdown + state, Expander, 3 tabs, buttons
    ├── prompt_logic.py      # Pure logic: dataset discovery + report loading + prompt compilation
    └── README.md            # How to run the utility (streamlit run ...)

tests/
└── tools/
    └── test_prompt_logic.py # Unit tests for discovery, load_report(), and compile_* (pure)
```

**Structure Decision**: Unchanged file layout from the prior revision — single-project tool under
`tools/`, with a thin Streamlit `app.py` and all decision logic in `prompt_logic.py`. The new
behavior (discovery + selection) is added to the existing two modules rather than introducing new
files. The previous "single configurable report path" is replaced by directory-pattern discovery;
an optional base-directory override (constant/env var, default `output_100`) keeps the scan root
configurable for tests and alternate layouts.

## Logical Function Breakdown

All non-UI behavior lives in `prompt_logic.py` as pure, side-effect-light functions:

1. **`discover_datasets(base_dir="output_100") -> list[DatasetEntry]`** *(new)*
   - Scans `base_dir` for folders matching `{dataset}_output_100/{dataset}/comparison_report.md`
     and returns a sorted list of `DatasetEntry(name, report_path)` for matches.
   - Never raises: a missing/empty/unscannable `base_dir` yields an empty list (the UI then shows
     "no datasets found"). Covers FR-002 and the `output_100`-missing/empty edge cases (FR-004a).
   - Derives the dataset name from the folder pattern; ignores non-matching entries (partial
     availability — only datasets with an actual report file are returned).

2. **`report_path_for(dataset, base_dir="output_100") -> str`** *(new helper)*
   - Builds the expected report path for a dataset name, used for messaging and for loading.

3. **`load_report(path) -> ReportResult`** *(reused, unchanged contract)*
   - Reads defensively with `read_text(encoding="utf-8", errors="replace")`.
   - Returns `OK` / `EMPTY` / `MISSING` / `ERROR` with a human-readable message; never raises.
   - Now invoked with the **selected dataset's** report path; handles a dataset folder that is
     missing/empty/unreadable its `comparison_report.md`.

4. **`compile_specify_prompt(task, report_result) -> str`** *(reused)*
   - Embeds the user task and, when `report_result.status == OK`, the full verbatim report text of
     the active dataset as a delimited context block; otherwise inserts an explicit "no context"
     note (FR-011).

5. **`compile_plan_prompt(task) -> str`** — unchanged (no report injection).

6. **`compile_implement_prompt(task) -> str`** — unchanged; always appends
   `ENGLISH_COMMENTS_RULE = "Write ALL internal function comments in ENGLISH ONLY"` (FR-012/FR-013).

7. **`validate_task(task) -> bool`** — unchanged (FR-015).

8. **(UI helpers in `app.py`)**
   - `render_dataset_selector(datasets) -> DatasetEntry | None` *(new)* — renders the dropdown of
     discovered dataset names and returns the chosen entry; disabled/empty when none found.
   - `render_report_preview(report_result)` — Expander showing content or the status message.
   - `render_stage_tab(stage, report_result)` — shared tab renderer: text input + compile button +
     `st.code(...)` output (copy button built into `st.code`).

## State Management (Streamlit)

- On each run: call `discover_datasets()` → render the selector. The selected dataset is held in
  `st.session_state` (keyed select box) so it survives reruns.
- When the selection changes (or on first load), resolve its report path and call `load_report`,
  then drive the Expander preview and the Specify context from that `ReportResult`.
- Re-running the app re-scans the directory and re-reads the active report (spec: refresh on
  rerun/selection change; no live file-watching).

## Edge-Case Handling Strategy

- **`output_100` missing or empty / no matching reports**: `discover_datasets` returns `[]`; the
  UI shows a clear "no datasets found" message, the dropdown is empty/disabled, and Specify notes
  no context. Plan/Implement remain fully usable (FR-004a, SC-003).
- **Selected dataset's report missing/empty/unreadable**: `load_report` returns
  `MISSING`/`EMPTY`/`ERROR`; preview and Specify show the per-dataset message; no crash (FR-004).
- **Partial availability**: only datasets with an actual report appear in the dropdown; others are
  silently skipped during discovery.
- **Encoding issues**: handled by `errors="replace"`.
- **Empty/whitespace task**: `validate_task` blocks compile and triggers `st.warning` (FR-015, SC-006).
- **Special characters / fences**: prompts shown via `st.code`, preserving backticks/fences (FR-016).
- **Large report**: full content still injected; Expander preview scrollable.

## Implementation Milestones

1. **M1 — Logic: discovery (test-first)**: Add `DatasetEntry`, `discover_datasets`, and
   `report_path_for` to `prompt_logic.py`. Add tests covering: matches found & sorted, `output_100`
   missing → `[]`, `output_100` empty → `[]`, dataset folder present but report missing → excluded,
   partial availability.
2. **M2 — Logic: integrate loading**: Confirm `load_report` works against a discovered
   `report_path`; add/adjust tests for a selected dataset whose report is missing/empty.
3. **M3 — UI: dataset selector + state**: Add `render_dataset_selector`, wire `st.session_state`
   for the active dataset, and resolve/load the selected report each run.
4. **M4 — UI: dynamic preview + Specify context**: Make the Expander preview and the Specify
   injected context follow the selected dataset; update on selection change.
5. **M5 — UI: no-datasets & error states**: Clear "no datasets found" banner, disabled dropdown,
   per-dataset missing/unreadable messaging; keep Plan/Implement operable.
6. **M6 — Verification**: Run `pytest`; manual `streamlit run` walkthrough with multiple datasets,
   a renamed/missing `output_100`, and a dataset with a removed report; confirm preserved features
   (3 tabs, copy-safe blocks, Implement rule) and all updated FRs/SCs.

## Preserved Behavior (regression guard)

- Three tabs (Specify / Plan / Implement), copy-safe `st.code` output, task validation, and the
  always-appended Implement rule are unchanged and must continue to pass their existing tests.

## Complexity Tracking

No constitution violations; section intentionally omitted.
