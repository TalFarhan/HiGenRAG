# Phase 0 Research: SpecKit Prompt Builder

All Technical Context items were resolvable from the existing project and the spec; there are no
outstanding `NEEDS CLARIFICATION` markers. Decisions below record the choices and rationale.

## Decision 1: UI framework — Streamlit

- **Decision**: Use Streamlit for the single-page utility.
- **Rationale**: Explicitly requested by the feature owner; gives tabs, an Expander, text inputs,
  buttons, and a built-in copy affordance (`st.code`) with near-zero boilerplate. Ideal for an
  internal local tool.
- **Alternatives considered**: Flask + HTML (more boilerplate, manual copy button), a CLI
  (rejected — owner wants interactive preview + tabs), a notebook (poor reusability/UX).

## Decision 2: Separate pure logic from UI

- **Decision**: Put all reading and prompt-compilation logic in `prompt_logic.py`; keep `app.py`
  as a thin UI layer.
- **Rationale**: Makes the riskiest behavior (file edge cases, mandatory rule injection, context
  injection) unit-testable with `pytest` without launching Streamlit, satisfying testability and
  the spec's strong correctness requirements (SC-002, SC-003, SC-006).
- **Alternatives considered**: Single monolithic `app.py` — simpler initially but logic becomes
  entangled with Streamlit calls and hard to test.

## Decision 3: Defensive file reading

- **Decision**: Read with `pathlib.Path.read_text(encoding="utf-8", errors="replace")` inside a
  try/except that maps every failure to a typed status (`OK` / `EMPTY` / `MISSING` / `ERROR`).
- **Rationale**: Guarantees the app never crashes on missing/empty/locked/non-UTF-8 files
  (FR-003, FR-004, SC-003) and gives the UI structured information to message the user precisely.
- **Alternatives considered**: Letting exceptions bubble and catching broadly in the UI (loses the
  distinction between empty vs missing vs error, producing vaguer messages).

## Decision 4: Render prompts via `st.code`

- **Decision**: Display every compiled prompt inside `st.code(prompt)`.
- **Rationale**: `st.code` provides a one-click copy button and renders text literally, so backticks
  and embedded markdown fences in the report or task do not break the output (FR-016, SC-004).
- **Alternatives considered**: `st.markdown` with manual fences — fragile when content itself
  contains ``` fences; `st.text_area` — copyable but no dedicated copy button and less prompt-like.

## Decision 5: Hard-coded Implement rule as a module constant

- **Decision**: Define `ENGLISH_COMMENTS_RULE = "Write ALL internal function comments in ENGLISH ONLY"`
  as a constant and always append it in `compile_implement_prompt`, independent of user input.
- **Rationale**: Ensures the rule is present in 100% of Implement prompts and cannot be removed via
  the task field (FR-012, FR-013, SC-002).
- **Alternatives considered**: Storing the rule in a config file (adds I/O + a new failure mode for
  a value that must be immutable and always present).

## Decision 6: Dynamic dataset discovery via directory pattern *(updated)*

- **Decision**: Replace the single configurable report path with a `discover_datasets(base_dir)`
  scan that matches `base_dir/{dataset}_output_100/{dataset}/comparison_report.md` and returns a
  sorted list of `DatasetEntry(name, report_path)`. `base_dir` defaults to `output_100` and is
  overridable (constant/env var) for tests and alternate layouts.
- **Rationale**: The updated spec requires choosing among multiple per-dataset reports; deriving the
  dataset list from the filesystem keeps the UI in sync with whatever reports exist, and only
  surfaces datasets that actually have a report (partial-availability handling, FR-002).
- **Alternatives considered**: Hard-coded dataset list (drifts from disk, shows unavailable
  options); recursive glob for any `comparison_report.md` anywhere (over-broad, could pick up
  unrelated reports — rejected in favor of the documented pattern).

## Decision 7: Scanning never raises; empty result drives "no datasets" UX

- **Decision**: `discover_datasets` catches filesystem errors and a missing/empty `base_dir`,
  returning an empty list rather than raising.
- **Rationale**: Guarantees the app loads even when `output_100` is absent or empty (FR-004a,
  SC-003); the UI shows a clear "no datasets found" message and disables the dropdown while keeping
  Plan/Implement usable.
- **Alternatives considered**: Letting the scan raise and catching in the UI (loses the clean
  separation and makes the empty-vs-error states harder to message precisely).

## Decision 8: Active dataset held in Streamlit session state

- **Decision**: Store the selected dataset in `st.session_state` via a keyed `st.selectbox`; resolve
  and `load_report` the selection on each run / when it changes.
- **Rationale**: Survives Streamlit reruns and makes the preview and Specify context follow the
  selection deterministically (US1/US2), with re-scan + re-read on rerun per the spec's refresh
  assumption.
- **Alternatives considered**: Caching reports across runs (premature for a few small files; risks
  stale content versus the spec's refresh-on-rerun expectation).
