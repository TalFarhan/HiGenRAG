# Phase 1 Data Model: SpecKit Prompt Builder

The tool is stateless across runs and persists nothing. "Data" here means the in-memory values
that flow through the pure logic functions.

## Entity: DatasetEntry *(new)*

Represents one dataset discovered under the scan root that has a report file.

| Field         | Type   | Description                                                            |
|---------------|--------|------------------------------------------------------------------------|
| `name`        | `str`  | Dataset name derived from the folder pattern (e.g., `fiqa`)            |
| `report_path` | `str`  | Resolved path to `{dataset}_output_100/{dataset}/comparison_report.md` |

**Discovery rule**: `discover_datasets(base_dir="output_100")` returns a list of `DatasetEntry`,
sorted by `name`, for every match of `base_dir/{dataset}_output_100/{dataset}/comparison_report.md`.
A missing/empty/unscannable `base_dir` yields an empty list (never raises). Only datasets whose
report file actually exists are included (partial-availability handling).

## Entity: ReportStatus (enumeration)

Represents the outcome of attempting to read the report.

| Value     | Meaning                                                        |
|-----------|----------------------------------------------------------------|
| `OK`      | File exists and contains non-whitespace content                |
| `EMPTY`   | File exists but is empty or whitespace-only                    |
| `MISSING` | File does not exist at the resolved path                       |
| `ERROR`   | File exists but could not be read (permission, lock, OS error) |

## Entity: ReportResult

Returned by `load_report(path)`. Immutable value object.

| Field      | Type            | Description                                                        |
|------------|-----------------|--------------------------------------------------------------------|
| `status`   | `ReportStatus`  | Which of the four outcomes occurred                                |
| `content`  | `str`           | Full report text when `OK`; otherwise empty string                 |
| `path`     | `str`           | The resolved path that was attempted (for messaging)              |
| `message`  | `str`           | Human-readable status/error message for the UI                     |

**Validation / invariants**:
- `content` is non-empty (after strip) **iff** `status == OK`.
- `message` is always populated and safe to display directly.
- `load_report` never raises; all failures map to `MISSING` or `ERROR`.

## Entity: WorkflowStage (enumeration)

| Value       | Report context injected? | Mandatory rule appended? |
|-------------|--------------------------|--------------------------|
| `SPECIFY`   | Yes (full report text)   | No                       |
| `PLAN`      | No                       | No                       |
| `IMPLEMENT` | No                       | Yes (English-comments)   |

## Entity: GeneratedPrompt

The compiled string output shown in the copyable code block. Composition by stage:

| Stage       | Composed from                                                                 |
|-------------|-------------------------------------------------------------------------------|
| `SPECIFY`   | stage header + user task + report context block (or "no context" note)        |
| `PLAN`      | stage header + user task                                                       |
| `IMPLEMENT` | stage header + user task + `ENGLISH_COMMENTS_RULE` (always)                     |

## Constant: ENGLISH_COMMENTS_RULE

- Exact value: `Write ALL internal function comments in ENGLISH ONLY`
- Immutable module constant; the only source of the Implement rule text.

## State Transitions

None persisted to disk. Within a single Streamlit run: app load → `discover_datasets` produces the
`DatasetEntry` list → user picks the active dataset (held in `st.session_state`) → `load_report` on
the selected entry's `report_path` produces a `ReportResult` → user selects a tab and submits a task
→ `validate_task` gates → `compile_*` produces a `GeneratedPrompt` → rendered in `st.code`.
Changing the dataset selection re-resolves and re-reads the corresponding report. Re-running the app
re-scans the directory and re-reads the active report. When discovery returns an empty list, no
dataset is active and the Specify context falls back to the explicit "no context" note.
