# UI Contract: SpecKit Prompt Builder

This is an interactive Streamlit application (no network API). The "contract" is the UI surface
and the guaranteed shape/content of each generated prompt.

## Screen Layout (top to bottom)

1. **Title/header** identifying the tool.
2. **Dataset selector (dropdown)**:
   - Populated from `discover_datasets("output_100")` — one option per discovered dataset name.
   - When no datasets are found: the dropdown is empty/disabled and a clear "no datasets found"
     message states where the app looked (`output_100`).
   - The chosen dataset is the "active dataset" and is preserved across reruns via session state.
3. **Report status banner** (reflects the active dataset's report load):
   - `OK`: no error banner (or a subtle success note).
   - `EMPTY`: warning — "report is empty".
   - `MISSING`: error — states the expected path and that no context will be injected.
   - `ERROR`: error — shows the read failure message and expected path.
4. **Report preview Expander** (collapsed by default): shows the **active dataset's** full report
   content when `OK`, otherwise the corresponding status message; updates when the selection changes.
5. **Three tabs**: `Specify`, `Plan`, `Implement`. Each tab contains:
   - A multi-line **task text input**.
   - A **compile button**.
   - A **`st.code` output block** (with built-in copy button) rendered after a successful compile.

## Interaction Contract (per tab)

- **Empty/whitespace task + compile** → a visible warning is shown; **no** `st.code` output is rendered.
- **Valid task + compile** → exactly one copyable code block containing the stage prompt.

## Output Prompt Contracts

### Specify tab
- MUST contain the user's task text.
- When the active dataset's report status is `OK`: MUST contain the **full, verbatim** report
  content of the selected dataset as a clearly delimited context section.
- When report status is `EMPTY`/`MISSING`/`ERROR`, or when no dataset is available: MUST contain an
  explicit note that no report context is available (never blank/placeholder context).

### Plan tab
- MUST contain the user's task text.
- MUST NOT inject report content and MUST NOT contain the Implement rule.

### Implement tab
- MUST contain the user's task text.
- MUST contain the exact string `Write ALL internal function comments in ENGLISH ONLY`.
- The rule MUST be present for **any** task input and MUST NOT be removable via the task field.

## Robustness Guarantees
- App loads and all tabs (esp. Plan, Implement) remain operable regardless of report status,
  including when `output_100` is missing/empty or a selected dataset's report is missing.
- Discovery never raises; a missing/empty scan root yields an empty dropdown + clear message.
- Prompts render literally (via `st.code`), preserving backticks and markdown fences.
- No user action causes an unhandled exception / app crash.
