# SpecKit Prompt Builder

An internal Streamlit utility that discovers per-dataset reports under `output_100`, lets you pick
the active dataset, and turns the selected `comparison_report.md` plus a free-text task into
ready-to-paste SpecKit prompts for the **Specify**, **Plan**, and **Implement** stages.

## Features

- **Dynamic dataset discovery**: scans `output_100` for
  `{dataset}_output_100/{dataset}/comparison_report.md` (e.g. fiqa, hotpotqa, scifact, topiocqa).
- **Dataset dropdown** to choose the active report; the preview and Specify context follow it.
- Safely reads each report (handles missing / empty / unreadable / non-UTF-8 files without
  crashing); handles a missing/empty `output_100` directory gracefully.
- Collapsible **report preview** (Expander).
- Three tabs (**Specify / Plan / Implement**), each with a task input, a compile button, and a
  copyable code-block output.
- **Specify** injects the selected dataset's full report as context.
- **Implement** always appends the rule: *"Write ALL internal function comments in ENGLISH ONLY"*.

## Run

```bash
pip install -r requirements.txt
streamlit run tools/speckit_prompt_builder/app.py
```

## Configure the scan root

The base directory is resolved as: explicit argument → `SPECKIT_OUTPUT_DIR` env var →
`output_100` (default).

```powershell
# PowerShell example
$env:SPECKIT_OUTPUT_DIR = "output_100"
streamlit run tools/speckit_prompt_builder/app.py
```

```bash
# bash example
export SPECKIT_OUTPUT_DIR="output_100"
streamlit run tools/speckit_prompt_builder/app.py
```

If `output_100` is missing or empty, the app still launches: it shows a clear "no datasets found"
banner, the dropdown is disabled, the Specify tab notes that no context is injected, and the
Plan/Implement tabs work normally.

## Tests

```bash
pytest tests/tools/test_prompt_logic.py
```
