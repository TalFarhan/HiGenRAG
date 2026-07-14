# Quickstart: SpecKit Prompt Builder

A small Streamlit utility that discovers per-dataset reports under `output_100`, lets you pick the
active dataset from a dropdown, and turns the selected `comparison_report.md` plus a free-text task
into ready-to-paste SpecKit prompts for the Specify, Plan, and Implement stages.

## Prerequisites

- Python 3.11
- Install dependencies (Streamlit will be added to `requirements.txt` during implementation):

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run tools/speckit_prompt_builder/app.py
```

The app opens in your browser.

## Dataset discovery

On launch the app scans `output_100` for reports matching
`output_100/{dataset}_output_100/{dataset}/comparison_report.md` (e.g. fiqa, hotpotqa, scifact,
topiocqa) and lists the discovered datasets in a dropdown. The scan root defaults to `output_100`
and can be overridden (constant/env var) for tests or alternate layouts.

If `output_100` is missing or empty, the app still launches: it shows a clear "no datasets found"
message, the dropdown is disabled, the Specify tab notes that no context is injected, and the
Plan/Implement tabs work normally. If a selected dataset's report is missing/empty/unreadable, a
clear per-dataset status banner is shown instead.

## Use it

1. Pick a dataset from the **dropdown** at the top.
2. Expand **Report preview** to review the selected dataset's report.
3. Open the **Specify**, **Plan**, or **Implement** tab.
4. Type your task and click **Compile**.
5. Copy the generated prompt from the code block (built-in copy button) and paste it into Cursor.

The **Implement** prompt always includes the rule: *"Write ALL internal function comments in ENGLISH ONLY"*.

## Run the tests

```bash
pytest tests/tools/test_prompt_logic.py
```
