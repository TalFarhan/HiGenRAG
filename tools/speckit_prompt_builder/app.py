"""Streamlit UI for the SpecKit Prompt Builder.

This module is a thin presentation layer. All decision logic (dataset discovery, report
reading, prompt compilation) lives in ``prompt_logic`` so it can be unit-tested without
launching Streamlit. Run with:

    streamlit run tools/speckit_prompt_builder/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Allow running via "streamlit run tools/speckit_prompt_builder/app.py" by making the repo
# root importable for the package-qualified import below.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.speckit_prompt_builder.prompt_logic import (  # noqa: E402
    DatasetEntry,
    ReportResult,
    ReportStatus,
    WorkflowStage,
    compile_prompt,
    discover_datasets,
    load_report,
    resolve_output_dir,
    validate_task,
)

# Session-state key holding the name of the currently active dataset.
ACTIVE_DATASET_KEY = "active_dataset"


def render_dataset_selector(datasets: list[DatasetEntry]) -> DatasetEntry | None:
    """Render the dataset dropdown and return the chosen entry, or None when none exist."""
    if not datasets:
        # No datasets discovered: disable the control and signal an empty selection.
        st.selectbox("Dataset", options=["(no datasets found)"], disabled=True)
        return None

    names = [entry.name for entry in datasets]
    # The keyed selectbox persists the choice across reruns via session state.
    selected_name = st.selectbox("Dataset", options=names, key=ACTIVE_DATASET_KEY)
    return next(entry for entry in datasets if entry.name == selected_name)


def render_status_banner(report: ReportResult) -> None:
    """Show a status banner that matches the report-loading outcome."""
    if report.status is ReportStatus.OK:
        st.success(report.message)
    elif report.status is ReportStatus.EMPTY:
        st.warning(report.message)
    else:
        # MISSING or ERROR: surface clearly but keep the rest of the app usable.
        st.error(report.message)


def render_report_preview(report: ReportResult) -> None:
    """Render the collapsible report preview with content or a status message."""
    with st.expander("Report preview (comparison_report.md)", expanded=False):
        if report.is_ok:
            # Show the report literally so markdown/backticks cannot break the preview.
            st.code(report.content, language="markdown")
        else:
            st.info(report.message)


def render_stage_tab(stage: WorkflowStage, label: str, report: ReportResult) -> None:
    """Render a single workflow tab: task input, compile button, and prompt output."""
    st.subheader(f"{label} prompt")

    if stage is WorkflowStage.SPECIFY and not report.is_ok:
        # Let the user know context injection is degraded before they compile.
        st.caption("No valid report loaded - the prompt will note that no context is injected.")

    task = st.text_area(
        "Your task",
        key=f"task_{stage.value}",
        height=140,
        placeholder=f"Describe the task you want SpecKit to {label.lower()}...",
    )

    if st.button(f"Compile {label} prompt", key=f"compile_{stage.value}"):
        if not validate_task(task):
            # Block compilation on empty/whitespace-only input and explain why.
            st.warning("Please enter a task description before compiling.")
        else:
            prompt = compile_prompt(stage, task, report)
            st.markdown("**Generated prompt** (use the copy button in the top-right):")
            # st.code provides a one-click copy button and renders text literally.
            st.code(prompt, language="markdown")


def main() -> None:
    """Compose the full single-page application."""
    st.set_page_config(page_title="SpecKit Prompt Builder", page_icon="🛠️", layout="wide")
    st.title("SpecKit Prompt Builder")
    st.caption(
        "Internal utility to generate Specify / Plan / Implement prompts for the SpecKit workflow."
    )

    # Discover datasets on every run (re-scan picks up filesystem changes on reload).
    base_dir = resolve_output_dir()
    datasets = discover_datasets(base_dir)
    st.caption(f"Scan root: `{base_dir}`")

    if not datasets:
        # No datasets: tell the user where we looked; Plan/Implement still work below.
        st.error(
            f"No datasets found under '{base_dir}'. Expected reports at "
            "`{dataset}_output_100/{dataset}/comparison_report.md`. "
            "No report context will be injected."
        )

    selected = render_dataset_selector(datasets)

    # Load the selected dataset's report (or a MISSING placeholder when none selected).
    report = load_report(selected.report_path if selected else None)

    if selected is not None:
        render_status_banner(report)
    render_report_preview(report)

    specify_tab, plan_tab, implement_tab = st.tabs(["Specify", "Plan", "Implement"])
    with specify_tab:
        render_stage_tab(WorkflowStage.SPECIFY, "Specify", report)
    with plan_tab:
        render_stage_tab(WorkflowStage.PLAN, "Plan", report)
    with implement_tab:
        render_stage_tab(WorkflowStage.IMPLEMENT, "Implement", report)


if __name__ == "__main__":
    main()
