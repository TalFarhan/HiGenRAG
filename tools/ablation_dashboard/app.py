"""Streamlit UI shell for the RAG Ablation Study Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.ablation_dashboard.config import (  # noqa: E402
    COLLECTION_SUFFIXES,
    METRIC_COLUMNS,
    METRIC_LABELS,
    MODE_LABELS,
    RETRIEVAL_MODES,
    SUFFIX_LABELS,
)
from tools.ablation_dashboard.data_processing import (  # noqa: E402
    DashboardLoadResult,
    FilterState,
    apply_filters,
    load_all_datasets,
)
from tools.ablation_dashboard.visualization import (  # noqa: E402
    build_dataset_chart,
    build_overview_chart,
)

SCOPE_ALL = "all"
SCOPE_DATASET = "dataset"


@st.cache_data(show_spinner="Loading ablation reports…")
def load_dashboard_data() -> DashboardLoadResult:
    """Load and cache all dataset metrics from output_100."""
    return load_all_datasets()


def render_status_banner(warnings: list[str]) -> None:
    """Show non-blocking warnings for skipped or fallback datasets."""
    for message in warnings:
        if "fell back to markdown" in message.lower():
            st.warning(message)
        elif "not found" in message.lower() or "no datasets" in message.lower():
            st.info(message)
        else:
            st.warning(message)


def render_sidebar(datasets: list[str], metrics_df: pd.DataFrame) -> FilterState:
    """Render sidebar filter widgets and return the active FilterState."""
    st.sidebar.header("Filters")

    metric_label_to_col = {METRIC_LABELS[m]: m for m in METRIC_COLUMNS}
    selected_metric_labels = st.sidebar.multiselect(
        "Metrics",
        options=list(metric_label_to_col.keys()),
        default=list(metric_label_to_col.keys()),
    )
    metrics = [metric_label_to_col[label] for label in selected_metric_labels]

    mode_label_to_col = {MODE_LABELS[m]: m for m in RETRIEVAL_MODES}
    selected_mode_labels = st.sidebar.multiselect(
        "Retrieval modes",
        options=list(mode_label_to_col.keys()),
        default=list(mode_label_to_col.keys()),
    )
    modes = [mode_label_to_col[label] for label in selected_mode_labels]

    if metrics_df.empty:
        available_approaches = list(COLLECTION_SUFFIXES)
    else:
        available_approaches = sorted(metrics_df["approach"].unique().tolist())

    approach_label_to_col = {
        SUFFIX_LABELS.get(a, a): a for a in available_approaches
    }
    selected_approach_labels = st.sidebar.multiselect(
        "Approaches",
        options=list(approach_label_to_col.keys()),
        default=list(approach_label_to_col.keys()),
    )
    approaches = [approach_label_to_col[label] for label in selected_approach_labels]
    approach_filter = (
        approaches if len(approaches) < len(available_approaches) else None
    )

    st.sidebar.header("Scope")
    scope_choice = st.sidebar.radio(
        "View",
        options=["All datasets (combined)", "Single dataset"],
        index=0,
    )
    scope = SCOPE_DATASET if scope_choice == "Single dataset" else SCOPE_ALL

    active_dataset: str | None = None
    if scope == SCOPE_DATASET and datasets:
        active_dataset = st.sidebar.selectbox("Dataset", options=datasets)

    return FilterState(
        metrics=metrics,
        modes=modes,
        datasets=None,
        approaches=approach_filter,
        scope=scope,
        active_dataset=active_dataset,
    )


def render_empty_state(message: str) -> None:
    """Show a clear message when filters or data yield nothing to display."""
    st.info(message)


def render_overview_section(filtered_df: pd.DataFrame, selected_metrics: list[str]) -> None:
    """Render cross-dataset overview charts for each selected metric."""
    st.subheader("Comparative Overview")

    if not selected_metrics:
        render_empty_state("Select at least one metric in the sidebar to display charts.")
        return

    if filtered_df.empty:
        render_empty_state("No data matches the current filters.")
        return

    for metric in selected_metrics:
        if metric not in METRIC_COLUMNS:
            continue
        chart = build_overview_chart(filtered_df, metric)
        st.altair_chart(chart, use_container_width=True)


def render_dataset_section(
    filtered_df: pd.DataFrame,
    selected_metrics: list[str],
    dataset_name: str,
) -> None:
    """Render per-dataset 4x3 charts for each selected metric."""
    st.subheader(f"Dataset: {dataset_name}")

    if not selected_metrics:
        render_empty_state("Select at least one metric in the sidebar to display charts.")
        return

    dataset_df = filtered_df[filtered_df["dataset"] == dataset_name]
    if dataset_df.empty:
        render_empty_state(f"No data for dataset '{dataset_name}' with the current filters.")
        return

    for metric in selected_metrics:
        if metric not in METRIC_COLUMNS:
            continue
        chart = build_dataset_chart(dataset_df, metric)
        st.altair_chart(chart, use_container_width=True)


def render_table_section(filtered_df: pd.DataFrame) -> None:
    """Render a sortable summary table matching the active chart filters."""
    st.subheader("Summary Table")

    if filtered_df.empty:
        render_empty_state("No data matches the current filters.")
        return

    display_df = filtered_df[
        [
            "dataset",
            "approach_label",
            "mode_label",
            "hit_at_3",
            "mrr",
            "precision_at_3",
            "total_claims",
            "hits",
            "source",
        ]
    ].copy()
    # Scale fraction metrics to 0-100 for readable percentage display in the table.
    display_df["hit_at_3"] = display_df["hit_at_3"] * 100
    display_df["precision_at_3"] = display_df["precision_at_3"] * 100
    display_df = display_df.rename(
        columns={
            "dataset": "Dataset",
            "approach_label": "Approach",
            "mode_label": "Mode",
            "hit_at_3": "Hit@3 (%)",
            "mrr": "MRR",
            "precision_at_3": "Precision@3 (%)",
            "total_claims": "Total Claims",
            "hits": "Hits",
            "source": "Source",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Hit@3 (%)": st.column_config.NumberColumn(format="%.1f"),
            "MRR": st.column_config.NumberColumn(format="%.3f"),
            "Precision@3 (%)": st.column_config.NumberColumn(format="%.1f"),
            "Total Claims": st.column_config.NumberColumn(format="%d"),
            "Hits": st.column_config.NumberColumn(format="%d"),
        },
    )


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="RAG Ablation Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("RAG Ablation Study Dashboard")
    st.caption("Read-only view of ablation results from `output_100`")

    load_result = load_dashboard_data()
    render_status_banner(load_result.warnings)

    if load_result.metrics_df.empty:
        st.error(
            "No ablation results found. Expected reports under "
            "`output_100/{dataset}_output_100/{dataset}/comparison_report.json`."
        )
        return

    filters = render_sidebar(load_result.datasets, load_result.metrics_df)
    filtered_df = apply_filters(load_result.metrics_df, filters)

    if filters.scope == SCOPE_DATASET and filters.active_dataset:
        render_dataset_section(filtered_df, filters.metrics, filters.active_dataset)
    else:
        render_overview_section(filtered_df, filters.metrics)

    render_table_section(filtered_df)


if __name__ == "__main__":
    main()
