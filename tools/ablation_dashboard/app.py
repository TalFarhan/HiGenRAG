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
    METRIC_COLUMNS,
    METRIC_LABELS,
    METHODOLOGY_FILENAME,
    MODE_LABELS,
    RETRIEVAL_MODES,
)
from tools.ablation_dashboard.data_processing import (  # noqa: E402
    DashboardLoadResult,
    FilterState,
    apply_filters,
    load_all_datasets,
)
from tools.ablation_dashboard.experiments_data import load_min256_metrics  # noqa: E402
from tools.ablation_dashboard.experiments_tabs import (  # noqa: E402
    render_anchor_fusion_tab,
    render_doc_budget_tab,
    render_min256_tab,
    render_overview_tab,
    render_qasper_tab,
    render_quick_fixes_tab,
    render_runs_tab,
)
from tools.ablation_dashboard.visualization import (  # noqa: E402
    build_comparison_chart,
    style_metrics_table,
)

PACKAGE_DIR = Path(__file__).resolve().parent
TABLE_METRIC_COLUMNS = ["Hit@3", "MRR", "P@3"]


@st.cache_data(show_spinner="Loading ablation reports…")
def load_dashboard_data() -> DashboardLoadResult:
    """Load and cache all dataset metrics from the output directory."""
    return load_all_datasets(include_qasper=True)


@st.cache_data(show_spinner="Loading min256 reports…")
def load_min256_data() -> pd.DataFrame:
    """Load and cache the ``*_min256`` comparison reports from output_experiments."""
    return load_min256_metrics()


@st.cache_data
def load_methodology_markdown() -> str:
    """Read the packaged methodology document for the documentation tab."""
    path = PACKAGE_DIR / METHODOLOGY_FILENAME
    return path.read_text(encoding="utf-8")


def render_status_banner(warnings: list[str]) -> None:
    """Show non-blocking warnings for skipped or fallback datasets."""
    for message in warnings:
        if "fell back to markdown" in message.lower():
            st.warning(message)
        elif any(s in message.lower() for s in ("not found", "no datasets", "same first", "shown from")):
            st.info(message)
        else:
            st.warning(message)


def render_sidebar(datasets: list[str], metrics_df: pd.DataFrame) -> FilterState:
    """Render global sidebar filters: dataset, metric, and search mode."""
    st.sidebar.header("Filters")

    dataset_options = datasets or sorted(metrics_df["dataset"].unique().tolist())
    selected_datasets = st.sidebar.multiselect(
        "Dataset",
        options=dataset_options,
        default=dataset_options,
        help="Limit the comparison to one or more benchmark corpora.",
    )

    metric_label_to_col = {METRIC_LABELS[m]: m for m in METRIC_COLUMNS}
    metric_options = list(metric_label_to_col.keys())
    selected_metric_labels = st.sidebar.multiselect(
        "Metric",
        options=metric_options,
        default=metric_options,
        help="Select one or more metrics. Each selected metric gets its own chart.",
    )
    selected_metrics = [metric_label_to_col[label] for label in selected_metric_labels]

    mode_label_to_col = {MODE_LABELS[m]: m for m in RETRIEVAL_MODES}
    available_modes = (
        [m for m in RETRIEVAL_MODES if m in set(metrics_df["mode"].unique())]
        if not metrics_df.empty
        else list(RETRIEVAL_MODES)
    )
    mode_options = [MODE_LABELS[m] for m in available_modes]
    selected_mode_labels = st.sidebar.multiselect(
        "Search mode",
        options=mode_options,
        default=mode_options,
        help="dense_only, hybrid, queries_only, and dense_fusion.",
    )
    modes = [mode_label_to_col[label] for label in selected_mode_labels]

    return FilterState(
        metrics=selected_metrics,
        modes=modes,
        datasets=selected_datasets,
        approaches=None,
        scope="all",
        active_dataset=None,
    )


def render_empty_state(message: str) -> None:
    """Show a clear message when filters or data yield nothing to display."""
    st.info(message)


def render_comparison_charts(filtered_df: pd.DataFrame, selected_metrics: list[str]) -> None:
    """Render one Plotly grouped bar chart per selected metric."""
    if not selected_metrics:
        render_empty_state("Select at least one metric in the sidebar to display the charts.")
        return
    if filtered_df.empty:
        render_empty_state("No data matches the current filters.")
        return
    qasper_only = set(filtered_df["dataset"]) == {"qasper"}
    for metric in selected_metrics:
        if filtered_df[metric].isna().all():
            st.info(
                f"{METRIC_LABELS.get(metric, metric)} is not computed for "
                f"{', '.join(sorted(filtered_df['dataset_label'].unique()))}."
            )
            continue
        fig = build_comparison_chart(filtered_df, metric)
        if qasper_only and metric == "hit_at_3":
            label = "Evidence-sentence hit @ 512-token budget (%)"
            fig.update_layout(title_text="QASPER: evidence-sentence hit at an equal 512-token budget, by method")
            fig.update_yaxes(title_text=label)
        st.plotly_chart(fig, width="stretch", key=f"comparison_chart_{metric}")
        if metric == "hit_at_3" and "qasper" in set(filtered_df["dataset"]) and not qasper_only:
            st.caption("For QASPER the Hit@3 bars show the evidence-sentence hit at an equal 512-token budget.")


def render_table_section(filtered_df: pd.DataFrame) -> None:
    """Render a sortable summary table and highlight the winning value per column."""
    st.subheader("Raw results")

    if filtered_df.empty:
        render_empty_state("No data matches the current filters.")
        return

    display_df = filtered_df[
        [
            "dataset_label",
            "approach_label",
            "mode_label",
            "hit_at_3",
            "mrr",
            "precision_at_3",
            "total_claims",
            "hits",
        ]
    ].copy()
    display_df["hit_at_3"] = display_df["hit_at_3"] * 100
    display_df["precision_at_3"] = display_df["precision_at_3"] * 100
    display_df = display_df.rename(
        columns={
            "dataset_label": "Dataset",
            "approach_label": "Method",
            "mode_label": "Search Mode",
            "hit_at_3": "Hit@3",
            "mrr": "MRR",
            "precision_at_3": "P@3",
            "total_claims": "Total Claims",
            "hits": "Hits",
        }
    )

    styler = style_metrics_table(display_df, TABLE_METRIC_COLUMNS)
    styler = styler.format(
        {
            "Hit@3": "{:.1f}",
            "MRR": "{:.3f}",
            "P@3": "{:.1f}",
            "Total Claims": "{:.0f}",
            "Hits": "{:.0f}",
        },
        na_rep="",
    )

    st.caption("Highest value in each metric column is highlighted.")
    st.dataframe(styler, width="stretch", hide_index=True)


def render_results_tab(filtered_df: pd.DataFrame, selected_metrics: list[str]) -> None:
    """Results Comparison tab: one chart per metric plus highlighted data table."""
    st.subheader("Method comparison")
    render_comparison_charts(filtered_df, selected_metrics)
    render_table_section(filtered_df)


def render_methodology_tab() -> None:
    """Methodology & Info tab: static research-setup documentation."""
    st.markdown(load_methodology_markdown())


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="RAG Ablation Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("RAG Ablation Study Dashboard")
    st.caption(
        "Read-only view of the main ablation (`output/{dataset}/comparison_report.json`) and the follow-up "
        "experiments (`output_experiments/`). The sidebar filters apply to the Main ablation tab only."
    )

    load_result = load_dashboard_data()
    render_status_banner(load_result.warnings)

    if load_result.metrics_df.empty:
        st.error(
            "No ablation results found. Expected reports under "
            "`output/{dataset}/comparison_report.json`."
        )
        return

    filters = render_sidebar(load_result.datasets, load_result.metrics_df)
    filtered_df = apply_filters(load_result.metrics_df, filters)

    main_with_min256 = pd.concat([load_result.metrics_df, load_min256_data()], ignore_index=True)

    tabs = st.tabs([
        "🧭 Overview",
        "📊 Main ablation",
        "📏 Chunk size (min256)",
        "🔧 Quick fixes",
        "💰 Doc-dedup & budget",
        "📄 QASPER",
        "⚓ Anchor fusion",
        "🗂️ Runs & files",
        "📚 Methodology",
    ])
    with tabs[0]:
        render_overview_tab(main_with_min256)
    with tabs[1]:
        render_results_tab(filtered_df, filters.metrics)
    with tabs[2]:
        render_min256_tab(main_with_min256)
    with tabs[3]:
        render_quick_fixes_tab()
    with tabs[4]:
        render_doc_budget_tab()
    with tabs[5]:
        render_qasper_tab()
    with tabs[6]:
        render_anchor_fusion_tab()
    with tabs[7]:
        render_runs_tab()
    with tabs[8]:
        render_methodology_tab()


if __name__ == "__main__":
    main()
