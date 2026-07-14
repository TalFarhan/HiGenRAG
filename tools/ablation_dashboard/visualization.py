"""Pure chart layer: Altair chart builders from filtered DataFrames."""

from __future__ import annotations

import altair as alt
import pandas as pd

from tools.ablation_dashboard.config import METRIC_LABELS, MODE_LABELS, RETRIEVAL_MODES, SUFFIX_COLORS

# Stable categorical ordering for retrieval-mode facets and axes.
MODE_LABEL_ORDER: list[str] = [MODE_LABELS[m] for m in RETRIEVAL_MODES]


def format_metric_value(metric: str, value: float | None) -> str:
    """Format a metric value for display (percent for Hit@3/P@3, decimal for MRR)."""
    if value is None or pd.isna(value):
        return "N/A"
    if metric in ("hit_at_3", "precision_at_3"):
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def _metric_label(metric: str) -> str:
    """Return the human-readable label for a metric column name."""
    return METRIC_LABELS.get(metric, metric)


def _y_encoding(metric: str) -> alt.Y:
    """Build a non-stacked Y axis with scores capped at 1.0 (no bar summing)."""
    return alt.Y(
        f"{metric}:Q",
        title=_metric_label(metric),
        scale=alt.Scale(domain=[0, 1]),
        stack=None,
    )


def _tooltip_fields(metric: str) -> list[alt.Tooltip]:
    """Build standard tooltips for a chart showing one metric."""
    return [
        alt.Tooltip("dataset:N", title="Dataset"),
        alt.Tooltip("approach_label:N", title="Approach"),
        alt.Tooltip("mode_label:N", title="Mode"),
        alt.Tooltip(f"{metric}:Q", title=_metric_label(metric), format=".3f"),
    ]


def build_overview_chart(df: pd.DataFrame, metric: str) -> alt.Chart:
    """Grouped bar chart comparing approaches across datasets for one metric.

    When multiple retrieval modes are present, facets by mode so each bar shows
    a single cell's score (max 1.0) instead of stacking/summing values.
    """
    chart_df = df.dropna(subset=[metric]).copy()
    title = f"{_metric_label(metric)} — All Datasets"
    unique_modes = chart_df["mode_label"].nunique()

    base = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("approach_label:N", title="Approach", sort=None),
            y=_y_encoding(metric),
            color=alt.Color("dataset:N", title="Dataset"),
            xOffset=alt.XOffset("dataset:N"),
            tooltip=_tooltip_fields(metric),
        )
        .properties(height=400)
    )

    if unique_modes > 1:
        return base.facet(
            column=alt.Column(
                "mode_label:N",
                title="Retrieval Mode",
                sort=MODE_LABEL_ORDER,
            )
        ).properties(title=title)

    return base.properties(title=title)


def build_dataset_chart(df: pd.DataFrame, metric: str) -> alt.Chart:
    """Grouped bar chart for one dataset: mode x approach (4x3 matrix layout)."""
    chart_df = df.dropna(subset=[metric]).copy()
    dataset_name = chart_df["dataset"].iloc[0] if not chart_df.empty else "dataset"
    title = f"{_metric_label(metric)} — {dataset_name}"

    color_scale = alt.Scale(
        domain=list(SUFFIX_COLORS.keys()),
        range=list(SUFFIX_COLORS.values()),
    )

    return (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X(
                "mode_label:N",
                title="Retrieval Mode",
                sort=MODE_LABEL_ORDER,
            ),
            y=_y_encoding(metric),
            color=alt.Color(
                "approach:N",
                title="Approach",
                scale=color_scale,
                legend=alt.Legend(
                    title="Approach",
                    labelExpr="{'fixed_token':'Fixed Token','llm_chunks':'LLM Chunks',"
                    "'enriched_chunks':'Enriched (Semantic GMM)',"
                    "'enriched_chunks_forced':'Enriched Forced',"
                    "'enriched_chunks_entities':'Enriched + Entities (new)'}[datum.value] "
                    "|| datum.value",
                ),
            ),
            xOffset=alt.XOffset("approach_label:N"),
            tooltip=_tooltip_fields(metric),
        )
        .properties(title=title, height=400)
    )


def build_metric_facets(df: pd.DataFrame, metrics: list[str]) -> alt.Chart:
    """Facet overview charts horizontally, one column per metric."""
    valid_metrics = [m for m in metrics if m in df.columns]
    if not valid_metrics:
        return alt.Chart(pd.DataFrame()).mark_text(text="No metrics to display")

    long_df = df.melt(
        id_vars=["dataset", "approach", "approach_label", "mode", "mode_label", "collection"],
        value_vars=valid_metrics,
        var_name="metric",
        value_name="value",
    )
    long_df["metric_label"] = long_df["metric"].map(lambda m: _metric_label(m))

    return (
        alt.Chart(long_df.dropna(subset=["value"]))
        .mark_bar()
        .encode(
            x=alt.X("approach_label:N", title="Approach"),
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0, 1]), stack=None),
            color=alt.Color("dataset:N", title="Dataset"),
            column=alt.Column("metric_label:N", title="Metric"),
            tooltip=[
                alt.Tooltip("dataset:N"),
                alt.Tooltip("approach_label:N"),
                alt.Tooltip("mode_label:N"),
                alt.Tooltip("metric_label:N"),
                alt.Tooltip("value:Q", format=".3f"),
            ],
        )
        .properties(height=300)
    )
