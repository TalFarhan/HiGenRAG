"""Pure chart layer: Plotly grouped-bar builders from filtered DataFrames."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from tools.ablation_dashboard.config import (
    COLLECTION_SUFFIXES,
    DATASET_COLORS,
    DATASET_LABELS,
    METRIC_LABELS,
    MODE_LABELS,
    RETRIEVAL_MODES,
    SUFFIX_LABELS,
)

PERCENT_METRICS = frozenset({"hit_at_3", "precision_at_3"})
WINNER_HIGHLIGHT = "#C6EFCE"


def format_metric_value(metric: str, value: float | None) -> str:
    """Format a metric value for display (percent for Hit@3/P@3, decimal for MRR)."""
    if value is None or pd.isna(value):
        return "N/A"
    if metric in PERCENT_METRICS:
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def _metric_label(metric: str) -> str:
    """Return the human-readable label for a metric column name."""
    return METRIC_LABELS.get(metric, metric)


def _approach_label_order() -> list[str]:
    """Stable left-to-right method order on the x-axis."""
    ordered = [SUFFIX_LABELS[s] for s in COLLECTION_SUFFIXES if s in SUFFIX_LABELS]
    extras = [label for key, label in SUFFIX_LABELS.items() if key not in COLLECTION_SUFFIXES]
    seen: set[str] = set()
    result: list[str] = []
    for label in ordered + extras:
        if label not in seen:
            seen.add(label)
            result.append(label)
    return result


def _mode_label_order() -> list[str]:
    """Stable retrieval-mode order."""
    return [MODE_LABELS[m] for m in RETRIEVAL_MODES]


def _dataset_label_order(df: pd.DataFrame) -> list[str]:
    """Stable dataset legend order (known labels first, then any extras)."""
    known = [DATASET_LABELS[k] for k in sorted(DATASET_LABELS) if k in set(df.get("dataset", []))]
    present = list(dict.fromkeys(df["dataset_label"].tolist())) if "dataset_label" in df.columns else []
    extras = [label for label in present if label not in known]
    return known + extras


def _empty_figure(message: str) -> go.Figure:
    """Return a blank Plotly figure with a centered annotation."""
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False}, height=360)
    return fig


def _prepare_plot_df(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Drop missing metric rows and scale percentages to 0-100 for plotting."""
    chart_df = df.dropna(subset=[metric]).copy()
    if metric in PERCENT_METRICS:
        chart_df["plot_value"] = chart_df[metric] * 100.0
    else:
        chart_df["plot_value"] = chart_df[metric]
    chart_df["bar_label"] = chart_df[metric].map(lambda value: format_metric_value(metric, value))
    return chart_df


def _apply_bar_labels(fig: go.Figure) -> None:
    """Show the score on top of each bar, not only in the hover tooltip."""
    fig.update_traces(textposition="outside", cliponaxis=False, textfont_size=11)


def build_comparison_chart(
    df: pd.DataFrame,
    metric: str,
    *,
    color_by: str | None = None,
) -> go.Figure:
    """Interactive grouped bar chart comparing methods on one metric.

    Bars are grouped (never stacked). Color encodes dataset when several datasets
    are present, otherwise retrieval mode. When both vary, facets split by mode.
    """
    if df.empty or metric not in df.columns:
        return _empty_figure("No data matches the current filters.")

    chart_df = _prepare_plot_df(df, metric)
    if chart_df.empty:
        return _empty_figure("No data matches the current filters.")

    n_datasets = chart_df["dataset"].nunique()
    n_modes = chart_df["mode"].nunique()
    y_title = f"{_metric_label(metric)} (%)" if metric in PERCENT_METRICS else _metric_label(metric)
    y_max = 100 if metric in PERCENT_METRICS else 1.0

    if color_by == "dataset":
        color_col = "dataset_label"
        color_map = {
            DATASET_LABELS.get(key, key.title()): color for key, color in DATASET_COLORS.items()
        }
    elif color_by == "mode":
        color_col = "mode_label"
        color_map = None
    elif n_datasets > 1:
        color_col = "dataset_label"
        color_map = {
            DATASET_LABELS.get(key, key.title()): color for key, color in DATASET_COLORS.items()
        }
    else:
        color_col = "mode_label"
        color_map = None

    facet_col = "mode_label" if n_datasets > 1 and n_modes > 1 and color_col == "dataset_label" else None

    category_orders: dict[str, list[str]] = {
        "approach_label": _approach_label_order(),
        "mode_label": _mode_label_order(),
        "dataset_label": _dataset_label_order(chart_df),
    }

    fig = px.bar(
        chart_df,
        x="approach_label",
        y="plot_value",
        color=color_col,
        barmode="group",
        facet_col=facet_col,
        category_orders=category_orders,
        color_discrete_map=color_map,
        text="bar_label",
        hover_data={
            "dataset_label": True,
            "approach_label": True,
            "mode_label": True,
            "plot_value": ":.2f",
            "bar_label": False,
        },
        labels={
            "approach_label": "Method",
            "plot_value": y_title,
            "dataset_label": "Dataset",
            "mode_label": "Search Mode",
        },
        title=f"{_metric_label(metric)} by method",
    )
    _apply_bar_labels(fig)
    fig.update_layout(
        bargap=0.25,
        legend_title_text="Dataset" if color_col == "dataset_label" else "Search Mode",
        xaxis_tickangle=-25,
        margin=dict(b=80, t=80),
        height=520,
    )
    fig.update_yaxes(range=[0, y_max * 1.12], title_text=y_title)
    fig.update_xaxes(title_text="Method")
    return fig


def build_overview_chart(df: pd.DataFrame, metric: str) -> go.Figure:
    """Grouped bar chart comparing methods across datasets for one metric."""
    return build_comparison_chart(df, metric, color_by="dataset")


def build_dataset_chart(df: pd.DataFrame, metric: str) -> go.Figure:
    """Grouped bar chart for one dataset: methods grouped by retrieval mode."""
    return build_comparison_chart(df, metric, color_by="mode")


def build_metric_facets(df: pd.DataFrame, metrics: list[str]) -> go.Figure:
    """Grouped bars faceted by metric (used when several metrics are selected)."""
    valid_metrics = [m for m in metrics if m in df.columns]
    if not valid_metrics or df.empty:
        return _empty_figure("No metrics to display")

    frames: list[pd.DataFrame] = []
    for metric in valid_metrics:
        subset = _prepare_plot_df(df, metric)
        if subset.empty:
            continue
        subset = subset.copy()
        subset["metric_label"] = _metric_label(metric)
        frames.append(
            subset[["dataset_label", "approach_label", "mode_label", "plot_value", "metric_label", "bar_label"]]
        )

    if not frames:
        return _empty_figure("No metrics to display")

    long_df = pd.concat(frames, ignore_index=True)
    fig = px.bar(
        long_df,
        x="approach_label",
        y="plot_value",
        color="dataset_label",
        barmode="group",
        facet_col="metric_label",
        text="bar_label",
        category_orders={
            "approach_label": _approach_label_order(),
            "metric_label": [_metric_label(m) for m in valid_metrics],
        },
        labels={
            "approach_label": "Method",
            "plot_value": "Score",
            "dataset_label": "Dataset",
        },
    )
    _apply_bar_labels(fig)
    fig.update_layout(bargap=0.25, height=460, margin=dict(t=80))
    return fig


def style_metrics_table(display_df: pd.DataFrame, metric_columns: list[str]) -> pd.io.formats.style.Styler:
    """Highlight the highest value in each metric column of a display table."""
    present = [col for col in metric_columns if col in display_df.columns]
    styler = display_df.style
    if present:
        styler = styler.highlight_max(subset=present, color=WINNER_HIGHLIGHT, axis=0)
    return styler
