"""
Visualize the 4x3 RAG ablation study from comparison_report.json.

Produces publication-style bar charts under output/<dataset>/figures/ that
highlight the two primary RAG metrics requested by the user:

  * ``ablation_overall_hit3.png``      – Hit@3 across all (method x mode) cells
                                         (primary RAG metric, emphasised).
  * ``ablation_overall_mrr.png``       – MRR across all (method x mode) cells.
  * ``ablation_semantic_quality_queries_only.png``
                                       – queries_only Hit@3 and MRR shown
                                         side-by-side for the four chunking
                                         methods.

All inline comments inside the module are written in English.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_paths import comparison_report_json, normalize_dataset_name, output_root

# Base collection suffixes (chunking methods) and retrieval modes in the 4x3 ablation matrix.
COLLECTION_SUFFIXES: tuple[str, ...] = (
    "fixed_token",
    "llm_chunks",
    "enriched_chunks",
    "enriched_chunks_forced",
)
RETRIEVAL_MODES: tuple[str, ...] = ("dense_only", "hybrid", "queries_only", "dense_fusion")

# Short, axis-friendly labels keyed by collection suffix.
# The two enriched variants share the "Enriched" stem so the grouped legend
# stays compact while still distinguishing the forced-coverage ablation.
SUFFIX_LABELS: dict[str, str] = {
    "fixed_token": "Fixed Token",
    "llm_chunks": "LLM Chunks",
    "enriched_chunks": "Enriched (Semantic GMM)",
    "enriched_chunks_forced": "Enriched Forced",
}
MODE_LABELS: dict[str, str] = {
    "dense_only": "Dense Only",
    "hybrid": "Hybrid",
    "queries_only": "Queries Only",
    "dense_fusion": "Dense Fusion",
}

# Highlight the two enriched (Semantic GMM) variants in teal tones; keep
# baselines in neutral cool grays so the proposed method visually pops.
SUFFIX_COLORS: dict[str, str] = {
    "fixed_token": "#94A3B8",
    "llm_chunks": "#64748B",
    "enriched_chunks": "#006D77",
    "enriched_chunks_forced": "#83C5BE",
}

# Display metadata for the two primary RAG metrics.
METRIC_LABELS: dict[str, str] = {
    "hit_at_3": "Hit@3",
    "mrr": "MRR",
}


def figures_dir(dataset_name: str) -> Path:
    """Return the directory where chart PNGs are written."""
    return output_root(dataset_name) / "figures"


def _prefixed_collections(dataset_name: str) -> tuple[str, ...]:
    """Build collection names with the dataset slug prefix."""
    slug = normalize_dataset_name(dataset_name)
    return tuple(f"{slug}_{suffix}" for suffix in COLLECTION_SUFFIXES)


def _suffix_for_collection(collection: str, dataset_name: str) -> str:
    """Return the method suffix (e.g. fixed_token) from a prefixed collection name."""
    slug = normalize_dataset_name(dataset_name)
    prefix = f"{slug}_"
    if not collection.startswith(prefix):
        raise ValueError(f"Collection {collection!r} does not match dataset prefix {prefix!r}")
    return collection[len(prefix) :]


def load_ablation_metrics(
    report_path: Path,
    collections: tuple[str, ...],
    dataset_name: str,
) -> pd.DataFrame:
    """Load MRR and Hit@3 for each collection x retrieval mode from the JSON report."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Comparison report not found: {report_path.resolve()}")

    with report_path.open(encoding="utf-8") as handle:
        payload: dict[str, Any] = json.load(handle)

    rows: list[dict[str, Any]] = []
    for cell in payload.get("cells", []):
        collection = cell.get("collection")
        mode = cell.get("mode")
        if collection not in collections or mode not in RETRIEVAL_MODES:
            continue

        metrics = cell.get("summary_metrics") or {}
        rows.append(
            {
                "collection": collection,
                "mode": mode,
                "mrr": float(metrics.get("mrr", 0.0)),
                "hit_at_3": float(metrics.get("hit_at_k", 0.0)),
            }
        )

    if not rows:
        raise ValueError(
            f"No matching ablation cells found in {report_path}. "
            f"Expected collections {collections} with modes {RETRIEVAL_MODES}."
        )

    df = pd.DataFrame(rows)
    # Validate completeness against the modes actually present in the report
    # rather than the full known mode set, so older reports that predate a
    # newly added mode (e.g. dense_fusion) still plot without error.
    present_modes = list(df["mode"].unique())
    expected = len(collections) * len(present_modes)
    if len(df) < expected:
        missing = expected - len(df)
        raise ValueError(
            f"Incomplete ablation matrix in {report_path}: "
            f"found {len(df)} cells, expected {expected} ({missing} missing)."
        )

    df["suffix"] = df["collection"].map(lambda c: _suffix_for_collection(c, dataset_name))
    df["collection_label"] = df["suffix"].map(SUFFIX_LABELS)
    df["mode_label"] = df["mode"].map(MODE_LABELS)
    return df


def _apply_plot_style() -> None:
    """Set a clean seaborn theme shared by all charts."""
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.edgecolor": "#CBD5E1",
            "grid.alpha": 0.35,
        }
    )


def _ordered_plot_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with categorical ordering for stable bar ordering."""
    ordered = df.copy()
    ordered["mode_label"] = pd.Categorical(
        ordered["mode_label"],
        categories=[MODE_LABELS[m] for m in RETRIEVAL_MODES],
        ordered=True,
    )
    ordered["collection_label"] = pd.Categorical(
        ordered["collection_label"],
        categories=[SUFFIX_LABELS[s] for s in COLLECTION_SUFFIXES],
        ordered=True,
    )
    return ordered


def plot_overall_metric(
    df: pd.DataFrame,
    metric: str,
    output_path: Path,
    *,
    is_primary: bool = False,
) -> None:
    """Grouped bar chart of *metric* across all four methods and three retrieval modes.

    ``is_primary`` flips the title to flag Hit@3 as the primary RAG metric.
    """
    if metric not in METRIC_LABELS:
        raise ValueError(f"Unsupported metric {metric!r}; expected one of {sorted(METRIC_LABELS)}")

    _apply_plot_style()
    plot_df = _ordered_plot_frame(df)

    # Slightly wider figure to comfortably fit 4 hues x 3 mode groups.
    fig, ax = plt.subplots(figsize=(12, 6.8))
    sns.barplot(
        data=plot_df,
        x="mode_label",
        y=metric,
        hue="collection_label",
        palette=[SUFFIX_COLORS[s] for s in COLLECTION_SUFFIXES],
        edgecolor="white",
        linewidth=0.8,
        ax=ax,
    )

    metric_label = METRIC_LABELS[metric]
    title_suffix = " (Primary RAG Metric)" if is_primary else ""
    ax.set_title(
        f"RAG Ablation Study – {metric_label}{title_suffix}",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Retrieval Mode", fontsize=12, labelpad=8)
    ax.set_ylabel(metric_label, fontsize=12, labelpad=8)
    ax.set_ylim(0, max(plot_df[metric].max() * 1.20, 0.05))
    ax.legend(
        title="Chunking Method",
        frameon=True,
        loc="upper right",
        fontsize=9,
        title_fontsize=10,
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.xaxis.grid(False)

    # Annotate each bar with its numeric value at three-decimal precision.
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=7.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_queries_only_quality(df: pd.DataFrame, output_path: Path) -> None:
    """Side-by-side bar chart of Hit@3 (primary) and MRR for queries_only mode."""
    _apply_plot_style()

    plot_df = df[df["mode"] == "queries_only"].copy()
    plot_df["collection_label"] = pd.Categorical(
        plot_df["collection_label"],
        categories=[SUFFIX_LABELS[s] for s in COLLECTION_SUFFIXES],
        ordered=True,
    )
    plot_df = plot_df.sort_values("collection_label")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    palette = [SUFFIX_COLORS[s] for s in COLLECTION_SUFFIXES]

    panel_specs = (
        ("hit_at_3", "Hit@3 (Primary RAG Metric)"),
        ("mrr", "MRR"),
    )

    for ax, (metric, panel_title) in zip(axes, panel_specs):
        sns.barplot(
            data=plot_df,
            x="collection_label",
            y=metric,
            hue="collection_label",
            palette=palette,
            legend=False,
            edgecolor="white",
            linewidth=0.8,
            ax=ax,
        )

        ax.set_title(panel_title, fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Chunking Method", fontsize=11, labelpad=8)
        ax.set_ylabel(f"{METRIC_LABELS[metric]} (Queries-Only)", fontsize=11, labelpad=8)
        ax.set_ylim(0, max(plot_df[metric].max() * 1.25, 0.05))
        ax.yaxis.grid(True, linestyle="--", alpha=0.45)
        ax.xaxis.grid(False)
        # Slightly tilt x labels to keep "Enriched Forced" readable.
        ax.tick_params(axis="x", labelsize=9)
        for label in ax.get_xticklabels():
            label.set_rotation(15)
            label.set_horizontalalignment("right")

        # Annotate bars with their numeric value for quick scanning.
        for bar in ax.patches:
            height = bar.get_height()
            if not height:
                continue
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(
        "Semantic Extraction Quality – Queries Only",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_figures(
    dataset_name: str = "topiocqa",
    report_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Load metrics and write all ablation charts; return their output paths.

    The returned mapping has stable keys so callers/CI can assert on them:
      ``overall_hit3``, ``overall_mrr``, ``queries_only_quality``.
    """
    collections = _prefixed_collections(dataset_name)
    report = report_path or comparison_report_json(dataset_name)
    out_dir = output_dir or figures_dir(dataset_name)

    df = load_ablation_metrics(report, collections, dataset_name)

    overall_hit3_path = out_dir / "ablation_overall_hit3.png"
    overall_mrr_path = out_dir / "ablation_overall_mrr.png"
    semantic_path = out_dir / "ablation_semantic_quality_queries_only.png"

    # Hit@3 is rendered first and flagged as the primary RAG metric in its title.
    plot_overall_metric(df, "hit_at_3", overall_hit3_path, is_primary=True)
    plot_overall_metric(df, "mrr", overall_mrr_path)
    plot_queries_only_quality(df, semantic_path)

    return {
        "overall_hit3": overall_hit3_path,
        "overall_mrr": overall_mrr_path,
        "queries_only_quality": semantic_path,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot 4x3 RAG ablation results from comparison_report.json.",
    )
    parser.add_argument(
        "--dataset",
        default="topiocqa",
        help="Dataset slug used to resolve default paths (default: topiocqa).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Path to comparison_report.json (default: output/<dataset>/comparison_report.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for PNG output (default: output/<dataset>/figures/).",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    paths = generate_figures(
        dataset_name=args.dataset,
        report_path=args.report,
        output_dir=args.output_dir,
    )
    print(f"Wrote overall Hit@3 chart: {paths['overall_hit3'].resolve()}")
    print(f"Wrote overall MRR chart:   {paths['overall_mrr'].resolve()}")
    print(f"Wrote queries-only chart:  {paths['queries_only_quality'].resolve()}")


if __name__ == "__main__":
    main()
