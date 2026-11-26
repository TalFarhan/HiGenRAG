"""Streamlit tabs for the follow-up experiments (``output_experiments/``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from tools.ablation_dashboard.config import (
    ANCHOR_QUERY_METHODS,
    CORE_METHODS,
    DATASET_LABELS,
    MODE_LABELS,
    QASPER_CORE_METHODS,
    SUFFIX_COLORS,
)
from tools.ablation_dashboard.experiments_data import (
    ANCHOR_RETRIEVALS,
    QASPER_RUNS,
    QUICK_FIX_CONFIGS,
    load_anchor_fusion,
    load_chunk_stats,
    load_doc_budget,
    load_qasper,
    load_qasper_anchors,
    load_qasper_controls,
    load_quick_fixes,
    load_run_log,
    load_size_controls,
    method_label,
    scan_result_inventory,
)

PACKAGE_DIR = Path(__file__).resolve().parent
FINDINGS_FILENAME = "findings.md"

METHOD_ORDER: tuple[str, ...] = CORE_METHODS
QASPER_ORDER: tuple[str, ...] = QASPER_CORE_METHODS
ANCHOR_ORDER: tuple[str, ...] = ANCHOR_QUERY_METHODS
# Body, query text, and the merge of the two. Hybrid stays in the table only.
ANCHOR_CHART_MODES: tuple[str, ...] = ("dense_only", "queries_only", "dense_fusion")
ANCHOR_MODE_LABELS: dict[str, str] = {
    "dense_only": "Chunk body",
    "queries_only": "Anchor query",
    "dense_fusion": "Body + query",
    "hybrid": "Hybrid",
}
DATASET_ORDER: tuple[str, ...] = ("scifact", "fiqa", "topiocqa", "hotpotqa", "qasper")
PERCENT_METRICS = frozenset({"hit_at_3", "precision_at_3"})
SIG_MARK = " *"


@st.cache_data(show_spinner="Loading experiment results…")
def _cached(loader_name: str):
    loaders = {
        "chunk_stats": load_chunk_stats,
        "quick_fixes": load_quick_fixes,
        "doc_budget": load_doc_budget,
        "size_controls": load_size_controls,
        "qasper": load_qasper,
        "qasper_controls": load_qasper_controls,
        "qasper_anchors": load_qasper_anchors,
        "anchor_fusion": load_anchor_fusion,
        "run_log": load_run_log,
        "inventory": scan_result_inventory,
    }
    return loaders[loader_name]()


def _ordered(values, order) -> list[str]:
    present = list(dict.fromkeys(values))
    return [v for v in order if v in present] + [v for v in present if v not in order]


def _method_labels_in_order(methods) -> list[str]:
    return [method_label(m) for m in _ordered(methods, METHOD_ORDER)]


def _fmt(value, percent: bool) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{value * 100:.1f}%" if percent else f"{value:.3f}"


def _marked_pivot(df: pd.DataFrame, index: str, columns: str, value: str, percent: bool,
                  index_order: list[str], column_order: list[str], sig_col: str | None = "significant") -> pd.DataFrame:
    """Pivot to formatted strings, appending ``*`` where the paired test is significant."""
    cells = df.copy()
    cells["cell"] = cells[value].map(lambda v: _fmt(v, percent))
    if sig_col:
        cells.loc[cells[sig_col].fillna(False).astype(bool), "cell"] += SIG_MARK
    pivot = cells.pivot_table(index=index, columns=columns, values="cell", aggfunc="first")
    rows = [r for r in index_order if r in pivot.index]
    cols = [c for c in column_order if c in pivot.columns]
    return pivot.reindex(index=rows, columns=cols).fillna("–")


def _method_color_map(df: pd.DataFrame) -> dict[str, str]:
    return {method_label(m): SUFFIX_COLORS[m] for m in df["method"].unique() if m in SUFFIX_COLORS}


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def _keep(df: pd.DataFrame, column: str, allowed: tuple[str, ...]) -> pd.DataFrame:
    if df.empty or column not in df.columns:
        return df
    return df[df[column].isin(allowed)].copy()


def render_overview_tab(main_df: pd.DataFrame) -> None:
    main_df = _keep(main_df, "approach", CORE_METHODS)
    st.markdown((PACKAGE_DIR / FINDINGS_FILENAME).read_text(encoding="utf-8"))
    st.divider()

    st.subheader("The four chunkers on all five datasets")
    col_mode, col_metric = st.columns(2)
    modes = [m for m in MODE_LABELS if m in set(main_df["mode"])]
    mode = col_mode.selectbox("Search mode", modes, format_func=MODE_LABELS.get, key="ov_mode")
    metric = col_metric.radio("Metric", ["hit_at_3", "mrr", "precision_at_3"], horizontal=True,
                              format_func={"hit_at_3": "Hit@3", "mrr": "MRR", "precision_at_3": "P@3"}.get,
                              key="ov_metric")
    subset = main_df[main_df["mode"] == mode].assign(method=main_df["approach"])
    datasets = _ordered(subset["dataset"], DATASET_ORDER)
    pivot = _marked_pivot(
        subset.assign(dataset_label=subset["dataset"].map(lambda d: DATASET_LABELS.get(d, d))),
        "approach_label", "dataset_label", metric, metric in PERCENT_METRICS,
        _method_labels_in_order(subset["approach"]), [DATASET_LABELS.get(d, d) for d in datasets], sig_col=None,
    )
    st.dataframe(pivot, width="stretch")

    st.subheader("Which cells exist (modes evaluated out of 4)")
    coverage = (main_df.dropna(subset=["mrr"]).groupby(["approach", "dataset"])["mode"].nunique()
                .reset_index())
    coverage["approach_label"] = coverage["approach"].map(method_label)
    coverage["dataset_label"] = coverage["dataset"].map(lambda d: DATASET_LABELS.get(d, d))
    cov_pivot = coverage.pivot_table(index="approach_label", columns="dataset_label", values="mode", aggfunc="first")
    cov_pivot = cov_pivot.reindex(
        index=[r for r in _method_labels_in_order(main_df["approach"]) if r in cov_pivot.index],
        columns=[DATASET_LABELS.get(d, d) for d in DATASET_ORDER if DATASET_LABELS.get(d, d) in cov_pivot.columns],
    )
    st.dataframe(cov_pivot.map(lambda v: "–" if pd.isna(v) else f"{int(v)}/4"), width="stretch")

    stats = _keep(_cached("chunk_stats"), "method", CORE_METHODS)
    if not stats.empty:
        st.subheader("Chunk statistics")
        stat = st.radio("Statistic", ["avg_tokens", "chunks", "median_tokens"], horizontal=True, key="ov_stat")
        stats_pivot = stats.pivot_table(index="method_label", columns="dataset_label", values=stat, aggfunc="first")
        stats_pivot = stats_pivot.reindex(
            index=[r for r in _method_labels_in_order(stats["method"]) if r in stats_pivot.index],
            columns=[DATASET_LABELS[d] for d in DATASET_ORDER if DATASET_LABELS[d] in stats_pivot.columns],
        )
        st.dataframe(stats_pivot.style.format("{:,.0f}", na_rep="–"), width="stretch")


# ---------------------------------------------------------------------------
# Chunk size control (min256)
# ---------------------------------------------------------------------------

def render_min256_tab(main_df: pd.DataFrame) -> None:
    st.markdown(
        "Enforcing a 256-token minimum makes the semantic chunkers produce chunks of roughly the same size as "
        "`fixed_token`. If the dense gap disappears, the gap was caused by chunk size, not by boundary placement."
    )
    methods = ("fixed_token", "llm_boundary", "llm_boundary_min256", "semantic_gmm_multi", "semantic_gmm_multi_min256")
    col_mode, col_metric = st.columns(2)
    mode = col_mode.selectbox("Search mode", list(MODE_LABELS), format_func=MODE_LABELS.get, key="m256_mode")
    metric = col_metric.radio("Metric", ["mrr", "hit_at_3"], horizontal=True,
                              format_func={"hit_at_3": "Hit@3", "mrr": "MRR"}.get, key="m256_metric")
    subset = main_df[(main_df["mode"] == mode) & main_df["approach"].isin(methods)
                     & main_df["dataset"].isin(("scifact", "fiqa"))].copy()
    subset["method"] = subset["approach"]
    scale = 100 if metric in PERCENT_METRICS else 1
    subset["plot_value"] = subset[metric] * scale
    fig = px.bar(
        subset, x="dataset_label", y="plot_value", color="approach_label", barmode="group",
        text=subset[metric].map(lambda v: _fmt(v, metric in PERCENT_METRICS)),
        category_orders={"approach_label": _method_labels_in_order(methods)},
        color_discrete_map=_method_color_map(subset),
        labels={"dataset_label": "Dataset", "plot_value": "Hit@3 (%)" if scale == 100 else "MRR",
                "approach_label": "Method"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch", key="min256_chart")

    stats = _cached("chunk_stats")
    if not stats.empty:
        rows = stats[stats["method"].isin(methods) & stats["dataset"].isin(("scifact", "fiqa"))]
        st.dataframe(
            rows[["dataset_label", "method_label", "chunks", "avg_tokens", "median_tokens"]]
            .rename(columns={"dataset_label": "Dataset", "method_label": "Method", "chunks": "Chunks",
                             "avg_tokens": "Avg tokens", "median_tokens": "Median tokens"}),
            hide_index=True, width="stretch",
        )


# ---------------------------------------------------------------------------
# Quick fixes
# ---------------------------------------------------------------------------

def render_quick_fixes_tab() -> None:
    df = _cached("quick_fixes")
    if df.empty:
        st.info("No quick-fix results found under `output_experiments/scifact_quick_fixes/`.")
        return
    st.markdown(
        "SciFact, 300 claims, top-3, same collections as production (no re-indexing). Every config is compared to "
        "`dense_only` on the same chunks: `*` = paired randomization test p < 0.05. Re-ranking was implemented but "
        "not run (all results have `rerank: None`)."
    )
    metric = st.radio("Metric", ["mrr", "hit_at_3", "precision_at_3"], horizontal=True,
                      format_func={"hit_at_3": "Hit@3", "mrr": "MRR", "precision_at_3": "P@3"}.get, key="qf_metric")
    config_order = [QUICK_FIX_CONFIGS[c] for c in QUICK_FIX_CONFIGS]
    st.dataframe(
        _marked_pivot(df, "config_label", "method_label", metric, metric in PERCENT_METRICS,
                      config_order, _method_labels_in_order(df["method"])),
        width="stretch",
    )
    st.caption("The significance mark is the paired randomization test on per-claim reciprocal rank vs dense_only.")

    st.subheader("Delta MRR vs dense_only (95% bootstrap CI)")
    configs = st.multiselect(
        "Configs", [c for c in QUICK_FIX_CONFIGS if c != "dense_only"],
        default=["hybrid_original", "fusion_convex_0.9", "bm25_text_only", "hybrid_bm25_text",
                 "hybrid_bm25_text+anchors"],
        format_func=QUICK_FIX_CONFIGS.get, key="qf_configs",
    )
    plot_df = df[df["config"].isin(configs)].dropna(subset=["delta"]).copy()
    if plot_df.empty:
        return
    plot_df["err_plus"] = plot_df["ci_high"] - plot_df["delta"]
    plot_df["err_minus"] = plot_df["delta"] - plot_df["ci_low"]
    fig = px.bar(
        plot_df, x="config_label", y="delta", color="method_label", barmode="group",
        error_y="err_plus", error_y_minus="err_minus",
        category_orders={"config_label": [QUICK_FIX_CONFIGS[c] for c in configs],
                         "method_label": _method_labels_in_order(plot_df["method"])},
        color_discrete_map=_method_color_map(plot_df),
        labels={"config_label": "Config", "delta": "Delta MRR", "method_label": "Method"},
    )
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(height=520, xaxis_tickangle=-20)
    st.plotly_chart(fig, width="stretch", key="quick_fixes_chart")


# ---------------------------------------------------------------------------
# Doc-dedup and token budget
# ---------------------------------------------------------------------------

def _render_size_controls(retriever: str) -> None:
    controls = _cached("size_controls")
    if controls.empty:
        return
    st.subheader("Semantic boundaries vs size-matched controls")
    st.markdown(
        "Two chunkings without semantic logic: `fixed_128`, and random sentence boundaries that reuse each "
        "document's `semantic_gmm_multi` chunk sizes. Cells show **GMM minus control** in budget hit "
        "(95% CI, p). Values near zero mean the GMM gain under an equal budget comes from chunk size, not from "
        "where the boundaries are placed. The QASPER equivalent is in the QASPER tab."
    )
    rows = controls[controls["retriever"] == retriever].copy()
    if rows.empty:
        st.info("No size-control results for this retriever.")
        return
    rows["cell"] = [
        f"{d * 100:+.1f}% [{lo * 100:+.1f}, {hi * 100:+.1f}] p={p:.3f}" + (SIG_MARK if s else "")
        for d, lo, hi, p, s in zip(rows["gmm_minus_control"], rows["ci_low"], rows["ci_high"], rows["p_value"],
                                   rows["significant"])
    ]
    rows["row"] = rows["dataset_label"] + " - " + rows["control_label"]
    order = [f"{DATASET_LABELS.get(d, d)} - {method_label(c)}" for d in DATASET_ORDER
             for c in ("fixed_128", "random_like_gmm")]
    pivot = rows.pivot_table(index="row", columns="budget", values="cell", aggfunc="first")
    pivot = pivot.reindex(index=[r for r in order if r in pivot.index], columns=sorted(pivot.columns))
    pivot.columns = [f"B={b}" for b in pivot.columns]
    st.dataframe(pivot.fillna("–"), width="stretch")
    st.caption("`*` = significant (paired randomization, p < 0.05), uncorrected for the number of comparisons.")


def render_doc_budget_tab() -> None:
    df = _keep(_cached("doc_budget"), "method", CORE_METHODS)
    if df.empty:
        st.info("No doc-budget results found under `output_experiments/*_doc_budget/`.")
        return
    st.markdown(
        "Fairer views than the production top-3 chunks: **doc-dedup** collapses chunks to documents before "
        "scoring; **token budget** takes chunks in rank order while the total stays within B tokens. "
        "`*` = significant vs `fixed_token` (paired randomization, p < 0.05)."
    )
    st.warning(
        "At B=256 most `fixed_token` chunks (average 200–310 tokens) do not fit at all, so the 256 column favours "
        "small chunks by construction. B >= 512 is the fairer comparison.", icon="⚠️",
    )
    c1, c2, c3 = st.columns(3)
    datasets = _ordered(df["dataset"], DATASET_ORDER)
    dataset = c1.selectbox("Dataset", datasets, format_func=lambda d: DATASET_LABELS.get(d, d), key="db_ds")
    retriever = c2.selectbox("Retriever", sorted(df["retriever"].unique()), key="db_ret")
    family = c3.selectbox("Budget metric", ["budget_hit", "budget_recall", "budget_docs"], key="db_family")
    subset = df[(df["dataset"] == dataset) & (df["retriever"] == retriever)]

    budget = subset[subset["family"] == family].copy()
    percent = family != "budget_docs"
    budget["plot_value"] = budget["value"] * (100 if percent else 1)
    fig = px.line(
        budget.sort_values("size"), x="size", y="plot_value", color="method_label", markers=True,
        category_orders={"method_label": _method_labels_in_order(budget["method"])},
        color_discrete_map=_method_color_map(budget), log_x=True,
        labels={"size": "Token budget B", "plot_value": f"{family} (%)" if percent else "documents that fit",
                "method_label": "Method"},
    )
    fig.update_xaxes(tickvals=sorted(budget["size"].unique()))
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch", key="doc_budget_chart")
    st.dataframe(
        _marked_pivot(budget, "method_label", "metric", "value", percent,
                      _method_labels_in_order(budget["method"]),
                      [f"{family}@{b}" for b in sorted(budget["size"].unique())],
                      sig_col="significant" if percent else None),
        width="stretch",
    )

    st.subheader("Production view and doc-dedup")
    view_metrics = ["chunk_hit@3", "chunk_rr@3", "doc_hit@1", "doc_hit@3", "doc_hit@10", "doc_rr@10",
                    "doc_recall@3", "doc_recall@10"]
    view = subset[subset["metric"].isin(view_metrics)].copy()
    rr = view["metric"].str.contains("_rr@")
    view.loc[rr, "cell"] = view.loc[rr, "value"].map(lambda v: _fmt(v, False))
    view.loc[~rr, "cell"] = view.loc[~rr, "value"].map(lambda v: _fmt(v, True))
    view.loc[view["significant"], "cell"] += SIG_MARK
    view_pivot = view.pivot_table(index="method_label", columns="metric", values="cell", aggfunc="first")
    view_pivot = view_pivot.reindex(
        index=[r for r in _method_labels_in_order(view["method"]) if r in view_pivot.index],
        columns=[m for m in view_metrics if m in view_pivot.columns],
    )
    st.dataframe(view_pivot.fillna("–"), width="stretch")


# ---------------------------------------------------------------------------
# QASPER
# ---------------------------------------------------------------------------

def render_qasper_tab() -> None:
    means, stats = _cached("qasper")
    if means.empty:
        st.info("No QASPER results found under `output_experiments/qasper_*`.")
        return
    st.markdown(
        "Long scientific papers, retrieval **within the question's own paper**. A chunk counts only if it covers "
        "the labelled evidence: `para_hit` = a gold paragraph >= 50% covered, `para_recall` = share of gold "
        "evidence text covered, `sent_hit` = a highlighted sentence >= 90% covered. "
        "Shown here are the four chunkers that were also run on the other four datasets."
    )
    c1, c2, c3 = st.columns(3)
    runs = [r for r in QASPER_RUNS if r in set(means["run"])]
    run = c1.selectbox("Run", runs, format_func=QASPER_RUNS.get, key="qa_run")
    retriever = c2.selectbox("Retriever", ["dense", "bm25", "hybrid"], key="qa_ret")
    family = c3.selectbox("Metric", ["para_hit", "para_recall", "sent_hit"], key="qa_family")
    subset = _keep(means[(means["run"] == run) & (means["retriever"] == retriever)], "method", QASPER_CORE_METHODS)
    all_methods = _ordered(subset["method"], QASPER_ORDER)
    methods = st.multiselect("Methods", all_methods, default=all_methods, format_func=method_label, key="qa_methods")
    subset = subset[subset["method"].isin(methods)]

    st.subheader("Equal token budget")
    budget = subset[(subset["family"] == family) & subset["is_budget"]].copy()
    budget["plot_value"] = budget["value"] * 100
    label_order = [method_label(m) for m in _ordered(budget["method"], QASPER_ORDER)]
    fig = px.line(
        budget.sort_values("size"), x="size", y="plot_value", color="method_label", markers=True, log_x=True,
        category_orders={"method_label": label_order},
        labels={"size": "Token budget B", "plot_value": f"{family} (%)", "method_label": "Method"},
    )
    fig.update_xaxes(tickvals=sorted(budget["size"].unique()))
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch", key="qasper_budget_chart")

    budget["cell"] = budget["value"].map(lambda v: _fmt(v, True))
    budget.loc[budget["sig_vs_fixed_512"], "cell"] += " *"
    budget.loc[budget["sig_vs_fixed_128"], "cell"] += " +"
    budget_pivot = budget.pivot_table(index="method_label", columns="metric", values="cell", aggfunc="first")
    budget_pivot = budget_pivot.reindex(
        index=[r for r in label_order if r in budget_pivot.index],
        columns=[f"{family}@B{b}" for b in sorted(budget["size"].unique())],
    )
    st.dataframe(budget_pivot.fillna("–"), width="stretch")
    st.caption("`*` = significant vs fixed_512, `+` = significant vs fixed_128 (paired randomization, p < 0.05).")

    st.subheader("Top-k chunks (token cost differs per method)")
    topk = subset[~subset["is_budget"] & subset["family"].isin([family, "tokens"])].copy()
    topk["cell"] = [
        f"{v:,.0f}" if fam == "tokens" else _fmt(v, True)
        for v, fam in zip(topk["value"], topk["family"])
    ]
    topk_pivot = topk.pivot_table(index="method_label", columns="metric", values="cell", aggfunc="first")
    topk_cols = [f"{family}@{k}" for k in (1, 3, 5)] + [f"tokens@{k}" for k in (1, 3, 5)]
    topk_pivot = topk_pivot.reindex(
        index=[r for r in label_order if r in topk_pivot.index],
        columns=[c for c in topk_cols if c in topk_pivot.columns],
    )
    st.dataframe(topk_pivot.fillna("–"), width="stretch")

    if not stats.empty:
        st.subheader("Chunk statistics")
        run_stats = _keep(stats[stats["run"] == run], "method", QASPER_CORE_METHODS)
        run_stats["order"] = run_stats["method"].map({m: i for i, m in enumerate(QASPER_ORDER)})
        st.dataframe(
            run_stats.sort_values("order")[["method_label", "chunks", "per_paper", "avg_tokens", "median_tokens",
                                            "unlocated"]]
            .style.format({"per_paper": "{:.1f}", "avg_tokens": "{:.0f}", "median_tokens": "{:.0f}"}),
            hide_index=True, width="stretch",
        )

    _render_qasper_anchors()


def _render_qasper_anchors() -> None:
    means, coverage = _cached("qasper_anchors")
    if means.empty:
        return
    st.subheader("Can a query represent the chunk?")
    st.markdown(
        "The anchor query is written for a topic, not for each chunk on its own. "
        "**Selective** gives the query only to chunks close to it, so most chunks stay without an anchor. "
        "**Every chunk** gives each chunk the query of its majority topic, without moving the cut. "
        "The chunk body, the query, and the fusion of the two are scored on the same token budget. "
        "If the query stays below the body even at full coverage, the query cannot stand in for the chunk."
    )
    c1, c2 = st.columns(2)
    runs = list(dict.fromkeys(means["run"]))
    labels = dict(zip(means["run"], means["run_label"]))
    run = c1.selectbox("Anchors run", runs, format_func=labels.get, key="qa_anchor_run")
    subset = _keep(means[means["run"] == run], "method", ANCHOR_ORDER)
    metrics = _ordered(subset["metric"], [f"{f}@{k}" for f in ("para_hit", "para_recall", "sent_hit")
                                          for k in ("1", "3", "5", "B128", "B256", "B512", "B1024")])
    default_metric = "para_hit@B512" if "para_hit@B512" in metrics else 0
    metric = c2.selectbox(
        "Metric",
        metrics,
        index=metrics.index(default_metric) if isinstance(default_metric, str) else 0,
        key="qa_anchor_metric",
    )
    label_order = [method_label(m) for m in ANCHOR_ORDER if m in set(subset["method"])]
    chart = subset[subset["metric"] == metric]
    chart = chart[chart["mode"].isin(ANCHOR_CHART_MODES)].copy()
    if not chart.empty:
        chart["plot_value"] = chart["value"] * 100
        chart["ranked_as"] = chart["mode"].map(ANCHOR_MODE_LABELS)
        fig = px.bar(
            chart,
            x="method_label",
            y="plot_value",
            color="ranked_as",
            barmode="group",
            text="plot_value",
            category_orders={
                "method_label": label_order,
                "ranked_as": [ANCHOR_MODE_LABELS[m] for m in ANCHOR_CHART_MODES],
            },
            labels={"method_label": "Method", "plot_value": f"{metric} (%)", "ranked_as": "Ranked by"},
        )
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_layout(height=520, margin=dict(t=40), yaxis_range=[0, max(chart["plot_value"].max() * 1.25, 1)])
        st.plotly_chart(fig, width="stretch", key="qasper_anchor_chart")
        st.caption(
            "GMM global selective anchors 8.9% of chunks. "
            "GMM global, every chunk anchors 100%, and on para_hit@B512 the query channel rises from 9.7% to 20.9% "
            "while the body stays at 37.5%."
        )

    cells = subset[subset["metric"] == metric].copy()
    cells["cell"] = cells["value"].map(lambda v: _fmt(v, True))
    cells.loc[cells["sig_vs_dense_only"], "cell"] += SIG_MARK
    pivot = cells.pivot_table(index="method_label", columns="mode", values="cell", aggfunc="first")
    pivot = pivot.reindex(
        index=[r for r in label_order if r in pivot.index],
        columns=[m for m in ("dense_only", "queries_only", "dense_fusion", "hybrid") if m in pivot.columns],
    ).rename(columns=ANCHOR_MODE_LABELS)
    st.dataframe(pivot.fillna("–"), width="stretch")
    st.caption("`*` = significant vs the same method's chunk body (paired randomization, p < 0.05).")

    if not coverage.empty:
        cov = _keep(coverage[coverage["run"] == run], "method", ANCHOR_ORDER)
        cov["order"] = cov["method"].map({m: i for i, m in enumerate(ANCHOR_ORDER)})
        st.caption("Anchor coverage: share of chunks that received at least one anchor query.")
        st.dataframe(
            cov.sort_values("order")[["method_label", "chunks", "anchored_chunk_share", "mean_paper_coverage",
                                      "papers_without_anchors", "questions_with_anchored_evidence"]]
            .style.format({c: "{:.1%}" for c in ("anchored_chunk_share", "mean_paper_coverage",
                                                  "papers_without_anchors", "questions_with_anchored_evidence")}),
            hide_index=True, width="stretch",
        )


# ---------------------------------------------------------------------------
# Anchor fusion
# ---------------------------------------------------------------------------

def render_anchor_fusion_tab() -> None:
    df = _cached("anchor_fusion")
    if df.empty:
        st.info("No anchor-fusion results found under `output_experiments/anchor_fusion/`.")
        return
    st.markdown(
        "Isolates the three choices behind the anchor-query modes, on the existing enriched chunks:\n"
        "- **association**: which chunks get which topic queries (`stored` = production artefact, `selective`, "
        "`forced_orig`, `forced_all`, `chunk_top1`, `chunk_top2`)\n"
        "- **representation**: `concat` (one vector for the joined queries) or `multi` (one vector per query, max)\n"
        "- **retrieval**: `queries_only`, `rrf` (production dense_fusion) and `max` (chunk score = max of body and "
        "query cosine)\n\n"
        "The dashed line is `dense_only` on the same chunks. `*` = significant vs dense_only."
    )
    c1, c2, c3 = st.columns(3)
    dataset = c1.selectbox("Dataset", _ordered(df["dataset"], DATASET_ORDER),
                           format_func=lambda d: DATASET_LABELS.get(d, d), key="af_ds")
    by_ds = df[df["dataset"] == dataset]
    method = c2.selectbox("Chunking method", _ordered(by_ds["method"], METHOD_ORDER), format_func=method_label,
                          key="af_method")
    metric = c3.radio("Metric", ["mrr", "hit_at_3"], horizontal=True,
                      format_func={"hit_at_3": "Hit@3", "mrr": "MRR"}.get, key="af_metric")
    subset = by_ds[by_ds["method"] == method].copy()
    first = subset.iloc[0]
    st.caption(f"{int(first['chunks']):,} chunks, {int(first['topics'])} topics, "
               f"{int(first['generated_queries'])} regenerated topic queries. dense_only: Hit@3 "
               f"{first['dense_hit_at_3'] * 100:.1f}%, MRR {first['dense_mrr']:.3f}.")

    percent = metric == "hit_at_3"
    subset["plot_value"] = subset[metric] * (100 if percent else 1)
    fig = px.bar(
        subset, x="variant", y="plot_value", color="retrieval", barmode="group",
        category_orders={"retrieval": list(ANCHOR_RETRIEVALS)},
        labels={"variant": "association / representation", "plot_value": "Hit@3 (%)" if percent else "MRR",
                "retrieval": "Retrieval"},
    )
    dense_value = first["dense_hit_at_3" if percent else "dense_mrr"] * (100 if percent else 1)
    fig.add_hline(y=dense_value, line_dash="dash", line_color="black", annotation_text="dense_only")
    fig.update_layout(height=480, xaxis_tickangle=-25)
    st.plotly_chart(fig, width="stretch", key="anchor_fusion_chart")

    table = subset.copy()
    table["cell"] = table[metric].map(lambda v: _fmt(v, percent))
    table["cell"] += table["delta"].map(lambda d: f" ({d:+.3f})" if metric == "mrr" and pd.notna(d) else "")
    table.loc[table["significant"], "cell"] += SIG_MARK
    pivot = table.pivot_table(index=["association", "representation", "coverage", "queries_per_chunk"],
                              columns="retrieval", values="cell", aggfunc="first")
    pivot = pivot.reindex(columns=[r for r in ANCHOR_RETRIEVALS if r in pivot.columns]).reset_index()
    pivot["coverage"] = pivot["coverage"].map(lambda v: f"{v * 100:.0f}%")
    pivot["queries_per_chunk"] = pivot["queries_per_chunk"].map(lambda v: f"{v:.2f}")
    st.dataframe(pivot, hide_index=True, width="stretch")
    if metric == "mrr":
        st.caption("Values in parentheses are delta MRR vs dense_only.")


# ---------------------------------------------------------------------------
# Run log and inventory
# ---------------------------------------------------------------------------

def render_runs_tab() -> None:
    st.subheader("Experiment queue log (`output_experiments/run_queue.log`)")
    log = _cached("run_log")
    if log.empty:
        st.info("No queue log found.")
    else:
        st.dataframe(log, hide_index=True, width="stretch")
    st.subheader("Result files read by this dashboard")
    st.dataframe(_cached("inventory"), hide_index=True, width="stretch")
