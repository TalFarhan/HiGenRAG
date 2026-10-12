"""Read-only loaders for the follow-up experiments under ``output_experiments/``."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tools.ablation_dashboard.config import (
    COLLECTION_SUFFIX_ALIASES,
    DATASET_LABELS,
    DEFAULT_OUTPUT_DIR,
    EXPERIMENTS_DIR_NAME,
    MD_REPORT_FILENAME,
    REPO_ROOT,
    SUFFIX_LABELS,
)
from tools.ablation_dashboard.data_processing import _rows_to_dataframe, load_json_report

SIGNIFICANCE_ALPHA = 0.05

MIN256_DATASETS: tuple[str, ...] = ("scifact", "fiqa")

QUICK_FIX_CONFIGS: dict[str, str] = {
    "dense_only": "Dense only (baseline)",
    "hybrid_original": "Production hybrid (dense + MatchText on anchors/keywords)",
    "fusion_original_0.6": "Production dense_fusion (RRF)",
    "fusion_0.6_0.4": "RRF fusion 0.6 / 0.4",
    "fusion_0.7_0.3": "RRF fusion 0.7 / 0.3",
    "fusion_0.8_0.2": "RRF fusion 0.8 / 0.2",
    "fusion_0.9_0.1": "RRF fusion 0.9 / 0.1",
    "fusion_convex_0.9": "Convex score fusion a=0.9",
    "fusion_convex_0.8": "Convex score fusion a=0.8",
    "fusion_convex_0.7": "Convex score fusion a=0.7",
    "bm25_text_only": "Okapi BM25 on chunk text only",
    "hybrid_bm25_text": "Dense + BM25(text), RRF 1:1",
    "hybrid_bm25_text+anchors": "Dense + BM25(text + anchors), RRF 1:1",
}

QASPER_RUNS: dict[str, str] = {
    "qasper_full": "Full dev split (281 papers, 888 questions)",
    "qasper_quick": "Quick sample (60 papers, 170 questions)",
}
QASPER_BASELINES: tuple[str, ...] = ("fixed_512", "fixed_128")
QASPER_METHOD_LABELS: dict[str, str] = {
    "fixed_128": "Fixed 128",
    "fixed_256": "Fixed 256",
    "fixed_512": "Fixed 512",
    "gmm_global": "GMM global",
    "random_like_gmm_global": "Random control (GMM global sizes)",
    "gmm_global_min256": "GMM global min256",
    "gmm_local": "GMM local",
    "random_like_gmm_local": "Random control (GMM local sizes)",
    "gmm_local_min256": "GMM local min256",
    "llm_boundary": "LLM boundary",
    "llm_boundary_min256": "LLM boundary min256",
}
_QASPER_CONTROL_FILES: dict[str, str] = {
    "semantic_vs_control.md": "dense",
    "semantic_vs_control_bm25.md": "bm25",
    "semantic_vs_control_hybrid.md": "hybrid",
}

ANCHOR_RETRIEVALS: tuple[str, ...] = ("queries_only", "rrf", "max")

_BUDGET_METRIC_RE = re.compile(r"^(?P<family>[a-z_]+)@B?(?P<size>\d+)$")
_LOG_LINE_RE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (?P<msg>.*)$")


def experiments_dir() -> Path:
    return REPO_ROOT / EXPERIMENTS_DIR_NAME


def method_label(method: str) -> str:
    return SUFFIX_LABELS.get(method, QASPER_METHOD_LABELS.get(method, method))


def dataset_label(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset.title())


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _method_from_collection(collection: str, dataset: str) -> str:
    prefix = f"{dataset}_"
    suffix = collection[len(prefix):] if collection.startswith(prefix) else collection
    return COLLECTION_SUFFIX_ALIASES.get(suffix, suffix)


def _test_fields(test: dict[str, Any] | None) -> dict[str, Any]:
    test = test or {}
    p_value = test.get("p_randomization")
    return {
        "delta": test.get("delta_mrr"),
        "ci_low": test.get("ci_low"),
        "ci_high": test.get("ci_high"),
        "p_value": p_value,
        "significant": p_value is not None and p_value < SIGNIFICANCE_ALPHA,
    }


def _metric_family_and_size(metric: str) -> tuple[str, int | None]:
    match = _BUDGET_METRIC_RE.match(metric)
    if not match:
        return metric, None
    return match.group("family"), int(match.group("size"))


def _parse_md_table(content: str, header_startswith: str) -> list[list[str]]:
    """Return the body rows of the first markdown table whose header starts with the given text."""
    lines = content.splitlines()
    for idx, line in enumerate(lines):
        if line.strip().startswith(f"| {header_startswith}"):
            rows = []
            for body in lines[idx + 2:]:
                if not body.strip().startswith("|"):
                    break
                rows.append([cell.strip().strip("`") for cell in body.strip().strip("|").split("|")])
            return rows
    return []


def _parse_percent(value: str) -> float | None:
    try:
        return float(value.strip().rstrip("%")) / 100.0
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Production reports: chunk statistics and the min256 runs
# ---------------------------------------------------------------------------

def load_min256_metrics() -> pd.DataFrame:
    """Metric cells of the ``*_min256`` comparison reports (same schema as the main reports)."""
    rows = []
    for dataset in MIN256_DATASETS:
        result = load_json_report(experiments_dir() / f"{dataset}_min256" / "comparison_report.json", dataset)
        if result.is_ok:
            rows.extend(result.rows)
    return _rows_to_dataframe(rows)


def load_chunk_stats() -> pd.DataFrame:
    """Chunk count and token statistics parsed from every comparison_report.md."""
    report_paths = sorted((REPO_ROOT / DEFAULT_OUTPUT_DIR).glob(f"*/{MD_REPORT_FILENAME}"))
    report_paths += sorted(experiments_dir().glob(f"*_min256/{MD_REPORT_FILENAME}"))
    records = []
    for path in report_paths:
        content = path.read_text(encoding="utf-8", errors="replace")
        dataset_match = re.search(r"\*\*dataset\*\*: (\S+)", content)
        dataset = dataset_match.group(1) if dataset_match else path.parent.name
        for cells in _parse_md_table(content, "Collection | Chunks"):
            if len(cells) < 5:
                continue
            method = _method_from_collection(cells[0], dataset)
            records.append({
                "dataset": dataset,
                "dataset_label": dataset_label(dataset),
                "method": method,
                "method_label": method_label(method),
                "chunks": int(cells[1]),
                "avg_tokens": float(cells[2]),
                "median_tokens": float(cells[3]),
                "bic_k": int(cells[4]),
            })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Quick-fix retrieval experiment (SciFact)
# ---------------------------------------------------------------------------

def load_quick_fixes() -> pd.DataFrame:
    """One row per (method, retrieval config) with paired test vs dense_only."""
    records = []
    seen: set[tuple[str, str]] = set()
    for filename in ("results_7methods.json", "results.json"):
        payload = _read_json(experiments_dir() / "scifact_quick_fixes" / filename)
        if not payload:
            continue
        dataset = payload.get("dataset", "scifact")
        for collection, configs in (payload.get("cells") or {}).items():
            method = _method_from_collection(collection, dataset)
            for config, cell in configs.items():
                if (method, config) in seen:
                    continue
                seen.add((method, config))
                records.append({
                    "dataset": dataset,
                    "method": method,
                    "method_label": method_label(method),
                    "config": config,
                    "config_label": QUICK_FIX_CONFIGS.get(config, config),
                    "hit_at_3": cell.get("hit"),
                    "mrr": cell.get("mrr"),
                    "precision_at_3": cell.get("p"),
                    **_test_fields(cell.get("vs_dense_only")),
                })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Doc-dedup and token-budget evaluation
# ---------------------------------------------------------------------------

def load_doc_budget() -> pd.DataFrame:
    """Long table: dataset x retriever x method x metric, with a paired test vs fixed_token."""
    records = []
    for path in sorted(experiments_dir().glob("*_doc_budget/results.json")):
        payload = _read_json(path)
        if not payload:
            continue
        dataset = payload["dataset"]
        for retriever, methods in payload["retrievers"].items():
            for method, entry in methods.items():
                tests = entry.get("vs_baseline") or {}
                for metric, value in entry["means"].items():
                    family, size = _metric_family_and_size(metric)
                    records.append({
                        "dataset": dataset,
                        "dataset_label": dataset_label(dataset),
                        "retriever": retriever,
                        "method": method,
                        "method_label": method_label(method),
                        "metric": metric,
                        "family": family,
                        "size": size,
                        "value": value,
                        **_test_fields(tests.get(metric)),
                    })
    for path, payload in _size_control_payloads():
        for retriever, methods in payload["retrievers"].items():
            for method in SIZE_CONTROLS:
                entry = methods.get(method)
                if not entry:
                    continue
                tests = entry.get("vs_fixed_token") or {}
                for metric, value in entry["means"].items():
                    family, size = _metric_family_and_size(metric)
                    records.append({
                        "dataset": payload["dataset"],
                        "dataset_label": dataset_label(payload["dataset"]),
                        "retriever": retriever,
                        "method": method,
                        "method_label": method_label(method),
                        "metric": metric,
                        "family": family,
                        "size": size,
                        "value": value,
                        **_test_fields(tests.get(metric)),
                    })
    return pd.DataFrame.from_records(records)


SIZE_CONTROLS: tuple[str, ...] = ("fixed_128", "random_like_gmm")


def _size_control_payloads() -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for path in sorted(experiments_dir().glob("*_size_controls/results.json")):
        payload = _read_json(path)
        if payload:
            out.append((path, payload))
    return out


def load_size_controls() -> pd.DataFrame:
    """``semantic_gmm_multi`` minus each size-matched control, per dataset x retriever x budget."""
    records = []
    for _path, payload in _size_control_payloads():
        for retriever, methods in payload["retrievers"].items():
            for control in SIZE_CONTROLS:
                tests = (methods.get(control) or {}).get("vs_semantic_gmm_multi") or {}
                for metric, test in tests.items():
                    family, size = _metric_family_and_size(metric)
                    if family != "budget_hit":
                        continue
                    fields = _test_fields(test)
                    records.append({
                        "dataset": payload["dataset"],
                        "dataset_label": dataset_label(payload["dataset"]),
                        "retriever": retriever,
                        "control": control,
                        "control_label": method_label(control),
                        "budget": size,
                        "gmm_minus_control": -fields["delta"],
                        "ci_low": -fields["ci_high"],
                        "ci_high": -fields["ci_low"],
                        "p_value": fields["p_value"],
                        "significant": fields["significant"],
                    })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# QASPER evidence-level comparison
# ---------------------------------------------------------------------------

def load_qasper() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (metric means with tests vs both fixed baselines, chunk statistics)."""
    means_records = []
    stats_records = []
    for run in QASPER_RUNS:
        run_dir = experiments_dir() / run
        for path in sorted(run_dir.glob("results*.json")):
            payload = _read_json(path)
            if not payload:
                continue
            retriever = payload.get("retriever", "dense")
            vs = payload.get("vs") or {}
            for method, metrics in payload["means"].items():
                for metric, value in metrics.items():
                    family, size = _metric_family_and_size(metric)
                    record = {
                        "run": run,
                        "retriever": retriever,
                        "method": method,
                        "method_label": method_label(method),
                        "metric": metric,
                        "family": family,
                        "size": size,
                        "is_budget": "@B" in metric,
                        "value": value,
                    }
                    for baseline in QASPER_BASELINES:
                        test = (vs.get(method) or {}).get(baseline, {}).get(metric)
                        record[f"sig_vs_{baseline}"] = _test_fields(test)["significant"]
                    means_records.append(record)
            if retriever == "dense":
                for method, stats in (payload.get("stats") or {}).items():
                    stats_records.append({"run": run, "method": method, "method_label": method_label(method), **stats})
    return pd.DataFrame.from_records(means_records), pd.DataFrame.from_records(stats_records)


def load_qasper_anchors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anchor-query retrieval modes on QASPER: (metric means with tests vs dense_only, anchor coverage)."""
    means_records = []
    coverage_records = []
    for path in sorted(experiments_dir().glob("qasper_anchors*/results.json")):
        payload = _read_json(path)
        if not payload:
            continue
        run = path.parent.name
        run_label = f"{run} ({payload.get('n_papers')} papers, {payload.get('n_questions')} questions)"
        summary = payload.get("summary") or {}
        vs_dense = summary.get("vs_dense_only") or {}
        for method, modes in (summary.get("means") or {}).items():
            for mode, metrics in modes.items():
                for metric, value in metrics.items():
                    family, size = _metric_family_and_size(metric)
                    test = ((vs_dense.get(method) or {}).get(mode) or {}).get(metric)
                    means_records.append({
                        "run": run,
                        "run_label": run_label,
                        "method": method,
                        "method_label": method_label(method),
                        "mode": mode,
                        "metric": metric,
                        "family": family,
                        "size": size,
                        "is_budget": "@B" in metric,
                        "value": value,
                        "sig_vs_dense_only": _test_fields(test)["significant"],
                    })
        for method, cov in (payload.get("coverage") or {}).items():
            coverage_records.append({"run": run, "method": method, "method_label": method_label(method), **cov})
    return pd.DataFrame.from_records(means_records), pd.DataFrame.from_records(coverage_records)


def load_qasper_controls() -> pd.DataFrame:
    """Semantic-vs-size-matched-control comparisons parsed from the markdown reports."""
    records = []
    for run in QASPER_RUNS:
        for filename, retriever in _QASPER_CONTROL_FILES.items():
            path = experiments_dir() / run / filename
            if not path.is_file():
                continue
            for cells in _parse_md_table(path.read_text(encoding="utf-8"), "comparison"):
                if len(cells) < 7:
                    continue
                p_value = float(cells[6])
                records.append({
                    "run": run,
                    "retriever": retriever,
                    "comparison": cells[0],
                    "metric": cells[1],
                    "control": _parse_percent(cells[2]),
                    "semantic": _parse_percent(cells[3]),
                    "diff": _parse_percent(cells[4]),
                    "ci_95": cells[5],
                    "p_value": p_value,
                    "significant": p_value < SIGNIFICANCE_ALPHA,
                })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Anchor-query association / fusion ablation
# ---------------------------------------------------------------------------

def load_anchor_fusion() -> pd.DataFrame:
    """One row per dataset x method x association x representation x retrieval."""
    records = []
    for path in sorted(experiments_dir().glob("anchor_fusion/*/results.json")):
        payload = _read_json(path)
        if not payload:
            continue
        dataset = path.parent.name
        for method, entry in payload.items():
            dense = entry.get("dense_only") or {}
            for row in entry.get("rows") or []:
                for retrieval in ANCHOR_RETRIEVALS:
                    cell = row.get(retrieval)
                    if not cell:
                        continue
                    records.append({
                        "dataset": dataset,
                        "dataset_label": dataset_label(dataset),
                        "method": method,
                        "method_label": method_label(method),
                        "chunks": entry.get("chunks"),
                        "topics": entry.get("topics"),
                        "generated_queries": entry.get("generated_queries"),
                        "dense_hit_at_3": dense.get("hit"),
                        "dense_mrr": dense.get("mrr"),
                        "association": row["association"],
                        "representation": row["representation"],
                        "variant": f"{row['association']} / {row['representation']}",
                        "coverage": row.get("coverage"),
                        "queries_per_chunk": row.get("avg_queries"),
                        "retrieval": retrieval,
                        "hit_at_3": cell.get("hit"),
                        "mrr": cell.get("mrr"),
                        **_test_fields(cell.get("vs_dense")),
                    })
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Run log and result inventory
# ---------------------------------------------------------------------------

def load_run_log() -> pd.DataFrame:
    path = experiments_dir() / "run_queue.log"
    if not path.is_file():
        return pd.DataFrame(columns=["timestamp", "event"])
    records = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = _LOG_LINE_RE.match(line.strip())
        if match:
            records.append({"timestamp": match.group("ts"), "event": match.group("msg")})
    return pd.DataFrame.from_records(records)


def scan_result_inventory() -> pd.DataFrame:
    """Every result file the dashboard can read, with its location and last-modified time."""
    patterns = [
        (REPO_ROOT / DEFAULT_OUTPUT_DIR, "*/comparison_report.json", "Main ablation"),
        (experiments_dir(), "*_min256/comparison_report.json", "min256 ablation"),
        (experiments_dir(), "scifact_quick_fixes/results*.json", "Quick fixes"),
        (experiments_dir(), "*_doc_budget/results.json", "Doc-dedup / token budget"),
        (experiments_dir(), "qasper_*/results*.json", "QASPER"),
        (experiments_dir(), "anchor_fusion/*/results.json", "Anchor fusion"),
    ]
    records = []
    for root, pattern, experiment in patterns:
        for path in sorted(root.glob(pattern)):
            stat = path.stat()
            records.append({
                "experiment": experiment,
                "file": path.relative_to(REPO_ROOT).as_posix(),
                "size_mb": round(stat.st_size / 1_000_000, 2),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            })
    return pd.DataFrame.from_records(records)
