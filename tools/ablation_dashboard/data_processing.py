"""Pure data layer: report discovery, parsing, DataFrame build, and filtering."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from tools.ablation_dashboard.config import (
    DEFAULT_ENTITIES_OUTPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    ENTITIES_OUTPUT_DIR_ENV_VAR,
    JSON_REPORT_FILENAME,
    MD_REPORT_FILENAME,
    METRIC_COLUMNS,
    MODE_LABELS,
    OUTPUT_DIR_ENV_VAR,
    REPO_ROOT,
    RETRIEVAL_MODES,
    SUFFIX_LABELS,
)


class ReportLoadStatus(Enum):
    """Outcome of loading a single dataset report."""

    OK = "ok"
    MISSING = "missing"
    MALFORMED = "malformed"
    ERROR = "error"


@dataclass(frozen=True)
class DatasetReportPaths:
    """Discovered report paths for one dataset."""

    name: str
    base_dir: Path
    json_path: Path | None
    md_path: Path | None


@dataclass
class MetricRow:
    """One summarized ablation cell."""

    dataset: str
    collection: str
    approach: str
    mode: str
    hit_at_3: float | None
    mrr: float | None
    precision_at_3: float | None
    total_claims: int | None
    hits: int | None
    source: str


@dataclass
class ReportLoadResult:
    """Result of parsing one report file."""

    status: ReportLoadStatus
    dataset: str
    source: str
    rows: list[MetricRow] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    @property
    def is_ok(self) -> bool:
        """True when rows were extracted successfully."""
        return self.status is ReportLoadStatus.OK and bool(self.rows)


@dataclass
class DashboardLoadResult:
    """Aggregated load outcome for all discovered datasets."""

    metrics_df: pd.DataFrame
    warnings: list[str]
    datasets: list[str]


@dataclass
class FilterState:
    """Sidebar filter selections."""

    metrics: list[str]
    modes: list[str]
    datasets: list[str] | None = None
    approaches: list[str] | None = None
    scope: str = "all"
    active_dataset: str | None = None


def resolve_output_dir(base_dir: str | Path | None = None) -> Path:
    """Resolve the scan root, relative to the repository root when not absolute."""
    if base_dir is None:
        base_dir = os.environ.get(OUTPUT_DIR_ENV_VAR, DEFAULT_OUTPUT_DIR)
    path = Path(base_dir)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def resolve_entities_output_dir(base_dir: str | Path | None = None) -> Path:
    """Resolve the scan root for the newer entities reports (flat output/ layout)."""
    if base_dir is None:
        base_dir = os.environ.get(ENTITIES_OUTPUT_DIR_ENV_VAR, DEFAULT_ENTITIES_OUTPUT_DIR)
    path = Path(base_dir)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _approach_from_collection(collection: str, dataset: str) -> str:
    """Strip the dataset prefix from a collection name to get the approach suffix."""
    prefix = f"{dataset}_"
    if collection.startswith(prefix):
        return collection[len(prefix) :]
    return collection


def discover_dataset_reports(base_dir: str | Path | None = None) -> list[DatasetReportPaths]:
    """Scan for dataset folders matching the output_100 layout pattern."""
    root = resolve_output_dir(base_dir)
    if not root.is_dir():
        return []

    entries: list[DatasetReportPaths] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not child.name.endswith("_output_100"):
            continue
        dataset_name = child.name[: -len("_output_100")]
        dataset_dir = child / dataset_name
        if not dataset_dir.is_dir():
            continue
        json_path = dataset_dir / JSON_REPORT_FILENAME
        md_path = dataset_dir / MD_REPORT_FILENAME
        entries.append(
            DatasetReportPaths(
                name=dataset_name,
                base_dir=dataset_dir,
                json_path=json_path if json_path.is_file() else None,
                md_path=md_path if md_path.is_file() else None,
            )
        )
    return entries


def discover_entities_reports(base_dir: str | Path | None = None) -> list[DatasetReportPaths]:
    """Scan the flat `output/{dataset}/` layout for the newer entities reports."""
    root = resolve_entities_output_dir(base_dir)
    if not root.is_dir():
        return []

    entries: list[DatasetReportPaths] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        dataset_name = child.name
        json_path = child / JSON_REPORT_FILENAME
        md_path = child / MD_REPORT_FILENAME
        if not json_path.is_file() and not md_path.is_file():
            continue
        entries.append(
            DatasetReportPaths(
                name=dataset_name,
                base_dir=child,
                json_path=json_path if json_path.is_file() else None,
                md_path=md_path if md_path.is_file() else None,
            )
        )
    return entries


def _cell_to_row(cell: dict[str, Any], dataset: str, source: str) -> MetricRow | None:
    """Convert one JSON cell dict into a MetricRow, or None when required fields are absent."""
    collection = cell.get("collection")
    mode = cell.get("mode")
    if not collection or not mode:
        return None

    metrics = cell.get("summary_metrics") or {}
    return MetricRow(
        dataset=dataset,
        collection=str(collection),
        approach=_approach_from_collection(str(collection), dataset),
        mode=str(mode),
        hit_at_3=_safe_float(metrics.get("hit_at_k")),
        mrr=_safe_float(metrics.get("mrr")),
        precision_at_3=_safe_float(metrics.get("precision_at_k")),
        total_claims=_safe_int(metrics.get("total_claims")),
        hits=_safe_int(metrics.get("hits")),
        source=source,
    )


def _safe_float(value: Any) -> float | None:
    """Coerce a value to float, returning None on failure."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    """Coerce a value to int, returning None on failure."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_json_report(json_path: Path, dataset: str) -> ReportLoadResult:
    """Parse comparison_report.json and extract summary metric rows."""
    if not json_path.is_file():
        return ReportLoadResult(
            status=ReportLoadStatus.MISSING,
            dataset=dataset,
            source="json",
            message=f"JSON report not found: {json_path}",
        )

    try:
        with json_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        return ReportLoadResult(
            status=ReportLoadStatus.MALFORMED,
            dataset=dataset,
            source="json",
            message=f"Malformed JSON in {json_path}: {exc}",
        )
    except OSError as exc:
        return ReportLoadResult(
            status=ReportLoadStatus.ERROR,
            dataset=dataset,
            source="json",
            message=f"Could not read {json_path}: {exc}",
        )

    metadata = payload.get("metadata") or {}
    rows: list[MetricRow] = []
    for cell in payload.get("cells") or []:
        row = _cell_to_row(cell, dataset, "json")
        if row is not None:
            rows.append(row)

    if not rows:
        return ReportLoadResult(
            status=ReportLoadStatus.MALFORMED,
            dataset=dataset,
            source="json",
            metadata=metadata,
            message=f"No metric cells found in {json_path}",
        )

    return ReportLoadResult(
        status=ReportLoadStatus.OK,
        dataset=dataset,
        source="json",
        rows=rows,
        metadata=metadata,
        message=f"Loaded {len(rows)} cells from {json_path.name}",
    )


def _parse_percent(value: str) -> float | None:
    """Parse a percentage string like '84.2%' into a 0-1 fraction."""
    cleaned = value.strip().rstrip("%")
    try:
        return float(cleaned) / 100.0
    except ValueError:
        return None


def _parse_metric_value(value: str) -> float | None:
    """Parse a metric cell that may be a percent or a decimal."""
    value = value.strip()
    if value.endswith("%"):
        return _parse_percent(value)
    try:
        parsed = float(value)
        # Values above 1 in markdown tables are percentages written without a % sign.
        if parsed > 1.0:
            return parsed / 100.0
        return parsed
    except ValueError:
        return None


def load_markdown_report(md_path: Path, dataset: str) -> ReportLoadResult:
    """Parse the metric matrix table from comparison_report.md (2-4 modes)."""
    if not md_path.is_file():
        return ReportLoadResult(
            status=ReportLoadStatus.MISSING,
            dataset=dataset,
            source="markdown",
            message=f"Markdown report not found: {md_path}",
        )

    try:
        content = md_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return ReportLoadResult(
            status=ReportLoadStatus.ERROR,
            dataset=dataset,
            source="markdown",
            message=f"Could not read {md_path}: {exc}",
        )

    rows = _parse_markdown_matrix(content, dataset)
    if not rows:
        return ReportLoadResult(
            status=ReportLoadStatus.MALFORMED,
            dataset=dataset,
            source="markdown",
            message=f"Could not parse metric matrix from {md_path}",
        )

    return ReportLoadResult(
        status=ReportLoadStatus.OK,
        dataset=dataset,
        source="markdown",
        rows=rows,
        message=f"Loaded {len(rows)} cells from {md_path.name} (markdown fallback)",
    )


def _parse_markdown_matrix(content: str, dataset: str) -> list[MetricRow]:
    """Extract metric rows from the markdown metric matrix table (2-4 modes)."""
    lines = content.splitlines()
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if "metric matrix" in line.lower() or (
            "Collection" in line and "dense_only" in line and "Hit@3" in line
        ):
            header_idx = idx
            break
        if line.strip().startswith("|") and "Collection" in line and "dense_only" in line:
            header_idx = idx
            break

    if header_idx is None:
        return []

    # Collect table rows after the header separator.
    table_lines = []
    for line in lines[header_idx:]:
        if not line.strip().startswith("|"):
            if table_lines:
                break
            continue
        table_lines.append(line)
        if len(table_lines) > 1 and line.strip().startswith("|---"):
            continue

    if len(table_lines) < 3:
        return []

    # Derive the ordered list of modes from the header row so the parser adapts
    # to reports with 2, 3, or 4 retrieval modes. Each mode contributes a triple
    # of columns named "<mode> Hit@K", "<mode> MRR", "<mode> P@K"; the trailing
    # "hybrid fallback?" column is not a mode and is ignored.
    header_cells = [part.strip() for part in table_lines[0].strip("|").split("|")]
    mode_order: list[str] = []
    for cell in header_cells[1:]:
        if cell.lower().startswith("hybrid fallback"):
            break
        if "Hit@" in cell:
            mode_name = cell.split("Hit@")[0].strip()
            if mode_name:
                mode_order.append(mode_name)

    if not mode_order:
        return []

    # Minimum columns: collection + 3 metric columns per detected mode.
    min_cells = 1 + 3 * len(mode_order)

    rows: list[MetricRow] = []
    for line in table_lines[2:]:  # skip header and separator
        cells = [part.strip() for part in line.strip("|").split("|")]
        if len(cells) < min_cells:
            continue
        collection = cells[0].strip("`").strip()
        if not collection:
            continue

        mode_metrics = {
            mode: (
                cells[1 + 3 * i],
                cells[2 + 3 * i],
                cells[3 + 3 * i],
            )
            for i, mode in enumerate(mode_order)
        }
        for mode, (hit_raw, mrr_raw, prec_raw) in mode_metrics.items():
            rows.append(
                MetricRow(
                    dataset=dataset,
                    collection=collection,
                    approach=_approach_from_collection(collection, dataset),
                    mode=mode,
                    hit_at_3=_parse_metric_value(hit_raw),
                    mrr=_parse_metric_value(mrr_raw),
                    precision_at_3=_parse_metric_value(prec_raw),
                    total_claims=None,
                    hits=None,
                    source="markdown",
                )
            )
    return rows


def load_dataset_metrics(entry: DatasetReportPaths) -> ReportLoadResult:
    """Load metrics for one dataset, preferring JSON over markdown."""
    if entry.json_path is not None:
        result = load_json_report(entry.json_path, entry.name)
        if result.is_ok:
            return result
        json_message = result.message

        if entry.md_path is not None:
            md_result = load_markdown_report(entry.md_path, entry.name)
            if md_result.is_ok:
                md_result.message = (
                    f"{json_message}; fell back to markdown: {md_result.message}"
                )
                return md_result
            return ReportLoadResult(
                status=result.status,
                dataset=entry.name,
                source="json",
                message=f"{json_message}; markdown fallback also failed: {md_result.message}",
            )
        return result

    if entry.md_path is not None:
        return load_markdown_report(entry.md_path, entry.name)

    return ReportLoadResult(
        status=ReportLoadStatus.MISSING,
        dataset=entry.name,
        source="json",
        message=f"No report files found for dataset {entry.name}",
    )


def _rows_to_dataframe(rows: list[MetricRow]) -> pd.DataFrame:
    """Convert MetricRow objects into a normalized DataFrame with label columns."""
    if not rows:
        return pd.DataFrame(
            columns=[
                "dataset",
                "collection",
                "approach",
                "approach_label",
                "mode",
                "mode_label",
                "hit_at_3",
                "mrr",
                "precision_at_3",
                "total_claims",
                "hits",
                "source",
            ]
        )

    records = []
    for row in rows:
        records.append(
            {
                "dataset": row.dataset,
                "collection": row.collection,
                "approach": row.approach,
                "approach_label": SUFFIX_LABELS.get(row.approach, row.approach),
                "mode": row.mode,
                "mode_label": MODE_LABELS.get(row.mode, row.mode),
                "hit_at_3": row.hit_at_3,
                "mrr": row.mrr,
                "precision_at_3": row.precision_at_3,
                "total_claims": row.total_claims,
                "hits": row.hits,
                "source": row.source,
            }
        )
    return pd.DataFrame.from_records(records)


def build_metrics_dataframe(load_results: list[ReportLoadResult]) -> tuple[pd.DataFrame, list[str]]:
    """Concatenate successful load results into one metrics DataFrame."""
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []

    for result in load_results:
        if result.is_ok:
            frames.append(_rows_to_dataframe(result.rows))
        elif result.status is not ReportLoadStatus.MISSING:
            warnings.append(f"[{result.dataset}] {result.message}")

    if not frames:
        return _rows_to_dataframe([]), warnings

    combined = pd.concat(frames, ignore_index=True)
    return combined, warnings


def load_all_datasets(
    base_dir: str | Path | None = None,
    entities_base_dir: str | Path | None = None,
) -> DashboardLoadResult:
    """Discover and load all datasets: the 4-method matrix plus the entities method."""
    entries = discover_dataset_reports(base_dir)
    entities_entries = discover_entities_reports(entities_base_dir)
    warnings: list[str] = []
    results: list[ReportLoadResult] = []

    if not entries and not entities_entries:
        root = resolve_output_dir(base_dir)
        warnings.append(f"No datasets found under {root}")
        return DashboardLoadResult(metrics_df=_rows_to_dataframe([]), warnings=warnings, datasets=[])

    for entry in entries:
        result = load_dataset_metrics(entry)
        results.append(result)
        if not result.is_ok:
            warnings.append(f"[{entry.name}] {result.message}")

    for entry in entities_entries:
        result = load_dataset_metrics(entry)
        results.append(result)
        if not result.is_ok:
            warnings.append(f"[{entry.name} entities] {result.message}")

    metrics_df, build_warnings = build_metrics_dataframe(results)
    warnings.extend(build_warnings)

    # Deduplicate: an approach/mode cell for a dataset should appear once even if
    # the same collection is present in both output roots.
    if not metrics_df.empty:
        metrics_df = metrics_df.drop_duplicates(
            subset=["dataset", "collection", "mode"], keep="first"
        ).reset_index(drop=True)

    datasets = sorted(metrics_df["dataset"].unique().tolist()) if not metrics_df.empty else []

    return DashboardLoadResult(metrics_df=metrics_df, warnings=warnings, datasets=datasets)


def apply_filters(df: pd.DataFrame, filters: FilterState) -> pd.DataFrame:
    """Return a filtered copy of the metrics DataFrame based on sidebar selections."""
    if df.empty:
        return df.copy()

    filtered = df.copy()

    if filters.modes:
        filtered = filtered[filtered["mode"].isin(filters.modes)]

    if filters.datasets:
        filtered = filtered[filtered["dataset"].isin(filters.datasets)]

    if filters.approaches:
        filtered = filtered[filtered["approach"].isin(filters.approaches)]

    if filters.scope == "dataset" and filters.active_dataset:
        filtered = filtered[filtered["dataset"] == filters.active_dataset]

    return filtered.reset_index(drop=True)


def default_filter_state(datasets: list[str]) -> FilterState:
    """Build a FilterState with all options selected (dashboard defaults)."""
    return FilterState(
        metrics=list(METRIC_COLUMNS),
        modes=list(RETRIEVAL_MODES),
        datasets=datasets or None,
        approaches=None,
        scope="all",
        active_dataset=None,
    )
