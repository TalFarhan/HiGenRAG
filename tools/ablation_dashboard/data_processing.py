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
    COLLECTION_SUFFIX_ALIASES,
    DATASET_LABELS,
    DEFAULT_OUTPUT_DIR,
    EXPERIMENTS_DIR_NAME,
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


def _approach_from_collection(collection: str, dataset: str) -> str:
    """Map a Qdrant collection name to the canonical research method id."""
    prefix = f"{dataset}_"
    suffix = collection[len(prefix) :] if collection.startswith(prefix) else collection
    return COLLECTION_SUFFIX_ALIASES.get(suffix, suffix)


def _report_paths_for_dir(dataset_name: str, dataset_dir: Path) -> DatasetReportPaths | None:
    """Build a DatasetReportPaths entry when at least one report file exists."""
    json_path = dataset_dir / JSON_REPORT_FILENAME
    md_path = dataset_dir / MD_REPORT_FILENAME
    json_ok = json_path.is_file()
    md_ok = md_path.is_file()
    if not json_ok and not md_ok:
        return None
    return DatasetReportPaths(
        name=dataset_name,
        base_dir=dataset_dir,
        json_path=json_path if json_ok else None,
        md_path=md_path if md_ok else None,
    )


def discover_dataset_reports(base_dir: str | Path | None = None) -> list[DatasetReportPaths]:
    """Scan dataset folders under the given root for comparison reports.

    Supports the current layout ``{root}/{dataset}/comparison_report.json`` and the
    legacy nested layout ``{root}/{dataset}_output_100/{dataset}/``.
    """
    root = resolve_output_dir(base_dir)
    if not root.is_dir():
        return []

    found: dict[str, DatasetReportPaths] = {}

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue

        if child.name.endswith("_output_100"):
            dataset_name = child.name[: -len("_output_100")]
            dataset_dir = child / dataset_name
            if dataset_dir.is_dir():
                entry = _report_paths_for_dir(dataset_name, dataset_dir)
                if entry is not None:
                    found[dataset_name] = entry
            continue

        entry = _report_paths_for_dir(child.name, child)
        if entry is not None:
            found[child.name] = entry

    return [found[name] for name in sorted(found)]


def discover_entities_reports(base_dir: str | Path | None = None) -> list[DatasetReportPaths]:
    """Compatibility alias for discover_dataset_reports (flat output layout)."""
    return discover_dataset_reports(base_dir)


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


def _prefix_summary(detailed: list[dict[str, Any]], n: int, top_k: int) -> dict[str, Any]:
    """Hit/MRR/P@K over the first ``n`` per-claim rows (same rules as the evaluator)."""
    hits, rr_sum, prec_sum = 0, 0.0, 0.0
    for row in detailed[:n]:
        gt = {g for g in str(row.get("ground_truth_doc_id") or "").split(",") if g}
        returned = [str(r.get("doc_id")) for r in (row.get("top_k_results") or [])][:top_k]
        ranks = [i for i, entry in enumerate(returned, start=1) if any(d in gt for d in entry.split("|"))]
        hits += int(bool(row.get("is_hit")))
        rr_sum += 1.0 / ranks[0] if ranks else 0.0
        prec_sum += len(ranks) / top_k if top_k > 0 else 0.0
    return {
        "total_claims": n,
        "hits": hits,
        "hit_at_k": hits / n,
        "mrr": rr_sum / n,
        "precision_at_k": prec_sum / n,
    }


def align_cells_to_common_prefix(cells: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int | None]:
    """Cut every cell to the shared claim prefix when cells were evaluated on different counts.

    Large datasets can be finished with ``--max-claims-per-cell``, leaving some cells on
    all claims and others on the first N. Paired comparison needs one claim set, so every
    cell's summary is recomputed from its first N per-claim rows. Returns the (possibly
    rewritten) cells and N, or ``None`` when no alignment was needed or possible.
    """
    details = [c.get("detailed_results") or [] for c in cells]
    lengths = {len(d) for d in details}
    if len(lengths) < 2 or 0 in lengths:
        return cells, None
    n = min(lengths)
    reference = [str(r.get("claim_id")) for r in details[0][:n]]
    if any([str(r.get("claim_id")) for r in d[:n]] != reference for d in details):
        return cells, None
    aligned = []
    for cell, detailed in zip(cells, details):
        if len(detailed) == n:
            aligned.append(cell)
            continue
        top_k = int(cell.get("top_k") or 3)
        aligned.append({**cell, "summary_metrics": _prefix_summary(detailed, n, top_k)})
    return aligned, n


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

    metadata = dict(payload.get("metadata") or {})
    cells, aligned_n = align_cells_to_common_prefix(payload.get("cells") or [])
    if aligned_n is not None:
        metadata["aligned_claims"] = aligned_n
    rows: list[MetricRow] = []
    for cell in cells:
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
                "dataset_label",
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
                "dataset_label": DATASET_LABELS.get(row.dataset, row.dataset.title()),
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


QASPER_DATASET = "qasper"
QASPER_HIT_METRIC = "sent_hit@B512"


def load_qasper_anchor_report(experiments_root: str | Path | None = None) -> ReportLoadResult:
    """QASPER rows for the main grid from the newest ``qasper_anchors*/results.json``.

    QASPER chunk sizes differ by up to 20x between methods, so a top-k hit mostly rewards
    large chunks. The Hit column therefore carries the equal-token-budget evidence-sentence
    hit (``sent_hit@B512``); MRR and P@3 are left empty. A full run (``qasper_anchors``)
    is preferred over the pilot.
    """
    root = Path(experiments_root) if experiments_root else REPO_ROOT / EXPERIMENTS_DIR_NAME
    candidates = sorted(root.glob("qasper_anchors*/results.json"), key=lambda p: (p.parent.name != "qasper_anchors",
                                                                                   p.parent.name))
    if not candidates:
        return ReportLoadResult(ReportLoadStatus.MISSING, QASPER_DATASET, "qasper_anchors",
                                message="No qasper_anchors*/results.json found")
    path = candidates[0]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        means = payload["summary"]["means"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return ReportLoadResult(ReportLoadStatus.MALFORMED, QASPER_DATASET, "qasper_anchors",
                                message=f"Could not read {path}: {exc}")
    n_questions = payload.get("n_questions")
    rows: list[MetricRow] = []
    for method, modes in means.items():
        for mode, metrics in modes.items():
            hit = metrics.get(QASPER_HIT_METRIC)
            rows.append(MetricRow(
                dataset=QASPER_DATASET,
                collection=f"{QASPER_DATASET}_{method}",
                approach=method,
                mode=mode,
                hit_at_3=hit,
                mrr=None,
                precision_at_3=None,
                total_claims=n_questions,
                hits=None,
                source="qasper_anchors",
            ))
    return ReportLoadResult(
        status=ReportLoadStatus.OK,
        dataset=QASPER_DATASET,
        source="qasper_anchors",
        rows=rows,
        metadata={"run": path.parent.name, "n_papers": payload.get("n_papers"), "n_questions": n_questions},
    )


def load_all_datasets(
    base_dir: str | Path | None = None,
    entities_base_dir: str | Path | None = None,
    include_qasper: bool = False,
) -> DashboardLoadResult:
    """Discover and load all dataset comparison reports under the scan root.

    ``entities_base_dir`` is an optional extra scan root kept for tests/backward
    compatibility; it is not used when omitted.
    """
    entries = list(discover_dataset_reports(base_dir))
    if entities_base_dir is not None:
        extra_names = {entry.name for entry in entries}
        for extra in discover_dataset_reports(entities_base_dir):
            if extra.name not in extra_names:
                entries.append(extra)

    warnings: list[str] = []
    results: list[ReportLoadResult] = []

    if not entries:
        root = resolve_output_dir(base_dir)
        warnings.append(f"No datasets found under {root}")
        return DashboardLoadResult(metrics_df=_rows_to_dataframe([]), warnings=warnings, datasets=[])

    for entry in entries:
        result = load_dataset_metrics(entry)
        results.append(result)
        if not result.is_ok:
            warnings.append(f"[{entry.name}] {result.message}")
        elif result.metadata.get("aligned_claims"):
            warnings.append(
                f"[{entry.name}] Cells were evaluated on different claim counts; every cell is "
                f"shown on the same first {result.metadata['aligned_claims']} claims (paired comparison)."
            )

    if include_qasper:
        qasper = load_qasper_anchor_report()
        if qasper.is_ok:
            results.append(qasper)
            meta = qasper.metadata
            warnings.append(
                f"[qasper] Shown from `{meta['run']}` ({meta['n_papers']} papers, {meta['n_questions']} questions), "
                "retrieval within each paper. For QASPER the Hit@3 column holds the equal-budget evidence hit: "
                "each method returns its top chunks up to 512 tokens, and a hit means the highlighted evidence "
                "sentence is covered. Top-3 is not used because chunk sizes differ by up to 20x between methods. "
                "MRR and P@3 are not computed for QASPER and show as empty."
            )

    metrics_df, build_warnings = build_metrics_dataframe(results)
    warnings.extend(build_warnings)

    # Deduplicate: an approach/mode cell for a dataset should appear once even if
    # the same collection is present in more than one scan root.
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

    if filters.modes is not None:
        filtered = filtered[filtered["mode"].isin(filters.modes)]

    if filters.datasets is not None:
        filtered = filtered[filtered["dataset"].isin(filters.datasets)]

    if filters.approaches is not None:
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
