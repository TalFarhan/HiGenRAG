"""Unit tests for the ablation dashboard data-processing module."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.ablation_dashboard.data_processing import (  # noqa: E402
    FilterState,
    ReportLoadStatus,
    apply_filters,
    build_metrics_dataframe,
    discover_dataset_reports,
    load_all_datasets,
    load_dataset_metrics,
    load_json_report,
    load_markdown_report,
    resolve_output_dir,
)
from tools.ablation_dashboard.config import (  # noqa: E402
    METRIC_COLUMNS,
    MODE_LABELS,
    RETRIEVAL_MODES,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "ablation_dashboard"
REAL_OUTPUT = REPO_ROOT / "output_100"


def _write_json(path: Path, cells: list[dict]) -> None:
    """Write a minimal comparison_report.json for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": {"dataset": "fiqa"}, "cells": cells}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sample_cell(collection: str, mode: str) -> dict:
    """Build one synthetic cell dict."""
    return {
        "collection": collection,
        "mode": mode,
        "summary_metrics": {
            "total_claims": 10,
            "hits": 8,
            "hit_at_k": 0.8,
            "mrr": 0.75,
            "precision_at_k": 0.5,
        },
    }


# --- discover_dataset_reports ---


def test_discover_dataset_reports_finds_fixture(tmp_path: Path) -> None:
  fixture = FIXTURE_ROOT
  entries = discover_dataset_reports(fixture)
  assert len(entries) == 1
  assert entries[0].name == "fiqa"
  assert entries[0].json_path is not None


def test_discover_dataset_reports_missing_base_dir(tmp_path: Path) -> None:
  missing = tmp_path / "does_not_exist"
  assert discover_dataset_reports(missing) == []


def test_discover_dataset_reports_partial_availability(tmp_path: Path) -> None:
  # A dataset folder without reports is skipped; a sibling with JSON is kept.
  (tmp_path / "hotpotqa").mkdir()
  json_path = tmp_path / "fiqa" / "comparison_report.json"
  _write_json(json_path, [_sample_cell("fiqa_fixed_token", "dense_only")])
  entries = discover_dataset_reports(tmp_path)
  assert len(entries) == 1
  assert entries[0].name == "fiqa"
  assert entries[0].json_path is not None


def test_discover_dataset_reports_flat_layout(tmp_path: Path) -> None:
  json_path = tmp_path / "scifact" / "comparison_report.json"
  _write_json(json_path, [_sample_cell("scifact_fixed_token", "dense_only")])
  entries = discover_dataset_reports(tmp_path)
  assert len(entries) == 1
  assert entries[0].name == "scifact"
  assert entries[0].json_path == json_path


# --- load_json_report ---


def test_load_json_report_valid_cells() -> None:
  json_path = FIXTURE_ROOT / "fiqa_output_100" / "fiqa" / "comparison_report.json"
  result = load_json_report(json_path, "fiqa")
  assert result.status is ReportLoadStatus.OK
  assert len(result.rows) == 12
  assert result.rows[0].hit_at_3 is not None
  assert result.rows[0].approach in {
      "fixed_token",
      "llm_boundary",
      "semantic_gmm",
      "semantic_gmm_forced",
  }


def test_load_json_report_malformed(tmp_path: Path) -> None:
  bad = tmp_path / "bad.json"
  bad.write_text("{not valid json", encoding="utf-8")
  result = load_json_report(bad, "fiqa")
  assert result.status is ReportLoadStatus.MALFORMED
  assert not result.is_ok


def test_load_json_report_missing(tmp_path: Path) -> None:
  result = load_json_report(tmp_path / "missing.json", "fiqa")
  assert result.status is ReportLoadStatus.MISSING


def _detailed_row(claim_id: str, gt: str, returned: list[str]) -> dict:
  return {
      "claim_id": claim_id,
      "ground_truth_doc_id": gt,
      "is_hit": gt in returned,
      "top_k_results": [{"doc_id": d} for d in returned],
  }


def test_load_json_report_aligns_mixed_claim_counts(tmp_path: Path) -> None:
  rows = [
      _detailed_row("q1", "a", ["x", "a", "y"]),
      _detailed_row("q2", "b", ["b", "x", "y"]),
      _detailed_row("q3", "c", ["x", "y", "z"]),
  ]
  full = _sample_cell("fiqa_fixed_token", "dense_only")
  full["top_k"] = 3
  full["detailed_results"] = rows
  capped = _sample_cell("fiqa_llm_chunks", "dense_only")
  capped["detailed_results"] = rows[:2]
  json_path = tmp_path / "comparison_report.json"
  _write_json(json_path, [full, capped])

  result = load_json_report(json_path, "fiqa")

  assert result.metadata["aligned_claims"] == 2
  aligned = next(r for r in result.rows if r.approach == "fixed_token")
  assert aligned.total_claims == 2
  assert aligned.hits == 2
  assert aligned.hit_at_3 == pytest.approx(1.0)
  assert aligned.mrr == pytest.approx(0.75)
  assert aligned.precision_at_3 == pytest.approx(1 / 3)
  untouched = next(r for r in result.rows if r.approach == "llm_boundary")
  assert untouched.total_claims == 10


# --- build_metrics_dataframe ---


def test_build_metrics_dataframe_shape_and_labels() -> None:
  json_path = FIXTURE_ROOT / "fiqa_output_100" / "fiqa" / "comparison_report.json"
  load_result = load_json_report(json_path, "fiqa")
  df, warnings = build_metrics_dataframe([load_result])
  assert warnings == []
  assert len(df) == 12
  assert set(df.columns) >= {
      "dataset",
      "dataset_label",
      "approach",
      "approach_label",
      "mode",
      "mode_label",
      "hit_at_3",
      "mrr",
      "precision_at_3",
  }
  assert df["approach_label"].iloc[0] == "Fixed Token"
  assert df["mode_label"].iloc[0] == "Dense Only"
  assert "LLM Boundary" in set(df["approach_label"])


# --- load_markdown_report ---


FIQA_MD_SNIPPET = """\
## 4 x 3 metric matrix (Hit@3 / MRR / P@3)

| Collection | dense_only Hit@3 | dense_only MRR | dense_only P@3 | hybrid Hit@3 | hybrid MRR | hybrid P@3 | queries_only Hit@3 | queries_only MRR | queries_only P@3 | hybrid fallback? |
|---|---|---|---|---|---|---|---|---|---|---|
| `fiqa_fixed_token` | 84.2% | 0.800 | 30.5% | 69.5% | 0.596 | 24.6% | 11.6% | 0.074 | 3.9% | no |
| `fiqa_llm_chunks` | 81.1% | 0.742 | 51.6% | 77.9% | 0.661 | 45.6% | 11.6% | 0.086 | 5.3% | no |
"""


def test_load_markdown_report_parses_matrix(tmp_path: Path) -> None:
  md_path = tmp_path / "comparison_report.md"
  md_path.write_text(FIQA_MD_SNIPPET, encoding="utf-8")
  result = load_markdown_report(md_path, "fiqa")
  assert result.is_ok
  assert len(result.rows) == 6  # 2 collections x 3 modes
  dense = [r for r in result.rows if r.mode == "dense_only" and r.approach == "fixed_token"]
  assert len(dense) == 1
  assert dense[0].hit_at_3 == pytest.approx(0.842, rel=1e-3)
  assert dense[0].mrr == pytest.approx(0.8, rel=1e-3)


# --- retrieval mode configuration (dense_fusion) ---


def test_retrieval_modes_include_dense_fusion() -> None:
  """The dashboard exposes all four retrieval modes, including dense_fusion."""
  assert RETRIEVAL_MODES == ("dense_only", "hybrid", "queries_only", "dense_fusion")
  assert MODE_LABELS["dense_fusion"] == "Dense Fusion"


# 4-mode markdown matrix (adds the dense_fusion triple before the fallback col).
FIQA_MD_SNIPPET_4MODE = """\
## 4 x 4 metric matrix (Hit@3 / MRR / P@3)

| Collection | dense_only Hit@3 | dense_only MRR | dense_only P@3 | hybrid Hit@3 | hybrid MRR | hybrid P@3 | queries_only Hit@3 | queries_only MRR | queries_only P@3 | dense_fusion Hit@3 | dense_fusion MRR | dense_fusion P@3 | hybrid fallback? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fiqa_fixed_token` | 84.2% | 0.800 | 30.5% | 69.5% | 0.596 | 24.6% | 11.6% | 0.074 | 3.9% | 85.0% | 0.760 | 33.0% | no |
"""


def test_load_markdown_report_parses_dense_fusion_column(tmp_path: Path) -> None:
  """The markdown parser handles the 4-mode matrix and surfaces dense_fusion."""
  md_path = tmp_path / "comparison_report.md"
  md_path.write_text(FIQA_MD_SNIPPET_4MODE, encoding="utf-8")
  result = load_markdown_report(md_path, "fiqa")
  assert result.is_ok
  assert len(result.rows) == 4  # 1 collection x 4 modes
  modes = {r.mode for r in result.rows}
  assert modes == {"dense_only", "hybrid", "queries_only", "dense_fusion"}
  fusion = [r for r in result.rows if r.mode == "dense_fusion"]
  assert len(fusion) == 1
  assert fusion[0].hit_at_3 == pytest.approx(0.85, rel=1e-3)
  assert fusion[0].mrr == pytest.approx(0.76, rel=1e-3)


# --- load_dataset_metrics JSON prefer / MD fallback ---


def test_load_dataset_metrics_prefers_json(tmp_path: Path) -> None:
  dataset_dir = tmp_path / "fiqa_output_100" / "fiqa"
  json_path = dataset_dir / "comparison_report.json"
  md_path = dataset_dir / "comparison_report.md"
  _write_json(json_path, [_sample_cell("fiqa_fixed_token", "dense_only")])
  md_path.write_text(FIQA_MD_SNIPPET, encoding="utf-8")

  from tools.ablation_dashboard.data_processing import DatasetReportPaths

  entry = DatasetReportPaths("fiqa", dataset_dir, json_path, md_path)
  result = load_dataset_metrics(entry)
  assert result.source == "json"
  assert result.is_ok


def test_load_dataset_metrics_md_fallback_when_json_missing(tmp_path: Path) -> None:
  dataset_dir = tmp_path / "fiqa_output_100" / "fiqa"
  dataset_dir.mkdir(parents=True)
  md_path = dataset_dir / "comparison_report.md"
  md_path.write_text(FIQA_MD_SNIPPET, encoding="utf-8")

  from tools.ablation_dashboard.data_processing import DatasetReportPaths

  entry = DatasetReportPaths("fiqa", dataset_dir, None, md_path)
  result = load_dataset_metrics(entry)
  assert result.source == "markdown"
  assert result.is_ok


def test_load_dataset_metrics_md_fallback_when_json_malformed(tmp_path: Path) -> None:
  dataset_dir = tmp_path / "fiqa_output_100" / "fiqa"
  dataset_dir.mkdir(parents=True)
  json_path = dataset_dir / "comparison_report.json"
  json_path.write_text("not json", encoding="utf-8")
  md_path = dataset_dir / "comparison_report.md"
  md_path.write_text(FIQA_MD_SNIPPET, encoding="utf-8")

  from tools.ablation_dashboard.data_processing import DatasetReportPaths

  entry = DatasetReportPaths("fiqa", dataset_dir, json_path, md_path)
  result = load_dataset_metrics(entry)
  assert result.source == "markdown"
  assert result.is_ok


# --- apply_filters ---


def _sample_df() -> pd.DataFrame:
  load_result = load_json_report(
      FIXTURE_ROOT / "fiqa_output_100" / "fiqa" / "comparison_report.json",
      "fiqa",
  )
  df, _ = build_metrics_dataframe([load_result])
  return df


def test_apply_filters_queries_only() -> None:
  df = _sample_df()
  filters = FilterState(
      metrics=list(METRIC_COLUMNS),
      modes=["queries_only"],
  )
  filtered = apply_filters(df, filters)
  assert set(filtered["mode"].unique()) == {"queries_only"}
  assert len(filtered) == 4


def test_apply_filters_empty_result() -> None:
  df = _sample_df()
  filters = FilterState(
      metrics=list(METRIC_COLUMNS),
      modes=["nonexistent_mode"],
  )
  filtered = apply_filters(df, filters)
  assert filtered.empty


def test_apply_filters_queries_only_preserves_unit_metric_values() -> None:
  """Filtered rows must keep per-cell scores in [0, 1], not aggregated sums."""
  df = _sample_df()
  filters = FilterState(
      metrics=list(METRIC_COLUMNS),
      modes=["queries_only"],
  )
  filtered = apply_filters(df, filters)
  assert filtered["hit_at_3"].max() <= 1.0
  assert filtered["mrr"].max() <= 1.0
  assert filtered["precision_at_3"].max() <= 1.0


# --- Real output_100 integration ---


# A path guaranteed not to exist, used to isolate output_100 loading from the
# separate entities reports under output/.
NO_ENTITIES_DIR = REPO_ROOT / "__no_entities_reports__"


@pytest.mark.skipif(not REAL_OUTPUT.is_dir(), reason="output_100 not present")
def test_load_real_output_100_all_datasets() -> None:
  """Verify safe parsing of real comparison_report.json files in output_100."""
  result = load_all_datasets(REAL_OUTPUT, entities_base_dir=NO_ENTITIES_DIR)
  assert len(result.datasets) == 4
  assert set(result.datasets) == {"fiqa", "hotpotqa", "scifact", "topiocqa"}
  # Full matrix: datasets x approaches x modes actually present in the reports.
  # Derived from the data so the check stays valid whether the reports carry
  # 3 modes (legacy) or 4 modes (with dense_fusion).
  n_datasets = result.metrics_df["dataset"].nunique()
  n_approaches = result.metrics_df["approach"].nunique()
  n_modes = result.metrics_df["mode"].nunique()
  assert len(result.metrics_df) == n_datasets * n_approaches * n_modes
  assert result.metrics_df["hit_at_3"].notna().all()
  assert result.metrics_df["mrr"].notna().all()
  assert result.metrics_df["precision_at_3"].notna().all()
  assert (result.metrics_df["source"] == "json").all()


@pytest.mark.skipif(not REAL_OUTPUT.is_dir(), reason="output_100 not present")
def test_real_fiqa_json_hit_values_match_report_order_of_magnitude() -> None:
  """Spot-check one real cell against known report values."""
  result = load_all_datasets(REAL_OUTPUT, entities_base_dir=NO_ENTITIES_DIR)
  fiqa_fixed_dense = result.metrics_df[
      (result.metrics_df["dataset"] == "fiqa")
      & (result.metrics_df["approach"] == "fixed_token")
      & (result.metrics_df["mode"] == "dense_only")
  ]
  assert len(fiqa_fixed_dense) == 1
  row = fiqa_fixed_dense.iloc[0]
  assert row["hit_at_3"] == pytest.approx(0.842, rel=0.01)
  assert row["mrr"] == pytest.approx(0.8, rel=0.01)


def test_resolve_output_dir_relative_to_repo() -> None:
  path = resolve_output_dir("output")
  assert path == REPO_ROOT / "output"


def test_collection_suffix_maps_to_canonical_method(tmp_path: Path) -> None:
  json_path = tmp_path / "fiqa" / "comparison_report.json"
  _write_json(
      json_path,
      [
          _sample_cell("fiqa_llm_chunks", "dense_only"),
          _sample_cell("fiqa_enriched_chunks_multi", "hybrid"),
          _sample_cell("fiqa_enriched_chunks_local_multi", "queries_only"),
          _sample_cell("fiqa_enriched_chunks_entities", "dense_fusion"),
      ],
  )
  result = load_json_report(json_path, "fiqa")
  approaches = {row.approach for row in result.rows}
  assert approaches == {
      "llm_boundary",
      "semantic_gmm_multi",
      "semantic_gmm_local_multi",
      "semantic_gmm_entities",
  }


FLAT_OUTPUT = REPO_ROOT / "output"


@pytest.mark.skipif(not FLAT_OUTPUT.is_dir(), reason="output/ not present")
def test_load_real_output_flat_layout() -> None:
  """Verify parsing of real comparison_report.json files under output/{dataset}/."""
  result = load_all_datasets(FLAT_OUTPUT)
  assert set(result.datasets) >= {"fiqa", "scifact", "topiocqa"}
  approaches = set(result.metrics_df["approach"].unique())
  assert "fixed_token" in approaches
  assert "llm_boundary" in approaches
  assert "semantic_gmm_multi" in approaches
  assert "semantic_gmm_local_multi" in approaches
  assert "semantic_gmm_entities" in approaches
  modes = set(result.metrics_df["mode"].unique())
  assert {"dense_only", "hybrid", "queries_only", "dense_fusion"} <= modes
  assert result.metrics_df["hit_at_3"].notna().all()
  assert (result.metrics_df["source"] == "json").all()
