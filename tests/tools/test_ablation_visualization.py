"""Smoke tests for the ablation dashboard visualization module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.ablation_dashboard.data_processing import (  # noqa: E402
    build_metrics_dataframe,
    load_all_datasets,
    load_json_report,
)
from tools.ablation_dashboard.visualization import (  # noqa: E402
    build_dataset_chart,
    build_metric_facets,
    build_overview_chart,
    format_metric_value,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "ablation_dashboard"
REAL_OUTPUT = REPO_ROOT / "output_100"


def _fixture_df():
  result = load_json_report(
      FIXTURE_ROOT / "fiqa_output_100" / "fiqa" / "comparison_report.json",
      "fiqa",
  )
  df, _ = build_metrics_dataframe([result])
  return df


def test_format_metric_value_percent() -> None:
  assert format_metric_value("hit_at_3", 0.842) == "84.2%"


def test_format_metric_value_mrr() -> None:
  assert format_metric_value("mrr", 0.8) == "0.800"


def _chart_spec(spec: dict) -> dict:
  """Return the inner chart spec (unwraps facet/layer wrappers)."""
  if "facet" in spec and "spec" in spec:
    return spec["spec"]
  return spec


def _mark_type(spec: dict) -> str:
  """Extract mark type from an Altair v4 or v5 chart spec."""
  inner = _chart_spec(spec)
  mark = inner["mark"]
  return mark["type"] if isinstance(mark, dict) else mark


def test_build_overview_chart_from_fixture() -> None:
  df = _fixture_df()
  chart = build_overview_chart(df, "hit_at_3")
  spec = chart.to_dict()
  assert _mark_type(spec) == "bar"
  # Three modes in fixture data → facet wrapper with per-mode sub-charts.
  assert "facet" in spec
  inner = _chart_spec(spec)
  assert inner["encoding"]["y"]["stack"] is None
  assert inner["encoding"]["y"]["scale"]["domain"] == [0, 1]


def test_build_overview_chart_single_mode_no_facet() -> None:
  df = _fixture_df()
  single_mode = df[df["mode"] == "dense_only"]
  chart = build_overview_chart(single_mode, "hit_at_3")
  spec = chart.to_dict()
  assert "facet" not in spec
  inner = _chart_spec(spec)
  assert inner["encoding"]["y"]["stack"] is None
  assert inner["encoding"]["y"]["scale"]["domain"] == [0, 1]


def test_build_dataset_chart_from_fixture() -> None:
  df = _fixture_df()
  chart = build_dataset_chart(df, "mrr")
  spec = chart.to_dict()
  assert _mark_type(spec) == "bar"
  assert spec["encoding"]["x"]["field"] == "mode_label"
  assert spec["encoding"]["y"]["stack"] is None
  assert spec["encoding"]["y"]["scale"]["domain"] == [0, 1]


def test_build_metric_facets_from_fixture() -> None:
  df = _fixture_df()
  chart = build_metric_facets(df, ["hit_at_3", "mrr"])
  spec = chart.to_dict()
  assert "facet" in spec or "column" in spec.get("encoding", {})


@pytest.mark.skipif(not REAL_OUTPUT.is_dir(), reason="output_100 not present")
def test_build_overview_chart_from_real_data() -> None:
  result = load_all_datasets(REAL_OUTPUT)
  chart = build_overview_chart(result.metrics_df, "hit_at_3")
  assert _mark_type(chart.to_dict()) == "bar"
