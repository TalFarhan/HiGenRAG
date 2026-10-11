"""Smoke tests for the ablation dashboard visualization module."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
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
    WINNER_HIGHLIGHT,
    build_comparison_chart,
    build_dataset_chart,
    build_metric_facets,
    build_overview_chart,
    format_metric_value,
    style_metrics_table,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "ablation_dashboard"
REAL_OUTPUT = REPO_ROOT / "output"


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


def test_build_overview_chart_from_fixture() -> None:
  df = _fixture_df()
  fig = build_overview_chart(df, "hit_at_3")
  assert fig.data
  assert fig.layout.barmode == "group"


def test_build_overview_chart_single_mode_grouped() -> None:
  df = _fixture_df()
  single_mode = df[df["mode"] == "dense_only"]
  fig = build_overview_chart(single_mode, "hit_at_3")
  assert fig.data
  assert fig.layout.barmode == "group"


def test_build_dataset_chart_from_fixture() -> None:
  df = _fixture_df()
  fig = build_dataset_chart(df, "mrr")
  assert fig.data
  assert fig.layout.barmode == "group"


def test_build_comparison_chart_from_fixture() -> None:
  df = _fixture_df()
  fig = build_comparison_chart(df, "precision_at_3")
  assert fig.data
  assert fig.layout.barmode == "group"
  assert any(trace.text is not None and len(trace.text) > 0 for trace in fig.data)
  assert all(trace.textposition == "outside" for trace in fig.data)


def test_build_metric_facets_from_fixture() -> None:
  df = _fixture_df()
  fig = build_metric_facets(df, ["hit_at_3", "mrr"])
  assert fig.data


def test_style_metrics_table_highlights_column_max() -> None:
  table = pd.DataFrame(
      {
          "Method": ["A", "B"],
          "Hit@3": [10.0, 90.0],
          "MRR": [0.2, 0.1],
      }
  )
  html = style_metrics_table(table, ["Hit@3", "MRR"]).to_html()
  assert WINNER_HIGHLIGHT in html
  assert "90.0" in html


def test_methodology_documents_four_datasets_and_local_gmm() -> None:
  """Tab 2 copy must describe all four corpora and the local-vs-global GMM note."""
  text = (REPO_ROOT / "tools" / "ablation_dashboard" / "methodology.md").read_text(
      encoding="utf-8"
  )
  assert "FIQA" in text
  assert "professional financial terminology" in text
  assert "TopiOCQA" in text
  assert "lack explicit context" in text
  assert "SciFact" in text
  assert "academic papers" in text
  assert "HotpotQA" in text
  assert "multiple distinct documents" in text
  assert "additional ablation variant" in text
  assert "not** a replacement" in text or "not a replacement" in text.lower()
  assert "Semantic boundaries explicitly identified by an LLM" in text


@pytest.mark.skipif(not REAL_OUTPUT.is_dir(), reason="output/ not present")
def test_build_overview_chart_from_real_data() -> None:
  result = load_all_datasets(REAL_OUTPUT)
  if result.metrics_df.empty:
    pytest.skip("no comparison reports under output/")
  fig = build_overview_chart(result.metrics_df, "hit_at_3")
  assert fig.data
  assert fig.layout.barmode == "group"
