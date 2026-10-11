"""Metric logic of ``scripts/experiment_doc_budget.py`` on hand-built rankings."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from experiment_doc_budget import _claim_metrics, _dedup_docs  # noqa: E402


def test_dedup_keeps_first_occurrence_rank() -> None:
    ranking = [["a", 50], ["a", 50], ["b", 50], ["a", 50], ["c", 50]]
    assert _dedup_docs(ranking) == [{"a"}, {"b"}, {"c"}]


def test_chunk_view_vs_doc_view() -> None:
    ranking = [["x", 40], ["x", 40], ["x", 40], ["gt", 40]]
    m = _claim_metrics({"gt"}, ranking)
    assert m["chunk_hit@3"] == 0.0
    assert m["doc_hit@1"] == 0.0
    assert m["doc_hit@3"] == 1.0
    assert m["doc_rr@10"] == pytest.approx(0.5)


def test_budget_stops_before_overflowing_chunk() -> None:
    ranking = [["x", 300], ["gt", 300]]
    m = _claim_metrics({"gt"}, ranking)
    assert m["budget_hit@256"] == 0.0
    assert m["budget_docs@256"] == 0.0
    assert m["budget_hit@512"] == 0.0
    assert m["budget_docs@512"] == 1.0
    assert m["budget_hit@1024"] == 1.0


def test_recall_counts_each_ground_truth_doc_once() -> None:
    ranking = [["g1", 100], ["g1", 100], ["x", 100], ["g2", 100]]
    m = _claim_metrics({"g1", "g2"}, ranking)
    assert m["doc_recall@1"] == pytest.approx(0.5)
    assert m["doc_recall@3"] == pytest.approx(1.0)
    assert m["budget_recall@256"] == pytest.approx(0.5)
    assert m["budget_recall@512"] == pytest.approx(1.0)
