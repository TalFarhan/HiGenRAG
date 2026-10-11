"""Tests for eval checkpoint save/load and mid-cell resume."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from src.evaluation.evaluation_framework import (
    CollectionEvalSummary,
    _dict_to_summary,
    _summary_to_dict,
    default_eval_checkpoint_path,
    empty_eval_checkpoint,
    eval_run_fingerprint,
    in_progress_matches_claims,
    load_eval_checkpoint,
    run_single_collection_evaluation,
    save_eval_checkpoint,
    truncate_in_progress,
)


def test_default_checkpoint_sits_beside_report() -> None:
    report = Path("output/hotpotqa/comparison_report.json")
    assert default_eval_checkpoint_path(report).name == "eval_checkpoint.json"
    assert default_eval_checkpoint_path(report).parent == report.resolve().parent


def test_truncate_in_progress_recomputes_sums() -> None:
    def row(cid: str, gt: str, docs: list[str], hit: bool) -> dict:
        return {
            "claim_id": cid,
            "ground_truth_doc_id": gt,
            "is_hit": hit,
            "top_k_results": [{"doc_id": d, "score": 0.0} for d in docs],
        }

    state = {
        "collection": "c",
        "requested_mode": "hybrid",
        "hits": 3,
        "mrr_sum": 9.0,
        "precision_sum": 9.0,
        "detailed_results": [
            row("q1", "a", ["x", "a", "y"], True),
            row("q2", "b,c", ["b", "c", "z"], True),
            row("q3", "d", ["d", "x", "y"], True),
        ],
    }
    out = truncate_in_progress(state, 2, top_k=3)

    assert [r["claim_id"] for r in out["detailed_results"]] == ["q1", "q2"]
    assert out["hits"] == 2
    assert out["mrr_sum"] == 0.5 + 1.0
    assert abs(out["precision_sum"] - (1 / 3 + 2 / 3)) < 1e-9
    assert in_progress_matches_claims(out, [{"claim_id": "q1"}, {"claim_id": "q2"}])


def test_fingerprint_mismatch_starts_empty(tmp_path: Path) -> None:
    claims = [{"claim_id": "q1"}]
    fp_full = eval_run_fingerprint("hotpotqa", None, 42, 3, claims)
    fp_sample = eval_run_fingerprint("hotpotqa", 1000, 42, 3, claims)
    path = tmp_path / "eval_checkpoint.json"
    payload = empty_eval_checkpoint(fp_full)
    payload["completed"] = [{"collection": "hotpotqa_fixed_token", "requested_mode": "dense_only"}]
    save_eval_checkpoint(path, payload)

    loaded = load_eval_checkpoint(path, fp_sample)
    assert loaded["completed"] == []
    assert loaded["fingerprint"] == fp_sample


def test_matching_fingerprint_keeps_completed_cells(tmp_path: Path) -> None:
    claims = [{"claim_id": "q1"}, {"claim_id": "q2"}]
    fingerprint = eval_run_fingerprint("hotpotqa", None, 42, 3, claims)
    path = tmp_path / "eval_checkpoint.json"
    payload = empty_eval_checkpoint(fingerprint)
    payload["completed"] = [{"collection": "c1", "requested_mode": "hybrid"}]
    save_eval_checkpoint(path, payload)

    loaded = load_eval_checkpoint(path, fingerprint)
    assert loaded["completed"] == payload["completed"]


def test_in_progress_matches_prefix_of_claims() -> None:
    claims = [{"claim_id": "1"}, {"claim_id": "2"}, {"claim_id": "3"}]
    assert in_progress_matches_claims({"detailed_results": [{"claim_id": "1"}]}, claims)
    assert not in_progress_matches_claims({"detailed_results": [{"claim_id": "9"}]}, claims)
    assert not in_progress_matches_claims(
        {"detailed_results": [{"claim_id": "1"}] * 4},
        claims,
    )


def test_summary_dict_roundtrip() -> None:
    summary = CollectionEvalSummary(
        collection="hotpotqa_fixed_token",
        mode="hybrid",
        requested_mode="hybrid",
        fell_back_to_dense_only=False,
        total_claims=2,
        hits=1,
        hit_at_k=0.5,
        mrr=0.5,
        precision_at_k=0.25,
        top_k=3,
        detailed_results=[{"claim_id": "a", "is_hit": True}],
        effective_collection="hotpotqa_fixed_token",
    )
    restored = _dict_to_summary(_summary_to_dict(summary))
    assert restored.collection == summary.collection
    assert restored.requested_mode == "hybrid"
    assert restored.hits == 1
    assert restored.detailed_results == summary.detailed_results


def test_resume_skips_already_evaluated_claims(monkeypatch) -> None:
    searched: list[str] = []

    def fake_search(**kwargs):
        searched.append(kwargs["claim_text"])
        return ["doc-a"], [0.9]

    monkeypatch.setattr(
        "src.evaluation.evaluation_framework._run_collection_search",
        fake_search,
    )
    monkeypatch.setattr(
        "src.evaluation.evaluation_framework._collection_has_anchor_queries",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "src.evaluation.evaluation_framework._check_hit",
        lambda gt, ids: True,
    )
    monkeypatch.setattr(
        "src.evaluation.evaluation_framework.reciprocal_rank_score",
        lambda *args, **kwargs: 1.0,
    )
    monkeypatch.setattr(
        "src.evaluation.evaluation_framework.precision_at_k_score",
        lambda *args, **kwargs: 1.0,
    )
    monkeypatch.setattr(
        "src.evaluation.evaluation_framework._first_relevant_rank",
        lambda *args, **kwargs: 1,
    )
    monkeypatch.setattr(
        "src.evaluation.evaluation_framework._ground_truth_doc_id_string",
        lambda gt: "doc-a",
    )

    claims = [
        {"claim_id": "c1", "text": "first", "ground_truth_doc_ids": {"doc-a"}},
        {"claim_id": "c2", "text": "second", "ground_truth_doc_ids": {"doc-a"}},
    ]
    resume_state = {
        "collection": "col",
        "requested_mode": "dense_only",
        "hits": 1,
        "mrr_sum": 1.0,
        "precision_sum": 1.0,
        "detailed_results": [{"claim_id": "c1", "is_hit": True}],
    }
    flushed: list[int] = []

    def hook(payload: dict) -> None:
        flushed.append(len(payload["detailed_results"]))

    summary = run_single_collection_evaluation(
        client=MagicMock(),
        model=MagicMock(),
        collection_name="col",
        mode="dense_only",
        claims=claims,
        resume_state=resume_state,
        progress_hook=hook,
        flush_every=1,
    )
    assert searched == ["second"]
    assert summary.hits == 2
    assert summary.total_claims == 2
    assert flushed[-1] == 2
