"""
Unified dataset loading for BEIR benchmarks (via ir_datasets) and TopiOCQA (via HF).

TopiOCQA uses the MTEB mirror ``mteb/TopiOCQA`` with validation split for
evaluation. The full Wikipedia corpus is ~25M passages; we only load documents
that appear in positive qrels and cache them under ``output/<dataset>/``.
"""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import ir_datasets

from src.data.dataset_paths import corpus_cache_path, normalize_dataset_name

logger = logging.getLogger(__name__)

# Datasets handled outside the standard BEIR / ir_datasets layout.
NON_BEIR_DATASETS: frozenset[str] = frozenset({"topiocqa"})

# Eval split name per dataset slug.
_EVAL_SPLIT: dict[str, str] = {
    "topiocqa": "validation",
}


def is_beir_dataset(dataset_name: str) -> bool:
    return normalize_dataset_name(dataset_name) not in NON_BEIR_DATASETS


def eval_split_name(dataset_name: str) -> str:
    slug = normalize_dataset_name(dataset_name)
    if slug in NON_BEIR_DATASETS:
        return _EVAL_SPLIT.get(slug, "validation")
    return "test"


def _beir_dataset_id(dataset_name: str, split: str | None = None) -> str:
    canonical = normalize_dataset_name(dataset_name)
    split = split or eval_split_name(dataset_name)
    return f"beir/{canonical}/{split}"


def get_evidence_doc_ids(dataset_name: str) -> set[str]:
    """Doc ids with positive relevance in the evaluation split qrels."""
    slug = normalize_dataset_name(dataset_name)
    if slug == "topiocqa":
        return _topiocqa_evidence_doc_ids(split=eval_split_name(dataset_name))

    dataset = ir_datasets.load(_beir_dataset_id(dataset_name))
    evidence_ids: set[str] = set()
    for qrel in dataset.qrels_iter():
        if qrel.relevance > 0:
            evidence_ids.add(qrel.doc_id)
    return evidence_ids


def _topiocqa_evidence_doc_ids(split: str = "validation") -> set[str]:
    from datasets import load_dataset

    qrels = load_dataset("mteb/TopiOCQA", "qrels", split=split)
    return {
        str(row["corpus-id"])
        for row in qrels
        if int(row["score"]) > 0
    }


def _query_text_to_string(raw_text: Any) -> str:
    """Normalize TopiOCQA conversational query text to a single search string."""
    if isinstance(raw_text, str):
        return raw_text.strip()
    if isinstance(raw_text, (list, tuple)):
        parts = [str(t).strip() for t in raw_text if str(t).strip()]
        return " ".join(parts)
    return str(raw_text).strip()


def _query_last_turn_text(raw_text: Any) -> str:
    """Return the latest user turn from a TopiOCQA multi-turn query."""
    if isinstance(raw_text, (list, tuple)):
        parts = [str(t).strip() for t in raw_text if str(t).strip()]
        if not parts:
            return ""
        # Odd length => last element is the current user question; even => answer.
        if len(parts) % 2 == 1:
            return parts[-1]
        return parts[-2] if len(parts) >= 2 else parts[-1]
    return str(raw_text).strip()


_TOPIOCQA_GOLD_PASSAGES_URLS: dict[str, str] = {
    "validation": (
        "https://zenodo.org/records/6151011/files/data/gold_passages_info/"
        "all_history/dev.json?download=1"
    ),
    "train": (
        "https://zenodo.org/records/6151011/files/data/gold_passages_info/"
        "all_history/train.json?download=1"
    ),
}


def _download_topiocqa_gold_passages(split: str) -> list[dict[str, Any]]:
    """Fetch official TopiOCQA gold-passage annotations (Zenodo release)."""
    import urllib.request

    url = _TOPIOCQA_GOLD_PASSAGES_URLS.get(split)
    if url is None:
        raise ValueError(
            f"No TopiOCQA gold-passages URL for split {split!r}; "
            f"expected one of {sorted(_TOPIOCQA_GOLD_PASSAGES_URLS)}.",
        )
    logger.info("Downloading TopiOCQA gold passages for split=%r", split)
    raw = urllib.request.urlopen(url, timeout=300).read()
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list from {url}")
    return data


def _load_topiocqa_corpus_from_gold_passages(
    evidence_doc_ids: set[str],
    split: str = "validation",
) -> list[dict[str, Any]]:
    """Build the evidence-filtered corpus from MTEB qrels + Zenodo gold passages.

    Each MTEB query id follows ``{conversation}-{turn}``, which maps to the
    ``conv_id`` / ``turn_id`` fields in the official gold-passage file. This
    avoids scanning the 25M-row Wikipedia mirror on HuggingFace while still
    using the dataset's published gold passage text for every qrel.
    """
    from datasets import load_dataset

    gold_rows = _download_topiocqa_gold_passages(split)
    gold_by_turn = {
        (int(row["conv_id"]), int(row["turn_id"])): row
        for row in gold_rows
    }

    qrels = load_dataset("mteb/TopiOCQA", "qrels", split=split)
    documents_by_id: dict[str, dict[str, Any]] = {}
    for qrel in qrels:
        if int(qrel["score"]) <= 0:
            continue
        doc_id = str(qrel["corpus-id"])
        if doc_id not in evidence_doc_ids:
            continue
        if doc_id in documents_by_id:
            continue
        qid = str(qrel["query-id"])
        parts = qid.split("-")
        if len(parts) != 2:
            logger.warning("Unexpected TopiOCQA query id format: %r", qid)
            continue
        gold = gold_by_turn.get((int(parts[0]), int(parts[1])))
        if gold is None:
            logger.warning("No gold passage for query id %r", qid)
            continue
        title = str(gold.get("title") or "")
        if " [SEP] " in title:
            title = title.split(" [SEP] ", 1)[0]
        documents_by_id[doc_id] = {
            "doc_id": doc_id,
            "title": title,
            "text": str(gold.get("context") or ""),
        }

    missing = evidence_doc_ids - set(documents_by_id)
    if missing:
        logger.warning(
            "TopiOCQA corpus: %d evidence doc ids lacked gold passage text",
            len(missing),
        )
    documents = list(documents_by_id.values())
    logger.info(
        "TopiOCQA corpus: resolved %d / %d evidence documents via gold passages",
        len(documents),
        len(evidence_doc_ids),
    )
    return documents


def _load_topiocqa_corpus_cached(
    evidence_doc_ids: set[str],
    cache_path: Path,
    split: str = "validation",
) -> list[dict[str, Any]]:
    if cache_path.is_file():
        with open(cache_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        if isinstance(cached, list):
            logger.info("Loaded %d TopiOCQA documents from cache %s", len(cached), cache_path)
            return cached

    documents = _load_topiocqa_corpus_from_gold_passages(evidence_doc_ids, split=split)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(documents, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote TopiOCQA corpus cache to %s", cache_path)
    return documents


def load_corpus(
    dataset_name: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load corpus filtered to documents with evidence in the evaluation qrels."""
    slug = normalize_dataset_name(dataset_name)
    lim_desc = "all" if limit is None else str(limit)
    logger.info("Loading corpus: %s (evidence-filtered, limit=%s)", slug, lim_desc)

    evidence_doc_ids = get_evidence_doc_ids(dataset_name)
    logger.info("Found %d unique doc_ids with evidence in qrels", len(evidence_doc_ids))

    if slug == "topiocqa":
        documents = _load_topiocqa_corpus_cached(
            evidence_doc_ids,
            corpus_cache_path(dataset_name),
            split=eval_split_name(dataset_name),
        )
    else:
        dataset = ir_datasets.load(_beir_dataset_id(dataset_name))
        documents = []
        for doc in dataset.docs_iter():
            if doc.doc_id not in evidence_doc_ids:
                continue
            documents.append(
                {
                    "doc_id": doc.doc_id,
                    "title": getattr(doc, "title", ""),
                    "text": doc.text,
                }
            )
            if limit is not None and len(documents) >= limit:
                break

    if slug != "topiocqa" and limit is not None and len(documents) > limit:
        documents = documents[:limit]

    if slug == "topiocqa" and limit is not None:
        documents = documents[:limit]

    logger.info(
        "Loaded %d documents from %s (filtered by evidence)",
        len(documents),
        slug,
    )
    return documents


def load_queries_with_ground_truth(
    dataset_name: str,
    indexed_doc_ids: set[str],
    sample_size: int | None = None,
    random_seed: int = 42,
) -> list[dict]:
    """Load evaluation queries whose relevant doc is in *indexed_doc_ids*.

    Each dict has keys: ``claim_id``, ``text``, ``last_turn_text``,
    ``ground_truth_doc_ids``.
    """
    slug = normalize_dataset_name(dataset_name)
    split = eval_split_name(dataset_name)

    if slug == "topiocqa":
        return _load_topiocqa_queries_with_ground_truth(
            indexed_doc_ids,
            split=split,
            sample_size=sample_size,
            random_seed=random_seed,
        )

    logger.info("Loading %s %s split via ir_datasets", slug, split)
    dataset = ir_datasets.load(_beir_dataset_id(dataset_name, split=split))

    qrels: dict[str, set[str]] = defaultdict(set)
    for qrel in dataset.qrels_iter():
        if qrel.relevance > 0:
            qrels[qrel.query_id].add(qrel.doc_id)

    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    return _finalize_eligible_queries(
        queries,
        qrels,
        indexed_doc_ids,
        sample_size=sample_size,
        random_seed=random_seed,
        dataset_label=slug,
    )


def _load_topiocqa_queries_with_ground_truth(
    indexed_doc_ids: set[str],
    split: str = "validation",
    sample_size: int | None = None,
    random_seed: int = 42,
) -> list[dict]:
    from datasets import load_dataset

    logger.info("Loading TopiOCQA %s split via HuggingFace mteb/TopiOCQA", split)
    qrels_ds = load_dataset("mteb/TopiOCQA", "qrels", split=split)
    queries_ds = load_dataset("mteb/TopiOCQA", "queries", split=split)

    qrels: dict[str, set[str]] = defaultdict(set)
    for row in qrels_ds:
        if int(row["score"]) > 0:
            qrels[str(row["query-id"])].add(str(row["corpus-id"]))

    queries = {
        str(row["id"]): {
            "text": _query_text_to_string(row["text"]),
            "last_turn_text": _query_last_turn_text(row["text"]),
        }
        for row in queries_ds
    }
    return _finalize_eligible_queries(
        queries,
        qrels,
        indexed_doc_ids,
        sample_size=sample_size,
        random_seed=random_seed,
        dataset_label="topiocqa",
    )


def _finalize_eligible_queries(
    queries: dict[str, str | dict[str, str]],
    qrels: dict[str, set[str]],
    indexed_doc_ids: set[str],
    sample_size: int | None,
    random_seed: int,
    dataset_label: str,
) -> list[dict]:
    eligible: list[dict] = []
    for qid, entry in queries.items():
        if isinstance(entry, dict):
            text = entry["text"]
            last_turn_text = entry.get("last_turn_text", text)
        else:
            text = str(entry)
            last_turn_text = text
        relevant = qrels.get(qid, set())
        overlap = relevant & indexed_doc_ids
        if overlap:
            eligible.append(
                {
                    "claim_id": qid,
                    "text": text,
                    "last_turn_text": last_turn_text,
                    "ground_truth_doc_ids": overlap,
                }
            )

    logger.info(
        "Found %d %s queries with ground-truth docs in the indexed subset",
        len(eligible),
        dataset_label,
    )

    eligible.sort(key=lambda row: str(row["claim_id"]))
    n_eligible = len(eligible)
    if sample_size is None or sample_size >= n_eligible:
        logger.info("Evaluating all %d eligible queries", n_eligible)
        return eligible

    if sample_size < 1:
        logger.error("sample_size must be >= 1 when limiting queries; got %s", sample_size)
        return []

    random.seed(random_seed)
    return random.sample(eligible, sample_size)


def load_indexed_doc_ids(
    dataset_name: str,
    limit: int | None = None,
) -> set[str]:
    """Return doc_ids of the evidence-filtered corpus subset (optionally capped)."""
    documents = load_corpus(dataset_name, limit=limit)
    return {str(d["doc_id"]) for d in documents}
