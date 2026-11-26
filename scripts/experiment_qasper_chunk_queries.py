"""Pilot: one query written from each fixed-512 chunk, not from a topic.

20 QASPER papers, seed 42. One Groq call per chunk returns exactly three
queries. Code keeps a query only when every word appears in the chunk.
Arm A ranks the first query. Arm B ranks the max cosine over the three.
Body ranking of the same windows is the comparison. Existing result
directories are not written.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_qasper import (  # noqa: E402
    attach_spans,
    load_qasper,
    rows_to_columns,
    score_order,
)
from src.chunking.fixed_token_chunker import chunk_documents_fixed_token  # noqa: E402
from src.chunking.semantic_chunker import EMBEDDING_MODEL_NAME  # noqa: E402
from src.enrichment.anchor_query_utils import (  # noqa: E402
    clean_anchor_query,
    extract_llm_response_text,
)
from src.enrichment.generative_threading import (  # noqa: E402
    ANCHOR_LLM_MODEL_NAME,
    _extract_json_array,
    _make_anchor_chat_groq,
    _normalize_single_line,
)

logger = logging.getLogger("qasper_chunk_queries")

N_PAPERS = 20
SEED = 42
N_QUERIES = 3
MAX_RETRIES = 5
DATA = ROOT / "output_experiments" / "qasper_quick" / "data" / "qasper-dev-v0.3.json"
OUT = ROOT / "output_experiments" / "qasper_chunk_queries_pilot"
WORD_RE = re.compile(r"\w+")

SYSTEM = (
    "You write search queries a user would type to find the given passage. "
    "Return ONLY a JSON array of exactly three strings. "
    "Every word of every query must appear in the passage. "
    "No explanations, no quotes around the array, no markdown, no citations."
)
HUMAN = (
    "Passage:\n{passage}\n\n"
    "Write exactly three search queries. "
    "Use only words that appear in the passage. "
    "Return ONLY a JSON array of three strings."
)


def _words(text: str) -> set[str]:
    return set(WORD_RE.findall(text.lower()))


def _parse_three(raw: str) -> list[str]:
    parsed = _extract_json_array(clean_anchor_query(raw))
    if not isinstance(parsed, list) or len(parsed) != N_QUERIES:
        raise ValueError(f"expected {N_QUERIES} queries, got {parsed!r}")
    queries = []
    for item in parsed:
        if not isinstance(item, str):
            raise ValueError(f"query is not a string: {item!r}")
        text = _normalize_single_line(item)
        if not text:
            raise ValueError("empty query")
        queries.append(text)
    return queries


def _generate(llm, passage: str) -> list[str]:
    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = llm.invoke([
                ("system", SYSTEM),
                ("human", HUMAN.format(passage=passage)),
            ])
            return _parse_three(extract_llm_response_text(result))
        except Exception as exc:
            last_exc = exc
            delay = 2.0 * (2 ** (attempt - 1))
            logger.warning("query call failed (%d/%d): %s", attempt, MAX_RETRIES, exc)
            if attempt < MAX_RETRIES:
                time.sleep(delay)
    raise RuntimeError("query generation failed") from last_exc


def _rank(questions, chunks, chunk_scores: np.ndarray) -> dict[str, np.ndarray]:
    by_doc: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        if chunk["span"] is not None:
            by_doc.setdefault(chunk["doc_ids"][0], []).append(i)
    rows = []
    for q, scores in zip(questions, chunk_scores):
        idx = by_doc.get(q["doc_id"], [])
        usable = [i for i in idx if np.isfinite(scores[i])]
        order = sorted(usable, key=lambda i: -scores[i])
        rows.append(score_order(q, chunks, order))
    return rows_to_columns(rows)


def _mean(columns: dict[str, np.ndarray], key: str) -> float:
    values = columns[key]
    return float(np.nanmean(values))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv(ROOT / ".env")
    OUT.mkdir(parents=True, exist_ok=True)

    documents, questions = load_qasper(DATA, N_PAPERS, SEED)
    docs = [{k: v for k, v in d.items() if not k.startswith("_")} for d in documents]
    chunks = chunk_documents_fixed_token(docs, chunk_size=512, overlap_ratio=0.1)
    missing = attach_spans(documents, chunks)
    logger.info(
        "%d papers, %d questions, %d chunks, %d unlocated",
        len(documents), len(questions), len(chunks), missing,
    )

    cache_path = OUT / "queries.json"
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else []
    by_id = {row["chunk_id"]: row for row in cached}

    llm = _make_anchor_chat_groq(max_tokens=256, temperature=0.0)

    for index, chunk in enumerate(chunks):
        if chunk["chunk_id"] in by_id:
            continue
        queries = _generate(llm, chunk["text"])
        chunk_words = _words(chunk["text"])
        kept = [q for q in queries if _words(q) and _words(q) <= chunk_words]
        by_id[chunk["chunk_id"]] = {
            "chunk_id": chunk["chunk_id"],
            "doc_ids": chunk["doc_ids"],
            "queries": queries,
            "grounded": kept,
        }
        cache_path.write_text(
            json.dumps(list(by_id.values()), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if (index + 1) % 20 == 0:
            logger.info("generated %d/%d", index + 1, len(chunks))

    rows = [by_id[c["chunk_id"]] for c in chunks]
    grounded_counts = [len(row["grounded"]) for row in rows]
    first_ok = sum(1 for row in rows if row["queries"] and _words(row["queries"][0]) <= _words(
        next(c["text"] for c in chunks if c["chunk_id"] == row["chunk_id"])
    ))

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    q_vecs = model.encode(
        [q["text"] for q in questions], convert_to_numpy=True,
        normalize_embeddings=True, batch_size=64,
    )
    body_vecs = model.encode(
        [c["text"] for c in chunks], convert_to_numpy=True,
        normalize_embeddings=True, batch_size=64,
    )

    texts, owners = [], []
    for chunk_i, row in enumerate(rows):
        for query in row["grounded"]:
            texts.append(query)
            owners.append(chunk_i)
    query_vecs = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=64,
    ) if texts else np.zeros((0, body_vecs.shape[1]))

    n_q, n_c = len(questions), len(chunks)
    first_scores = np.full((n_q, n_c), np.nan)
    max_scores = np.full((n_q, n_c), np.nan)
    grouped: dict[int, list[int]] = {}
    for vec_i, chunk_i in enumerate(owners):
        grouped.setdefault(chunk_i, []).append(vec_i)
    body_scores = q_vecs @ body_vecs.T
    for chunk_i, vec_ids in grouped.items():
        sims = q_vecs @ query_vecs[vec_ids].T
        max_scores[:, chunk_i] = sims.max(axis=1)
        if vec_ids and rows[chunk_i]["grounded"]:
            chunk = chunks[chunk_i]
            first = rows[chunk_i]["queries"][0]
            if _words(first) and _words(first) <= _words(chunk["text"]):
                first_index = rows[chunk_i]["grounded"].index(first)
                first_scores[:, chunk_i] = sims[:, first_index]

    modes = {
        "body": _rank(questions, chunks, body_scores),
        "first_query": _rank(questions, chunks, first_scores),
        "max_of_three": _rank(questions, chunks, max_scores),
    }
    summary = {
        "papers": len(documents),
        "questions": len(questions),
        "chunks": len(chunks),
        "unlocated": missing,
        "chunks_with_any_grounded_query": sum(1 for n in grounded_counts if n),
        "chunks_with_grounded_first_query": int(first_ok),
        "mean_grounded_queries": float(np.mean(grounded_counts)),
        "model": ANCHOR_LLM_MODEL_NAME,
        "metrics": {
            name: {
                "para_hit@B512": _mean(cols, "para_hit@B512"),
                "para_hit@3": _mean(cols, "para_hit@3"),
            }
            for name, cols in modes.items()
        },
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    body = summary["metrics"]["body"]["para_hit@B512"]
    first = summary["metrics"]["first_query"]["para_hit@B512"]
    best = summary["metrics"]["max_of_three"]["para_hit@B512"]
    lines = [
        "# Chunk-written queries, QASPER pilot",
        "",
        f"- papers: {summary['papers']}, questions: {summary['questions']}, seed {SEED}",
        f"- chunks: {summary['chunks']} fixed-512 windows, {summary['unlocated']} unlocated",
        f"- grounded first query: {summary['chunks_with_grounded_first_query']} chunks",
        f"- any grounded query: {summary['chunks_with_any_grounded_query']} chunks",
        f"- mean grounded queries per chunk: {summary['mean_grounded_queries']:.2f}",
        "",
        "| arm | para_hit@B512 | para_hit@3 | gap vs body at B512 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("body", "first_query", "max_of_three"):
        hit = summary["metrics"][name]["para_hit@B512"]
        top3 = summary["metrics"][name]["para_hit@3"]
        lines.append(f"| {name} | {hit:.1%} | {top3:.1%} | {hit - body:+.1%} |")
    lines += [
        "",
        f"Decision on the single-query arm ({first:.1%}): "
        "run all 281 papers if it is 19% or higher; stop if it is 14% or lower.",
        f"Max of three is {best:.1%}. It does not by itself send the run to the full set.",
        "",
    ]
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("body %.3f first %.3f max %.3f", body, first, best)


if __name__ == "__main__":
    main()
