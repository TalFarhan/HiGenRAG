"""Anchor-query enrichment ablation on QASPER (within-paper retrieval).

The cached QASPER chunks (``qasper_full/chunks.json``) are mapped onto the main
pipeline's seven methods and enriched with the main pipeline's own
``run_enrichment_stage`` (global sentence GMM, Groq anchor queries per topic,
corpus-wide cosine association). Nothing in the engine is QASPER-specific.

Evaluation keeps QASPER's within-paper scope: every paper gets its own
in-memory Qdrant collections (chunk-body vectors plus the anchor-query
sibling) and each question is ranked with the engine's search functions for
``dense_only``, ``hybrid``, ``queries_only`` and ``dense_fusion``. The whole
paper is ranked, so the token-budget metrics of ``experiment_qasper`` apply.

    python scripts/experiment_qasper_anchors.py --n-papers 20 \
        --dataset-slug qasper_pilot --out-dir output_experiments/qasper_anchors_pilot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from experiment_qasper import attach_spans, evaluate, load_qasper, rows_to_columns, score_order
from experiment_quick_fixes import _paired_tests
from src.chunking.semantic_chunker import EMBEDDING_MODEL_NAME
from src.evaluation.evaluation_framework import (
    MODE_DENSE_FUSION,
    MODE_DENSE_ONLY,
    MODE_HYBRID,
    MODE_QUERIES_ONLY,
    _search_baseline,
    _search_dense_fusion,
    _search_enriched,
)
from src.enrichment import generative_threading
from src.indexing.indexer import _anchor_query_text, extract_anchor_queries_from_chunk
from src.pipeline import run_comparison as rc

logger = logging.getLogger("experiment_qasper_anchors")

# Hours-long unattended run: ride out network drops of several minutes (2+4+...+256 s).
generative_threading.ANCHOR_LLM_MAX_RETRIES = 9

# Main-pipeline method -> QASPER chunker that produces the same cut.
METHOD_SOURCE = {
    "fixed_token": "fixed_512",
    "llm_boundary": "llm_boundary",
    "semantic_gmm_multi": "gmm_global",
    "semantic_gmm_multi_forced": "gmm_global",
    "semantic_gmm_entities": "gmm_global",
    "semantic_gmm_local_multi": "gmm_local",
    "semantic_gmm_local_multi_forced": "gmm_local",
    "llm_boundary_min256": "llm_boundary_min256",
    "semantic_gmm_multi_min256": "gmm_global_min256",
}
DEFAULT_METHODS = tuple(m for m in METHOD_SOURCE if not m.endswith("_min256"))
MODES = (MODE_DENSE_ONLY, MODE_HYBRID, MODE_QUERIES_ONLY, MODE_DENSE_FUSION)
REPORT_COLUMNS = (
    "para_hit@1", "para_hit@3", "para_hit@B256", "para_hit@B512", "para_recall@B512", "sent_hit@B512",
)
FORCED_PAIRS = (
    ("semantic_gmm_multi", "semantic_gmm_multi_forced"),
    ("semantic_gmm_local_multi", "semantic_gmm_local_multi_forced"),
)
BODY, ANCHORS = "paper_body", "paper_anchors"


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------

class CachedEncoder:
    """SentenceTransformer proxy that reuses large ``encode`` results for identical inputs.

    Methods sharing a cut (global GMM x3, local GMM x2) re-embed the same
    sentences; encoding is deterministic, so a disk cache changes no result.
    """

    MIN_BATCH = 500

    def __init__(self, model: SentenceTransformer, cache_dir: Path) -> None:
        self._model = model
        self._cache_dir = cache_dir

    def encode(self, sentences: Any, **kwargs: Any) -> Any:
        if isinstance(sentences, str) or len(sentences) < self.MIN_BATCH or kwargs.get("convert_to_tensor"):
            return self._model.encode(sentences, **kwargs)
        opts = sorted((k, repr(v)) for k, v in kwargs.items() if k not in ("show_progress_bar", "batch_size"))
        key = hashlib.sha1(json.dumps([list(sentences), opts]).encode("utf-8")).hexdigest()[:12]
        path = self._cache_dir / f"encode_{key}.npy"
        if path.is_file():
            logger.info("Reusing cached encoding of %d texts (%s)", len(sentences), path.name)
            return np.load(path)
        out = self._model.encode(sentences, **kwargs)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(out))
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def enrich(methods: list[str], chunks_by_source: dict[str, list[dict]], model: Any) -> None:
    for method in methods:
        path = rc._enriched_path(method)
        if path.is_file():
            logger.info("%s: enriched chunks exist at %s, skipping", method, path)
            continue
        raw = [dict(c) for c in chunks_by_source[METHOD_SOURCE[method]]]
        for i, c in enumerate(raw):
            c.setdefault("chunk_id", f"{method}_{i}")
        t0 = time.time()
        rc.run_enrichment_stage({method: raw}, embedding_model=model)
        logger.info("%s: enriched %d chunks in %.0fs", method, len(raw), time.time() - t0)


# ---------------------------------------------------------------------------
# Within-paper evaluation through the engine's search functions
# ---------------------------------------------------------------------------

def _anchor_vectors(texts: list[str], model: SentenceTransformer, cache_dir: Path, method: str) -> np.ndarray:
    digest = hashlib.sha1("\x1e".join(texts).encode("utf-8")).hexdigest()[:10]
    path = cache_dir / f"{method}_anchors_{digest}.npy"
    if path.is_file():
        return np.load(path)
    vecs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs


def _payload(i: int, chunk: dict) -> dict[str, Any]:
    # ``doc_ids`` carries the chunk index so the engine's result rows identify chunks, not papers.
    return {
        "doc_ids": [str(i)],
        "text": chunk["text"],
        "anchor_queries": extract_anchor_queries_from_chunk(chunk),
        "keywords": chunk.get("keywords") or [],
    }


def _load_paper(client: QdrantClient, name: str, ids: list[int], vecs: np.ndarray, chunks: list[dict]) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    if ids:
        client.upsert(name, points=[
            PointStruct(id=i, vector=v.tolist(), payload=_payload(i, chunks[i])) for i, v in zip(ids, vecs)
        ])


def _rank(client: QdrantClient, model: SentenceTransformer, mode: str, query: str, n: int) -> list[int]:
    if mode == MODE_DENSE_ONLY:
        ids, _ = _search_baseline(client, model, query, top_k=n, collection_name=BODY)
    elif mode == MODE_QUERIES_ONLY:
        ids, _ = _search_baseline(client, model, query, top_k=n, collection_name=ANCHORS)
    elif mode == MODE_HYBRID:
        ids, _, _ = _search_enriched(client, model, query, collect_limit=n, collection_name=BODY)
    else:
        ids, _ = _search_dense_fusion(
            client, model, query, top_k=n, primary_collection_name=BODY, secondary_collection_name=ANCHORS,
        )
    return [int(i) for i in ids if i]


def evaluate_method(
    method: str, chunks: list[dict], text_vecs: np.ndarray, documents: list[dict], questions: list[dict],
    model: SentenceTransformer, cache_dir: Path,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    unlocated = attach_spans(documents, chunks)
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        if c["span"] is not None:
            by_doc.setdefault(c["doc_ids"][0], []).append(i)

    anchor_text = [_anchor_query_text(c) for c in chunks]
    anchored = [i for i, t in enumerate(anchor_text) if t]
    anchor_vecs = _anchor_vectors([anchor_text[i] for i in anchored], model, cache_dir, method)
    anchor_row = {i: r for r, i in enumerate(anchored)}

    q_by_doc: dict[str, list[int]] = {}
    for qi, q in enumerate(questions):
        q_by_doc.setdefault(q["doc_id"], []).append(qi)

    rows: dict[str, list[dict]] = {m: [{} for _ in questions] for m in MODES}
    client = QdrantClient(":memory:")
    t0 = time.time()
    for doc_id, q_idx in q_by_doc.items():
        ids = by_doc.get(doc_id, [])
        a_ids = [i for i in ids if i in anchor_row]
        _load_paper(client, BODY, ids, text_vecs[ids] if ids else text_vecs[:0], chunks)
        _load_paper(client, ANCHORS, a_ids, anchor_vecs[[anchor_row[i] for i in a_ids]] if a_ids else text_vecs[:0], chunks)
        for qi in q_idx:
            for mode in MODES:
                order = _rank(client, model, mode, questions[qi]["text"], len(ids)) if ids else []
                rows[mode][qi] = score_order(questions[qi], chunks, order)
    client.close()
    logger.info("%s: ranked %d questions x %d modes in %.0fs", method, len(questions), len(MODES), time.time() - t0)

    located = [i for ids in by_doc.values() for i in ids]
    per_paper = [sum(i in anchor_row for i in ids) / len(ids) for ids in by_doc.values() if ids]
    gold_anchored = []
    for q in questions:
        gold = [i for i in by_doc.get(q["doc_id"], [])
                if any(chunks[i]["span"][0] < e and s < chunks[i]["span"][1] for s, e in q["para_spans"])]
        gold_anchored.append(any(i in anchor_row for i in gold))
    coverage = {
        "chunks": len(chunks),
        "unlocated": unlocated,
        "anchored_chunk_share": sum(i in anchor_row for i in located) / max(len(located), 1),
        "mean_paper_coverage": float(np.mean(per_paper)) if per_paper else 0.0,
        "papers_without_anchors": float(np.mean([c == 0 for c in per_paper])) if per_paper else 0.0,
        "questions_with_anchored_evidence": float(np.mean(gold_anchored)) if gold_anchored else 0.0,
    }
    return {m: rows_to_columns(r) for m, r in rows.items()}, coverage


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _tests(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(a) & ~np.isnan(b)
    return _paired_tests(a[ok], b[ok], a[ok] > 0, b[ok] > 0)


def summarize(scores: dict[str, dict[str, dict[str, np.ndarray]]]) -> dict[str, Any]:
    means = {
        m: {mode: {k: float(np.nanmean(v)) for k, v in cols.items()} for mode, cols in by_mode.items()}
        for m, by_mode in scores.items()
    }
    vs_dense = {
        m: {mode: {c: _tests(by_mode[MODE_DENSE_ONLY][c], by_mode[mode][c]) for c in REPORT_COLUMNS}
            for mode in MODES if mode != MODE_DENSE_ONLY}
        for m, by_mode in scores.items()
    }
    forced = {
        f"{sel}->{frc}": {mode: {c: _tests(scores[sel][mode][c], scores[frc][mode][c]) for c in REPORT_COLUMNS}
                          for mode in MODES}
        for sel, frc in FORCED_PAIRS if sel in scores and frc in scores
    }
    return {"means": means, "vs_dense_only": vs_dense, "forced_vs_selective": forced}


def write_report(result: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    s = result["summary"]
    lines = [
        "# QASPER anchor-enrichment ablation (within-paper retrieval)",
        "",
        f"- papers: {result['n_papers']}, questions: {result['n_questions']} (seed {result['seed']}), "
        f"enrichment dataset slug: `{result['dataset_slug']}`",
        "- enrichment: main pipeline `run_enrichment_stage` unchanged (corpus-wide topics and association)",
        "- retrieval: per-paper in-memory Qdrant, engine search functions per mode, whole paper ranked",
        "- `*` = significant vs the same method's `dense_only` (paired randomization test, p < 0.05)",
        "",
        "## Anchor coverage",
        "",
        "| method | chunks | anchored chunks | mean per-paper coverage | papers with no anchors "
        "| questions whose evidence chunk has anchors |",
        "|---|---|---|---|---|---|",
    ]
    for m, c in result["coverage"].items():
        lines.append(
            f"| `{m}` | {c['chunks']} | {c['anchored_chunk_share']:.1%} | {c['mean_paper_coverage']:.1%} | "
            f"{c['papers_without_anchors']:.1%} | {c['questions_with_anchored_evidence']:.1%} |"
        )
    if result.get("parity"):
        lines += ["", "## dense_only parity with `experiment_qasper.evaluate` (para_hit@3)", "",
                  "| method | engine path | experiment_qasper |", "|---|---|---|"]
        for m, (a, b) in result["parity"].items():
            lines.append(f"| `{m}` | {a:.1%} | {b:.1%} |")
    for col in REPORT_COLUMNS:
        lines += ["", f"## {col}", "", "| method | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
        for m, by_mode in s["means"].items():
            cells = []
            for mode in MODES:
                cell = f"{by_mode[mode][col]:.1%}"
                t = s["vs_dense_only"][m].get(mode, {}).get(col)
                if t is not None and t["p_randomization"] < 0.05:
                    cell += " *"
                cells.append(cell)
            lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
    if s["forced_vs_selective"]:
        lines += ["", "## Forced vs selective (forced - selective, para_hit@B512)", "",
                  "| pair | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
        for pair, by_mode in s["forced_vs_selective"].items():
            cells = [f"{t['para_hit@B512']['delta_mrr']:+.1%} (p={t['para_hit@B512']['p_randomization']:.3f})"
                     for t in (by_mode[mode] for mode in MODES)]
            lines.append(f"| {pair} | " + " | ".join(cells) + " |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("enrich", "evaluate", "all"), default="all")
    parser.add_argument("--data", default="output_experiments/qasper_quick/data/qasper-dev-v0.3.json")
    parser.add_argument("--chunks", default="output_experiments/qasper_full/chunks.json")
    parser.add_argument("--embeddings-dir", default="output_experiments/qasper_full/embeddings")
    parser.add_argument("--n-papers", type=int, default=None, help="seeded paper sample (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-slug", default="qasper", help="enrichment output: output/<slug>/ablation/")
    parser.add_argument("--enriched-dir", default=None,
                        help="read enriched chunks from this directory instead of output/<slug>/ablation/enriched_chunks")
    parser.add_argument("--out-dir", default="output_experiments/qasper_anchors")
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS), choices=tuple(METHOD_SOURCE))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    documents, questions = load_qasper(Path(args.data), args.n_papers, args.seed)
    paper_ids = {d["doc_id"] for d in documents}
    all_chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8"))
    sources = sorted({METHOD_SOURCE[m] for m in args.methods})
    chunk_index = {s: [i for i, c in enumerate(all_chunks[s]) if c["doc_ids"][0] in paper_ids] for s in sources}
    chunks_by_source = {s: [all_chunks[s][i] for i in idx] for s, idx in chunk_index.items()}
    del all_chunks
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    rc._configure_dataset(args.dataset_slug)

    if args.stage in ("enrich", "all"):
        enrich(args.methods, chunks_by_source, CachedEncoder(model, out_dir / "embeddings"))
    if args.stage == "enrich":
        return

    q_vecs = model.encode([q["text"] for q in questions], convert_to_numpy=True,
                          normalize_embeddings=True, batch_size=64)
    scores, coverage, parity = {}, {}, {}
    for method in args.methods:
        source = METHOD_SOURCE[method]
        enriched_path = Path(args.enriched_dir) / f"{method}.json" if args.enriched_dir else rc._enriched_path(method)
        enriched = json.loads(enriched_path.read_text(encoding="utf-8"))
        raw = chunks_by_source[source]
        if len(enriched) != len(raw) or any(e["text"] != r["text"] for e, r in zip(enriched, raw)):
            raise ValueError(f"{method}: enriched chunks do not match the {source} cut")
        text_vecs = np.load(Path(args.embeddings_dir) / f"{source}.npy")[chunk_index[source]]
        scores[method], coverage[method] = evaluate_method(
            method, enriched, text_vecs, documents, questions, model, out_dir / "embeddings",
        )
        reference = evaluate(questions, enriched, text_vecs, q_vecs)["para_hit@3"]
        parity[method] = (float(np.nanmean(scores[method][MODE_DENSE_ONLY]["para_hit@3"])),
                          float(np.nanmean(reference)))
        logger.info("%s: coverage %s, dense parity %s", method, coverage[method], parity[method])

        result = {
            "n_papers": len(documents), "n_questions": len(questions), "seed": args.seed,
            "dataset_slug": args.dataset_slug, "coverage": coverage, "parity": parity,
            "summary": summarize(scores),
        }
        write_report(result, out_dir)
    print((out_dir / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
