"""Offline ablation of anchor-query association, representation and fusion.

The production ``queries_only`` / ``dense_fusion`` cells mix three separate
choices. This script isolates them on the existing enriched chunks (no
re-chunking, no Qdrant):

* association - which chunks receive which anchor queries:
  ``stored`` (the anchor_queries saved by the production run; reproduction
  check), ``selective`` (production: each query -> its flexible top-3 chunks
  above a similarity floor), ``forced_orig`` (production forced: one topic
  query per chunk + selective extras), ``forced_all`` (every query of the
  chunk's topic + selective extras), ``chunk_top1`` / ``chunk_top2`` (each
  chunk pulls its 1-2 most similar queries of its own topic);
* representation - ``concat`` (production: one vector for the joined queries)
  or ``multi`` (one vector per query, chunk query score = max cosine);
* retrieval - ``queries_only`` (query vectors only; chunks without queries are
  unreachable), ``rrf`` (production dense_fusion: weighted RRF of the body and
  query lists over de-duplicated doc rows) and ``max`` (chunk score =
  max(body cosine, query cosine); chunks without queries keep the body score).

Production runs do not persist the per-topic query list, so topic queries are
regenerated once per distinct topic set with the production generator (N=3
styles) and cached; every association variant except ``stored`` uses them.
Every row is compared to ``dense_only`` on the same chunks with paired tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentence_transformers import SentenceTransformer

from experiment_quick_fixes import _paired_tests
from src.data.dataset_paths import (
    anchors_dir,
    enriched_chunks_dir,
    method_collections,
    normalize_dataset_name,
    qdrant_db_path,
)
from src.enrichment.anchor_query_utils import FALLBACK_ANCHOR_QUERY, clean_anchor_query
from src.enrichment.generative_threading import (
    ANCHOR_QUERY_STYLES_MULTI,
    flexible_top_k_chunk_indices,
    generate_global_anchor_queries,
    resolve_association_thresholds,
)
from src.evaluation.evaluation_framework import (
    DENSE_FUSION_PRIMARY_WEIGHT,
    DENSE_FUSION_SECONDARY_WEIGHT,
    EMBEDDING_MODEL_NAME,
    ENRICHED_LEXICAL_PREFETCH_MIN,
    ENRICHED_PREFETCH_FACTOR,
    RRF_K,
    _reciprocal_rank_fusion,
    load_claims_with_ground_truth,
    load_indexed_doc_ids,
)
from src.indexing.indexer import extract_anchor_queries_from_chunk

logger = logging.getLogger("experiment_anchor_fusion")

TOP_K = 3
FETCH = max(TOP_K * ENRICHED_PREFETCH_FACTOR, ENRICHED_LEXICAL_PREFETCH_MIN)
DEFAULT_METHODS = ("fixed_token", "llm_boundary", "semantic_gmm_multi", "semantic_gmm_local_multi")
ASSOCIATIONS = ("stored", "selective", "forced_orig", "forced_all", "chunk_top1", "chunk_top2")
REPRESENTATIONS = ("concat", "multi")
RETRIEVALS = ("queries_only", "rrf", "max")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _encode(model: SentenceTransformer, texts: list[str], cache: Path | None = None) -> np.ndarray:
    if cache is not None and cache.is_file():
        vecs = np.load(cache)
        if vecs.shape[0] == len(texts):
            return vecs
    vecs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vecs)
    return vecs


def body_vectors_from_qdrant(client: Any, collection: str, chunk_ids: list[str]) -> np.ndarray | None:
    """Chunk-body vectors already indexed by the production run (None if any is missing)."""
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, cid)) for cid in chunk_ids]
    found: dict[str, list[float]] = {}
    for start in range(0, len(ids), 1024):
        for p in client.retrieve(collection, ids=ids[start:start + 1024], with_vectors=True, with_payload=False):
            found[str(p.id)] = p.vector
    if len(found) != len(ids):
        logger.warning("%s: %d / %d chunk vectors in Qdrant; re-embedding", collection, len(found), len(ids))
        return None
    vecs = np.asarray([found[i] for i in ids], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def topic_queries(slug: str, method: str, out_dir: Path) -> tuple[list[str], list[int]]:
    """Per-topic anchor queries for the method's topic set (generated once, cached)."""
    raw = (anchors_dir(slug) / f"{method}.json").read_bytes()
    cache = out_dir / f"topic_queries_{hashlib.sha1(raw).hexdigest()[:10]}.json"
    if cache.is_file():
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        topics = json.loads(raw)["topics"]
        logger.info("Generating anchor queries for %d topics (%s)", len(topics), method)
        texts, tids, _k = generate_global_anchor_queries(
            topics, n_queries=len(ANCHOR_QUERY_STYLES_MULTI), styles=ANCHOR_QUERY_STYLES_MULTI,
        )
        data = [{"topic_id": int(t), "text": q} for q, t in zip(texts, tids)]
        cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [(clean_anchor_query(d["text"]), int(d["topic_id"])) for d in data]
    rows = [(q, t) for q, t in rows if q and q != FALLBACK_ANCHOR_QUERY]
    return [q for q, _ in rows], [t for _, t in rows]


# ---------------------------------------------------------------------------
# Association variants (lists of indices into the method's query pool)
# ---------------------------------------------------------------------------

def associate(
    kind: str, sims_qc: np.ndarray, q_topics: list[int], chunk_topics: list[int], slug: str,
) -> list[list[int]]:
    """``sims_qc`` is (generated queries x chunks) cosine similarity."""
    n_q, n_c = sims_qc.shape
    per_chunk: list[list[int]] = [[] for _ in range(n_c)]
    by_topic: dict[int, list[int]] = {}
    for qi, t in enumerate(q_topics):
        by_topic.setdefault(t, []).append(qi)

    if kind in ("chunk_top1", "chunk_top2"):
        n = 1 if kind == "chunk_top1" else 2
        for c, t in enumerate(chunk_topics):
            cand = by_topic.get(t, [])
            per_chunk[c] = sorted(cand, key=lambda q: -sims_qc[q, c])[:n]
        return per_chunk

    def add(c: int, q: int) -> None:
        if q not in per_chunk[c]:
            per_chunk[c].append(q)

    if kind in ("forced_orig", "forced_all"):
        for c, t in enumerate(chunk_topics):
            cand = by_topic.get(t, [])
            # Production keeps only the last query of each topic (dict keyed by topic id).
            for q in (cand[-1:] if kind == "forced_orig" else cand):
                add(c, q)
    thresholds = resolve_association_thresholds(sims_qc, dataset_name=slug)
    for qi in range(n_q):
        for c in flexible_top_k_chunk_indices(
            sims_qc[qi], min_threshold=thresholds.min_similarity, tolerance=thresholds.tolerance,
        ):
            add(c, qi)
    return per_chunk


def query_scores(
    rep: str, per_chunk: list[list[int]], pool_texts: list[str], pool_vecs: np.ndarray,
    claim_vecs: np.ndarray, model: SentenceTransformer,
) -> np.ndarray:
    """(claims x chunks) query-side cosine; ``-inf`` where a chunk has no queries."""
    out = np.full((claim_vecs.shape[0], len(per_chunk)), -np.inf, dtype=np.float32)
    if rep == "multi":
        s = claim_vecs @ pool_vecs.T
        for c, qs in enumerate(per_chunk):
            if qs:
                out[:, c] = s[:, qs].max(axis=1)
        return out
    joined = ["\n".join(pool_texts[q] for q in qs) for qs in per_chunk]
    uniq = sorted({j for j in joined if j})
    if not uniq:
        return out
    pos = {j: i for i, j in enumerate(uniq)}
    s = claim_vecs @ _encode(model, uniq).T
    valid = [c for c, j in enumerate(joined) if j]
    out[:, valid] = s[:, [pos[joined[c]] for c in valid]]
    return out


# ---------------------------------------------------------------------------
# Retrieval + metrics
# ---------------------------------------------------------------------------

def _top(scores: np.ndarray, k: int) -> np.ndarray:
    finite = np.flatnonzero(np.isfinite(scores))
    if finite.size == 0:
        return finite
    k = min(k, finite.size)
    part = finite[np.argpartition(-scores[finite], k - 1)[:k]]
    return part[np.argsort(-scores[part], kind="stable")]


def _rows(idx: np.ndarray, doc_rows: list[str]) -> list[str]:
    return [doc_rows[i] for i in idx]


def _rank_rows(retrieval: str, body: np.ndarray, qs: np.ndarray | None, doc_rows: list[str]) -> list[str]:
    if retrieval == "dense_only":
        return _rows(_top(body, TOP_K), doc_rows)
    if retrieval == "queries_only":
        return _rows(_top(qs, TOP_K), doc_rows)
    if retrieval == "max":
        return _rows(_top(np.maximum(body, qs), TOP_K), doc_rows)
    primary = [d for d in dict.fromkeys(_rows(_top(body, FETCH), doc_rows)) if d]
    secondary = [d for d in dict.fromkeys(_rows(_top(qs, FETCH), doc_rows)) if d]
    fused = _reciprocal_rank_fusion(
        [primary, secondary], k=RRF_K,
        list_weights=[DENSE_FUSION_PRIMARY_WEIGHT, DENSE_FUSION_SECONDARY_WEIGHT],
    )
    return [d for d, _ in fused[:TOP_K]]


def _score(gt: set[str], rows: list[str]) -> tuple[float, float]:
    for rank, row in enumerate(rows[:TOP_K], start=1):
        if set(row.split("|")) & gt:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def evaluate(
    retrieval: str, body: np.ndarray, qs: np.ndarray | None, doc_rows: list[str], gts: list[set[str]],
) -> tuple[np.ndarray, np.ndarray]:
    hits, rrs = np.zeros(len(gts)), np.zeros(len(gts))
    for i, gt in enumerate(gts):
        hits[i], rrs[i] = _score(gt, _rank_rows(retrieval, body[i], None if qs is None else qs[i], doc_rows))
    return hits, rrs


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_method(
    slug: str, method: str, model: SentenceTransformer, claim_vecs: np.ndarray,
    gts: list[set[str]], out_dir: Path, client: Any = None, concat_stored_only: bool = False,
) -> dict[str, Any]:
    chunks = json.loads((enriched_chunks_dir(slug) / f"{method}.json").read_text(encoding="utf-8"))
    texts = [str(c["text"]) for c in chunks]
    doc_rows = ["|".join(str(d) for d in c.get("doc_ids") or []) for c in chunks]
    chunk_topics = [int(c.get("topic_id", -1)) for c in chunks]
    cache = out_dir / "embeddings" / f"{method}.npy"
    body_vecs = None
    if client is not None and not cache.is_file():
        collection = method_collections(slug, include_min_size=True)[method]["collection"]
        body_vecs = body_vectors_from_qdrant(client, collection, [str(c["chunk_id"]) for c in chunks])
        if body_vecs is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, body_vecs)
    if body_vecs is None:
        body_vecs = _encode(model, texts, cache)
    body = claim_vecs @ body_vecs.T

    gen_q, gen_topics = topic_queries(slug, method, out_dir)
    stored = [extract_anchor_queries_from_chunk(c) for c in chunks]
    pool_texts = list(dict.fromkeys(gen_q + [q for qs in stored for q in qs]))
    pool_pos = {q: i for i, q in enumerate(pool_texts)}
    pool_vecs = _encode(model, pool_texts)
    gen_idx = [pool_pos[q] for q in gen_q]
    sims_qc = pool_vecs[gen_idx] @ body_vecs.T

    base_hit, base_rr = evaluate("dense_only", body, None, doc_rows, gts)
    result: dict[str, Any] = {
        "chunks": len(chunks), "generated_queries": len(gen_q),
        "topics": len(set(gen_topics)), "dense_only": {"hit": base_hit.mean(), "mrr": base_rr.mean()},
        "rows": [],
    }
    logger.info("%s: %d chunks, %d generated queries, dense_only Hit@3=%.3f MRR=%.3f",
                method, len(chunks), len(gen_q), base_hit.mean(), base_rr.mean())

    for assoc in ASSOCIATIONS:
        if assoc == "stored":
            per_chunk = [[pool_pos[q] for q in qs] for qs in stored]
        else:
            per_chunk = [[gen_idx[q] for q in qs] for qs in associate(assoc, sims_qc, gen_topics, chunk_topics, slug)]
        n_q = np.array([len(qs) for qs in per_chunk])
        for rep in REPRESENTATIONS:
            if rep == "concat" and (assoc == "chunk_top1" or (concat_stored_only and assoc != "stored")):
                continue
            t0 = time.time()
            qs_scores = query_scores(rep, per_chunk, pool_texts, pool_vecs, claim_vecs, model)
            row: dict[str, Any] = {
                "association": assoc, "representation": rep,
                "coverage": float((n_q > 0).mean()), "avg_queries": float(n_q.mean()),
            }
            for retrieval in RETRIEVALS:
                hit, rr = evaluate(retrieval, body, qs_scores, doc_rows, gts)
                tests = _paired_tests(base_rr, rr, base_hit > 0, hit > 0)
                row[retrieval] = {"hit": float(hit.mean()), "mrr": float(rr.mean()), "vs_dense": tests}
            result["rows"].append(row)
            logger.info(
                "%s %s/%s cov=%.0f%% q/chunk=%.2f | queries_only %.3f | rrf %.3f | max %.3f (MRR) [%.0fs]",
                method, assoc, rep, 100 * row["coverage"], row["avg_queries"],
                row["queries_only"]["mrr"], row["rrf"]["mrr"], row["max"]["mrr"], time.time() - t0,
            )
    return result


def _cell(m: dict[str, Any]) -> str:
    t = m["vs_dense"]
    star = "*" if t["p_randomization"] < 0.05 else ""
    return f"{m['hit']:.1%} | {m['mrr']:.3f}{star} ({t['delta_mrr']:+.3f})"


def write_report(slug: str, n_claims: int, results: dict[str, Any], out_dir: Path) -> None:
    lines = [
        f"# Anchor-query association / fusion ablation - {slug} ({n_claims} queries, top-{TOP_K})",
        "",
        "Cells: Hit@3 | MRR (delta MRR vs dense_only on the same chunks). "
        "`*` = paired randomization p < 0.05 vs dense_only. "
        "`stored/concat` with `queries_only` and `rrf` reproduces the production "
        "`queries_only` and `dense_fusion` cells.",
        "",
    ]
    for method, res in results.items():
        d = res["dense_only"]
        lines += [
            f"## `{method}`",
            "",
            f"{res['chunks']} chunks, {res['topics']} topics, {res['generated_queries']} regenerated "
            f"topic queries. dense_only: Hit@3 {d['hit']:.1%}, MRR {d['mrr']:.3f}.",
            "",
            "| association | repr | coverage | queries/chunk | queries_only | rrf (production fusion) | max fusion |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in res["rows"]:
            lines.append(
                f"| {r['association']} | {r['representation']} | {r['coverage']:.0%} | {r['avg_queries']:.2f} | "
                f"{_cell(r['queries_only'])} | {_cell(r['rrf'])} | {_cell(r['max'])} |"
            )
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run(args: argparse.Namespace) -> None:
    slug = normalize_dataset_name(args.dataset)
    out_dir = Path(args.out_dir) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    claims = load_claims_with_ground_truth(
        load_indexed_doc_ids(dataset_name=slug), sample_size=None, dataset_name=slug,
    )
    gts = [{str(d) for d in c["ground_truth_doc_ids"]} for c in claims]
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    claim_vecs = _encode(model, [c["text"] for c in claims])
    logger.info("%s: %d queries", slug, len(claims))

    client = None
    if args.qdrant_vectors:
        from qdrant_client import QdrantClient

        client = QdrantClient(path=str(qdrant_db_path(slug)))
    results: dict[str, Any] = {}
    results_file = out_dir / "results.json"
    if results_file.is_file():
        results = json.loads(results_file.read_text(encoding="utf-8"))
    for method in args.methods:
        results[method] = run_method(
            slug, method, model, claim_vecs, gts, out_dir, client, args.concat_stored_only,
        )
        (out_dir / "results.json").write_text(json.dumps(_jsonable(results), indent=1), encoding="utf-8")
        write_report(slug, len(claims), results, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    parser.add_argument("--out-dir", default="output_experiments/anchor_fusion")
    parser.add_argument("--qdrant-vectors", action="store_true",
                        help="Reuse chunk-body vectors from the dataset's production qdrant_db")
    parser.add_argument("--concat-stored-only", action="store_true",
                        help="Skip the joined-query vector except for the stored (production) association")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run(args)


if __name__ == "__main__":
    main()
