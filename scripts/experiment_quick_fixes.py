"""Quick-fix retrieval experiment (no re-indexing) on an isolated Qdrant copy.

Re-runs the original ``dense_only`` / ``hybrid`` / ``dense_fusion`` cells with
the production search functions (reproduction check), then evaluates three
families of fixes against the same claims and collections:

* dense_fusion with primary-dominant RRF weights and with convex (min-max
  normalised score) fusion,
* hybrid with a real Okapi BM25 branch over chunk text (and text + anchors),
* cross-encoder re-ranking of dense / BM25-hybrid candidates.

Every non-baseline cell is compared to ``dense_only`` with paired tests on the
per-claim reciprocal rank (randomization test + bootstrap CI) and an exact
McNemar test on Hit@K. Nothing under ``output/`` is read-write: point
``--db-path`` at a copy of the dataset's ``qdrant_db``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.data.dataset_paths import method_collections, normalize_dataset_name
from src.evaluation.evaluation_framework import (
    _ENGLISH_STOPWORDS,
    _LEX_TOKEN_RE,
    ENRICHED_LEXICAL_PREFETCH_MIN,
    ENRICHED_PREFETCH_FACTOR,
    EMBEDDING_MODEL_NAME,
    RRF_K,
    _check_hit,
    _extract_doc_ids_from_payload,
    _reciprocal_rank_fusion,
    _search_baseline,
    _search_dense_fusion,
    _search_enriched,
    load_claims_with_ground_truth,
    load_indexed_doc_ids,
    precision_at_k_score,
    reciprocal_rank_score,
)
from src.indexing.indexer import extract_anchor_queries_from_payload

logger = logging.getLogger("experiment_quick_fixes")

TOP_K = 3
CANDIDATES = max(TOP_K * ENRICHED_PREFETCH_FACTOR, ENRICHED_LEXICAL_PREFETCH_MIN)
FUSION_WEIGHTS = ((0.6, 0.4), (0.7, 0.3), (0.8, 0.2), (0.9, 0.1))
CONVEX_ALPHAS = (0.9, 0.8, 0.7)
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
N_BOOTSTRAP = 10_000
N_PERMUTATIONS = 10_000
SEED = 42


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

def _bm25_tokens(text: str) -> list[str]:
    return [
        t for t in (m.group(0).lower() for m in _LEX_TOKEN_RE.finditer(text or ""))
        if len(t) >= 2 and t not in _ENGLISH_STOPWORDS
    ]


class BM25Index:
    """Okapi BM25 over an in-memory list of point texts."""

    def __init__(self, point_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.point_ids = point_ids
        self.k1 = k1
        self.b = b
        docs = [_bm25_tokens(t) for t in texts]
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, toks in enumerate(docs):
            for tok, tf in Counter(toks).items():
                self.postings[tok].append((i, tf))
        n = len(docs)
        self.idf = {
            tok: math.log(1.0 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for tok, p in self.postings.items()
        }

    def search(self, query: str, limit: int) -> list[str]:
        scores = np.zeros(len(self.point_ids))
        for tok in set(_bm25_tokens(query)):
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf in self.postings[tok]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        order = np.argsort(-scores, kind="stable")[:limit]
        return [self.point_ids[i] for i in order if scores[i] > 0]


# ---------------------------------------------------------------------------
# Collection snapshot + search primitives (precomputed query vectors)
# ---------------------------------------------------------------------------

class CollectionSnapshot:
    def __init__(self, client: QdrantClient, name: str):
        self.name = name
        self.doc_row: dict[str, str] = {}
        self.text: dict[str, str] = {}
        ids: list[str] = []
        texts_plain: list[str] = []
        texts_enriched: list[str] = []
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=name, limit=1024, offset=offset,
                with_payload=True, with_vectors=False,
            )
            for p in points:
                pid = str(p.id)
                payload = p.payload or {}
                body = str(payload.get("text") or "")
                meta = list(extract_anchor_queries_from_payload(payload))
                meta += [k for k in (payload.get("keywords") or []) if isinstance(k, str)]
                ids.append(pid)
                self.doc_row[pid] = "|".join(_extract_doc_ids_from_payload(payload))
                self.text[pid] = body
                texts_plain.append(body)
                texts_enriched.append(body + " " + " ".join(meta))
            if offset is None:
                break
        self.bm25_text = BM25Index(ids, texts_plain)
        self.bm25_enriched = BM25Index(ids, texts_enriched)
        logger.info("Snapshot %s: %d points", name, len(ids))


def _dense_point_ids(client: QdrantClient, collection: str, vec: list[float], limit: int) -> list[str]:
    hits = client.query_points(collection_name=collection, query=vec, limit=limit).points
    return [str(h.id) for h in hits]


def _dense_doc_scores(client: QdrantClient, collection: str, vec: list[float], limit: int) -> dict[str, float]:
    """Best cosine score per doc-id row, in descending rank order."""
    hits = client.query_points(collection_name=collection, query=vec, limit=limit).points
    out: dict[str, float] = {}
    for h in hits:
        row = "|".join(_extract_doc_ids_from_payload(h.payload or {}))
        if row and row not in out:
            out[row] = float(h.score)
    return out


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi <= lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def _convex_fusion(primary: dict[str, float], secondary: dict[str, float], alpha: float) -> list[str]:
    """alpha * norm(primary) + (1 - alpha) * norm(secondary); absent rows score 0 on that list."""
    p, s = _minmax(primary), _minmax(secondary)
    fused = {k: alpha * p.get(k, 0.0) + (1 - alpha) * s.get(k, 0.0) for k in set(p) | set(s)}
    return sorted(fused, key=lambda k: (-fused[k], k))


def _fuse_points(lists: list[list[str]], weights: list[float]) -> list[str]:
    return [pid for pid, _ in _reciprocal_rank_fusion(lists, k=RRF_K, list_weights=weights)]


def _rerank(ce: CrossEncoder, query: str, pids: list[str], snap: CollectionSnapshot) -> list[str]:
    if not pids:
        return []
    scores = ce.predict([[query, snap.text[p]] for p in pids], batch_size=64, show_progress_bar=False)
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [pids[i] for i in order]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _paired_tests(rr_a: np.ndarray, rr_b: np.ndarray, hit_a: np.ndarray, hit_b: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    diff = rr_b - rr_a
    n = len(diff)
    observed = float(diff.mean())
    boots = diff[rng.integers(0, n, size=(N_BOOTSTRAP, n))].mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(N_PERMUTATIONS, n))
    perm = (signs * diff).mean(axis=1)
    p_perm = float((np.abs(perm) >= abs(observed) - 1e-12).mean())
    b = int(np.sum(hit_a & ~hit_b))
    c = int(np.sum(~hit_a & hit_b))
    m = b + c
    if m == 0:
        p_mcnemar = 1.0
    else:
        tail = sum(math.comb(m, i) for i in range(0, min(b, c) + 1)) / 2 ** m
        p_mcnemar = min(1.0, 2 * tail)
    return {
        "delta_mrr": observed,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "p_randomization": p_perm,
        "hits_lost": b,
        "hits_gained": c,
        "p_mcnemar": p_mcnemar,
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> dict[str, Any]:
    slug = normalize_dataset_name(args.dataset)
    registry = method_collections(slug, include_min_size=True)
    methods = args.methods or list(method_collections(slug).keys())

    claims = load_claims_with_ground_truth(load_indexed_doc_ids(dataset_name=slug), dataset_name=slug)
    logger.info("Loaded %d claims", len(claims))

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vecs = model.encode([c["text"] for c in claims], convert_to_numpy=True, batch_size=64)
    ce = None if args.skip_rerank else CrossEncoder(args.rerank_model)

    cache_dir = Path(args.out_dir) / "cells"
    cache_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=args.db_path)
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    try:
        for method in methods:
            coll = registry[method]["collection"]
            sibling = registry[method]["queries_only_collection"]
            cache_file = cache_dir / f"{coll}.json"
            per_claim: dict[str, dict[str, list]] | None = None
            if cache_file.is_file():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if ce is None or "dense+rerank" in cached:
                    per_claim = cached
                    logger.info("%s: using cached per-claim results", coll)
            if per_claim is None:
                per_claim = _evaluate_collection(client, model, ce, claims, vecs, coll, sibling, args)
                cache_file.write_text(json.dumps(per_claim), encoding="utf-8")

            cells[coll] = {}
            for cfg, arrays in per_claim.items():
                hits = np.array(arrays["hits"], dtype=bool)
                rr = np.array(arrays["rr"], dtype=float)
                cells[coll][cfg] = {
                    "hit": float(hits.mean()), "mrr": float(rr.mean()),
                    "p": float(np.mean(arrays["p"])), "_hits": hits, "_rr": rr,
                }
            base = cells[coll]["dense_only"]
            for cfg, cell in cells[coll].items():
                if cfg != "dense_only":
                    cell["vs_dense_only"] = _paired_tests(base["_rr"], cell["_rr"], base["_hits"], cell["_hits"])
    finally:
        client.close()

    return {
        "dataset": slug,
        "n_claims": len(claims),
        "top_k": TOP_K,
        "candidates": CANDIDATES,
        "rerank_model": None if args.skip_rerank else args.rerank_model,
        "rerank_candidates": args.rerank_candidates,
        "cells": cells,
    }


def _evaluate_collection(
    client: QdrantClient,
    model: SentenceTransformer,
    ce: CrossEncoder | None,
    claims: list[dict],
    vecs: np.ndarray,
    coll: str,
    sibling: str,
    args: argparse.Namespace,
) -> dict[str, dict[str, list]]:
    """Run every config for one collection; return per-claim hits / RR / P@K per config."""
    snap = CollectionSnapshot(client, coll)
    per_config: dict[str, list[list[str]]] = defaultdict(list)
    t0 = time.time()
    for claim, vec in zip(claims, vecs):
        text = claim["text"]
        lex = claim.get("last_turn_text") or text
        v = vec.tolist()

        per_config["dense_only"].append(
            _search_baseline(client, model, text, top_k=TOP_K, collection_name=coll)[0])
        per_config["hybrid_original"].append(
            _search_enriched(client, model, text, collect_limit=TOP_K,
                             collection_name=coll, lexical_query=lex)[0])
        per_config["fusion_original_0.6"].append(
            _search_dense_fusion(client, model, text, top_k=TOP_K,
                                 primary_collection_name=coll,
                                 secondary_collection_name=sibling)[0])

        dense_pids = _dense_point_ids(client, coll, v, CANDIDATES)
        primary = _dense_doc_scores(client, coll, v, CANDIDATES)
        secondary = _dense_doc_scores(client, sibling, v, CANDIDATES)
        for wp, ws in FUSION_WEIGHTS:
            fused = [d for d, _ in _reciprocal_rank_fusion(
                [list(primary), list(secondary)], k=RRF_K, list_weights=[wp, ws])]
            per_config[f"fusion_{wp:.1f}_{ws:.1f}"].append(fused[:TOP_K])
        for alpha in CONVEX_ALPHAS:
            per_config[f"fusion_convex_{alpha:.1f}"].append(
                _convex_fusion(primary, secondary, alpha)[:TOP_K])

        bm25_text = snap.bm25_text.search(lex, CANDIDATES)
        bm25_enr = snap.bm25_enriched.search(lex, CANDIDATES)
        hybrid_text = _fuse_points([dense_pids, bm25_text], [1.0, 1.0])
        per_config["bm25_text_only"].append([snap.doc_row[p] for p in bm25_text[:TOP_K]])
        per_config["hybrid_bm25_text"].append([snap.doc_row[p] for p in hybrid_text[:TOP_K]])
        per_config["hybrid_bm25_text+anchors"].append(
            [snap.doc_row[p] for p in _fuse_points([dense_pids, bm25_enr], [1.0, 1.0])[:TOP_K]])

        if ce is not None:
            n = args.rerank_candidates
            per_config["dense+rerank"].append(
                [snap.doc_row[p] for p in _rerank(ce, text, dense_pids[:n], snap)[:TOP_K]])
            per_config["hybrid_bm25_text+rerank"].append(
                [snap.doc_row[p] for p in _rerank(ce, text, hybrid_text[:n], snap)[:TOP_K]])
    logger.info("%s done in %.0fs", coll, time.time() - t0)

    return {
        cfg: {
            "hits": [_check_hit(c["ground_truth_doc_ids"], r) for c, r in zip(claims, results)],
            "rr": [reciprocal_rank_score(c["ground_truth_doc_ids"], r, TOP_K) for c, r in zip(claims, results)],
            "p": [precision_at_k_score(c["ground_truth_doc_ids"], r, TOP_K) for c, r in zip(claims, results)],
        }
        for cfg, results in per_config.items()
    }


def _write_reports(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = result["cells"]
    serialisable = {
        **result,
        "cells": {
            coll: {cfg: {k: v for k, v in cell.items() if not k.startswith("_")}
                   | {"per_claim_rr": cell["_rr"].tolist()}
                   for cfg, cell in cfgs.items()}
            for coll, cfgs in cells.items()
        },
    }
    (out_dir / "results.json").write_text(json.dumps(serialisable, indent=2), encoding="utf-8")

    colls = list(cells)
    configs = list(dict.fromkeys(cfg for cfgs in cells.values() for cfg in cfgs))
    short = {c: c.replace(f"{result['dataset']}_", "") for c in colls}
    lines = [
        f"# Quick-fix experiment - {result['dataset']}",
        "",
        f"- claims: {result['n_claims']}, top_k: {result['top_k']}, candidates per list: {result['candidates']}",
        f"- rerank: {result['rerank_model']} over top-{result['rerank_candidates']}",
        "- significance: paired randomization test on per-claim RR, exact McNemar on Hit@K, vs `dense_only`",
        "",
    ]
    for metric, label in (("mrr", "MRR"), ("hit", "Hit@3")):
        lines += [f"## {label}", "", "| config | " + " | ".join(short[c] for c in colls) + " |",
                  "|---|" + "---|" * len(colls)]
        for cfg in configs:
            row = []
            for c in colls:
                cell = cells[c].get(cfg)
                if cell is None:
                    row.append("-")
                    continue
                val = f"{cell[metric]:.3f}" if metric == "mrr" else f"{cell[metric]:.1%}"
                sig = cell.get("vs_dense_only")
                if sig is not None:
                    p = sig["p_randomization"] if metric == "mrr" else sig["p_mcnemar"]
                    if p < 0.05:
                        val += " *"
                row.append(val)
            lines.append(f"| `{cfg}` | " + " | ".join(row) + " |")
        lines += ["", "`*` = significantly different from `dense_only` (p < 0.05).", ""]

    lines += ["## Delta MRR vs dense_only (95% bootstrap CI)", "",
              "| config | " + " | ".join(short[c] for c in colls) + " |", "|---|" + "---|" * len(colls)]
    for cfg in configs:
        if cfg == "dense_only":
            continue
        row = []
        for c in colls:
            if cfg not in cells[c]:
                row.append("-")
                continue
            s = cells[c][cfg]["vs_dense_only"]
            row.append(f"{s['delta_mrr']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]")
        lines.append(f"| `{cfg}` | " + " | ".join(row) + " |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--db-path", required=True, help="Path to a COPY of the dataset qdrant_db")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--rerank-candidates", type=int, default=30)
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()

    db_parts = Path(args.db_path).resolve().parts
    if len(db_parts) >= 3 and db_parts[-3] == "output":
        parser.error("Refusing to run against output/<dataset>/qdrant_db - pass a copy.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    result = run(args)
    _write_reports(result, Path(args.out_dir))
    print((Path(args.out_dir) / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
