"""Document-deduplicated and equal-token-budget evaluation of chunking methods.

The production report scores the top-3 *chunks*. That favours methods with many
small chunks on P@3 (several slots can hold the same document) and ignores how
much text each method hands to the generator. This script re-scores every
method on the same queries with two fairer views:

* **doc-dedup** - chunks are collapsed to their document (first occurrence
  keeps the rank) before computing Hit@k / MRR / Recall@k.
* **token budget** - chunks are taken in rank order while the cumulative token
  count stays within a budget B; a query is a hit at B if any ground-truth
  document is among the chunks that fit.

Two retrievers are scored: ``dense`` (cosine over chunk body) and
``hybrid_bm25`` (RRF 1:1 of dense and Okapi BM25 over chunk text). Every method
is compared to ``fixed_token`` with paired tests. Point ``--db-path`` at a copy
of the dataset's ``qdrant_db``; nothing under ``output/`` is written.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tiktoken
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from experiment_quick_fixes import BM25Index, _dense_point_ids, _fuse_points, _paired_tests
from src.data.dataset_paths import method_collections, normalize_dataset_name
from src.evaluation.evaluation_framework import (
    EMBEDDING_MODEL_NAME,
    _extract_doc_ids_from_payload,
    load_claims_with_ground_truth,
    load_indexed_doc_ids,
)

logger = logging.getLogger("experiment_doc_budget")

DEPTH = 50
DOC_KS = (1, 3, 5, 10)
BUDGETS = (256, 512, 1024, 2048)
BASELINE_METHOD = "fixed_token"
RETRIEVERS = ("dense", "hybrid_bm25")
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


class _Snapshot:
    """Doc row, token count and BM25 index for every point of one collection."""

    def __init__(self, client: QdrantClient, name: str, with_bm25: bool):
        self.doc_row: dict[str, str] = {}
        self.tokens: dict[str, int] = {}
        ids: list[str] = []
        texts: list[str] = []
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
                tc = payload.get("token_count")
                ids.append(pid)
                texts.append(body)
                self.doc_row[pid] = "|".join(_extract_doc_ids_from_payload(payload))
                self.tokens[pid] = int(tc) if isinstance(tc, (int, float)) else len(_TOKENIZER.encode(body))
            if offset is None:
                break
        self.bm25 = BM25Index(ids, texts) if with_bm25 else None
        logger.info("Snapshot %s: %d points", name, len(ids))


def _rankings(
    client: QdrantClient, claims: list[dict], vecs: np.ndarray, coll: str, with_bm25: bool,
) -> dict[str, list[list[list[Any]]]]:
    """Per retriever, per claim: ranked ``[doc_row, token_count]`` pairs (top DEPTH)."""
    snap = _Snapshot(client, coll, with_bm25)
    out: dict[str, list[list[list[Any]]]] = {r: [] for r in RETRIEVERS if with_bm25 or r == "dense"}
    t0 = time.time()
    for i, (claim, vec) in enumerate(zip(claims, vecs)):
        dense = _dense_point_ids(client, coll, vec.tolist(), DEPTH)
        out["dense"].append([[snap.doc_row[p], snap.tokens[p]] for p in dense])
        if snap.bm25 is not None:
            lex = claim.get("last_turn_text") or claim["text"]
            fused = _fuse_points([dense, snap.bm25.search(lex, DEPTH)], [1.0, 1.0])[:DEPTH]
            out["hybrid_bm25"].append([[snap.doc_row[p], snap.tokens[p]] for p in fused])
        if (i + 1) % 500 == 0:
            logger.info("%s: %d / %d claims", coll, i + 1, len(claims))
    logger.info("%s ranked in %.0fs", coll, time.time() - t0)
    return out


# ---------------------------------------------------------------------------
# Metrics over cached rankings
# ---------------------------------------------------------------------------

def _row_docs(row: str) -> set[str]:
    return {d for d in row.split("|") if d}


def _dedup_docs(ranking: list[list[Any]]) -> list[set[str]]:
    seen: set[str] = set()
    docs: list[set[str]] = []
    for row, _tok in ranking:
        ids = _row_docs(row)
        if ids and not ids <= seen:
            docs.append(ids - seen)
            seen |= ids
    return docs


def _claim_metrics(gt: set[str], ranking: list[list[Any]]) -> dict[str, float]:
    m: dict[str, float] = {}
    top3 = ranking[:3]
    first = next((i for i, (row, _) in enumerate(top3) if _row_docs(row) & gt), None)
    m["chunk_hit@3"] = float(first is not None)
    m["chunk_rr@3"] = 0.0 if first is None else 1.0 / (first + 1)

    docs = _dedup_docs(ranking)
    first_doc = next((i for i, ids in enumerate(docs) if ids & gt), None)
    for k in DOC_KS:
        covered = set().union(*docs[:k]) & gt if docs[:k] else set()
        m[f"doc_hit@{k}"] = float(bool(covered))
        m[f"doc_recall@{k}"] = len(covered) / len(gt)
    m["doc_rr@10"] = 0.0 if first_doc is None or first_doc >= 10 else 1.0 / (first_doc + 1)

    for budget in BUDGETS:
        used, covered, n_docs = 0, set(), set()
        for row, tok in ranking:
            if used + tok > budget:
                break
            used += tok
            ids = _row_docs(row)
            n_docs |= ids
            covered |= ids & gt
        m[f"budget_hit@{budget}"] = float(bool(covered))
        m[f"budget_recall@{budget}"] = len(covered) / len(gt)
        m[f"budget_docs@{budget}"] = float(len(n_docs))
    return m


METRIC_COLUMNS = (
    ["chunk_hit@3", "chunk_rr@3"]
    + [f"doc_hit@{k}" for k in (1, 3, 10)] + ["doc_rr@10", "doc_recall@3", "doc_recall@10"]
    + [f"budget_hit@{b}" for b in BUDGETS] + [f"budget_recall@{b}" for b in BUDGETS]
    + [f"budget_docs@{b}" for b in BUDGETS]
)
_TESTED = {c for c in METRIC_COLUMNS if not c.startswith("budget_docs")}


def _score(claims: list[dict], rankings: list[list[list[Any]]]) -> dict[str, np.ndarray]:
    per = [_claim_metrics({str(g) for g in c["ground_truth_doc_ids"]}, r) for c, r in zip(claims, rankings)]
    return {k: np.array([p[k] for p in per], dtype=float) for k in per[0]}


def _significance(base: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out = {}
    for col in _TESTED:
        a, b = base[col], other[col]
        out[col] = _paired_tests(a, b, a > 0, b > 0)
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> dict[str, Any]:
    slug = normalize_dataset_name(args.dataset)
    registry = method_collections(slug, include_min_size=True)
    methods = args.methods or list(method_collections(slug).keys())
    if BASELINE_METHOD not in methods:
        methods = [BASELINE_METHOD, *methods]

    claims = load_claims_with_ground_truth(
        load_indexed_doc_ids(dataset_name=slug), sample_size=args.sample_size, dataset_name=slug,
    )
    if args.max_claims:
        claims = claims[:args.max_claims]
    logger.info("Loaded %d claims", len(claims))

    cache_dir = Path(args.out_dir) / "rankings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model: SentenceTransformer | None = None
    vecs: np.ndarray | None = None
    client = QdrantClient(path=args.db_path)
    scores: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    try:
        for method in methods:
            coll = registry[method]["collection"]
            cache_file = cache_dir / f"{coll}.json"
            cached = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else None
            if cached is not None and (
                cached.get("n_claims") != len(claims) or (not args.skip_bm25 and "hybrid_bm25" not in cached["rankings"])
            ):
                cached = None
            if cached is None:
                if model is None:
                    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
                    vecs = model.encode([c["text"] for c in claims], convert_to_numpy=True, batch_size=64)
                ranks = _rankings(client, claims, vecs, coll, with_bm25=not args.skip_bm25)
                cached = {"n_claims": len(claims), "depth": DEPTH, "rankings": ranks}
                cache_file.write_text(json.dumps(cached), encoding="utf-8")
            else:
                logger.info("%s: using cached rankings", coll)
            scores[method] = {r: _score(claims, rk) for r, rk in cached["rankings"].items()}
    finally:
        client.close()

    result: dict[str, Any] = {
        "dataset": slug, "n_claims": len(claims), "depth": DEPTH, "budgets": list(BUDGETS),
        "baseline": BASELINE_METHOD, "methods": methods, "retrievers": {},
    }
    for retriever in RETRIEVERS:
        if retriever not in scores[BASELINE_METHOD]:
            continue
        base = scores[BASELINE_METHOD][retriever]
        block = {}
        for method in methods:
            cur = scores[method][retriever]
            block[method] = {
                "collection": registry[method]["collection"],
                "means": {k: float(v.mean()) for k, v in cur.items()},
                "vs_baseline": None if method == BASELINE_METHOD else _significance(base, cur),
            }
        result["retrievers"][retriever] = block
    return result


def _fmt(col: str, val: float) -> str:
    if col.startswith("budget_docs"):
        return f"{val:.2f}"
    if "rr" in col:
        return f"{val:.3f}"
    return f"{val:.1%}"


def _write_reports(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        f"# Doc-dedup and token-budget evaluation - {result['dataset']}",
        "",
        f"- claims: {result['n_claims']}, ranking depth: {result['depth']}",
        f"- `*` = significantly different from `{result['baseline']}` (paired randomization test on the "
        "per-claim value, p < 0.05)",
        "- `chunk_*`: production view (top-3 chunks). `doc_*`: chunks collapsed to documents. "
        "`budget_*@B`: chunks taken in rank order while total tokens <= B; "
        "`budget_docs@B` = distinct documents that fit.",
        "",
    ]
    groups = (
        ("Production view and doc-dedup", [c for c in METRIC_COLUMNS if c.startswith(("chunk", "doc"))]),
        ("Token budget - Hit", [c for c in METRIC_COLUMNS if c.startswith("budget_hit")]),
        ("Token budget - Recall of ground-truth docs", [c for c in METRIC_COLUMNS if c.startswith("budget_recall")]),
        ("Token budget - distinct documents that fit", [c for c in METRIC_COLUMNS if c.startswith("budget_docs")]),
    )
    for retriever, block in result["retrievers"].items():
        lines += [f"## Retriever: `{retriever}`", ""]
        for title, cols in groups:
            lines += [f"### {title}", "", "| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for method, cell in block.items():
                row = []
                for col in cols:
                    val = _fmt(col, cell["means"][col])
                    sig = (cell["vs_baseline"] or {}).get(col)
                    if sig is not None and sig["p_randomization"] < 0.05:
                        val += " *"
                    row.append(val)
                lines.append(f"| `{method}` | " + " | ".join(row) + " |")
            lines.append("")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--db-path", required=True, help="Path to a COPY of the dataset qdrant_db")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--max-claims", type=int, default=None,
                        help="Keep the first N claims in evaluation order (matches --max-claims-per-cell)")
    parser.add_argument("--skip-bm25", action="store_true")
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
