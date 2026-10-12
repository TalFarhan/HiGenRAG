"""Size-matched chunking controls under the equal-token-budget evaluation.

Extends an existing doc-budget run (``scripts/experiment_doc_budget.py``) with two
control chunkings that have no semantic logic:

* ``fixed_128`` - fixed-token chunks of 128 tokens (same overlap ratio as the
  512-token ``fixed_token`` baseline).
* ``random_like_gmm`` - every document is cut at random sentence boundaries using a
  shuffled copy of that document's ``semantic_gmm_multi`` chunk sizes, so chunk sizes
  match global GMM while the boundaries carry no topic information.

Controls are embedded and searched in memory with the same model, ranking depth and
retrievers as the doc-budget run. ``semantic_gmm_multi`` and ``fixed_token`` are
re-ranked in memory too and checked against the cached Qdrant rankings (parity). All
methods are scored on the same claims and compared with ``fixed_token`` and with
``semantic_gmm_multi``.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentence_transformers import SentenceTransformer

from experiment_doc_budget import BUDGETS, DEPTH, _score, _significance
from experiment_qasper import build_random_control
from experiment_quick_fixes import BM25Index, _fuse_points
from src.chunking.fixed_token_chunker import DEFAULT_OVERLAP_RATIO, chunk_documents_fixed_token
from src.data.dataset_loader import load_corpus
from src.data.dataset_paths import enriched_chunks_dir, method_collections, normalize_dataset_name
from src.evaluation.evaluation_framework import EMBEDDING_MODEL_NAME, load_claims_with_ground_truth

logger = logging.getLogger("experiment_size_controls")

GMM_METHOD = "semantic_gmm_multi"
BASELINE_METHOD = "fixed_token"
CONTROLS = ("fixed_128", "random_like_gmm")
PARITY_METHODS = (BASELINE_METHOD, GMM_METHOD)
REPORT_ORDER = (
    "fixed_token", "fixed_128", "llm_boundary", "semantic_gmm_multi", "random_like_gmm",
    "semantic_gmm_local_multi",
)
REFERENCES = (BASELINE_METHOD, GMM_METHOD)
HIT_COLUMNS = [f"budget_hit@{b}" for b in BUDGETS]


def _load_chunks(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_controls(slug: str, gmm_chunks: list[dict], seed: int) -> dict[str, list[dict]]:
    gmm_doc_ids = {c["doc_ids"][0] for c in gmm_chunks}
    documents = [d for d in load_corpus(slug) if str(d["doc_id"]) in gmm_doc_ids]
    logger.info("Building controls over %d documents", len(documents))
    return {
        "fixed_128": chunk_documents_fixed_token(documents, chunk_size=128, overlap_ratio=DEFAULT_OVERLAP_RATIO),
        "random_like_gmm": build_random_control(documents, gmm_chunks, seed),
    }


def rank_in_memory(
    chunks: list[dict], claims: list[dict], q_unit: np.ndarray, model: SentenceTransformer,
) -> dict[str, list[list[list[Any]]]]:
    """Per retriever, per claim: ranked ``[doc_row, token_count]`` pairs, as in the doc-budget cache."""
    texts = [str(c["text"]) for c in chunks]
    vecs = model.encode(texts, convert_to_numpy=True, batch_size=32, normalize_embeddings=True)
    rows = ["|".join(str(d) for d in c["doc_ids"]) for c in chunks]
    tokens = [int(c["token_count"]) for c in chunks]
    ids = [str(i) for i in range(len(chunks))]
    bm25 = BM25Index(ids, texts)
    out: dict[str, list] = {"dense": [], "hybrid_bm25": []}
    for claim, qv in zip(claims, q_unit):
        dense = [str(i) for i in np.argsort(-(vecs @ qv), kind="stable")[:DEPTH]]
        lex = claim.get("last_turn_text") or claim["text"]
        fused = _fuse_points([dense, bm25.search(lex, DEPTH)], [1.0, 1.0])[:DEPTH]
        out["dense"].append([[rows[int(p)], tokens[int(p)]] for p in dense])
        out["hybrid_bm25"].append([[rows[int(p)], tokens[int(p)]] for p in fused])
    return out


def _chunk_stats(chunks: list[dict]) -> dict[str, float]:
    tok = np.array([c["token_count"] for c in chunks], dtype=float)
    return {"chunks": len(chunks), "mean_tokens": float(tok.mean()), "median_tokens": float(np.median(tok))}


def run(args: argparse.Namespace) -> dict[str, Any]:
    slug = normalize_dataset_name(args.dataset)
    registry = method_collections(slug, include_min_size=True)
    budget_dir = Path(args.budget_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "rankings").mkdir(parents=True, exist_ok=True)

    gmm_chunks = _load_chunks(enriched_chunks_dir(slug) / f"{GMM_METHOD}.json")
    controls = build_controls(slug, gmm_chunks, args.seed)
    references = {m: _load_chunks(enriched_chunks_dir(slug) / f"{m}.json") for m in PARITY_METHODS}
    parity_methods = () if args.skip_parity else PARITY_METHODS
    in_memory = {**controls, **{m: references[m] for m in parity_methods}}
    stats = {m: _chunk_stats(c) for m, c in {**references, **controls}.items()}
    for method, s in stats.items():
        logger.info("%s: %d chunks, mean %.0f tokens", method, s["chunks"], s["mean_tokens"])

    doc_ids = {str(d["doc_id"]) for d in load_corpus(slug)}
    claims = load_claims_with_ground_truth(doc_ids, sample_size=None, dataset_name=slug)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    q_unit = model.encode([c["text"] for c in claims], convert_to_numpy=True, batch_size=64,
                          normalize_embeddings=True)

    scores: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for cache_file in sorted((budget_dir / "rankings").glob("*.json")):
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        method = next((m for m, r in registry.items() if r["collection"] == cache_file.stem), None)
        if method is None:
            continue
        if cached["n_claims"] != len(claims):
            raise SystemExit(f"{cache_file} has {cached['n_claims']} claims, expected {len(claims)}")
        scores[method] = {r: _score(claims, rk) for r, rk in cached["rankings"].items()}

    parity: dict[str, dict[str, float]] = {}
    for method, chunks in in_memory.items():
        cache_file = out_dir / "rankings" / f"{method}.json"
        if cache_file.is_file():
            ranks = json.loads(cache_file.read_text(encoding="utf-8"))["rankings"]
        else:
            ranks = rank_in_memory(chunks, claims, q_unit, model)
            cache_file.write_text(json.dumps({"n_claims": len(claims), "depth": DEPTH, "rankings": ranks}),
                                  encoding="utf-8")
        mem_scores = {r: _score(claims, rk) for r, rk in ranks.items()}
        if method in PARITY_METHODS:
            parity[method] = {
                f"{r}/{col}": float(np.mean(mem_scores[r][col] == scores[method][r][col]))
                for r in mem_scores for col in ("budget_hit@512", "budget_hit@1024")
            }
            logger.info("%s parity (share of claims with identical value): %s", method, parity[method])
        else:
            scores[method] = mem_scores

    result: dict[str, Any] = {
        "dataset": slug, "n_claims": len(claims), "seed": args.seed, "budgets": list(BUDGETS),
        "chunk_stats": stats, "parity": parity, "retrievers": {},
    }
    for retriever in ("dense", "hybrid_bm25"):
        block = {}
        for method in [m for m in REPORT_ORDER if m in scores] + [m for m in scores if m not in REPORT_ORDER]:
            cur = scores[method][retriever]
            block[method] = {
                "means": {k: float(v.mean()) for k, v in cur.items()},
                **{f"vs_{ref}": None if method == ref else _significance(scores[ref][retriever], cur)
                   for ref in REFERENCES},
            }
        result["retrievers"][retriever] = block
    return result


def write_report(result: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        f"# Size-matched controls under equal token budget - {result['dataset']}",
        "",
        f"- claims: {result['n_claims']}, random-control seed: {result['seed']}",
        "- `budget_hit@B`: chunks taken in rank order while total tokens <= B; hit if a ground-truth document "
        "is among them.",
        "- `*` = significant vs `fixed_token`, `†` = significant vs `semantic_gmm_multi` (paired randomization, "
        "p < 0.05).",
        "",
        "## Chunk sizes",
        "",
        "| method | chunks | mean tokens | median tokens |",
        "|---|---|---|---|",
    ]
    for method, s in result["chunk_stats"].items():
        lines.append(f"| `{method}` | {s['chunks']:,} | {s['mean_tokens']:.0f} | {s['median_tokens']:.0f} |")
    lines += ["", "## Parity of in-memory search with the indexed (Qdrant) rankings", "",
              "Share of claims whose metric value is identical.", ""]
    for method, p in result["parity"].items():
        lines.append(f"- `{method}`: " + ", ".join(f"{k} {v:.1%}" for k, v in p.items()))

    for retriever, block in result["retrievers"].items():
        lines += ["", f"## Retriever: `{retriever}`", "",
                  "| method | " + " | ".join(HIT_COLUMNS) + " |", "|---|" + "---|" * len(HIT_COLUMNS)]
        for method, cell in block.items():
            vals = []
            for col in HIT_COLUMNS:
                val = f"{cell['means'][col]:.1%}"
                for ref, mark in ((BASELINE_METHOD, " *"), (GMM_METHOD, " †")):
                    test = (cell.get(f"vs_{ref}") or {}).get(col)
                    if test is not None and test["p_randomization"] < 0.05:
                        val += mark
                vals.append(val)
            lines.append(f"| `{method}` | " + " | ".join(vals) + " |")
        lines += ["", f"### `semantic_gmm_multi` minus control ({retriever})", "",
                  "| control | budget | GMM - control | 95% CI | p |", "|---|---|---|---|---|"]
        for control in CONTROLS:
            for col in HIT_COLUMNS:
                t = block[control][f"vs_{GMM_METHOD}"][col]
                lines.append(f"| `{control}` | {col.split('@')[1]} | {-t['delta_mrr']:+.1%} | "
                             f"[{-t['ci_high']:+.1%}, {-t['ci_low']:+.1%}] | {t['p_randomization']:.4f} |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--budget-dir", required=True, help="Existing doc-budget output dir with rankings/")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-parity", action="store_true",
                        help="Do not re-rank fixed_token / semantic_gmm_multi in memory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    result = run(args)
    write_report(result, Path(args.out_dir))
    print((Path(args.out_dir) / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
