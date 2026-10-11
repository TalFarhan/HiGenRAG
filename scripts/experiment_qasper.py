"""Evidence-level chunking comparison on QASPER (long scientific papers).

Every question is answered by retrieving chunks from its own paper only
(within-paper dense retrieval). Unlike the BEIR datasets, QASPER labels the
*evidence paragraphs* (and highlighted sentences) that answer each question, so
a retrieved chunk only counts if it actually covers that text.

All chunk texts and evidence strings are mapped to spans in a normalised
(lower-case word) copy of the paper, which makes coverage comparable across
chunkers regardless of whitespace or sentence splitting.

Metrics per question (top-k chunks, or chunks in rank order within a token
budget B):

* ``para_hit``    - some gold evidence paragraph is >= 50% covered,
* ``para_recall`` - fraction of gold evidence characters covered,
* ``sent_hit``    - some highlighted evidence sentence is >= 90% covered.

Methods: fixed-token windows at several sizes (size controls) and the
project's semantic chunkers (global GMM, per-document GMM, embedding boundary),
with and without the 256-token minimum. Only files under ``--out-dir`` are
written.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentence_transformers import SentenceTransformer

from experiment_quick_fixes import BM25Index, _fuse_points, _paired_tests
from src.chunking.fixed_token_chunker import chunk_documents_fixed_token
from src.chunking.llm_chunker import _EmbeddingBoundaryDetector, llm_chunk_documents
from src.chunking.semantic_chunker import (
    EMBEDDING_MODEL_NAME,
    GMM_PCA_N_COMPONENTS,
    MAX_TOKENS,
    MIN_GLOBAL_K,
    MIN_TOKENS,
    _count_tokens,
    compute_global_max_k,
    embed_sentence_texts,
    find_optimal_k_bic,
    fit_global_sentence_gmm,
    flatten_sentences_for_corpus,
    form_semantic_physical_chunks,
    label_sentences_for_corpus_local,
    reduce_embeddings_for_gmm,
)

logger = logging.getLogger("experiment_qasper")

TOP_KS = (1, 3, 5)
BUDGETS = (128, 256, 512, 1024)
FIXED_SIZES = (128, 256, 512)
BASELINES = ("fixed_512", "fixed_128")
# Scoring order: chunk embedding dominates runtime, so the key contrasts come first.
METHOD_ORDER = (
    "fixed_512", "gmm_global", "fixed_128", "random_like_gmm_global", "gmm_global_min256",
    "fixed_256", "llm_boundary", "gmm_local", "random_like_gmm_local",
    "llm_boundary_min256", "gmm_local_min256",
)
# Size-matched controls: same per-paper chunk sizes (in sentences) as the source
# method, but boundaries placed by a seeded shuffle instead of topic changes.
RANDOM_CONTROLS = {"random_like_gmm_global": "gmm_global", "random_like_gmm_local": "gmm_local"}
PARA_HIT_COVERAGE = 0.5
SENT_HIT_COVERAGE = 0.9
FLOAT_PREFIX = "FLOAT SELECTED"
_WORD_RE = re.compile(r"\w+")


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_qasper(path: Path, n_papers: int | None, seed: int) -> tuple[list[dict], list[dict]]:
    """Return (documents, questions) for a seeded sample of papers."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    paper_ids = sorted(raw)
    if n_papers is not None and n_papers < len(paper_ids):
        paper_ids = sorted(random.Random(seed).sample(paper_ids, n_papers))

    documents, questions = [], []
    n_skipped = 0
    for pid in paper_ids:
        paper = raw[pid]
        paragraphs = [paper.get("abstract") or ""]
        for section in paper.get("full_text") or []:
            paragraphs += section.get("paragraphs") or []
        paragraphs = [p.strip() for p in paragraphs if p and p.strip()]
        text = "\n\n".join(paragraphs)
        norm_text = _norm(text)
        documents.append({"doc_id": pid, "title": "", "text": text, "_norm": norm_text})

        for qa in paper.get("qas") or []:
            para_spans, sent_spans = set(), set()
            for ans in qa.get("answers") or []:
                a = ans.get("answer") or {}
                if a.get("unanswerable"):
                    continue
                for ev in a.get("evidence") or []:
                    span = _locate(norm_text, ev)
                    if span is not None:
                        para_spans.add(span)
                for ev in a.get("highlighted_evidence") or []:
                    span = _locate(norm_text, ev)
                    if span is not None:
                        sent_spans.add(span)
            if not para_spans:
                n_skipped += 1
                continue
            questions.append({
                "question_id": qa["question_id"], "doc_id": pid, "text": qa["question"],
                "para_spans": sorted(para_spans), "sent_spans": sorted(sent_spans),
            })
    logger.info(
        "QASPER: %d papers, %d questions with locatable text evidence (%d skipped: "
        "unanswerable / figure-table-only / not found)", len(documents), len(questions), n_skipped,
    )
    return documents, questions


def _locate(norm_text: str, evidence: str) -> tuple[int, int] | None:
    if not evidence or evidence.startswith(FLOAT_PREFIX):
        return None
    ev = _norm(evidence)
    if not ev:
        return None
    pos = norm_text.find(ev)
    return None if pos < 0 else (pos, pos + len(ev))


# ---------------------------------------------------------------------------
# Chunkers
# ---------------------------------------------------------------------------

def build_chunks(documents: list[dict], model: SentenceTransformer) -> dict[str, list[dict]]:
    """Run every chunking method once; sentence embeddings are shared."""
    docs = [{k: v for k, v in d.items() if not k.startswith("_")} for d in documents]
    methods: dict[str, list[dict]] = {}
    for size in FIXED_SIZES:
        methods[f"fixed_{size}"] = chunk_documents_fixed_token(docs, chunk_size=size, overlap_ratio=0.1)

    flat, _ids, sentences_per_doc = flatten_sentences_for_corpus(docs)
    t0 = time.time()
    emb = embed_sentence_texts(flat, model=model)
    logger.info("Embedded %d sentences in %.0fs", len(flat), time.time() - t0)

    reduced = reduce_embeddings_for_gmm(emb, n_components=GMM_PCA_N_COMPONENTS)
    k = find_optimal_k_bic(reduced, max_k=compute_global_max_k(int(reduced.shape[0])), min_k=MIN_GLOBAL_K)
    _gmm, labels = fit_global_sentence_gmm(reduced, k)
    topics_global, cursor = [], 0
    for sents in sentences_per_doc:
        topics_global.append([int(labels[cursor + i]) for i in range(len(sents))])
        cursor += len(sents)
    topics_local = label_sentences_for_corpus_local(sentences_per_doc, emb)

    for name, topics in (("gmm_global", topics_global), ("gmm_local", topics_local)):
        for enforce, suffix in ((False, ""), (True, "_min256")):
            chunks = form_semantic_physical_chunks(
                docs, sentences_per_doc, topics,
                min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS, enforce_min_tokens=enforce,
            )
            methods[f"{name}{suffix}"] = [_as_dict(c) for c in chunks]

    detector = _EmbeddingBoundaryDetector(model=model)
    unit = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    for sent, vec in zip(flat, unit):
        detector._embedding_cache[sent] = vec.astype(np.float64)
    for enforce, suffix in ((False, ""), (True, "_min256")):
        chunks = llm_chunk_documents(docs, judge=detector, enforce_min_tokens=enforce)
        methods[f"llm_boundary{suffix}"] = [_as_dict(c) for c in chunks]
    return methods


def build_random_control(documents: list[dict], source: list[dict], seed: int) -> list[dict]:
    """Cut each paper's sentences using a shuffled copy of the source chunk sizes."""
    docs = [{k: v for k, v in d.items() if not k.startswith("_")} for d in documents]
    _flat, _ids, sentences_per_doc = flatten_sentences_for_corpus(docs)
    sents_by_doc = {d["doc_id"]: s for d, s in zip(docs, sentences_per_doc)}
    sizes_by_doc: dict[str, list[int]] = {}
    cursor: dict[str, int] = {}
    for c in source:
        did = c["doc_ids"][0]
        sents, pos = sents_by_doc[did], cursor.get(did, 0)
        n = 1
        while pos + n < len(sents) and len("\n\n".join(sents[pos:pos + n])) < len(c["text"]):
            n += 1
        sizes_by_doc.setdefault(did, []).append(n)
        cursor[did] = pos + n
    rng = random.Random(seed)
    out: list[dict] = []
    for doc, sents in zip(docs, sentences_per_doc):
        sizes = sizes_by_doc.get(doc["doc_id"], [len(sents)])
        rng.shuffle(sizes)
        pos = 0
        for i, size in enumerate(sizes):
            end = len(sents) if i == len(sizes) - 1 else min(len(sents), pos + size)
            if end > pos:
                text = "\n\n".join(sents[pos:end])
                out.append({"doc_ids": [doc["doc_id"]], "text": text, "token_count": _count_tokens(text)})
            pos = end
    return out


def _as_dict(chunk: Any) -> dict:
    return {"doc_ids": list(chunk.doc_ids), "text": chunk.text, "token_count": int(chunk.token_count)}


def attach_spans(documents: list[dict], chunks: list[dict]) -> int:
    """Set ``span`` (normalised-paper char range) on every chunk; return #unlocated."""
    norm_by_doc = {d["doc_id"]: d["_norm"] for d in documents}
    last_start: dict[str, int] = {}
    missing = 0
    for c in chunks:
        did = c["doc_ids"][0]
        paper = norm_by_doc[did]
        start_from = last_start.get(did, 0)
        span = _find_chunk(paper, _norm(c["text"]), start_from)
        c["span"] = span
        if span is None:
            missing += 1
        else:
            last_start[did] = span[0]
    return missing


def _find_chunk(paper: str, chunk: str, start_from: int) -> tuple[int, int] | None:
    if not chunk:
        return None
    candidates = [chunk]
    words = chunk.split(" ")
    if len(words) > 2:
        candidates.append(" ".join(words[1:-1]))
    for cand in candidates:
        for origin in (start_from, 0):
            pos = paper.find(cand, origin)
            if pos >= 0:
                return pos, pos + len(cand)
    return None


# ---------------------------------------------------------------------------
# Retrieval + metrics
# ---------------------------------------------------------------------------

def _covered(spans: list[tuple[int, int]], target: tuple[int, int]) -> int:
    a, b = target
    pts = sorted((max(s, a), min(e, b)) for s, e in spans if e > a and s < b)
    total, cur_s, cur_e = 0, None, None
    for s, e in pts:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _view_metrics(q: dict, spans: list[tuple[int, int]]) -> dict[str, float]:
    para = q["para_spans"]
    covs = [_covered(spans, p) / (p[1] - p[0]) for p in para]
    merged = _merge(para)
    gold_chars = sum(e - s for s, e in merged)
    m = {
        "para_hit": float(any(c >= PARA_HIT_COVERAGE for c in covs)),
        "para_recall": sum(_covered(spans, p) for p in merged) / gold_chars,
    }
    if q["sent_spans"]:
        m["sent_hit"] = float(any(
            _covered(spans, s) / (s[1] - s[0]) >= SENT_HIT_COVERAGE for s in q["sent_spans"]))
    return m


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def evaluate(
    questions: list[dict], chunks: list[dict], chunk_vecs: np.ndarray, q_vecs: np.ndarray,
    retriever: str = "dense",
) -> dict[str, np.ndarray]:
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        if c["span"] is not None:
            by_doc.setdefault(c["doc_ids"][0], []).append(i)
    bm25_by_doc: dict[str, BM25Index] = {}

    rows: list[dict[str, float]] = []
    for q, qv in zip(questions, q_vecs):
        idx = by_doc.get(q["doc_id"], [])
        order = [idx[j] for j in np.argsort(-(chunk_vecs[idx] @ qv), kind="stable")] if idx else []
        if retriever != "dense" and idx:
            if q["doc_id"] not in bm25_by_doc:
                bm25_by_doc[q["doc_id"]] = BM25Index([str(i) for i in idx], [chunks[i]["text"] for i in idx])
            lexical = [int(p) for p in bm25_by_doc[q["doc_id"]].search(q["text"], len(idx))]
            if retriever == "bm25":
                seen = set(lexical)
                order = lexical + [i for i in order if i not in seen]
            else:
                fused = _fuse_points([[str(i) for i in order], [str(i) for i in lexical]], [1.0, 1.0])
                order = [int(p) for p in fused]
        rows.append(score_order(q, chunks, order))
    return rows_to_columns(rows)


def score_order(q: dict, chunks: list[dict], order: list[int]) -> dict[str, float]:
    """Top-k and token-budget metrics for one question given a ranked chunk order."""
    row: dict[str, float] = {}
    for k in TOP_KS:
        top = order[:k]
        for name, val in _view_metrics(q, [chunks[i]["span"] for i in top]).items():
            row[f"{name}@{k}"] = val
        row[f"tokens@{k}"] = float(sum(chunks[i]["token_count"] for i in top))
    for budget in BUDGETS:
        used, picked = 0, []
        for i in order:
            if used + chunks[i]["token_count"] > budget:
                break
            used += chunks[i]["token_count"]
            picked.append(chunks[i]["span"])
        for name, val in _view_metrics(q, picked).items():
            row[f"{name}@B{budget}"] = val
    return row


def rows_to_columns(rows: list[dict[str, float]]) -> dict[str, np.ndarray]:
    keys = sorted({k for r in rows for k in r})
    return {k: np.array([r.get(k, np.nan) for r in rows], dtype=float) for k in keys}


# ---------------------------------------------------------------------------
# Driver + report
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    documents, questions = load_qasper(Path(args.data), args.n_papers, args.seed)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    chunk_file = out_dir / "chunks.json"
    if chunk_file.is_file():
        methods = json.loads(chunk_file.read_text(encoding="utf-8"))
        logger.info("Loaded cached chunks for %d methods", len(methods))
    else:
        methods = build_chunks(documents, model)
        chunk_file.write_text(json.dumps(methods), encoding="utf-8")
    missing_controls = [c for c, src in RANDOM_CONTROLS.items() if c not in methods and src in methods]
    for control in missing_controls:
        methods[control] = build_random_control(documents, methods[RANDOM_CONTROLS[control]], args.seed)
    if missing_controls:
        chunk_file.write_text(json.dumps(methods), encoding="utf-8")

    q_vecs = model.encode([q["text"] for q in questions], convert_to_numpy=True,
                          normalize_embeddings=True, batch_size=64)
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(exist_ok=True)
    order = [m for m in METHOD_ORDER if m in methods] + [m for m in methods if m not in METHOD_ORDER]
    if args.methods:
        order = [m for m in order if m in args.methods]

    scores: dict[str, dict[str, np.ndarray]] = {}
    stats: dict[str, dict[str, float]] = {}
    result: dict[str, Any] = {}
    for name in order:
        chunks = methods[name]
        missing = attach_spans(documents, chunks)
        t0 = time.time()
        emb_file = emb_dir / f"{name}.npy"
        if emb_file.is_file():
            vecs = np.load(emb_file)
        else:
            vecs = model.encode([c["text"] for c in chunks], convert_to_numpy=True,
                                normalize_embeddings=True, batch_size=64)
            np.save(emb_file, vecs)
        toks = np.array([c["token_count"] for c in chunks], dtype=float)
        stats[name] = {
            "chunks": len(chunks), "per_paper": len(chunks) / len(documents),
            "avg_tokens": float(toks.mean()), "median_tokens": float(np.median(toks)),
            "unlocated": missing,
        }
        scores[name] = evaluate(questions, chunks, vecs, q_vecs, args.retriever)
        logger.info("%s: %d chunks (%d unlocated), embedded+scored in %.0fs",
                    name, len(chunks), missing, time.time() - t0)
        result = _summarize(len(documents), len(questions), args.seed, stats, scores)
        result["retriever"] = args.retriever
        _write_report(result, out_dir)
    _write_control_report(scores, args.retriever, len(documents), out_dir)
    return result


# Semantic method vs its size-matched control (random boundaries or fixed windows).
CONTROL_PAIRS = (
    ("gmm_global", "random_like_gmm_global"),
    ("gmm_local", "random_like_gmm_local"),
    ("gmm_global_min256", "fixed_256"),
    ("gmm_local_min256", "fixed_512"),
)
CONTROL_COLUMNS = (
    "para_hit@B128", "para_hit@B256", "para_hit@B512", "para_hit@B1024",
    "para_recall@B256", "para_recall@B1024",
    "sent_hit@B128", "sent_hit@B256", "sent_hit@B512", "sent_hit@B1024",
)


def _suffix(retriever: str) -> str:
    return "" if retriever == "dense" else f"_{retriever}"


def _write_control_report(
    scores: dict[str, dict[str, np.ndarray]], retriever: str, n_papers: int, out_dir: Path,
) -> None:
    lines = [
        f"# Semantic boundaries vs size-matched controls (QASPER, {n_papers} papers, retriever: {retriever})",
        "",
        "| comparison | metric | control | semantic | diff | 95% CI | p |",
        "|---|---|---|---|---|---|---|",
    ]
    for sem, ctrl in CONTROL_PAIRS:
        if sem not in scores or ctrl not in scores:
            continue
        for col in CONTROL_COLUMNS:
            a, b = scores[ctrl][col], scores[sem][col]
            ok = ~np.isnan(a) & ~np.isnan(b)
            t = _paired_tests(a[ok], b[ok], a[ok] > 0, b[ok] > 0)
            lines.append(
                f"| {sem} vs {ctrl} | {col} | {a[ok].mean():.1%} | {b[ok].mean():.1%} | "
                f"{t['delta_mrr']:+.1%} | [{t['ci_low']:+.1%}, {t['ci_high']:+.1%}] | {t['p_randomization']:.3f} |"
            )
    (out_dir / f"semantic_vs_control{_suffix(retriever)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summarize(
    n_papers: int, n_questions: int, seed: int,
    stats: dict[str, dict[str, float]], scores: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "dataset": "qasper-dev", "n_papers": n_papers, "n_questions": n_questions,
        "seed": seed, "stats": stats, "means": {}, "vs": {},
    }
    for name, cols in scores.items():
        result["means"][name] = {k: float(np.nanmean(v)) for k, v in cols.items()}
        result["vs"][name] = {}
        for base in BASELINES:
            if base == name or base not in scores:
                continue
            tests = {}
            for col, vals in cols.items():
                if col.startswith("tokens"):
                    continue
                ref = scores[base][col]
                ok = ~np.isnan(vals) & ~np.isnan(ref)
                tests[col] = _paired_tests(ref[ok], vals[ok], ref[ok] > 0, vals[ok] > 0)
            result["vs"][name][base] = tests
    return result


RETRIEVER_LABELS = {
    "dense": "dense (all-mpnet-base-v2)",
    "bm25": "Okapi BM25 over chunk text",
    "hybrid": "RRF 1:1 of dense (all-mpnet-base-v2) and BM25",
}


def _write_report(result: dict[str, Any], out_dir: Path) -> None:
    suffix = _suffix(result.get("retriever", "dense"))
    (out_dir / f"results{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    names = list(result["means"])
    lines = [
        "# QASPER evidence-level chunking comparison",
        "",
        f"- papers: {result['n_papers']}, questions: {result['n_questions']} (dev split, seed {result['seed']})",
        f"- retrieval: {RETRIEVER_LABELS[result.get('retriever', 'dense')]}, within the question's own paper",
        f"- `*` = significant vs `{BASELINES[0]}`, `+` = significant vs `{BASELINES[1]}` "
        "(paired randomization test, p < 0.05)",
        f"- `para_hit`: a gold evidence paragraph >= {PARA_HIT_COVERAGE:.0%} covered; `para_recall`: share of "
        f"gold evidence text covered; `sent_hit`: a highlighted sentence >= {SENT_HIT_COVERAGE:.0%} covered",
        "- `@k`: top-k chunks; `@B`: chunks in rank order while total tokens <= B",
        "",
        "## Chunk statistics",
        "",
        "| method | chunks | per paper | avg tokens | median tokens | unlocated |",
        "|---|---|---|---|---|---|",
    ]
    for n in names:
        s = result["stats"][n]
        lines.append(f"| `{n}` | {s['chunks']} | {s['per_paper']:.1f} | {s['avg_tokens']:.0f} | "
                     f"{s['median_tokens']:.0f} | {s['unlocated']} |")
    lines.append("")

    def table(title: str, cols: list[str]) -> None:
        lines.extend([f"## {title}", "", "| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)])
        for n in names:
            row = []
            for col in cols:
                v = result["means"][n].get(col, float("nan"))
                cell = f"{v:.0f}" if col.startswith("tokens") else f"{v:.1%}"
                for base, mark in zip(BASELINES, ("*", "+")):
                    t = result["vs"][n].get(base, {}).get(col)
                    if t is not None and t["p_randomization"] < 0.05:
                        cell += f" {mark}"
                row.append(cell)
            lines.append(f"| `{n}` | " + " | ".join(row) + " |")
        lines.append("")

    table("Equal token budget - paragraph hit", [f"para_hit@B{b}" for b in BUDGETS])
    table("Equal token budget - evidence recall", [f"para_recall@B{b}" for b in BUDGETS])
    table("Equal token budget - highlighted sentence hit", [f"sent_hit@B{b}" for b in BUDGETS])
    table("Top-k chunks (cost differs per method)",
          [f"{m}@{k}" for m in ("para_hit", "sent_hit") for k in TOP_KS] + [f"tokens@{k}" for k in TOP_KS])
    (out_dir / f"results{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="output_experiments/qasper_quick/data/qasper-dev-v0.3.json")
    parser.add_argument("--out-dir", default="output_experiments/qasper_quick")
    parser.add_argument("--n-papers", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--retriever", choices=tuple(RETRIEVER_LABELS), default="dense")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    run(args)
    print((Path(args.out_dir) / f"results{_suffix(args.retriever)}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
