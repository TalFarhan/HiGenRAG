"""
Intrinsic chunk-quality evaluation (standalone, decoupled from retrieval).

Metrics:
  - Topic coherence: variance of pairwise cosine distances between sentences
    within each chunk (lower variance implies more uniform topical focus).
  - Chunk size distribution: mean, variance, min, max, and median token counts.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_chunker import (
    EMBEDDING_MODEL_NAME,
    _count_tokens,
    split_document_into_sentences,
)

logger = logging.getLogger(__name__)


@dataclass
class ChunkCoherenceStats:
    """Per-chunk intrinsic coherence derived from sentence embeddings."""

    chunk_id: str
    num_sentences: int
    mean_cosine_similarity: float
    cosine_distance_variance: float


@dataclass
class IntrinsicEvalReport:
    """Aggregated intrinsic metrics for one chunking method."""

    method: str
    num_chunks: int
    token_mean: float
    token_variance: float
    token_median: float
    token_min: int
    token_max: int
    coherence_mean_similarity: float
    coherence_distance_variance_mean: float
    coherence_distance_variance_median: float
    chunks_with_single_sentence: int
    per_chunk: list[ChunkCoherenceStats] = field(default_factory=list)


def _pairwise_cosine_distance_variance(embeddings: np.ndarray) -> tuple[float, float]:
    """Return (mean cosine similarity, variance of cosine distances) for n>=2."""
    sim = cosine_similarity(embeddings)
    idx = np.triu_indices(len(sim), k=1)
    pairwise_sim = sim[idx]
    if pairwise_sim.size == 0:
        return 1.0, 0.0
    distances = 1.0 - pairwise_sim
    return float(np.mean(pairwise_sim)), float(np.var(distances))


def compute_chunk_coherence(
    chunk: dict[str, Any],
    model: SentenceTransformer,
) -> ChunkCoherenceStats | None:
    """Compute sentence-level coherence for one chunk."""
    text = str(chunk.get("text") or "")
    sents = split_document_into_sentences({"title": "", "text": text})
    if not sents:
        return None
    if len(sents) == 1:
        return ChunkCoherenceStats(
            chunk_id=str(chunk.get("chunk_id", "")),
            num_sentences=1,
            mean_cosine_similarity=1.0,
            cosine_distance_variance=0.0,
        )
    emb = model.encode(sents, show_progress_bar=False, convert_to_numpy=True)
    mean_sim, dist_var = _pairwise_cosine_distance_variance(emb)
    return ChunkCoherenceStats(
        chunk_id=str(chunk.get("chunk_id", "")),
        num_sentences=len(sents),
        mean_cosine_similarity=mean_sim,
        cosine_distance_variance=dist_var,
    )


def evaluate_chunk_quality(
    chunks: list[dict[str, Any]],
    method: str = "unknown",
    embedding_model: Optional[SentenceTransformer] = None,
    sample_coherence: int | None = None,
) -> IntrinsicEvalReport:
    """Aggregate intrinsic metrics over a list of chunk dicts."""
    token_counts = [
        int(c.get("token_count") or 0)
        for c in chunks
        if int(c.get("token_count") or 0) > 0 or str(c.get("text", "")).strip()
    ]
    if not token_counts:
        token_counts = [_count_tokens(str(c.get("text", ""))) for c in chunks]

    if token_counts:
        token_mean = float(statistics.mean(token_counts))
        token_variance = float(statistics.pvariance(token_counts))
        token_median = float(statistics.median(token_counts))
        token_min = int(min(token_counts))
        token_max = int(max(token_counts))
    else:
        token_mean = token_variance = token_median = 0.0
        token_min = token_max = 0

    model = embedding_model or SentenceTransformer(EMBEDDING_MODEL_NAME)
    target = chunks
    if sample_coherence is not None and sample_coherence < len(chunks):
        import random

        random.seed(42)
        target = random.sample(chunks, sample_coherence)

    per_chunk: list[ChunkCoherenceStats] = []
    single_sentence = 0
    for ch in target:
        stats = compute_chunk_coherence(ch, model)
        if stats is None:
            continue
        per_chunk.append(stats)
        if stats.num_sentences <= 1:
            single_sentence += 1

    if per_chunk:
        coh_mean = float(statistics.mean(s.mean_cosine_similarity for s in per_chunk))
        var_mean = float(statistics.mean(s.cosine_distance_variance for s in per_chunk))
        var_median = float(statistics.median(s.cosine_distance_variance for s in per_chunk))
    else:
        coh_mean = var_mean = var_median = 0.0

    return IntrinsicEvalReport(
        method=method,
        num_chunks=len(chunks),
        token_mean=token_mean,
        token_variance=token_variance,
        token_median=token_median,
        token_min=token_min,
        token_max=token_max,
        coherence_mean_similarity=coh_mean,
        coherence_distance_variance_mean=var_mean,
        coherence_distance_variance_median=var_median,
        chunks_with_single_sentence=single_sentence,
        per_chunk=per_chunk,
    )


def load_chunks_json(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def write_report(report: IntrinsicEvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote intrinsic evaluation report to %s", path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Intrinsic chunk-quality evaluation (coherence + size distribution).",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to enriched or raw chunks JSON",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output JSON report path (default: beside input as *_intrinsic.json)",
    )
    parser.add_argument("--method", default="unknown", help="Method label for the report")
    parser.add_argument(
        "--sample-coherence",
        type=int,
        default=None,
        help="Evaluate coherence on a random subset of N chunks (faster)",
    )
    args = parser.parse_args()

    inp = Path(args.input)
    chunks = load_chunks_json(inp)
    report = evaluate_chunk_quality(
        chunks,
        method=args.method,
        sample_coherence=args.sample_coherence,
    )
    out = Path(args.output) if args.output else inp.with_name(inp.stem + "_intrinsic.json")
    write_report(report, out)

    print(f"Method: {report.method}")
    print(f"Chunks: {report.num_chunks}")
    print(
        f"Tokens: mean={report.token_mean:.1f} var={report.token_variance:.1f} "
        f"median={report.token_median:.0f} min={report.token_min} max={report.token_max}"
    )
    print(
        f"Coherence: mean_sim={report.coherence_mean_similarity:.3f} "
        f"dist_var_mean={report.coherence_distance_variance_mean:.4f} "
        f"dist_var_median={report.coherence_distance_variance_median:.4f}"
    )
    print(f"Report: {out.resolve()}")


if __name__ == "__main__":
    main()
