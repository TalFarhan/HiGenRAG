"""Diagnose anchor-chunk association coverage and similarity scores."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.enrichment.anchor_query_utils import sanitize_anchor_query_list  # noqa: E402
from src.enrichment.generative_threading import (  # noqa: E402
    associate_queries_to_chunks,
    embed_texts,
    flexible_top_k_chunk_indices,
    resolve_association_thresholds,
)
from src.chunking.semantic_chunker import EMBEDDING_MODEL_NAME  # noqa: E402

METHOD = "semantic_gmm_multi"
DATASET = "topiocqa"
OUT = ROOT / "output" / DATASET / "ablation"


def main() -> None:
    chunks = json.loads(
        (OUT / "enriched_chunks" / f"{METHOD}.json").read_text(encoding="utf-8")
    )
    anchors_data = json.loads(
        (OUT / "anchors" / f"{METHOD}.json").read_text(encoding="utf-8")
    )
    print(f"global topics K={anchors_data.get('k', '?')}")
    anchor_queries = sanitize_anchor_query_list(
        [
            q
            for ch in chunks
            for q in (ch.get("anchor_queries") or [])
        ]
    )
    if not anchor_queries:
        raise SystemExit(
            "No anchor_queries found in enriched chunks; re-run enrichment with Groq LLM."
        )
    anchor_topic_ids = list(range(len(anchor_queries)))
    chunk_texts = [str(c["text"]) for c in chunks]
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    q_emb = embed_texts(anchor_queries, model)
    c_emb = embed_texts(chunk_texts, model)
    sims = cosine_similarity(q_emb, c_emb)

    thresholds = resolve_association_thresholds(sims, dataset_name=DATASET)
    print(f"dataset={DATASET} thresholds={thresholds}")

    max_per_q = sims.max(axis=1)
    print(
        "per-anchor max cosine (all chunks): "
        f"min={max_per_q.min():.3f} p25={np.percentile(max_per_q, 25):.3f} "
        f"median={np.median(max_per_q):.3f} p75={np.percentile(max_per_q, 75):.3f} "
        f"max={max_per_q.max():.3f}"
    )
    print(
        f"anchors with max>=resolved threshold ({thresholds.min_similarity:.3f}): "
        f"{int((max_per_q >= thresholds.min_similarity).sum())}/{len(max_per_q)}"
    )

    picks_per_q = [
        flexible_top_k_chunk_indices(
            sims[i],
            min_threshold=thresholds.min_similarity,
            tolerance=thresholds.tolerance,
        )
        for i in range(len(anchor_queries))
    ]
    n_picks = sum(len(p) for p in picks_per_q)
    print(f"total chunk picks across all anchors: {n_picks}")

    chunk_texts = [str(c["text"]) for c in chunks]
    chunk_topic_ids = [int(c.get("topic_id", -1)) for c in chunks]
    associations = associate_queries_to_chunks(
        anchor_queries,
        anchor_topic_ids,
        chunk_texts,
        model,
        chunk_topic_ids=chunk_topic_ids,
        dataset_name=DATASET,
        log_stats=True,
    )
    n_chunks = sum(1 for i in range(len(chunks)) if associations.get(i))
    print(f"chunks with >=1 anchor (recomputed): {n_chunks}/{len(chunks)}")

    saved = sum(1 for c in chunks if c.get("anchor_queries"))
    print(f"chunks with anchor_queries on disk: {saved}/{len(chunks)}")

    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        cnt = 0
        for i in range(sims.shape[0]):
            order = np.argsort(-sims[i])
            top3 = order[:3]
            if any(float(sims[i, j]) >= thr for j in top3):
                cnt += 1
        print(f"  anchors with top-3 chunk >= {thr}: {cnt}/{len(anchor_queries)}")


if __name__ == "__main__":
    main()
