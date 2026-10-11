"""
Fixed-size token chunking baseline for the RAG ablation study.

Splits each document into rolling windows of ``chunk_size`` tokens with
``overlap_ratio`` overlap (default 512 tokens, 10% overlap) using tiktoken
(cl100k_base), matching the tokenizer used elsewhere in the pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

import tiktoken

from src.chunking.semantic_chunker import _count_tokens

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 512
DEFAULT_OVERLAP_RATIO = 0.10
_ENCODING_NAME = "cl100k_base"
_ENCODER = tiktoken.get_encoding(_ENCODING_NAME)


def _document_full_text(doc: dict[str, Any]) -> str:
    """Combine title and body the same way as the semantic chunker."""
    body = (doc.get("text") or "").strip()
    title = (doc.get("title") or "").strip()
    return f"{title}\n\n{body}" if title else body


def _token_windows(
    token_ids: list[int],
    chunk_size: int,
    overlap_tokens: int,
) -> list[tuple[int, int]]:
    """Return (start, end) token index pairs for each chunk window."""
    if not token_ids:
        return []
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    overlap_tokens = max(0, min(overlap_tokens, chunk_size - 1))
    stride = chunk_size - overlap_tokens
    windows: list[tuple[int, int]] = []
    start = 0
    n = len(token_ids)
    while start < n:
        end = min(start + chunk_size, n)
        windows.append((start, end))
        if end >= n:
            break
        start += stride
    return windows


def chunk_documents_fixed_token(
    documents: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> list[dict[str, Any]]:
    """Chunk documents with a rolling token window.

    Returns canonical chunk dicts:
    ``{chunk_id, doc_ids, text, token_count, topic_id, keywords}``.
    """
    overlap_tokens = max(1, int(round(chunk_size * overlap_ratio)))
    chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for doc in documents:
        doc_id = str(doc["doc_id"])
        full_text = _document_full_text(doc)
        if not full_text.strip():
            continue
        token_ids = _ENCODER.encode(full_text)
        for start, end in _token_windows(token_ids, chunk_size, overlap_tokens):
            text = _ENCODER.decode(token_ids[start:end]).strip()
            if not text:
                continue
            chunks.append(
                {
                    "chunk_id": f"chunk-{chunk_counter:05d}",
                    "doc_ids": [doc_id],
                    "text": text,
                    "token_count": _count_tokens(text),
                    "topic_id": -1,
                    "keywords": [],
                }
            )
            chunk_counter += 1

    logger.info(
        "Fixed-token chunking: %d chunks from %d documents "
        "(chunk_size=%d, overlap_tokens=%d)",
        len(chunks),
        len(documents),
        chunk_size,
        overlap_tokens,
    )
    return chunks


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_OVERLAP_RATIO",
    "chunk_documents_fixed_token",
]
