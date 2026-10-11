"""Utilities for normalizing LLM-generated anchor search queries."""

from __future__ import annotations

import re
from typing import Any

FALLBACK_ANCHOR_QUERY = "FALLBACK_QUERY"

# Built via concatenation so ``\r`` in "redacted" is never parsed as CR in literals.
_COT_CLOSE_TAG = "</" + "redacted_thinking>"
_COT_OPEN_TAG = "<" + "redacted_thinking>"
_COT_CLOSE_RE = re.compile(re.escape(_COT_CLOSE_TAG), flags=re.IGNORECASE)
_COT_OPEN_RE = re.compile(re.escape(_COT_OPEN_TAG), flags=re.IGNORECASE)
_COT_OPEN_TO_END_RE = re.compile(
    re.escape(_COT_OPEN_TAG) + r".*",
    flags=re.IGNORECASE | re.DOTALL,
)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", flags=re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>.*?(?=</think\s*>|$)", flags=re.IGNORECASE | re.DOTALL)


def clean_anchor_query(raw: str) -> str:
    """Remove CoT / thinking blocks from raw LLM anchor output."""
    if not raw or not raw.strip():
        return FALLBACK_ANCHOR_QUERY

    text = raw.strip()
    for _ in range(8):
        prev = text
        text = _strip_thinking_blocks(text)
        if text == prev:
            break

    text = " ".join(text.split()).strip()
    if not text:
        return FALLBACK_ANCHOR_QUERY
    return text


def _strip_thinking_blocks(text: str) -> str:
    """Drop known reasoning wrappers; keep text after the final closed block."""
    close_matches = list(_COT_CLOSE_RE.finditer(text))
    if close_matches:
        text = text[close_matches[-1].end() :]

    think_closes = list(_THINK_CLOSE_RE.finditer(text))
    if think_closes:
        text = text[think_closes[-1].end() :]

    if _COT_OPEN_RE.search(text) and not _COT_CLOSE_RE.search(text):
        text = _COT_OPEN_TO_END_RE.sub("", text)
    else:
        text = _COT_OPEN_RE.sub("", text)
    text = _THINK_OPEN_RE.sub("", text)
    return text.strip()


def extract_llm_response_text(result: Any) -> str:
    """Best-effort plain text from a LangChain / Groq chat result."""
    if hasattr(result, "content"):
        content = result.content
    else:
        return str(result).strip()

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            if str(block.get("type", "")).lower() in {"reasoning", "thinking"}:
                continue
            piece = block.get("text") or block.get("content")
            if piece:
                parts.append(str(piece))
        return " ".join(parts).strip()

    return str(content).strip()


def sanitize_anchor_query_list(queries: list[str]) -> list[str]:
    """Clean and deduplicate anchor query strings."""
    seen: set[str] = set()
    out: list[str] = []
    for item in queries:
        cleaned = clean_anchor_query(str(item))
        if cleaned == FALLBACK_ANCHOR_QUERY:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def validate_anchor_queries(value: Any) -> list[str]:
    """Validate and normalize a chunk's ``anchor_queries`` into a clean ``List[str]``.

    Single schema authority for the ``anchor_queries`` metadata field, shared by
    the enrichment layer (producer) and the Qdrant indexer (payload builder). It
    enforces a strict ``List[str]`` contract instead of silently coercing
    malformed input.

    Rules:
        * ``None`` returns an empty list.
        * A ``list`` is validated element by element: every element must be a
          ``str`` (a non-string element raises ``TypeError``). Each string is
          cleaned (CoT/thinking blocks removed, whitespace collapsed); empty,
          whitespace-only, and ``FALLBACK_ANCHOR_QUERY`` results are dropped.
          Survivors are de-duplicated with first-occurrence order preserved.
        * Any other input type raises ``TypeError`` -- a bare string is NOT a
          valid ``List[str]`` and is rejected rather than wrapped.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(
            "anchor_queries must be a list of str or None, got "
            f"{type(value).__name__}",
        )
    seen: set[str] = set()
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(
                "anchor_queries elements must be str, got "
                f"{type(item).__name__}",
            )
        cleaned = clean_anchor_query(item)
        if cleaned == FALLBACK_ANCHOR_QUERY:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out
