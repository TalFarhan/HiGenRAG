"""Validation tests for multi-style global anchor query generation.

Phase 2 (SDD) tests for the ``semantic_gmm_multi`` ablation variant. These
tests lock the *contract* of the multi-query generator BEFORE the
implementation lands, so they are expected to fail until
``generate_global_anchor_queries`` learns its ``n_queries`` / ``styles``
keyword arguments.

Contract under test (see ``specs/spec_multi_query.md`` section 3):

* The generator makes a SINGLE multi-style LLM call per topic. The model
  returns a structured JSON array of objects, one per requested style::

      [
        {"style": "technical",        "query": "..."},
        {"style": "natural_language", "query": "..."},
        {"style": "keyword",          "query": "..."}
      ]

* ``generate_global_anchor_queries(topics_payload, use_llm=True,
  n_queries=3, styles=(...))`` parses that response and returns FLAT parallel
  lists ``(texts, topic_ids, k)`` where:
    - ``texts`` holds up to ``3 * K`` query strings,
    - ``topic_ids`` repeats each topic id once per emitted query,
    - ``k`` is the number of DISTINCT topics (not ``len(texts)``).

* Per-topic dedup drops repeated phrasings; partial/short LLM output is
  tolerated (a topic may end up with ``< n_queries`` queries).

The LLM is mocked by patching ``_build_anchor_llm_chain_with_retry`` to return
a fake chain whose ``.invoke(...)`` yields a LangChain-style message object
exposing ``.content``.
"""

from __future__ import annotations

import json

import pytest

import src.enrichment.generative_threading as gt

MULTI_STYLES = ("technical", "natural_language", "keyword")


class _FakeMessage:
    """Minimal stand-in for a LangChain AIMessage (exposes ``.content``)."""

    def __init__(self, content: str) -> None:
        self.content = content


class _FakeMultiStyleChain:
    """Fake chain returning a structured multi-style JSON array per topic.

    The query strings embed the topic id and style so the test can assert the
    generator flattens topics in ``topic_id`` order and preserves per-topic
    style order.
    """

    def __init__(self, styles=MULTI_STYLES) -> None:
        self.styles = tuple(styles)
        self.invocations: list[dict] = []

    def invoke(self, payload):  # noqa: ANN001 - mimic LangChain runnable
        self.invocations.append(dict(payload) if isinstance(payload, dict) else {})
        topic_id = payload.get("topic_id") if isinstance(payload, dict) else None
        arr = [
            {"style": style, "query": f"topic {topic_id} {style} query"}
            for style in self.styles
        ]
        return _FakeMessage(json.dumps(arr))


def _patch_chain(monkeypatch: pytest.MonkeyPatch, chain) -> None:
    # The generator MUST obtain its chain via _build_anchor_llm_chain_with_retry;
    # accept any args so the patch is robust to a parameterized builder.
    monkeypatch.setattr(
        gt, "_build_anchor_llm_chain_with_retry", lambda *a, **k: chain
    )


def test_multi_query_emits_flat_parallel_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = _FakeMultiStyleChain(MULTI_STYLES)
    _patch_chain(monkeypatch, chain)

    topics_payload = [
        {"topic_id": 0, "core_sentences": ["s0a", "s0b"]},
        {"topic_id": 1, "core_sentences": ["s1a"]},
    ]

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        topics_payload, use_llm=True, n_queries=3, styles=MULTI_STYLES,
    )

    assert k == 2, "k must be the number of distinct topics, not len(texts)"
    assert len(texts) == 6, "2 topics x 3 styles -> 6 flat queries"
    assert len(topic_ids) == len(texts)
    assert topic_ids == [0, 0, 0, 1, 1, 1]

    # Topic 0's three queries appear first, in the requested style order.
    assert texts[0:3] == [
        "topic 0 technical query",
        "topic 0 natural_language query",
        "topic 0 keyword query",
    ]
    assert texts[3:6] == [
        "topic 1 technical query",
        "topic 1 natural_language query",
        "topic 1 keyword query",
    ]

    # Exactly one LLM call per topic (single multi-style call).
    assert len(chain.invocations) == 2


def test_multi_query_sorts_topics_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    chain = _FakeMultiStyleChain(MULTI_STYLES)
    _patch_chain(monkeypatch, chain)

    # Deliberately unsorted topic ids in the payload.
    topics_payload = [
        {"topic_id": 5, "core_sentences": ["b"]},
        {"topic_id": 2, "core_sentences": ["a"]},
    ]

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        topics_payload, use_llm=True, n_queries=3, styles=MULTI_STYLES,
    )

    assert k == 2
    assert topic_ids == [2, 2, 2, 5, 5, 5]
    assert texts[0].startswith("topic 2 ")
    assert texts[3].startswith("topic 5 ")


def test_multi_query_dedupes_within_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DupChain:
        def invoke(self, payload):  # noqa: ANN001
            arr = [
                {"style": "technical", "query": "same question"},
                {"style": "natural_language", "query": "same question"},
                {"style": "keyword", "query": "distinct question"},
            ]
            return _FakeMessage(json.dumps(arr))

    _patch_chain(monkeypatch, _DupChain())

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        [{"topic_id": 7, "core_sentences": ["x"]}],
        use_llm=True, n_queries=3, styles=MULTI_STYLES,
    )

    assert k == 1
    assert texts == ["same question", "distinct question"]
    assert topic_ids == [7, 7]


def test_multi_query_tolerates_partial_output(monkeypatch: pytest.MonkeyPatch) -> None:
    class _PartialChain:
        def invoke(self, payload):  # noqa: ANN001
            arr = [{"style": "technical", "query": "only one formulation"}]
            return _FakeMessage(json.dumps(arr))

    _patch_chain(monkeypatch, _PartialChain())

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        [{"topic_id": 0, "core_sentences": ["x"]}],
        use_llm=True, n_queries=3, styles=MULTI_STYLES,
    )

    assert k == 1
    assert texts == ["only one formulation"]
    assert topic_ids == [0]


def test_multi_query_parses_json_wrapped_in_code_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real LLMs frequently wrap JSON in a ```json ... ``` fence; the parser
    # must recover the array from surrounding prose/markdown.
    class _FencedChain:
        def invoke(self, payload):  # noqa: ANN001
            arr = [
                {"style": "technical", "query": "fenced technical"},
                {"style": "natural_language", "query": "fenced natural"},
                {"style": "keyword", "query": "fenced keyword"},
            ]
            content = "Here are the queries:\n```json\n" + json.dumps(arr) + "\n```"
            return _FakeMessage(content)

    _patch_chain(monkeypatch, _FencedChain())

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        [{"topic_id": 0, "core_sentences": ["x"]}],
        use_llm=True, n_queries=3, styles=MULTI_STYLES,
    )

    assert k == 1
    assert texts == ["fenced technical", "fenced natural", "fenced keyword"]
    assert topic_ids == [0, 0, 0]


def test_default_single_query_is_backward_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With the default (n_queries=1) the generator keeps the legacy
    # one-plain-text-query-per-topic behavior: exactly K queries, topic ids
    # in sorted order, and no JSON parsing required.
    class _SingleChain:
        def invoke(self, payload):  # noqa: ANN001
            tid = payload.get("topic_id")
            return _FakeMessage(f"topic {tid} anchor")

    _patch_chain(monkeypatch, _SingleChain())

    topics_payload = [
        {"topic_id": 0, "core_sentences": ["a"]},
        {"topic_id": 1, "core_sentences": ["b"]},
    ]

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        topics_payload, use_llm=True,
    )

    assert k == 2
    assert texts == ["topic 0 anchor", "topic 1 anchor"]
    assert topic_ids == [0, 1]


def test_use_llm_false_still_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mock anchors remain disabled regardless of multi-query settings.
    with pytest.raises(ValueError):
        gt.generate_global_anchor_queries(
            [{"topic_id": 0, "core_sentences": ["x"]}],
            use_llm=False, n_queries=3, styles=MULTI_STYLES,
        )


# ---------------------------------------------------------------------------
# Entity-driven strategy (semantic_gmm_entities) — Phase 2 (SDD) contract tests
#
# Contract under test (see spec_entities_query.md section 3):
#
# * generate_global_anchor_queries(topics_payload, use_llm=True,
#   strategy="entities") makes a SINGLE Chain-of-Thought LLM call per topic. The
#   model first extracts 3-5 core financial/economic entities and then returns a
#   structured JSON array of objects, one per entity::
#
#       [
#         {"entity": "Roth IRA", "query": "..."},
#         {"entity": "401k",     "query": "..."}
#       ]
#
# * The generator parses that response (reusing the existing JSON-array
#   extraction), reads each object's "query" field, then returns FLAT parallel
#   lists (texts, topic_ids, k) exactly like the style strategy: queries are
#   de-duplicated within a topic, topics are flattened in topic_id order, and k
#   is the number of DISTINCT topics (not len(texts)).
#
# * Omitting the strategy argument keeps the legacy single-query behavior so
#   existing variants are unaffected.
# ---------------------------------------------------------------------------


class _FakeEntitiesChain:
    """Fake CoT chain returning a JSON array of ``{"entity", "query"}`` objects.

    Each query string embeds the topic id and entity so the test can assert the
    generator flattens topics in ``topic_id`` order and preserves per-entity
    order within a topic.
    """

    def __init__(self, entities=("Roth IRA", "401k")) -> None:
        self.entities = tuple(entities)
        self.invocations: list[dict] = []

    def invoke(self, payload):  # noqa: ANN001 - mimic LangChain runnable
        self.invocations.append(dict(payload) if isinstance(payload, dict) else {})
        topic_id = payload.get("topic_id") if isinstance(payload, dict) else None
        arr = [
            {"entity": entity, "query": f"topic {topic_id} {entity} query"}
            for entity in self.entities
        ]
        return _FakeMessage(json.dumps(arr))


def test_entities_strategy_emits_flat_parallel_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain = _FakeEntitiesChain(("Roth IRA", "401k"))
    _patch_chain(monkeypatch, chain)

    topics_payload = [
        {"topic_id": 0, "core_sentences": ["s0a", "s0b"]},
        {"topic_id": 1, "core_sentences": ["s1a"]},
    ]

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        topics_payload, use_llm=True, strategy="entities",
    )

    assert k == 2, "k must be the number of distinct topics, not len(texts)"
    assert len(texts) == 4, "2 topics x 2 entities -> 4 flat queries"
    assert len(topic_ids) == len(texts)
    assert topic_ids == [0, 0, 1, 1]

    # Topic 0's per-entity queries appear first, in extraction order.
    assert texts[0:2] == [
        "topic 0 Roth IRA query",
        "topic 0 401k query",
    ]
    assert texts[2:4] == [
        "topic 1 Roth IRA query",
        "topic 1 401k query",
    ]

    # Exactly one CoT LLM call per topic.
    assert len(chain.invocations) == 2


def test_entities_strategy_sorts_topics_by_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain = _FakeEntitiesChain(("inflation", "bond yield"))
    _patch_chain(monkeypatch, chain)

    # Deliberately unsorted topic ids in the payload.
    topics_payload = [
        {"topic_id": 5, "core_sentences": ["b"]},
        {"topic_id": 2, "core_sentences": ["a"]},
    ]

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        topics_payload, use_llm=True, strategy="entities",
    )

    assert k == 2
    assert topic_ids == [2, 2, 5, 5]
    assert texts[0].startswith("topic 2 ")
    assert texts[2].startswith("topic 5 ")


def test_entities_strategy_dedupes_within_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DupEntitiesChain:
        def invoke(self, payload):  # noqa: ANN001
            # Two distinct entities collapse to identical query text after
            # cleaning; the duplicate must be dropped within the topic.
            arr = [
                {"entity": "Roth IRA", "query": "retirement account tax rules"},
                {"entity": "401k", "query": "retirement account tax rules"},
                {"entity": "HSA", "query": "health savings account limits"},
            ]
            return _FakeMessage(json.dumps(arr))

    _patch_chain(monkeypatch, _DupEntitiesChain())

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        [{"topic_id": 7, "core_sentences": ["x"]}],
        use_llm=True, strategy="entities",
    )

    assert k == 1
    assert texts == [
        "retirement account tax rules",
        "health savings account limits",
    ]
    assert topic_ids == [7, 7]


def test_entities_strategy_parses_json_wrapped_in_code_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real LLMs frequently wrap CoT JSON in a ```json ... ``` fence; the parser
    # must recover the array from surrounding prose/markdown.
    class _FencedEntitiesChain:
        def invoke(self, payload):  # noqa: ANN001
            arr = [
                {"entity": "ETF", "query": "fenced etf query"},
                {"entity": "dividend", "query": "fenced dividend query"},
            ]
            content = "Entities and queries:\n```json\n" + json.dumps(arr) + "\n```"
            return _FakeMessage(content)

    _patch_chain(monkeypatch, _FencedEntitiesChain())

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        [{"topic_id": 0, "core_sentences": ["x"]}],
        use_llm=True, strategy="entities",
    )

    assert k == 1
    assert texts == ["fenced etf query", "fenced dividend query"]
    assert topic_ids == [0, 0]


def test_omitting_strategy_defaults_to_single_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Omitting BOTH strategy and n_queries must reproduce the legacy single
    # plain-text query per topic, so existing variants stay byte-for-byte
    # unaffected by the new entity strategy.
    class _SingleChain:
        def invoke(self, payload):  # noqa: ANN001
            tid = payload.get("topic_id")
            return _FakeMessage(f"topic {tid} anchor")

    _patch_chain(monkeypatch, _SingleChain())

    topics_payload = [
        {"topic_id": 0, "core_sentences": ["a"]},
        {"topic_id": 1, "core_sentences": ["b"]},
    ]

    texts, topic_ids, k = gt.generate_global_anchor_queries(
        topics_payload, use_llm=True,
    )

    assert k == 2
    assert texts == ["topic 0 anchor", "topic 1 anchor"]
    assert topic_ids == [0, 1]


def test_entities_strategy_rejects_use_llm_false() -> None:
    # Mock anchors remain disabled regardless of the selected strategy.
    with pytest.raises(ValueError):
        gt.generate_global_anchor_queries(
            [{"topic_id": 0, "core_sentences": ["x"]}],
            use_llm=False, strategy="entities",
        )


def test_make_anchor_chat_groq_disables_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Qwen3.6 ignores /no_think; Groq must send reasoning_effort=none or the
    # token budget is spent on CoT and clean_anchor_query yields FALLBACK_QUERY.
    captured: dict = {}

    class _FakeChatGroq:
        def __init__(self, **kwargs):  # noqa: ANN003
            captured.update(kwargs)

    monkeypatch.setattr("langchain_groq.ChatGroq", _FakeChatGroq)

    llm = gt._make_anchor_chat_groq(max_tokens=256, temperature=0.35)

    assert isinstance(llm, _FakeChatGroq)
    assert captured["model"] == gt.ANCHOR_LLM_MODEL_NAME
    assert captured["max_tokens"] == 256
    assert captured["temperature"] == 0.35
    assert captured["reasoning_effort"] == "none"
    assert captured["reasoning_effort"] == gt.ANCHOR_LLM_REASONING_EFFORT
