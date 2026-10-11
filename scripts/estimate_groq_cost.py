#!/usr/bin/env python
"""Estimate (and, on real runs, exactly count) Groq anchor-generation cost.

Groq is the ONLY billable API in the pipeline: one chat call per global topic,
per enriched method, during the enrichment stage. Everything else (mpnet
embeddings, GMM, BERTopic, Qdrant, tiktoken sizing) runs locally for free.

This tool has two modes:

1. ``report`` (default) -- No API calls, no cost. It reconstructs the *exact*
   prompt that was / would be sent to Groq for every topic by replaying the
   real LangChain prompt templates from ``generative_threading`` against the
   persisted ``ablation/anchors/<method>.json`` payloads (which store each
   topic's ``core_sentences``). Input tokens are counted precisely; output
   tokens are reported both as the guaranteed upper bound (``max_tokens`` cap)
   and a structural typical estimate.

2. ``project`` -- For datasets that have not been run yet (no anchors files),
   it projects cost from a per-topic average and an assumed K per method.

A live ``GroqUsageTracker`` callback is also provided so a real pipeline run
can emit 100%-exact usage/cost (see ``--help`` epilog).

Usage
-----
    python -m scripts.estimate_groq_cost                 # report all datasets found
    python -m scripts.estimate_groq_cost --datasets scifact fiqa
    python -m scripts.estimate_groq_cost project --datasets fiqa hotpotqa --assume-k 20
    python -m scripts.estimate_groq_cost --input-price 0.29 --output-price 0.59
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# The estimator never actually calls Groq (the chat client is monkeypatched to
# an identity Runnable), but ChatGroq construction and dotenv loading expect a
# key to be present. Provide a harmless placeholder if none is set.
os.environ.setdefault("GROQ_API_KEY", "cost-estimator-dummy")

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import tiktoken  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

import src.enrichment.generative_threading as gt  # noqa: E402

# ---------------------------------------------------------------------------
# Pricing & method configuration
# ---------------------------------------------------------------------------

# Groq list price for the qwen anchor model (USD per 1M tokens). qwen3-32b was
# $0.29 in / $0.59 out; qwen/qwen3.6-27b is the current replacement and is
# priced comparably. Override with --input-price / --output-price.
DEFAULT_INPUT_PRICE = 0.29
DEFAULT_OUTPUT_PRICE = 0.59

# The 7 active methods and their anchor-generation shape. ``max_tokens`` is the
# Groq completion cap (the guaranteed output upper bound); ``kind`` selects the
# prompt template and a structural typical-output estimate.
METHOD_CONFIG: dict[str, dict] = {
    "fixed_token": {"kind": "single", "max_tokens": 256},
    "llm_boundary": {"kind": "single", "max_tokens": 256},
    "semantic_gmm_multi": {"kind": "multi", "max_tokens": 512},
    "semantic_gmm_multi_forced": {"kind": "multi", "max_tokens": 512},
    "semantic_gmm_local_multi": {"kind": "multi", "max_tokens": 512},
    "semantic_gmm_local_multi_forced": {"kind": "multi", "max_tokens": 512},
    "semantic_gmm_entities": {"kind": "entities", "max_tokens": 512},
}

# Structural "typical" completion sizes (tokens) actually emitted with
# reasoning_effort="none": one short query vs. a small JSON array of queries.
TYPICAL_OUTPUT_TOKENS = {"single": 20, "multi": 95, "entities": 130}

# cl100k_base mirrors the pipeline's own tiktoken usage. Qwen uses a different
# BPE, so treat counts as a close approximation (typically within ~10-15%).
_ENC = tiktoken.get_encoding("cl100k_base")


def _ntok(text: str) -> int:
    return len(_ENC.encode(text))


# ---------------------------------------------------------------------------
# Prompt reconstruction (drift-proof: replays the real templates)
# ---------------------------------------------------------------------------


def _install_prompt_only_patch() -> None:
    """Replace the Groq chat client with an identity Runnable.

    ``_build_anchor_*_chain`` returns ``prompt | llm``; swapping ``llm`` for an
    identity means ``chain.invoke(inputs)`` returns the fully-rendered
    ``ChatPromptValue`` without any network call.
    """
    gt._make_anchor_chat_groq = lambda **_kw: RunnableLambda(lambda x: x)


def _chain_for(kind: str):
    if kind == "entities":
        return gt._build_anchor_entities_chain()
    if kind == "multi":
        return gt._build_anchor_llm_chain(multi=True, styles=gt.ANCHOR_QUERY_STYLES_MULTI)
    return gt._build_anchor_llm_chain(multi=False, styles=gt.DEFAULT_ANCHOR_QUERY_STYLES)


def _render_prompt(kind: str, chain, topic: dict) -> str:
    """Return the exact prompt string for one topic using the real template."""
    core_sentences = list(topic.get("core_sentences", []))[:12]
    core_block = "\n".join(f"- {s}" for s in core_sentences)
    inputs: dict = {"topic_id": topic.get("topic_id", 0), "core_block": core_block}

    if kind == "entities":
        inputs["entities_min"] = gt.ENTITIES_MIN
        inputs["entities_max"] = gt.ENTITIES_MAX
    elif kind == "multi":
        styles = gt.ANCHOR_QUERY_STYLES_MULTI
        style_block = "\n".join(
            f"- {style}: {gt._ANCHOR_STYLE_DEFINITIONS.get(style, 'on-topic search query')}"
            for style in styles
        )
        inputs["n_queries"] = len(styles)
        inputs["style_block"] = style_block

    prompt_value = chain.invoke(inputs)
    return prompt_value.to_string()


# ---------------------------------------------------------------------------
# Discovery of persisted anchor payloads
# ---------------------------------------------------------------------------


def _find_anchor_dirs(root: Path) -> dict[str, Path]:
    """Map dataset name -> ablation/anchors directory for every run on disk."""
    found: dict[str, Path] = {}
    for anchors_dir in root.glob("**/ablation/anchors"):
        if not anchors_dir.is_dir():
            continue
        dataset = anchors_dir.parent.parent.name
        # Prefer the canonical output/<ds> over output_100 duplicates.
        if dataset in found and "output_100" in str(anchors_dir):
            continue
        found[dataset] = anchors_dir
    return found


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------


@dataclass
class MethodUsage:
    method: str
    kind: str
    topics: int = 0
    input_tokens: int = 0
    output_cap_tokens: int = 0
    output_typical_tokens: int = 0


@dataclass
class DatasetUsage:
    dataset: str
    methods: list[MethodUsage] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return sum(m.topics for m in self.methods)

    @property
    def input_tokens(self) -> int:
        return sum(m.input_tokens for m in self.methods)

    @property
    def output_cap_tokens(self) -> int:
        return sum(m.output_cap_tokens for m in self.methods)

    @property
    def output_typical_tokens(self) -> int:
        return sum(m.output_typical_tokens for m in self.methods)


def measure_dataset(dataset: str, anchors_dir: Path) -> DatasetUsage:
    usage = DatasetUsage(dataset=dataset)
    for method, cfg in METHOD_CONFIG.items():
        payload_path = anchors_dir / f"{method}.json"
        if not payload_path.is_file():
            continue
        with open(payload_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        topics = payload.get("topics", [])
        kind = cfg["kind"]
        chain = _chain_for(kind)
        mu = MethodUsage(method=method, kind=kind)
        for topic in topics:
            prompt = _render_prompt(kind, chain, topic)
            mu.topics += 1
            mu.input_tokens += _ntok(prompt)
            mu.output_cap_tokens += cfg["max_tokens"]
            mu.output_typical_tokens += TYPICAL_OUTPUT_TOKENS[kind]
        usage.methods.append(mu)
    return usage


def project_dataset(dataset: str, assume_k: int, avg_input_per_call: float) -> DatasetUsage:
    """Project usage for a dataset with no run, using an assumed K per method."""
    usage = DatasetUsage(dataset=dataset)
    for method, cfg in METHOD_CONFIG.items():
        kind = cfg["kind"]
        mu = MethodUsage(method=method, kind=kind, topics=assume_k)
        mu.input_tokens = int(round(avg_input_per_call * assume_k))
        mu.output_cap_tokens = cfg["max_tokens"] * assume_k
        mu.output_typical_tokens = TYPICAL_OUTPUT_TOKENS[kind] * assume_k
        usage.methods.append(mu)
    return usage


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _cost(input_tokens: int, output_tokens: int, in_price: float, out_price: float) -> float:
    return input_tokens / 1e6 * in_price + output_tokens / 1e6 * out_price


def _fmt_usd(value: float) -> str:
    return f"${value:,.4f}"


def print_report(
    usages: list[DatasetUsage],
    in_price: float,
    out_price: float,
    label: str,
) -> None:
    print(f"\nGroq anchor-generation cost - {label}")
    print(f"Model: {gt.ANCHOR_LLM_MODEL_NAME}   Pricing: "
          f"${in_price}/1M in, ${out_price}/1M out\n")

    header = (
        f"{'dataset':<26}{'calls':>7}{'in_tok':>10}{'out(typ)':>10}"
        f"{'out(cap)':>10}{'cost(typ)':>12}{'cost(cap)':>12}"
    )
    print(header)
    print("-" * len(header))

    tot_calls = tot_in = tot_out_typ = tot_out_cap = 0
    for u in usages:
        cost_typ = _cost(u.input_tokens, u.output_typical_tokens, in_price, out_price)
        cost_cap = _cost(u.input_tokens, u.output_cap_tokens, in_price, out_price)
        print(
            f"{u.dataset:<26}{u.calls:>7}{u.input_tokens:>10}"
            f"{u.output_typical_tokens:>10}{u.output_cap_tokens:>10}"
            f"{_fmt_usd(cost_typ):>12}{_fmt_usd(cost_cap):>12}"
        )
        tot_calls += u.calls
        tot_in += u.input_tokens
        tot_out_typ += u.output_typical_tokens
        tot_out_cap += u.output_cap_tokens

    print("-" * len(header))
    cost_typ = _cost(tot_in, tot_out_typ, in_price, out_price)
    cost_cap = _cost(tot_in, tot_out_cap, in_price, out_price)
    print(
        f"{'TOTAL':<26}{tot_calls:>7}{tot_in:>10}{tot_out_typ:>10}"
        f"{tot_out_cap:>10}{_fmt_usd(cost_typ):>12}{_fmt_usd(cost_cap):>12}"
    )
    print(
        "\ncost(typ) = realistic (short queries); "
        "cost(cap) = worst case (full max_tokens on every call)."
    )
    print(
        "Retries (up to 5 on failure) can multiply call count in rare cases; "
        "these figures assume 1 successful call per topic."
    )


def _avg_input_per_call(usages: list[DatasetUsage]) -> float:
    calls = sum(u.calls for u in usages)
    toks = sum(u.input_tokens for u in usages)
    return (toks / calls) if calls else 900.0


# ---------------------------------------------------------------------------
# Live usage tracker (for exact numbers during a real pipeline run)
# ---------------------------------------------------------------------------

_LIVE_TRACKER_HELP = """\
For 100%-exact counting during a real (billable) run, register this callback
with the Groq chain in generative_threading._make_anchor_chat_groq:

    from scripts.estimate_groq_cost import GroqUsageTracker
    _TRACKER = GroqUsageTracker()
    # ChatGroq(..., callbacks=[_TRACKER])
    # then at end of run: _TRACKER.report(in_price, out_price)

It reads Groq's own token counts from each response's usage metadata, so it is
exact for both input and output (no tokenizer approximation)."""


class GroqUsageTracker:
    """LangChain callback that accumulates real Groq token usage."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    def on_llm_end(self, response, **_kwargs) -> None:  # noqa: D401
        self.calls += 1
        usage = {}
        try:
            gens = getattr(response, "generations", None) or []
            if gens and gens[0]:
                msg = getattr(gens[0][0], "message", None)
                usage = getattr(msg, "usage_metadata", None) or {}
        except Exception:
            usage = {}
        if not usage:
            llm_out = getattr(response, "llm_output", None) or {}
            usage = llm_out.get("token_usage") or llm_out.get("usage") or {}
        self.input_tokens += int(
            usage.get("input_tokens") or usage.get("prompt_tokens") or 0
        )
        self.output_tokens += int(
            usage.get("output_tokens") or usage.get("completion_tokens") or 0
        )

    def report(self, in_price: float = DEFAULT_INPUT_PRICE,
               out_price: float = DEFAULT_OUTPUT_PRICE) -> dict:
        cost = _cost(self.input_tokens, self.output_tokens, in_price, out_price)
        summary = {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(cost, 6),
        }
        print("\n[GroqUsageTracker]", json.dumps(summary))
        return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_LIVE_TRACKER_HELP,
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["report", "project"],
        default="report",
        help="report: measure real prompts from anchors files (default). "
             "project: estimate datasets that have not been run yet.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Restrict to these dataset names (default: all found for report).",
    )
    parser.add_argument("--root", default=str(_REPO_ROOT),
                        help="Repo root to scan for output*/**/ablation/anchors.")
    parser.add_argument("--assume-k", type=int, default=gt_max_k(),
                        help="Assumed topics/method for project mode (default: heuristic estimate).")
    parser.add_argument("--avg-input-per-call", type=float, default=None,
                        help="Override avg input tokens/call for project mode "
                             "(default: derived from measured runs, else 900).")
    parser.add_argument("--input-price", type=float, default=DEFAULT_INPUT_PRICE)
    parser.add_argument("--output-price", type=float, default=DEFAULT_OUTPUT_PRICE)
    parser.add_argument("--json", dest="json_out", default=None,
                        help="Optional path to write the report as JSON.")
    return parser


def gt_max_k() -> int:
    # Default per-method topic count assumed for cost projection only. K is now
    # discovered dynamically per dataset, so this is a coarse estimate.
    return 20


def _usage_to_dict(u: DatasetUsage, in_price: float, out_price: float) -> dict:
    return {
        "dataset": u.dataset,
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens_typical": u.output_typical_tokens,
        "output_tokens_cap": u.output_cap_tokens,
        "cost_typical_usd": round(_cost(u.input_tokens, u.output_typical_tokens, in_price, out_price), 6),
        "cost_cap_usd": round(_cost(u.input_tokens, u.output_cap_tokens, in_price, out_price), 6),
        "methods": [
            {
                "method": m.method,
                "topics": m.topics,
                "input_tokens": m.input_tokens,
                "output_tokens_typical": m.output_typical_tokens,
                "output_tokens_cap": m.output_cap_tokens,
            }
            for m in u.methods
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _install_prompt_only_patch()

    root = Path(args.root)
    found = _find_anchor_dirs(root)

    if args.mode == "report":
        datasets = args.datasets or sorted(found)
        usages: list[DatasetUsage] = []
        missing: list[str] = []
        for ds in datasets:
            if ds not in found:
                missing.append(ds)
                continue
            usages.append(measure_dataset(ds, found[ds]))
        if not usages:
            print("No datasets with anchors files found under", root)
            if missing:
                print("Requested but missing:", ", ".join(missing))
            print("Tip: use 'project' mode to estimate datasets not yet run.")
            return 1
        print_report(usages, args.input_price, args.output_price, "measured from anchors files")
        if missing:
            print("\nNot found on disk (use project mode):", ", ".join(missing))
    else:  # project
        if not args.datasets:
            print("project mode requires --datasets")
            return 2
        avg = args.avg_input_per_call
        if avg is None:
            measured = [measure_dataset(ds, found[ds]) for ds in found]
            avg = _avg_input_per_call(measured)
        usages = [project_dataset(ds, args.assume_k, avg) for ds in args.datasets]
        print_report(
            usages, args.input_price, args.output_price,
            f"projected (assume_k={args.assume_k}, avg_input/call={avg:.0f})",
        )

    if args.json_out:
        out = {
            "model": gt.ANCHOR_LLM_MODEL_NAME,
            "input_price_per_1m": args.input_price,
            "output_price_per_1m": args.output_price,
            "datasets": [_usage_to_dict(u, args.input_price, args.output_price) for u in usages],
        }
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("\nWrote JSON report to", args.json_out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
