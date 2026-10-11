"""Compare every eval cell of a checkpoint on a common claim prefix.

Used when the remaining cells of a large dataset were evaluated with
``run_comparison --max-claims-per-cell N``: all cells (full or capped) are
cut to the same first N claims so the paired tests stay valid.

    python scripts/subset_eval_report.py --dataset hotpotqa --n 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_quick_fixes import _paired_tests

BASELINE = "fixed_token"
PAIRS = [
    ("multi", "multi_forced"),
    ("local_multi", "local_multi_forced"),
    ("multi", "local_multi"),
    ("multi_forced", "local_multi_forced"),
    ("multi", "entities"),
]


def _short_name(collection: str, dataset: str) -> str:
    return collection.removeprefix(f"{dataset}_").removeprefix("enriched_chunks_")


def load_cells(checkpoint: Path, dataset: str, n: int) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    cells: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    prefix_ids: list[str] | None = None
    for cell in data.get("completed") or []:
        rows = cell["detailed_results"]
        if len(rows) < n:
            print(f"skip {cell['collection']} / {cell['requested_mode']}: only {len(rows)} claims")
            continue
        rows = rows[:n]
        ids = [str(r["claim_id"]) for r in rows]
        if prefix_ids is None:
            prefix_ids = ids
        elif ids != prefix_ids:
            raise ValueError(f"Claim order differs for {cell['collection']} / {cell['requested_mode']}")
        hit = np.array([bool(r["is_hit"]) for r in rows])
        rr = np.array([1.0 / r["hit_rank"] if r["is_hit"] and r.get("hit_rank") else 0.0 for r in rows])
        key = (_short_name(cell["collection"], dataset), cell["requested_mode"])
        cells[key] = {"hit": hit, "rr": rr, "n_full": len(cell["detailed_results"])}
    return cells


def build_report(cells: dict, n: int) -> dict:
    methods = list(dict.fromkeys(m for m, _ in cells))
    modes = list(dict.fromkeys(mode for _, mode in cells))
    metrics = {
        f"{m}/{mode}": {
            "hit_at_3": float(c["hit"].mean()),
            "mrr": float(c["rr"].mean()),
            "n_full": int(c["n_full"]),
        }
        for (m, mode), c in cells.items()
    }
    comparisons = []
    pairs = [(BASELINE, m) for m in methods if m != BASELINE] + PAIRS
    for a, b in pairs:
        for mode in modes:
            if (a, mode) not in cells or (b, mode) not in cells:
                continue
            ca, cb = cells[(a, mode)], cells[(b, mode)]
            t = _paired_tests(ca["rr"], cb["rr"], ca["hit"], cb["hit"])
            t["delta_hit"] = float(cb["hit"].mean() - ca["hit"].mean())
            comparisons.append({"a": a, "b": b, "mode": mode, **t})
    return {"n_claims": n, "methods": methods, "modes": modes, "metrics": metrics, "comparisons": comparisons}


def render_markdown(report: dict, dataset: str) -> str:
    n = report["n_claims"]
    lines = [
        f"# {dataset}: all eval cells on the first {n} claims",
        "",
        f"- every cell is cut to the same first {n} claims of the checkpoint claim order",
        "- `n_full` = claims the cell was originally evaluated on",
        "- tests: paired randomization on reciprocal rank, McNemar on Hit@3; `*` = p < 0.05",
        "",
        "## Hit@3 / MRR",
        "",
        "| method | " + " | ".join(report["modes"]) + " | n_full |",
        "|---|" + "---|" * (len(report["modes"]) + 1),
    ]
    for m in report["methods"]:
        vals, n_full = [], ""
        for mode in report["modes"]:
            cell = report["metrics"].get(f"{m}/{mode}")
            vals.append(f"{cell['hit_at_3']:.3f} / {cell['mrr']:.3f}" if cell else "-")
            n_full = n_full or (str(cell["n_full"]) if cell else "")
        lines.append(f"| `{m}` | " + " | ".join(vals) + f" | {n_full} |")
    lines += [
        "",
        "## Paired comparisons (b - a)",
        "",
        "| a | b | mode | dHit@3 | p McNemar | dMRR | 95% CI | p rand |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in report["comparisons"]:
        star_h = "*" if c["p_mcnemar"] < 0.05 else ""
        star_m = "*" if c["p_randomization"] < 0.05 else ""
        lines.append(
            f"| `{c['a']}` | `{c['b']}` | {c['mode']} | {c['delta_hit']:+.3f}{star_h} | {c['p_mcnemar']:.4f} "
            f"| {c['delta_mrr']:+.3f}{star_m} | [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['p_randomization']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--checkpoint", default=None, help="default: output/<dataset>/eval_checkpoint.json")
    parser.add_argument("--out-dir", default=None, help="default: output_experiments/<dataset>_subset<n>")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint or f"output/{args.dataset}/eval_checkpoint.json")
    out_dir = Path(args.out_dir or f"output_experiments/{args.dataset}_subset{args.n}")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = build_report(load_cells(checkpoint, args.dataset, args.n), args.n)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(render_markdown(report, args.dataset), encoding="utf-8")
    print(f"{len(report['metrics'])} cells -> {out_dir / 'results.md'}")


if __name__ == "__main__":
    main()
