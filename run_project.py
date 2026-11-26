"""Entry point for running the project.

The pipeline chunks documents, writes anchor queries, indexes them in a local
Qdrant store, and evaluates four search modes. Chunking itself does not call a
language model. The method called semantic in the report is stored under the
historical code id ``llm_boundary``: cosine similarity between the sentence
embedding and a context vector, with a threshold of 0.55. A language model
(Qwen through Groq) is called only afterwards, to write one anchor query per topic.

Examples
--------
A short SciFact check::

    python run_project.py --dataset scifact --limit 15 --sample-size 20 --methods fixed_token llm_boundary

A full run on one dataset (the dataset is downloaded automatically)::

    python run_project.py --dataset scifact

The report portal, after ``output/<dataset>/comparison_report.json`` exists::

    python run_project.py --dashboard

QASPER, after the dev file has been downloaded (see the README)::

    python run_project.py --qasper --data data/qasper-dev-v0.3.json --n-papers 5 --out-dir output_experiments/qasper_quick

With no arguments this help text is printed and no run starts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HELP = """\
Final project: semantic chunking, anchor queries, and retrieval under a token budget.

The semantic method is named llm_boundary in the code (a historical id). Chunking does not call a language model.

Setup
  python -m venv .venv
  .venv\\Scripts\\activate
  pip install -r requirements.txt
  copy .env.example .env
  Then paste GROQ_API_KEY from https://console.groq.com/keys

Short check
  python run_project.py --dataset scifact --limit 15 --sample-size 20 --methods fixed_token llm_boundary

Full run (one of: scifact, fiqa, hotpotqa, topiocqa)
  python run_project.py --dataset scifact

Report portal
  python run_project.py --dashboard

QASPER
  python run_project.py --qasper --data data/qasper-dev-v0.3.json --n-papers 5

Dataset links and the method descriptions are in README.md.
Any other flag is forwarded to src.pipeline.run_comparison (for example --skip-indexing).
"""


def main() -> int:
    """Dispatch to the ablation pipeline, the report portal, or the QASPER runner."""
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help", "help"}:
        print(HELP)
        return 0

    if args[0] == "--dashboard":
        # The portal reads output/<dataset>/comparison_report.json. It does not recompute scores.
        app = ROOT / "tools" / "ablation_dashboard" / "app.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)], cwd=ROOT)

    if args[0] == "--qasper":
        # QASPER is within-paper evidence coverage, not the BEIR document-hit pipeline.
        script = ROOT / "scripts" / "experiment_qasper.py"
        return subprocess.call([sys.executable, str(script), *args[1:]], cwd=ROOT)

    # Default path: chunk, enrich, index, evaluate. Datasets download on first use.
    return subprocess.call(
        [sys.executable, "-m", "src.pipeline.run_comparison", *args],
        cwd=ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())
