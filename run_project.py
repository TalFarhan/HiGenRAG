"""נקודת הכניסה להרצת הפרויקט.

הצינור חותך מסמכים, כותב שאילתות עוגן, מאנדקס ב-Qdrant מקומי, ומעריך ארבעה מצבי חיפוש.
חיתוך הטקסט עצמו אינו קורא למודל שפה. השיטה שהדוח קורא לה semantic שמורה בקוד
במזהה ההיסטורי ``llm_boundary``: קוסינוס בין אמבדינג המשפט לווקטור ההקשר, סף 0.55.
מודל שפה (Qwen דרך Groq) נקרא רק אחר כך, כדי לכתוב שאילתת עוגן לנושא.

דוגמאות
--------
ריצת בדיקה קצרה על SciFact::

    python run_project.py --dataset scifact --limit 15 --sample-size 20 --methods fixed_token llm_boundary

ריצה מלאה על מאגר אחד (מוריד את המאגר בעצמו)::

    python run_project.py --dataset scifact

פורטל הדוחות, אחרי שנוצרו ``output/<dataset>/comparison_report.json``::

    python run_project.py --dashboard

QASPER, אחרי הורדת קובץ ה-dev (ראו README)::

    python run_project.py --qasper --data data/qasper-dev-v0.3.json --n-papers 5 --out-dir output_experiments/qasper_quick

בלי ארגומנטים מודפסת עזרה זו, ולא מתחילה ריצה.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HELP = """\
הרצת פרויקט הגמר: חיתוך סמנטי, עוגנים, ואחזור בתקציב טוקנים.

השיטה semantic בקוד נקראת llm_boundary (שם היסטורי). אין מודל שפה בחיתוך.

התקנה
  python -m venv .venv
  .venv\\Scripts\\activate
  pip install -r requirements.txt
  copy .env.example .env
  ואז להדביק GROQ_API_KEY מ-https://console.groq.com/keys

ריצת בדיקה
  python run_project.py --dataset scifact --limit 15 --sample-size 20 --methods fixed_token llm_boundary

ריצה מלאה (אחד מ: scifact, fiqa, hotpotqa, topiocqa)
  python run_project.py --dataset scifact

פורטל הדוחות
  python run_project.py --dashboard

QASPER
  python run_project.py --qasper --data data/qasper-dev-v0.3.json --n-papers 5

קישורי המאגרים והסבר השיטות נמצאים ב-README.md.
כל דגל אחר מועבר אל src.pipeline.run_comparison (למשל --skip-indexing).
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
