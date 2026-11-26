# חיתוך סמנטי ושאילתות עוגן לאחזור

פרויקט גמר. המערכת חותכת מסמכים ליחידות חיפוש, כותבת שאילתת עוגן לכל נושא, ומודדת אם החיתוך והעוגן משפרים שליפה מעבר לחלון טוקנים קבוע ומעבר לאמבדינג של גוף הקטע.

הקוד כאן הוא הצינור שרץ. תוצאות הריצה נכתבות אל `output/` ואינן חלק מהמאגר.

## שמות השיטות

בדוח השיטה המקומית נקראת **semantic**. בקוד המזהה שלה הוא `llm_boundary`. זה שם שנשאר מגרסה ישנה. במה שנמדד אין קריאת מודל שפה בחיתוך: משפט פותח קטע חדש כשהקוסינוס שלו מול ממוצע ארבעת המשפטים האחרונים יורד מתחת ל-0.55, ובתקרה של 512 טוקנים. מודל שפה נכנס רק בכתיבת שאילתות העוגן, אחרי שהקטע כבר נחתך.

| שם בדוח | מזהה בקוד | מה רץ |
|---|---|---|
| fixed window | `fixed_token` | חלון של 512 טוקנים עם חפיפה של 10% |
| semantic | `llm_boundary` | גבול לפי ירידת קוסינוס מתחת ל-0.55 |
| GMM global | `semantic_gmm_multi` | תערובת גאוסיאנית על כל הקורפוס, ואריזה של רצף משפטים מאותו נושא |
| GMM local | `semantic_gmm_local_multi` | אותה תערובת, מותאמת לכל מסמך בנפרד |
| random, same size | `random_like_gmm` | אותם אורכי קטע, סדר האורכים מעורבב בתוך המסמך |

`forced` אינו משנה את הגבול. הוא נותן לכל קטע את שאילתת נושא הרוב שלו.

## התקנה

נדרש Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

בקובץ `.env` שמים מפתח מ-[Groq](https://console.groq.com/keys):

```text
GROQ_API_KEY=...
```

המפתח נדרש לכתיבת העוגנים (`qwen/qwen3.6-27b`). החיתוך עצמו רץ מקומית עם [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). המודל יורד אוטומטית בהרצה הראשונה.

## הרצה

הסקריפט `run_project.py` הוא נקודת הכניסה. הוא מוריד את המאגר, חותך, מעשיר, מאנדקס ב-Qdrant מקומי, וכותב דוח.

ריצת בדיקה, על מעט מסמכים ומעט שאלות:

```bash
python run_project.py --dataset scifact --limit 15 --sample-size 20 --methods fixed_token llm_boundary
```

ריצה מלאה על מאגר אחד. בלי `--limit` נטענים כל מסמכי הראיה.

```bash
python run_project.py --dataset scifact
python run_project.py --dataset fiqa
python run_project.py --dataset hotpotqa
python run_project.py --dataset topiocqa
```

הדוח נכתב אל `output/<dataset>/comparison_report.json` ואל `comparison_report.md`. פורטל הדוחות קורא את ה-JSON:

```bash
python run_project.py --dashboard
```

בדיקות היחידה:

```bash
pip install pytest
python -m pytest tests
```

## מה כל שלב עושה

1. **טעינה.** נשמרים רק מסמכים עם רלוונטיות חיובית ב-qrels.
2. **חיתוך.** `fixed_token`, `llm_boundary` (semantic), ו-GMM גלובלי או מקומי.
3. **העשרה.** GMM על אמבדינג המשפטים, מילות מפתח ב-c-TF-IDF, ושאילתת עוגן ש-Qwen כותב למרכז הנושא.
4. **אינדוקס.** אוסף Qdrant לגוף הקטע, ואוסף אח לווקטורי העוגן.
5. **הערכה.** ארבעה מצבים על אותם קטעים:
   - `dense_only` — קוסינוס על הגוף
   - `hybrid` — קוסינוס על הגוף במשקל 0.85, והתאמת מילים על העוגנים ועל מילות המפתח במשקל 0.15
   - `queries_only` — קוסינוס על טקסט העוגן בלבד
   - `dense_fusion` — שני חיפושי קוסינוס, גוף ועוגן, ב-RRF במשקל 0.6 ו-0.4

## מאגרים

הצינור הראשי מוריד את המאגר בעצמו דרך `ir_datasets` או Hugging Face. אין צורך להניח קבצים ידנית, חוץ מ-QASPER.

| מאגר | מה נמדד | קישור פעיל | איך הקוד טוען |
|---|---|---|---|
| SciFact | פגיעה במסמך, 300 טענות | [ir_datasets: beir/scifact](https://ir-datasets.com/beir.html#beir/scifact), [המאגר](https://github.com/allenai/scifact) | `ir_datasets`, מזהה `beir/scifact/test` |
| FiQA | פגיעה במסמך, 648 שאלות | [ir_datasets: beir/fiqa](https://ir-datasets.com/beir.html#beir/fiqa), [BEIR](https://github.com/beir-cellar/beir) | `ir_datasets`, מזהה `beir/fiqa/test` |
| HotpotQA | Hit@3, 500 השאלות הראשונות בדוח | [ir_datasets: beir/hotpotqa](https://ir-datasets.com/beir.html#beir/hotpotqa), [האתר](https://hotpotqa.github.io/) | `ir_datasets`, מזהה `beir/hotpotqa/test` |
| TopiOCQA | פגיעה בקטע, 2,514 שאלות | [mteb/TopiOCQA](https://huggingface.co/datasets/mteb/TopiOCQA), [פסקאות הזהב ב-Zenodo](https://zenodo.org/records/6151011), [המאגר](https://github.com/McGill-NLP/topiocqa) | qrels מ-Hugging Face, טקסט הפסקאות מ-Zenodo |
| QASPER | כיסוי פסקת ראיה, dev | [העמוד הרשמי](https://allenai.org/data/qasper), [הקוד](https://github.com/allenai/qasper), [ארכיון train+dev](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) | קובץ JSON מקומי מתוך הארכיון, ראו למטה |

המקודד: [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2).

### QASPER

QASPER אינו חלק מ-BEIR. מורידים את קובץ ה-dev ושמים אותו תחת `data/`:

```bash
mkdir data
curl -L -o data/qasper-train-dev-v0.3.tgz https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
tar -xzf data/qasper-train-dev-v0.3.tgz -C data
python run_project.py --qasper --data data/qasper-dev-v0.3.json --n-papers 5 --out-dir output_experiments/qasper_quick
```

`--n-papers 5` הוא מדגם לבדיקה. הריצה שמופיעה בדוח משתמשת במדגם גדול יותר (`--n-papers 60` הוא ברירת המחדל של הסקריפט, והריצה המלאה היא בלי תקרת מאמרים). כל שאלה מדורגת רק מול קטעי המאמר שלה. הציון המרכזי הוא `para_hit`: 1 אם פסקת ראיה אחת לפחות מכוסה ב-50 אחוז.

בקרת האורך האקראית נמצאת ב-`scripts/experiment_qasper.py` (`build_random_control`) וב-`scripts/experiment_size_controls.py` עבור SciFact ו-FiQA. היא מעתיקה את מספר המשפטים בכל קטע של ה-GMM ומערבבת רק את סדר האורכים בתוך המסמך, עם seed 42.

## מבנה

```text
run_project.py                 נקודת הכניסה
src/data/dataset_loader.py     טעינת BEIR ו-TopiOCQA
src/chunking/                  fixed_token, semantic (llm_chunker.py), GMM
src/enrichment/                נושאים, מילות מפתח, שאילתות עוגן
src/indexing/                  Qdrant
src/evaluation/                ארבעת מצבי החיפוש והדוח
src/pipeline/run_comparison.py הצינור המלא
scripts/                       QASPER, תקציב טוקנים, בקרת אורך
tools/ablation_dashboard/      פורטל הדוחות
tests/                         בדיקות
```

`output/` נוצר בזמן הריצה ואינו עולה לגיט: קטעים, אינדקס Qdrant, ו-`comparison_report.json`.
