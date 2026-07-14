# מתודולוגיה: ארכיטקטורה

מסמך זה משקף את המימוש הנוכחי ב־`src/`: זרימת מחקר ה־ablation (`run_comparison.py`), שלוש שיטות חלוקה, שכבת העשרה משותפת (`enrichment_layer.py`), אינדוקס (`indexer.py`) והערכה (`evaluation_framework.py`). מודולים ישנים כמו `granular_topic_modeler.py` נשארו לתאימות לאחור בלבד.

---

## זרימת Ablation (3×3) — `run_comparison.py`

האורקסטרטור `run_comparison.py` מריץ את כל השלבים end-to-end ומייצר דוח השוואה תחת `output/<dataset>/`:

| שלב | מודול | פלט |
|-----|--------|-----|
| 1. חלוקה | `fixed_token_chunker`, `llm_chunker`, `semantic_chunker` | `ablation/raw_chunks/{method}.json` |
| 2. העשרה | `enrichment_layer.enrich_chunk_set` | `ablation/enriched_chunks/{method}.json`, `ablation/anchors/{method}.json` |
| 3. אינדוקס | `indexer.index_chunks_to_qdrant` | אוספי Qdrant לכל שיטה (+ `_queries_only`) |
| 4. הערכה | `evaluation_framework.run_ablation_evaluation` | `comparison_report.{json,md}` |

מטריצת ההערכה כוללת עד **4 מצבי אחזור**: `dense_only`, `hybrid` (RRF על גוף הצ'אנק + `anchor_queries`/`keywords`), `queries_only` (אוסף אחים המבוסס על הטמעות שאילתות עוגן בלבד), ו־`dense_fusion` (איחוד RRF של שני חיפושים צפופים במקביל — וקטורי גוף הצ'אנק ווקטורי שאילתות העוגן, כאשר אות גוף הצ'אנק מקבל משקל מעט גבוה יותר).

כל שלב ניתן לדילוג עם `--skip-chunking`, `--skip-enrichment`, `--skip-indexing`, `--skip-evaluation` כאשר הארטיפקטים כבר קיימים בדיסק.

---

## קלט מאגר

המסמכים נטענים ממאגר BEIR דרך `ir_datasets`, עם סינון למסמכים שמופיעים ב־qrels של סט הבדיקה עם רלוונטיות חיובית (`load_corpus` / `dataset_loader`).

**`DOCUMENT_LIMIT`:** ברירת המחדל היא `None` — נטענים **כל** המסמכים שמופיעים ב־qrels חיוביים (למשל SciFact: 283 מסמכים). ניתן להגדיר מספר שלם לניסוי מהיר.

---

## שלב 1: שלוש שיטות חלוקה (מקבילות)

כל שלוש השיטות רצות על **אותו** קורפוס מסונן; החלוקה בלבד שונה. העשרת נושאים, עוגנים ו־BERTopic מתבצעת **אחר כך** באופן אחיד ב־`enrichment_layer` (ראו להלן).

### Method A — `fixed_token` (`fixed_token_chunker.py`)

חלון טוקנים קבוע (ברירת מחדל 512 טוקנים, חפיפה 10%) עם `tiktoken` (`cl100k_base`). אין החלטות סמנטיות — baseline מבני.

### Method B — `llm_boundary` (`llm_chunker.py`)

חלוקה לפי גבולות סמנטיים מקומיים (שם היסטורי; **אין** קריאות Groq בשלב החלוקה):

- **קידוד מקומי:** כל משפט מקודד ב־`sentence-transformers/all-mpnet-base-v2`.
- **וקטור הקשר (Lookback):** ממוצע מנורמל של עד `LOOKBACK_SENTENCES` משפטים אחרונים בבופר.
- **החלטת גבול:** דמיון קוסינוס בין המשפט המועמד לוקטור ההקשר; מתחת ל־`BOUNDARY_SIMILARITY_THRESHOLD` (ברירת מחדל 0.55) נסגר הבופר.
- **חסם קשיח:** `MAX_TOKENS` (512) נאכף כמו בשאר השיטות.

### Method C — `semantic_gmm` (`semantic_chunker.py`)

חלוקה הוליסטית ברמת המשפט עם GMM גלובלי (ראו §3.0). בשלב זה נוצרים צ'אנקים בלבד — **ללא** יצירת שאילתות עוגן; אותה לוגיקת GMM חוזרת בשכבת ההעשרה על משפטי הצ'אנקים.

---

## 3.0 חלוקה סמנטית הוליסטית (Global Sentence-Level Chunking)

תהליך החלוקה ב־`semantic_gmm` מתבצע ברמת המשפט הבודד, גלובלית על פני כל המאגר.

**הטמעה:** כל המסמכים נפצלים למשפטים לפי סדר קריאה פיזי. כותרת המסמך (אם קיימת) מוצמדת לגוף (`title` + `\n\n` + `text`). **משפטים מוטמעים כטקסט גולמי בלבד** — אין קידומת `[Doc: <id>]`; שיוך למסמך נשמר במטא־דאטה (`doc_ids` בצ'אנק). מודל ההטמעה: `sentence-transformers/all-mpnet-base-v2` (768 ממדים).

**הפחתת ממד (PCA לפני GMM):** לפני התאמת ה־GMM, וקטורי המשפטים עוברים **PCA** ל־`GMM_PCA_N_COMPONENTS = 15` ממדים (`reduce_embeddings_for_gmm`). חיפוש BIC והתאמת GMM רצים על המרחב המופחת.

**מידול נושאי גלובלי:** **Gaussian Mixture Model (GMM)** יחיד, `covariance_type='diag'`, על המשפטים המופחתים. לכל משפט מתקבלת תווית נושא גלובלית.

**אופטימיזציה של K (BIC):** K נבחר בטווח `[MIN_GLOBAL_K, min(MAX_GLOBAL_TOPICS, n)]` (ברירת מחדל 3–20) לפי **BIC** הנמוך ביותר.

**אריזה פיזית־סמנטית:** מעבר סדרתי על משפטי כל מסמך; **נקודת שבירה** כאשר נושא ה־GMM של המשפט הנכנס **אינו תואם את נושא הרוב** בבופר. חריגה מ־`MAX_TOKENS` (512) סוגרת בופר; משפט בודד חורג מפולח גס לפי מילים. `MIN_TOKENS` קיים ב־API אך **אינו נאכף** באריזה.

**פלט נלווה (בהרצה עצמאית של `semantic_chunker`):** `global_topic_anchors.json` עם משפטי ליבה לכל אשכול — מרכז גיאומטרי כ**ממוצע וקטורי** של הטמעות המשפטים (768-d), ליבה לפי **דמיון קוסינוס** למרכז (לא `means_` של ה־GMM).

---

## שלב 2: שכבת העשרה — `enrichment_layer.py`

`enrich_chunk_set` מיישמת את אותה לוגיקת נושאים + עוגנים + BERTopic על **כל** רשימת צ'אנקים (לא משנה איך נוצרו):

1. פיצול טקסט כל צ'אנק למשפטים והטמעה (טקסט גולמי).
2. **PCA** → **BIC** → **GMM** גלובלי על משפטי כל הצ'אנקים.
3. `topic_id` לכל צ'אנק לפי **רוב הצבעות** משפטים.
4. `collect_core_sentences_per_topic` — משפטי ליבה לאשכול.
5. יצירת **שאילתת עוגן אחת לכל נושא** דרך `generative_threading.generate_global_anchor_queries` (Groq; ראו §3.1).
6. `associate_queries_to_chunks` — **baseline** שיוך לפי `topic_id` (כל צ'אנק מקבל את עוגן הנושא שלו) + Flexible Top-K לקישורים חוצי-נושא; התוצאה נשמרת ב־**`anchor_queries`** (רשימת מחרוזות לכל צ'אנק).
7. **`enrich_chunks_with_bertopic`** (`semantic_chunker`) — BERTopic **מונחה**: `y` = `topic_id` מה־GMM; רק c-TF-IDF למילות `keywords` (ללא UMAP/HDBSCAN).

> **Legacy:** `granular_topic_modeler.py` (Task 2) הוחלף. BERTopic המונחה מופעל דרך `semantic_chunker.enrich_chunks_with_bertopic`, שנקרא משכבת ההעשרה. `generative_threading.py` עדיין מספק את לוגיקת העוגנים והשיוך; ניתן להריץו כסקריפט עצמאי על `enriched_chunks.json` ישן.

---

## 3.1 תפירה גנרטיבית גלובלית (Global Anchor Queries)

המערכת מגשרת בין שפת המסמך לשפת שאילתה, **ברמת נושא־העל הגלובלי**:

**חילוץ משפטי ליבה:** לכל אשכול גלובלי — המשפטים הקרובים ביותר לממוצע הווקטורי של האשכול (מתוך `topics_payload` / `global_topic_anchors.json`).

**מיפוי 1:1 (Anchor Query Mapping):** מודל שפה דרך **LangChain + ChatGroq** (`qwen/qwen3-32b`, `max_tokens=256`, `temperature=0.35`). הפרומפט כולל `/no_think`; התשובה עוברת ניקוי CoT ב־`anchor_query_utils.clean_anchor_query`. **בדיוק K** שאילתות עוגן (אחת לנושא GMM). כשל אתחול → שאילתות mock דטרמיניסטיות.

---

## 3.2 שיוך שאילתות רב־מקטעי (Cross-Chunk Association)

שאילתות העוגן הגלובליות מעוגנות חזרה לצ'אנקים:

**שיוך בסיס לפי topic_id:** כל צ'אנק מקבל **תמיד** את שאילתת העוגן של נושא ה־GMM שלו (`topic_id`), ללא תלות בסף קוסינוס. זה מבטיח כיסוי מלא לעוגן הנושאי המרכזי.

**מטריצת דמיון (תוספת):** דמיון קוסינוס בין הטמעת כל שאילתת עוגן להטמעת טקסט הצ'אנק (אותו מודל) — לשיוך צ'אנקים נוספים חוצי-נושא.

**Flexible Top-K:** עד **`BASE_K`** צ'אנקים (ברירת מחדל 3); הרחבה סדרתית כל עוד הציון הבא לפחות **`SIMILARITY_TOLERANCE`** מתחת לציון במקום ה־K (SciFact: 0.05; open-domain: 0.06); סינון מתחת לסף מינימלי — SciFact **0.45**; TopiOCQA ודומים — סף אדפטיבי (רצפה 0.28).

**שדה בפלט:** השאילתות המשויכות נשמרות ב־**`anchor_queries`** (רשימת מחרוזות). `indexer.py` תומך גם ב־**`synthetic_queries`** (פורמט ישן עם `typology: "anchor"`) לתאימות לאחור.

---

## שלב 3: אינדוקס — `indexer.py`

צ'אנקים מועשרים נטענים ל־Qdrant (נתיב DB: `output/<dataset>/qdrant_db/`). לכל שיטה נוצרים:

- אוסף ראשי — וקטור על גוף הצ'אנק (`text`).
- אוסף `_queries_only` — נקודות מהטמעות `anchor_queries` בלבד (למצב `queries_only`).

שדות payload כוללים בין השאר: `text`, `topic_id`, `keywords`, `anchor_queries`. מצב `hybrid` משלב דירוג צפוף עם `MatchText` על `anchor_queries`/`keywords` (RRF).

---

## שלב 4: הערכה — `evaluation_framework.py`

`run_ablation_evaluation` מריץ את מטריצת 3×3, מחשב MRR / Recall@k / nDCG@k (לפי הגדרות המאגר), וכותב `comparison_report.json` ו־`comparison_report.md`. `src/plot_ablation_results.py` מייצר גרפים מתוך תוצאות ה־ablation ב־`output/<dataset>/figures/`.

---

## סיכום זרימה (נוכחי)

```
run_comparison.py
  ├─ load_corpus (DOCUMENT_LIMIT=None)
  ├─ chunking ×3  →  raw_chunks/{fixed_token,llm_boundary,semantic_gmm}.json
  ├─ enrich_chunk_set ×3  →  enriched_chunks/*.json + anchors/*.json
  ├─ index_chunks_to_qdrant ×3 (+ queries_only siblings)
  └─ run_ablation_evaluation  →  comparison_report.{json,md}
```

**זרימה ישנה (deprecated):** `semantic_chunker` → `granular_topic_modeler` → `generative_threading` → `threaded_chunks.json`

---

## English summary

- **Corpus:** BEIR via `ir_datasets`; positive qrels only; `DOCUMENT_LIMIT=None` loads all evidence docs (e.g. 283 for SciFact).
- **Chunking (parallel):** `fixed_token` (512-token windows); `llm_boundary` (local mpnet + lookback cosine, threshold 0.55); `semantic_gmm` (global sentence GMM + majority-topic buffers, max 512 tokens).
- **Embedding:** plain sentence text (title inlined); **no** `[Doc: id]` prefix; `all-mpnet-base-v2` (768-d).
- **GMM:** PCA to **15** components (`GMM_PCA_N_COMPONENTS`), then single global `diag` GMM; **K** from **BIC** in `[MIN_GLOBAL_K, min(MAX_GLOBAL_TOPICS, n)]`.
- **Enrichment (`enrichment_layer`):** same PCA→BIC→GMM on chunk sentences → core sentences → Groq anchors (`qwen/qwen3-32b`) → topic-id baseline + flexible top‑K → **`anchor_queries`** → guided BERTopic keywords (`enrich_chunks_with_bertopic`; not `granular_topic_modeler`).
- **Index / eval:** Qdrant per method; modes `dense_only` / `hybrid` / `queries_only` / `dense_fusion` (dual dense search over chunk-body + anchor-query indexes fused with weighted RRF); `comparison_report` + optional plots.
- **Legacy:** `granular_topic_modeler.py`; standalone `generative_threading` pipeline; `synthetic_queries` still readable in `indexer.py`.
