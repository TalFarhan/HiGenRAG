# מתודולוגיה: ארכיטקטורה

מסמך זה משקף את המימוש הנוכחי ב־`src/`: זרימת מחקר ה־ablation (`src.pipeline.run_comparison`), שלוש שיטות חלוקה, שכבת העשרה משותפת (`src.enrichment.enrichment_layer`), אינדוקס (`src.indexing.indexer`) והערכה (`src.evaluation.evaluation_framework`). מודולים ישנים נמצאים ב־`src/legacy/` לתאימות לאחור בלבד.

```text
src/
  data/          dataset_loader, dataset_paths
  chunking/      fixed_token_chunker, llm_chunker, semantic_chunker
  enrichment/    enrichment_layer, generative_threading, anchor_query_utils
  indexing/      indexer
  evaluation/    evaluation_framework, plot_ablation_results, chunk_intrinsic_eval
  pipeline/      run_comparison
  legacy/        granular_topic_modeler, sentence_window_chunker,
                 vector_store_manager, retrieval_engine, baseline_pipeline
```

הרצה: `python -m src.pipeline.run_comparison`

---

## זרימת Ablation (3×3) — `src.pipeline.run_comparison`

האורקסטרטור `src.pipeline.run_comparison` מריץ את כל השלבים end-to-end ומייצר דוח השוואה תחת `output/<dataset>/`:

| שלב | מודול | פלט |
|-----|--------|-----|
| 1. חלוקה | `src.chunking.fixed_token_chunker`, `src.chunking.llm_chunker`, `src.chunking.semantic_chunker` | `ablation/raw_chunks/{method}.json` |
| 2. העשרה | `src.enrichment.enrichment_layer.enrich_chunk_set` | `ablation/enriched_chunks/{method}.json`, `ablation/anchors/{method}.json` |
| 3. אינדוקס | `src.indexing.indexer.index_chunks_to_qdrant` | אוספי Qdrant לכל שיטה (+ `_queries_only`) |
| 4. הערכה | `src.evaluation.evaluation_framework.run_ablation_evaluation` | `comparison_report.{json,md}` |

מטריצת ההערכה כוללת עד **4 מצבי אחזור**: `dense_only`, `hybrid` (RRF על גוף הצ'אנק + `anchor_queries`/`keywords`), `queries_only` (אוסף אחים המבוסס על הטמעות שאילתות עוגן בלבד), ו־`dense_fusion` (איחוד RRF של שני חיפושים צפופים במקביל — וקטורי גוף הצ'אנק ווקטורי שאילתות העוגן, כאשר אות גוף הצ'אנק מקבל משקל מעט גבוה יותר).

כל שלב ניתן לדילוג עם `--skip-chunking`, `--skip-enrichment`, `--skip-indexing`, `--skip-evaluation` כאשר הארטיפקטים כבר קיימים בדיסק.

---

## קלט מאגר

המסמכים נטענים ממאגר BEIR דרך `ir_datasets`, עם סינון למסמכים שמופיעים ב־qrels של סט הבדיקה עם רלוונטיות חיובית (`load_corpus` / `dataset_loader`).

**`DOCUMENT_LIMIT`:** ברירת המחדל היא `None` — נטענים **כל** המסמכים שמופיעים ב־qrels חיוביים (למשל SciFact: 283 מסמכים). ניתן להגדיר מספר שלם לניסוי מהיר.

---

## שלב 1: שלוש שיטות חלוקה (מקבילות)

כל שלוש השיטות רצות על **אותו** קורפוס מסונן; החלוקה בלבד שונה. העשרת נושאים, עוגנים ו־BERTopic מתבצעת **אחר כך** באופן אחיד ב־`enrichment_layer` (ראו להלן).

### Method A — `fixed_token` (`src/chunking/fixed_token_chunker.py`)

חלון טוקנים קבוע (ברירת מחדל 512 טוקנים, חפיפה 10%) עם `tiktoken` (`cl100k_base`). אין החלטות סמנטיות — baseline מבני.

### Method B — `llm_boundary` (`src/chunking/llm_chunker.py`)

חלוקה לפי גבולות סמנטיים מקומיים (שם היסטורי; **אין** קריאות Groq בשלב החלוקה):

- **קידוד מקומי:** כל משפט מקודד ב־`sentence-transformers/all-mpnet-base-v2`.
- **וקטור הקשר (Lookback):** ממוצע מנורמל של עד `LOOKBACK_SENTENCES` משפטים אחרונים בבופר.
- **החלטת גבול:** דמיון קוסינוס בין המשפט המועמד לוקטור ההקשר; מתחת ל־`BOUNDARY_SIMILARITY_THRESHOLD` (ברירת מחדל 0.55) נסגר הבופר.
- **חסם קשיח:** `MAX_TOKENS` (512) נאכף כמו בשאר השיטות.

### Method C — semantic GMM chunkers (`src/chunking/semantic_chunker.py`)

חלוקה הוליסטית ברמת המשפט עם GMM (ראו §3.0). שני חתכי בסיס:

- **Global GMM** (`chunk_semantic_gmm`) — GMM גלובלי יחיד על כל משפטי המאגר. ארטיפקט הצ'אנקים הגולמי נשמר תחת המפתח `semantic_gmm_multi`.
- **Local / per-document GMM** (`chunk_semantic_gmm_local`) — GMM עצמאי לכל מסמך; משנה **גבולות צ'אנק בלבד**. ארטיפקט הצ'אנקים הגולמי נשמר תחת המפתח `semantic_gmm_local_multi`.

בשלב זה נוצרים צ'אנקים בלבד — **ללא** יצירת שאילתות עוגן; לוגיקת ה־GMM חוזרת בשכבת ההעשרה על משפטי הצ'אנקים.

---

## מטריצת השיטות הפעילות (7 שיטות בלבד)

המערכת מריצה **בדיוק 7 שיטות פעילות**. כל וריאנטי ה־GMM הרב־שאילתיים גוזרים N=3 שאילתות עוגן לכל נושא מ־`ANCHOR_QUERY_STYLES_MULTI`. וריאנטי ה־`forced` מבטיחים כיסוי עוגן־נושא של 100% (`force_topic_anchors=True`) והם משתמשים מחדש בצ'אנקים הגולמיים של הווריאנט הסלקטיבי המקביל (ללא חישוב GMM חוזר). ב־`local` ה־GMM הפר־מסמכי משפיע על **גבולות הצ'אנק בלבד**; יצירת העוגנים והשיוך נשארים גלובליים.

| # | שיטה | חלוקה | חתך גולמי (raw key) | אנקורים | N | forced |
|---|------|--------|---------------------|---------|---|--------|
| 1 | `fixed_token` | חלון טוקנים קבוע | `fixed_token` | style | 1 | No |
| 2 | `llm_boundary` | גבול סמנטי מקומי | `llm_boundary` | style | 1 | No |
| 3 | `semantic_gmm_multi` | Global GMM | `semantic_gmm_multi` | style | 3 | No |
| 4 | `semantic_gmm_multi_forced` | Global GMM | `semantic_gmm_multi` | style | 3 | Yes |
| 5 | `semantic_gmm_local_multi` | Per-document GMM | `semantic_gmm_local_multi` | style | 3 | No |
| 6 | `semantic_gmm_local_multi_forced` | Per-document GMM | `semantic_gmm_local_multi` | style | 3 | Yes |
| 7 | `semantic_gmm_entities` | Global GMM | `semantic_gmm_multi` | entities | — | No |

> **שיטות בארכיון:** וריאנטי ה־N=1 הישנים (`semantic_gmm`, `semantic_gmm_forced`, `semantic_gmm_local`, `semantic_gmm_local_forced`) הוצאו מהזרימה הפעילה. השמות והאוספים הישנים נשמרים לקריאת ארטיפקטים היסטוריים בלבד ב־`src/pipeline/archive_methods.py`.

---

## 3.0 חלוקה סמנטית הוליסטית (Global Sentence-Level Chunking)

תהליך החלוקה ב־`semantic_gmm` מתבצע ברמת המשפט הבודד, גלובלית על פני כל המאגר.

**הטמעה:** כל המסמכים נפצלים למשפטים לפי סדר קריאה פיזי. כותרת המסמך (אם קיימת) מוצמדת לגוף (`title` + `\n\n` + `text`). **משפטים מוטמעים כטקסט גולמי בלבד** — אין קידומת `[Doc: <id>]`; שיוך למסמך נשמר במטא־דאטה (`doc_ids` בצ'אנק). מודל ההטמעה: `sentence-transformers/all-mpnet-base-v2` (768 ממדים).

**הפחתת ממד (PCA לפני GMM):** לפני התאמת ה־GMM, וקטורי המשפטים עוברים **PCA** ל־`GMM_PCA_N_COMPONENTS = 15` ממדים (`reduce_embeddings_for_gmm`). חיפוש BIC והתאמת GMM רצים על המרחב המופחת.

**מידול נושאי גלובלי:** **Gaussian Mixture Model (GMM)** יחיד, `covariance_type='diag'`, על המשפטים המופחתים. לכל משפט מתקבלת תווית נושא גלובלית.

**אופטימיזציה של K (BIC):** K נבחר בטווח `[MIN_GLOBAL_K, min(compute_global_max_k(n), n-1)]` לפי **BIC** הנמוך ביותר, כאשר `compute_global_max_k(n) = min(150, max(10, n // 50))` מתאים דינמית לגודל הקורפוס. חיפוש ה־BIC כולל **early stopping** (עצירה לאחר `patience=3` צעדים רצופים בהם ה־BIC מחמיר).

**אריזה פיזית־סמנטית:** מעבר סדרתי על משפטי כל מסמך; **נקודת שבירה** כאשר נושא ה־GMM של המשפט הנכנס **אינו תואם את נושא הרוב** בבופר. חריגה מ־`MAX_TOKENS` (512) סוגרת בופר; משפט בודד חורג מפולח גס לפי מילים. `MIN_TOKENS` קיים ב־API אך **אינו נאכף** באריזה.

**פלט נלווה (בהרצה עצמאית של `semantic_chunker`):** `global_topic_anchors.json` עם משפטי ליבה לכל אשכול — מרכז גיאומטרי כ**ממוצע וקטורי** של הטמעות המשפטים (768-d), ליבה לפי **דמיון קוסינוס** למרכז (לא `means_` של ה־GMM).

---

## שלב 2: שכבת העשרה — `src.enrichment.enrichment_layer`

`enrich_chunk_set` מיישמת את אותה לוגיקת נושאים + עוגנים + BERTopic על **כל** רשימת צ'אנקים (לא משנה איך נוצרו):

1. פיצול טקסט כל צ'אנק למשפטים והטמעה (טקסט גולמי).
2. **PCA** → **BIC** → **GMM** גלובלי על משפטי כל הצ'אנקים.
3. `topic_id` לכל צ'אנק לפי **רוב הצבעות** משפטים.
4. `collect_core_sentences_per_topic` — משפטי ליבה לאשכול.
5. יצירת **שאילתת עוגן אחת לכל נושא** דרך `generative_threading.generate_global_anchor_queries` (Groq; ראו §3.1).
6. `associate_queries_to_chunks` — **baseline** שיוך לפי `topic_id` (כל צ'אנק מקבל את עוגן הנושא שלו) + Flexible Top-K לקישורים חוצי-נושא; התוצאה נשמרת ב־**`anchor_queries`** (רשימת מחרוזות לכל צ'אנק).
7. **`enrich_chunks_with_bertopic`** (`semantic_chunker`) — BERTopic **מונחה**: `y` = `topic_id` מה־GMM; רק c-TF-IDF למילות `keywords` (ללא UMAP/HDBSCAN).

> **Legacy:** `src/legacy/granular_topic_modeler.py` (Task 2) הוחלף. BERTopic המונחה מופעל דרך `semantic_chunker.enrich_chunks_with_bertopic`, שנקרא משכבת ההעשרה. `src.enrichment.generative_threading` עדיין מספק את לוגיקת העוגנים והשיוך; ניתן להריץו כסקריפט עצמאי על `enriched_chunks.json` ישן.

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

## שלב 3: אינדוקס — `src.indexing.indexer`

צ'אנקים מועשרים נטענים ל־Qdrant (נתיב DB: `output/<dataset>/qdrant_db/`). לכל שיטה נוצרים:

- אוסף ראשי — וקטור על גוף הצ'אנק (`text`).
- אוסף `_queries_only` — נקודות מהטמעות `anchor_queries` בלבד (למצב `queries_only`).

שדות payload כוללים בין השאר: `text`, `topic_id`, `keywords`, `anchor_queries`. מצב `hybrid` משלב דירוג צפוף עם `MatchText` על `anchor_queries`/`keywords` (RRF).

---

## שלב 4: הערכה — `src.evaluation.evaluation_framework`

`run_ablation_evaluation` מריץ את מטריצת 3×3, מחשב MRR / Recall@k / nDCG@k (לפי הגדרות המאגר), וכותב `comparison_report.json` ו־`comparison_report.md`. `src.evaluation.plot_ablation_results` מייצר גרפים מתוך תוצאות ה־ablation ב־`output/<dataset>/figures/`.

---

## סיכום זרימה (נוכחי)

```
src.pipeline.run_comparison
  ├─ load_corpus (DOCUMENT_LIMIT=None)
  ├─ chunking  →  raw_chunks/{fixed_token,llm_boundary,semantic_gmm_multi,semantic_gmm_local_multi}.json
  ├─ enrich_chunk_set ×7  →  enriched_chunks/*.json + anchors/*.json
  ├─ index_chunks_to_qdrant ×7 (+ queries_only siblings)
  └─ run_ablation_evaluation  →  comparison_report.{json,md}
```

**זרימה ישנה (deprecated):** `semantic_chunker` → `src.legacy.granular_topic_modeler` → `generative_threading` → `threaded_chunks.json`

---

## English summary

- **Corpus:** BEIR via `ir_datasets`; positive qrels only; `DOCUMENT_LIMIT=None` loads all evidence docs (e.g. 283 for SciFact).
- **Chunking:** three base chunkers — `fixed_token` (512-token windows); `llm_boundary` (local mpnet + lookback cosine, threshold 0.55); semantic GMM (global sentence GMM and per-document/local GMM, majority-topic buffers, max 512 tokens).
- **Active methods (7 only):** `fixed_token`, `llm_boundary`, `semantic_gmm_multi` (global GMM, N=3 selective), `semantic_gmm_multi_forced` (global GMM, N=3 forced), `semantic_gmm_local_multi` (per-document GMM, N=3 selective), `semantic_gmm_local_multi_forced` (per-document GMM, N=3 forced), `semantic_gmm_entities` (global GMM, entity anchors). The four N=3 variants derive queries from `ANCHOR_QUERY_STYLES_MULTI`; `*_forced` reuse the selective variant's raw chunks (no GMM recompute). Legacy N=1 methods are archived in `src/pipeline/archive_methods.py`.
- **Embedding:** plain sentence text (title inlined); **no** `[Doc: id]` prefix; `all-mpnet-base-v2` (768-d).
- **GMM:** PCA to **15** components (`GMM_PCA_N_COMPONENTS`), then single global `diag` GMM; **K** from **BIC** in `[MIN_GLOBAL_K, min(compute_global_max_k(n), n-1)]` where `compute_global_max_k(n) = min(150, max(10, n // 50))`, with early stopping (`patience=3`). Per-document (local) GMM uses `compute_local_max_k(n) = min(20, max(3, n // 4))`.
- **Enrichment (`enrichment_layer`):** same PCA→BIC→GMM on chunk sentences → core sentences → Groq anchors (`qwen/qwen3-32b`) → topic-id baseline + flexible top‑K → **`anchor_queries`** → guided BERTopic keywords (`enrich_chunks_with_bertopic`; not `granular_topic_modeler`).
- **Index / eval:** Qdrant per method; modes `dense_only` / `hybrid` / `queries_only` / `dense_fusion` (dual dense search over chunk-body + anchor-query indexes fused with weighted RRF); `comparison_report` + optional plots.
- **Legacy:** `src.legacy.granular_topic_modeler`; standalone `generative_threading` pipeline; `synthetic_queries` still readable in `src.indexing.indexer`.
