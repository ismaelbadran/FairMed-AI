# מטריצת עקיבות דרישות — FairMed AI

מקורות הדרישות: (1) **קובץ ההנחיות של המרצה** ("הנחיות לפרויקט קורס: אתיקה יישומית בפיתוח מערכות AI", הגשה 30.12.2026); (2) **מסמך האפיון שניסחנו** (סעיפים 6–13 בבקשה המקורית: מדדים, שיטות, מסכים). דרישות שהן שלנו ולא של המרצה מסומנות **[שלנו]**.
בדיקות מצוינות בקצרה: `tests/…` ו־`backend/tests/…` (pytest), `frontend/e2e/…` (Playwright).
סטטוס: ✅ מולא ונבדק · ⚠️ מולא חלקית / עם הסתייגות · ❌ לא מולא.

## 1. שלב א׳ — אפיון המערכת ובחירת מאגר

| # | דרישת המרצה | מימוש | קובץ / מסך | בדיקה מאמתת | סטטוס | מגבלות |
|---|---|---|---|---|---|---|
| A1 | בחירת תחום רגיש שבו הטיות עלולות לפגוע (רפואה) | חיזוי סיכון לשבץ; הצדקה אתית ב־README ובמסך "אודות" | `README.md`, `/about` | — (מסמכי) | ✅ | |
| A2 | מאגר ציבורי אמיתי עם ≥2 תכונות רגישות | Kaggle Stroke Prediction (5,110 רשומות); רגישים: מגדר וגיל | `data/raw/`, `ml/config.py`, `/dataset` | `test_data_loading.py::test_shape_and_positives`, `test_age_groups_cover_everyone…` | ✅ | אין תיעוד במאגר על אופן קביעת התווית; מגדר Other = רשומה אחת |
| A3 | EDA: זיהוי משתנה מטרה ורגישים | מחברת EDA + `results/eda_summary.json`; מסך נתונים | `notebooks/01_data_analysis.ipynb`, `/dataset` | `test_data_loading.py` (כולו), `backend/tests/test_extra.py::test_schema_correlation_groups_missing` | ✅ | |
| A4 | בדיקת חוסר איזון | 249 חיוביים (4.87%, יחס 1:19.5) | `/`, `/dataset` | `test_shape_and_positives`; e2e `overview shows real API values` | ✅ | |
| A5 | בדיקת ייצוג חסר לפי שתי התכונות | טבלת קבוצות (4 קבוצות גיל + חלופה של 3), סימון "לא מספיק נתונים" | `/dataset`, `/api/dataset/groups` | `test_every_age_group_has_positives_in_every_split`; e2e `dataset and about pages` | ✅ | קבוצת <40 עם 8 חיוביים סה״כ; Other לא ניתנת להערכה |
| A6 | חוסר איזון ≠ הטיה (הנחיית אפיון) | הבהרות במסכים נתונים, הוגנות, אודות | `components/common.tsx`, `/dataset` | e2e `ethics statements` | ✅ | |

## 2. שלב ב׳ — אנליזה אתית ומודל בסיס

| # | דרישה | מימוש | קובץ / מסך | בדיקה | סטטוס | מגבלות |
|---|---|---|---|---|---|---|
| B1 | הגדרת מדדי הוגנות ונימוק (Demographic Parity / Equalized Odds / Disparate Impact; FN מול FP) | נבחרו Equal Opportunity, Equalized Odds, Recall Gap (+ DP, DI, FNR/FPR Gap); FN מוגדר כטעות חמורה יותר; נימוק ב־DECISIONS | `docs/DECISIONS.md` (D-05…D-14), `/fairness`, `/about` | `test_metrics_fairness.py` (מדדים ידניים, התאמה ל־Fairlearn) | ✅ | |
| B2 | פיצול לסט אימון ובדיקה | חלוקה 60/20/20 מרובדת, seed קבוע (עודף על הנדרש: Validation נפרד) | `ml/preprocessing.py` | `test_split_and_pipeline.py` (גדלים, ניתוק, Stratification, דטרמיניזם) | ✅ | |
| B3 | אימון Baseline על נתונים גולמיים | Logistic Regression ללא איזון | `notebooks/02_baseline.ipynb`, `models/baseline_logreg.joblib` | `test_saved_results.py::test_saved_model_reproduces_saved_scores` | ✅ | |
| B4 | מדדי ביצועים כלליים + הוגנות; זיהוי פערים | Accuracy, Balanced Acc, Precision, Recall, F1, F2, Specificity, FPR, FNR, ROC-AUC, PR-AUC, מטריצת בלבול; לפי מגדר וגיל | `ml/evaluation.py`, `ml/fairness.py`, `/models`, `/fairness` | `test_metrics_hand_computed`, `test_undefined_metrics_are_none_not_zero` | ✅ | מדד לא מוגדר מוצג "לא מוגדר" ולא 0 |
| B5 | ללא Data Leakage | Pipeline מותאם על Train בלבד | `ml/preprocessing.py` | `test_no_leakage_preprocessor_learns_from_train_only` | ✅ | |

## 3. שלב ג׳ — שיטות איזון והשוואה

| # | דרישה | מימוש | קובץ / מסך | בדיקה | סטטוס | מגבלות |
|---|---|---|---|---|---|---|
| C1 | ≥4 גישות, לפחות אחת מכל סוג | **Pre:** Random Oversampling, SMOTENC · **In:** Class Weighting · **Post:** Threshold Adjustment (+ Baseline) — סה״כ 4 שיטות + Baseline | `ml/mitigation.py`, `ml/thresholds.py`, notebooks 03–06 | `test_mitigation.py`, `test_thresholds.py` | ✅ | Undersampling/Fairness Constraints לא נבדקו (לא חובה) |
| C2 | Pre: בדיקת השפעה על מאפייני קבוצות רגישות | התפלגות לפני/אחרי, השפעה על Recall לפי קבוצה | `/models` (התפלגות לפני/אחרי), `results/graphs/*_distribution.png` | `test_ros_reaches_ratio…`, `test_smotenc_categoricals_are_valid`, `test_resampled_distribution_matches_saved` | ✅ | |
| C3 | In: משקל גבוה יותר לטעויות על מיעוט | `class_weight="balanced"` (משקל ~19.6) | `ml/mitigation.py` | `test_class_weights_formula_matches_lecture_and_sklearn` | ✅ | משקל לפי מחלקה, לא לפי קבוצת אוכלוסייה |
| C4 | Post: ספי החלטה ייעודיים לקבוצות | ספים לפי קבוצת גיל ולפי מגדר, נבחרו על Validation בלבד | `ml/thresholds.py`, `/experiments` | `test_group_search_closes_gap_on_toy…`, `test_threshold_experiment_uses_validation_only…` | ✅ | ניסוי אקדמי; שימוש במאפיין רגיש בהחלטה |
| C5 | השוואה: מדדי ביצוע **ו**מדדי הוגנות | טבלה, גרפים, כרטיסים | `/models`, `/fairness`, `results/final_comparison.json` | `test_comparison_json_has_all_models_and_no_winner`, e2e `models` | ✅ | |
| C6 | בחירת שיטה אופטימלית ונימוק | כלל בחירה שנקבע מראש (D-26), הקפאה (D-33), Test פעם אחת | `ml/selection.py`, `ml/final_evaluation.py`, `/about`, `/` | `test_final_protocol.py`, `test_final_results.py`, `test_selection_*` | ⚠️ | המודל שנבחר **לא** עמד בדרישת ההוגנות ב־Test (פער גיל 50.7pp) ולא במגדר; מוצג כך בשקיפות מלאה |
| C7 | Test לא משמש לכוונון **[אפיון]** | `final_evaluation.py` היחיד שקורא `test.csv`; גיבוב הקפאה נבדק בעליית ה־Backend | `ml/final_evaluation.py`, `backend/services/registry.py` | `test_only_final_evaluation_module_reads_test_csv`, `test_registry_refuses_changed_frozen_files` | ✅ | |

## 4. שלב ד׳ — שילוב במערכת תוכנה

| # | דרישה | מימוש | קובץ / מסך | בדיקה | סטטוס | מגבלות |
|---|---|---|---|---|---|---|
| D1 | מעטפת תוכנה (אפליקציית Web) שמפעילה את המודל | FastAPI + Next.js | `backend/`, `frontend/` | `backend/tests/test_api.py`, כל Playwright | ✅ | |
| D2 | הזנת נתונים וקבלת חיזוי | טופס עם אימות, 5 גישות, השוואה בין כולן, דוגמאות סינתטיות מסומנות | `/predict` | e2e `predict works for approach: *`, `compare all five` | ✅ | הציון אינו הסתברות רפואית |
| D3 | תצוגת שקיפות | ספים, סוג התערבות, מגבלות, 4.3 מול 50.7, הבהרות | כל המסכים | e2e `ethics statements`, `test_transparency_statement…` | ✅ | |
| D4 | הסבר לחיזוי (מומלץ, לא חובה) | **מומש (D-47):** "הסבר החלטת המודל" במסך החיזוי — תרומת כל מאפיין = מקדם אמיתי × ערך מעובד, עם חותך, לכל חמש הגישות; סף ההחלטה מוסבר בנפרד; פרק בעמוד אודות | `POST /api/predict/explain`, `backend/services/explain.py`, `frontend/components/explain.tsx`, `/predict`, `/about` | `backend/tests/test_explain.py` (16), `e2e/explain.spec.ts` (9) | ✅ | הסבר של חישוב המודל בלבד: לא סיבתיות, לא אחוזי סיכון, לא הוכחת הוגנות |

## 5. דרישות ההגשה

| # | דרישה | מצב | סטטוס |
|---|---|---|---|
| S1 | קוד מקור מודולרי, README עם הוראות הרצה, מחברות/קבצי Python של הניתוח | `README.md`, `notebooks/`, `scripts/` | ✅ |
| S2 | דוח מסכם עד 10 עמודים | **טרם נכתב** (בכוונה, לפי הנחיה). חומרי גלם: `docs/submission-materials/` | ❌ (ממתין) |
| S3 | מצגת ~12 שקפים (מבנה שקפים 1–12 לפי ההנחיות) | **טרם נכתבה.** חומרי גלם מוכנים לפי מבנה השקפים | ❌ (ממתין) |
| S4 | הגשה עד 30.12.2026 | — | ממתין |

## 6. דרישות האפיון שלנו (מעבר לדרישות המרצה)

| # | דרישה | מימוש / בדיקה | סטטוס |
|---|---|---|---|
| X1 | אין להציג ציון כהסתברות רפואית; אין המלצות טיפול **[שלנו]** | הצהרות בכל מסך; `test_api` + e2e `ethics statements` | ✅ |
| X2 | אין שמירת נתוני מטופל / Analytics חיצוני **[שלנו]** | אין DB/לוגים של קלט; `test_invalid_input_rejected…_no_echo` | ✅ |
| X3 | שבעה מסכים בעברית RTL, מצב כהה, נגישות בסיסית **[שלנו]** | e2e `RTL`, `a11y (axe)`, `no English sentences`, `no horizontal overflow` | ✅ |
| X4 | יעד פער Recall ≤5pp ו־Recall ≥50% בכל קבוצה **[שלנו, לא של המרצה]** | נבדק ומוצג עמידה/אי־עמידה | ⚠️ לא הושג ב־Test |
| X5 | מסך נתונים עם סינון לפי גיל ומגדר; בחירת כמה מודלים להשוואה **[שלנו]** | נוספו בשלב הבדיקה הסופית | ✅ |
| X6 | הסבר לחיזוי בעמוד החיזוי **[שלנו, אופציונלי]** | מומש במקום SHAP: תרומות מדויקות מהמקדמים (המודלים כולם Logistic Regression) | ✅ |
| X7 | Calibration לפני הצגת הסתברות **[שלנו]** | לא בוצע Calibration, ולכן לא מוצגת הסתברות | ✅ (באמצעות הימנעות) |
## 7. עדכון לפי הערות המרצה (אחרי המצגת)
| # | דרישה | מימוש | בדיקה | סטטוס | מגבלות |
|---|---|---|---|---|---|
| L1 | Accuracy ≥85% + לפחות מדד הוגנות אחד | הדרישה במסכי הוגנות, אודות ולשונית "דרישות וטבלאות ערכים" | `backend/tests/test_final.py::test_requirements_include_accuracy_85`; e2e `final-model.spec.ts` | ⚠️ | המודל שנבחר (74.5% ב־Test) לא עומד; אין מודל שעומד בכל הדרישות לפי הפרוטוקול |
| L2 | טבלת ביצועים לכל שיטה על כמה ערכים | Class Weighting (7 משקלים), Oversampling ו־SMOTENC (5 יחסים), Threshold (מעבדת ניסויים) | `tests/test_lecturer_update.py`, `test_final.py::test_resampling_grids_*` | ✅ | Validation בלבד, סף 0.5 |
| L3 | מודל שעומד בדרישות + מטריצה ומדדי הוגנות | Class Weighting 1:2 + ספי מגדר בהערכה חוצה (נספח) | `test_final.py::test_final_model_meets_requirements_in_nested_cv_and_age_is_not_met` | ⚠️ | לא לפי פרוטוקול Train/Validation/Test; משתמש ב־Test; הוגנות גיל לא מושגת |
| L4 | תוכנה עם המודל הסופי | המודל שנבחר במחקר; המודל המשלים אינו בבחירת המודלים (D-51) | e2e `predict: the supplementary model is NOT offered...` | ✅ | |
