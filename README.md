# FairMed AI

מערכת הוגנת לחיזוי סיכון לשבץ מוחי באמצעות למידת מכונה — פרויקט באתיקה יישומית בפיתוח מערכות AI.

> ⚠️ **אב־טיפוס אקדמי בלבד.** המערכת אינה כלי רפואי, אינה מיועדת לאבחון או לקבלת החלטות קליניות, והתווית `stroke` במאגר איננה הסתברות מאומתת לשבץ עתידי.

מועד הגשה: 30.12.2026

## מה הפרויקט בודק
האם מודל שמציג Accuracy גבוה מפספס מקרי שבץ, והאם הפספוס אינו שווה בין קבוצות מגדר וקבוצות גיל. **לא מניחים מראש שקיימת הטיה** — בודקים אותה בנתונים אמיתיים, מודדים, ומיישמים ארבע שיטות שיפור (Pre / In / Post-processing).

## מצב נוכחי
ראו [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md). הושלם: כל חלק המחקר (EDA, Baseline, Random Oversampling, SMOTENC, Class Weighting, Threshold Adjustment, השוואה סופית והערכה חד־פעמית על סט הבדיקה). הושלמו גם ה־Backend (FastAPI), ה־Frontend (Next.js, שבעה מסכים בעברית RTL) ובדיקת הקבלה הסופית. טרם נכתבו: הדוח האקדמי והמצגת.

**המודל הסופי שנבחר (D-56, D-57; ברירת המחדל באתר):** מודל Logistic Regression, עם שיטת Pre-processing בשם SMOTENC (יחס 0.5) ועם סף החלטה אחיד **0.525** (שיטת Post-processing). נבחר על Validation בלבד, לפי הדרישות: Accuracy ≥85%, Recall ≥50%, פער Recall לפי מגדר ≤5 נק׳ ו־Disparate Impact לפי מגדר ≥0.8, ומביניהן ה־F2 הגבוה ביותר. **תוצאות Test (הערכה אחת לאחר הקפאה):** Accuracy 86.2%, Recall 70.0%, Precision 21.7%, F1 33.2%, F2 48.5%, FPR 13.0%, מטריצת בלבול TP 35 / FN 15 / FP 126 / TN 846. הוגנות: פער Recall לפי מגדר **5.2 נק׳ (חורג ב־0.2 נק׳ מהיעד)**, Disparate Impact לפי מגדר **0.95 (עומד)**, פער Recall לפי גיל **80.7 נק׳ (לא עומד; יעד הגיל אינו בר־השגה יחד עם Accuracy ≥85%)**. המודל **אינו מודל הוגן לחלוטין ואינו מודל רפואי מאומת**; זהו אב־טיפוס אקדמי, והציונים אינם הסתברויות מכוילות.

**הבחנה בין מודל לשיטה:** המודל הוא Logistic Regression; Oversampling, SMOTENC, Class Weighting ו־Threshold Adjustment הן שיטות שמפעילים עליו כדי לשפר הוגנות.

**שקיפות מחקרית:** (1) Disparate Impact ≥0.8 נוסף כדרישה (D-55) לאחר ניסויי Validation שהראו שפער הגיל אינו בר־השגה יחד עם Accuracy ≥85%; הוא לא היה חלק מהדרישות הראשוניות. (2) כלל הבחירה הסופי (מקסימום F2 מבין התצורות שעומדות בדרישות) נקבע ב־D-56 לאחר שהתוצאות ב־Test של D-55 (פער מגדר 13.2 נק׳) הניעו חיפוש סף אחיד. (3) סט ה־Test נחשף בשלושה שלבים (המחקר הראשון, D-55, D-56); תוצאות Test קודמות השפיעו על כיוון המחקר, ולכן אין הערכת Test עצמאית חדשה, והפרוטוקול אינו ״Pre-registered״ מלא. (4) רק סף 0.525 עומד בכל הכללים ביחס 0.5 ב־Validation, כלומר הבחירה צרה. מחקר ראשון: Threshold Adjustment לפי קבוצת גיל על Baseline נבחר לפי כלל שנקבע מראש (D-26): פער גיל 4.3 נק׳ ב־Validation מול 50.7 נק׳ ב־Test; הוא נשמר להשוואה.

## מבנה
```
data/raw/            המאגר המקורי (לא משתנה)
data/processed/      נתונים מעובדים
notebooks/           מחברות ניתוח וניסויים
ml/                  קוד משותף: config, preprocessing, evaluation, fairness, mitigation, train
models/              מודלים מאומנים (joblib)
results/             metrics.json, fairness.json, graphs/
backend/             FastAPI (שלב 12)
frontend/            Next.js (שלב 13)
docs/                החלטות הנדסיות, חומרי דוח ומצגת
scripts/             סקריפטי עזר (בניית מחברות)
```

## הפעלה מהירה אחרי Clone (מחשב Windows חדש)
דרישות: Git, Python 3.14 (נבדק עם 3.14.10) ו־Node.js 22+. את כל הפקודות מריצים ב־PowerShell.

```powershell
git clone https://github.com/ismaelbadran/FairMed-AI.git
cd FairMed-AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend; npm install; cd ..
.\scripts\start-all.ps1 -Production
```

אחרי כדקה פותחים `http://localhost:3000`. לעצירה: `.\scripts\stop-all.ps1`. אם הרצת סקריפטים חסומה: `Set-ExecutionPolicy -Scope Process Bypass`.
המודלים המאומנים ותוצאות המחקר כלולים במאגר, ולכן אין צורך לאמן מחדש כדי להריץ את המערכת.

## התקנה והרצה (Windows / PowerShell)
דרישות: Python 3.14 (נבדק עם 3.14.10), Node.js 22+ (לשלב ה-Frontend).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### הורדת המאגר
המאגר: [Stroke Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset). 
אפשרות א׳ — אוטומטית (הורדה ציבורית, ללא חשבון):
```powershell
.\.venv\Scripts\python.exe -c "import kagglehub,shutil,glob; p=kagglehub.dataset_download('fedesoriano/stroke-prediction-dataset'); [shutil.copy(f,'data/raw/') for f in glob.glob(p+'/*.csv')]"
```
אפשרות ב׳ — ידנית: הורידו מ-Kaggle את `healthcare-dataset-stroke-data.csv` והניחו ב־`data/raw/`.

הקובץ הצפוי: 5,110 שורות, 12 עמודות, 249 מקרים חיוביים (SHA-256 מתועד ב־PROJECT_PROGRESS).

### הרצת ניתוח הנתונים (EDA)
```powershell
.\.venv\Scripts\python.exe scripts\build_eda_notebook.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_data_analysis.ipynb
```
פלט: גרפים ב־`results/graphs/eda_*.png` וסיכום ב־`results/eda_summary.json`.

### הרצת הניסויים (לפי הסדר)
```powershell
.\.venv\Scripts\python.exe scripts\build_baseline_notebook.py
.\.venv\Scripts\python.exe scripts\build_mitigation_notebooks.py
.\.venv\Scripts\python.exe scripts\build_smotenc_consistency_notebook.py
.\.venv\Scripts\python.exe scripts\build_threshold_notebook.py
.\.venv\Scripts\python.exe scripts\build_comparison_notebook.py
foreach ($nb in "02_baseline","03_oversampling","04_smote","04b_smotenc_consistency","05_class_weighting","06_threshold") {
  .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace "notebooks\$nb.ipynb"
}
.\.venv\Scripts\python.exe scripts\ci_coverage_study.py 400
```
פלט: `models/*.joblib`, `results/exp_<method>.json`, `results/threshold_experiments.json`, `results/ci_coverage.json`, תחזיות Validation ב־`results/predictions/`, וגרפים ב־`results/graphs/`.

**מחברת 07 (`07_comparison.ipynb`) אינה להרצה חוזרת רגילה:** היא מקפיאה את ההחלטות (`results/frozen_decisions.json`) ומריצה את הערכת ה־Test **פעם אחת**. `final_evaluation.run_final_test()` מחזירה את התוצאה השמורה ואינה מעריכה שוב; הקפאה שאינה תואמת (גיבוב מודל/סף/קונפיגורציה) גורמת לכישלון. התוצאות הסופיות: `results/final_comparison.json`, `best_model.json`, `test_evaluation.json`.

### בדיקות
```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
91 בדיקות (לפני ה־Backend): טעינת נתונים, חלוקה ו־Data Leakage, מדדים והוגנות, שיטות ההתערבות, ספים ובחירת מודל, פרוטוקול ההקפאה וה־Test, ועקביות בין מודלים/תחזיות/JSON שמורים.

### קבצי קוד משותף
`ml/config.py` (קבועים), `ml/preprocessing.py` (חלוקה ו־Pipeline), `ml/evaluation.py` (מדדים), `ml/fairness.py` (הוגנות, Wilson, Bootstrap), `ml/mitigation.py` (שלוש השיטות), `ml/experiments.py` (תשתית ניסויים).

## הרצת המערכת המלאה (Backend + Frontend)
פורט 8000 תפוס במחשב הפיתוח, לכן Backend על **8765** ו־Frontend על **3000**.
```powershell
cd frontend; npm install; cd ..           # פעם אחת
.\scripts\start-all.ps1                    # פיתוח: שני חלונות PowerShell, חוזר מיד
.\scripts\start-all.ps1 -Production        # npm run build ואז npm run start (מוכן אחרי ~דקה)
.\scripts\stop-all.ps1                     # עוצר את התהליכים שמאזינים ל־8765 ול־3000
```
בדיקת זמינות: `http://127.0.0.1:8765/api/health` ו־`http://localhost:3000`. תיעוד ה־API: `http://127.0.0.1:8765/docs`. כתובת ה־API נקבעת ב־`NEXT_PUBLIC_API_BASE_URL` (`frontend/.env.example`), ו־CORS ב־`FRONTEND_ORIGINS` (`.env.example`). אין סודות או מפתחות בפרויקט.

> אם הפורטים תפוסים אחרת: `.\scripts\start-all.ps1 -BackendPort 8770 -FrontendPort 3001`.

### בדיקות
```powershell
.\.venv\Scripts\python.exe -m pytest tests backend/tests -q                  # 148 בדיקות Python
.\.venv\Scripts\python.exe scripts\audit_numbers.py                           # 196 בדיקות התאמה: קבצי תוצאות ↔ API ↔ נתונים גולמיים (דורש Backend רץ)
cd frontend
npx tsc --noEmit; npx eslint .; npm run build
npx playwright install chromium            # פעם אחת
npm run e2e                                # Playwright מול Backend אמיתי וגרסת Production (מפעיל שרתים בעצמו אם אינם רצים)
```
קבצי הבדיקה: `e2e/app.spec.ts` (תרחישים), `hebrew.spec.ts` (אין משפטים באנגלית), `ethics.spec.ts` (הצהרות אתיות), `numbers.spec.ts` (התאמת UI ל־API), `quality.spec.ts` (נגישות axe, גלישה אופקית), `explain.spec.ts` (הסבר החלטת המודל). צילומי מסך: `npx playwright test e2e/screenshots.spec.ts` ← `docs/screenshots/`.

### נקודות קצה נוספות (תצוגה בלבד, ללא שינוי תוצאות מחקר — D-41)
`POST /api/predict/explain` (הסבר תרומות המאפיינים — מקדם × ערך מעובד), `/api/dataset/schema|correlation|groups|missing`, `/api/models/{id}/curves|training-distribution|fairness-ci`, `/api/experiments/sweep|presets`, `/api/research/summary`.

### שחזור המחקר
קבצי `data/processed/*.csv` אינם נשמרים ב־Git; הם נוצרים בצורה דטרמיניסטית ממחברת `notebooks/02_baseline.ipynb` (seed קבוע) ומאומתים מול הפיצול המאושר. ה־Backend אינו זקוק להם (משתמש בנתונים הגולמיים ובתחזיות Validation השמורות). מודלים ותוצאות (`models/`, `results/`) כלולים. **אין להריץ מחדש את מחברת 07** (הערכת Test חד־פעמית — ראו לעיל).

### חומרי הגשה
`docs/REQUIREMENTS_TRACEABILITY.md` (עקיבות דרישות), `docs/FINAL_AUDIT.md` (בדיקת קבלה), `docs/submission-materials/` (חומרי גלם לדוח ולמצגת), `docs/EXPLAINABILITY_IMPLEMENTATION.md` (הסבר החלטת המודל — מומש, D-47).
## עקרונות מתודולוגיים
- חלוקה 60/20/20 מובנית (Stratified, `random_state=42`).
- כל למידה (imputation, scaling, איזון) על סט האימון בלבד — ללא Data Leakage.
- סט הבדיקה לא משמש לבחירת פרמטרים, ספים או מודל.
- לא ממציאים נתונים: כל מספר בגרף או באתר מגיע מקבצי `results/`.

## גרסאות ספריות
ראו [requirements.txt](requirements.txt).

## חומרי הצגה והגשה

- `docs/DEMO_GUIDE.md` — תרחיש הדגמה של 3–5 דקות, כולל דוגמאות סינתטיות לחיזוי והשוואה.
- `docs/RESEARCH_SUMMARY_HE.md` — סיכום המחקר בעברית (נוצר מקובצי `results/` על ידי `scripts/build_research_summary.py`).
- `docs/submission-materials/` — טבלאות, גרפים וצילומי מסך לדוח ולמצגת (`scripts/build_submission_materials.py`).
- ZIP נקי להגשה (ללא `.venv`, `node_modules`, `.next` וקבצים זמניים): `.venv\Scripts\python.exe scripts\make_submission_zip.py`.

### GitHub

המאגר: https://github.com/ismaelbadran/FairMed-AI. אין בפרויקט סודות או מפתחות (קבצי `.env.example` מכילים כתובות מקומיות בלבד); `.gitignore` מחריג `.venv`, `node_modules`, `.next`, קבצי `.env` אמיתיים ונתוני `data/processed` (נוצרים מחדש לפי ההוראות למעלה).
## עדכון לפי הערות המרצה
דרישת Accuracy ≥85% נוספה (דרישת המרצה; דרישות ההוגנות הן דרישות הצוות). נוספו טבלאות ערכים (Class Weighting, Random Oversampling, SMOTENC) ונספח של הערכה חוצה. אין מודל שעומד בכל הדרישות לפי פרוטוקול Train/Validation/Test: ראו [docs/LECTURER_UPDATE.md](docs/LECTURER_UPDATE.md). המחקר הראשון לא שונה. הערכה חוצה משתמשת גם ב־Test, ולכן היא נספח מחקרי בלבד ואינה משנה את הכלל "סט הבדיקה לא משמש לבחירה" לגבי המודל שנבחר.
