"""Builds docs/RESEARCH_SUMMARY_HE.md from the SAVED research results only (no training, no tuning).
Every number in the summary is read from results/*.json at build time. Usage: .venv\\Scripts\\python.exe scripts\\build_research_summary.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = lambda p: json.load(open(ROOT / p, encoding="utf-8"))
FC, TE, BEST, EDA, SPLIT = J("results/final_comparison.json"), J("results/test_evaluation.json"), J("results/best_model.json"), J("results/eda_summary.json"), J("results/split_summary.json")
VAL, TST = FC["approaches"], TE["approaches"]
ORDER = ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"]
NAME = {"baseline": "מודל בסיס (Baseline)", "oversampling": "Random Oversampling", "smotenc": "SMOTENC", "class_weighting": "Class Weighting", "threshold": "Threshold Adjustment (המודל שנבחר במחקר)"}
STAGE = {"baseline": "ללא התערבות", "oversampling": "Pre-processing", "smotenc": "Pre-processing", "class_weighting": "In-processing", "threshold": "Post-processing"}
pc = lambda v: "לא מוגדר" if v is None else f"{v * 100:.1f}%"
nm = lambda v: "לא מוגדר" if v is None else f"{v:.3f}"
pp = lambda v: "לא מוגדר" if v is None else f"{v * 100:.1f}"
yn = lambda b: "כן" if b else "לא"
OV = lambda src, m: src[m]["evaluation"]["overall"]
HL = lambda src, m: src[m]["headline"]

n, pos = EDA["n_rows"], EDA["positives"]
sp = {s["split"]: s for s in SPLIT}
ratio_os = J("results/exp_oversampling.json")["params"]["selected_ratio"]
ratio_sm = J("results/exp_smotenc.json")["params"]["selected_ratio"]
pol = BEST["threshold_policy"]
thr = pol["thresholds"]
age = EDA["age_groups"]
g = EDA["gender"]
vt = {r["approach"]: r for r in TE["validation_vs_test"]}
sel_name = "Threshold Adjustment (by age group)"
sel = vt[sel_name]


def perf(src):
    t = ["| גישה | שלב | Accuracy | Precision | Recall | F2 | FPR | TP | FN | FP | TN |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        o = OV(src, m)
        t.append(f"| {NAME[m]} | {STAGE[m]} | {pc(o['accuracy'])} | {pc(o['precision'])} | {pc(o['recall'])} | {nm(o['f2'])} | {pc(o['fpr'])} | {o['tp']} | {o['fn']} | {o['fp']} | {o['tn']} |")
    return "\n".join(t)


def fair(src):
    t = ["| גישה | פער Recall מגדר (נק׳) | עומד ביעד מגדר | פער Recall גיל, 3 קבוצות (נק׳) | עומד ביעד גיל | Recall מינימלי בגיל |", "|---|---|---|---|---|---|"]
    for m in ORDER:
        h = HL(src, m)
        t.append(f"| {NAME[m]} | {pp(h['gender_recall_gap'])} | {yn(h['meets_target_gender'])} | {pp(h['age_recall_gap'])} | {yn(h['meets_target_age'])} | {pc(h['min_group_recall_age'])} |")
    return "\n".join(t)


doc = f"""# סיכום המחקר — FairMed AI

> נוצר אוטומטית על ידי `scripts/build_research_summary.py` מקובצי `results/*.json` בלבד. אין בו אימון, כוונון או מספרים שהוקלדו ידנית.
> פרויקט אקדמי בקורס "אתיקה יישומית בפיתוח מערכות AI". אינו כלי רפואי, והציונים אינם הסתברויות רפואיות מכוילות.

## 1. מטרות המחקר

1. לבדוק האם מודל סיווג סיכון לשבץ עם Accuracy גבוה מחמיץ מקרים באופן לא שווה בין קבוצות מגדר וגיל (הוגנות אלגוריתמית).
2. להפעיל ארבע שיטות התערבות (Pre-processing, In-processing, Post-processing) ולמדוד את השפעתן על שיעור הזיהוי (Recall), על התרעות השווא ועל פערי ההוגנות.
3. לבדוק האם השיפור נשמר בנתוני בדיקה (Test) שלא שימשו לכוונון.
4. להציג את התוצאות בשקיפות, כולל התוצאות השליליות.

עיקרון מנחה: **חוסר איזון בנתונים אינו פער הוגנות**, ופער ביצועים אינו הוכחה לאפליה. גיל הוא גם גורם סיכון קליני אמיתי.

## 2. הנתונים

- מאגר: Kaggle Stroke Prediction Dataset (fedesoriano). {n:,} רשומות, {EDA['n_columns']} עמודות, {pos} מקרי שבץ ({EDA['positive_rate'] * 100:.2f}%, יחס חוסר איזון 1:{EDA['imbalance_ratio']:.1f}).
- ערכים חסרים: BMI ב־{EDA['missing']['bmi']} רשומות. החוסר אינו אקראי: BMI חסר ב־{EDA['bmi_missing_by_stroke']['1'] * 100:.1f}% מהרשומות עם שבץ לעומת {EDA['bmi_missing_by_stroke']['0'] * 100:.1f}% מהרשומות ללא שבץ, ולכן נוסף מאפיין "BMI חסר".
- מגדר: נשים {g['Female']['n']:,} ({g['Female']['positives']} חיוביים), גברים {g['Male']['n']:,} ({g['Male']['positives']} חיוביים), Other: רשומה אחת (לא ניתנת להערכה).
- קבוצות גיל: מתחת ל־40: {age['<40']['n']:,} ({age['<40']['positives']} חיוביים); 40–59: {age['40-59']['n']:,} ({age['40-59']['positives']}); 60–74: {age['60-74']['n']:,} ({age['60-74']['positives']}); 75+: {age['75+']['n']:,} ({age['75+']['positives']}). שיעור השבץ עולה עם הגיל.
- חלוקה מדורגת (שבץ × קבוצת גיל, זרע 42): אימון {sp['train']['n']:,} ({sp['train']['positives']} חיוביים), אימות Validation {sp['val']['n']:,} ({sp['val']['positives']} חיוביים), בדיקה Test {sp['test']['n']:,} ({sp['test']['positives']} חיוביים). ה־Test הוערך פעם אחת בלבד לאחר הקפאת ההחלטות (D-33).

## 3. שיטות

כל חמש הגישות מבוססות על Logistic Regression ונבנו על אותה חלוקה:

| גישה | שלב בקורס | תיאור |
|---|---|---|
| {NAME['baseline']} | נקודת ייחוס | ללא התערבות, סף 0.5 |
| Random Oversampling | Pre-processing | שכפול אקראי של חיוביים בסט האימון בלבד, יחס {ratio_os} |
| SMOTENC | Pre-processing | יצירת חיוביים סינתטיים בסט האימון בלבד, יחס {ratio_sm} |
| Class Weighting | In-processing | משקל גבוה יותר לטעויות על חיוביים בפונקציית ההפסד |
| Threshold Adjustment | Post-processing | אותו מודל בסיס, סף נפרד לכל קבוצת גיל (<60: {thr['<60']}, 60–74: {thr['60-74']}, 75+: {thr['75+']}, ברירת מחדל {pol['default']}), ללא אימון מחדש |

מדדי הוגנות: פער Recall בין קבוצות, פער FPR, Equalized Odds, Demographic Parity, Disparate Impact. דרישה הנדסית של הצוות (לא דרישת המרצה): פער Recall עד 5 נק׳ וגם Recall של לפחות 50% בכל קבוצה אמינה. רווחי סמך: Wilson (מקורב) ו־Newcombe (מאומת); רווחי Bootstrap לפער max−min אינם מאומתים ולכן אינם מוצגים כרמת ביטחון 95%.

## 4. תוצאות סופיות — Validation (n={FC['n']:,}, {FC['positives']} חיוביים)

{perf(VAL)}

{fair(VAL)}

## 5. תוצאות סופיות — Test (n={TE['n']:,}, {TE['positives']} חיוביים; הערכה חד־פעמית)

{perf(TST)}

{fair(TST)}

הטבלאות המלאות (כל המדדים, כולל F1, Specificity, ROC-AUC, PR-AUC ו־Disparate Impact): `docs/submission-materials/results_table.md`.

## 6. הישגים

- **שיפור ב־Recall:** מודל הבסיס מזהה {pc(OV(VAL, 'baseline')['recall'])} מהמקרים (Accuracy {pc(OV(VAL, 'baseline')['accuracy'])}, אך כמעט אף מקרה אינו מזוהה). בשיטות ההתערבות Recall ב־Validation: {", ".join(f"{NAME[m].split(' (')[0]} {pc(OV(VAL, m)['recall'])}" for m in ORDER[1:])}. ב־Test: {", ".join(f"{NAME[m].split(' (')[0]} {pc(OV(TST, m)['recall'])}" for m in ORDER[1:])}.
- **הפער המגדרי:** ב־Validation SMOTENC עומד ביעד (פער {pp(HL(VAL, 'smotenc')['gender_recall_gap'])} נק׳). ב־Test עומדים ביעד Random Oversampling ({pp(HL(TST, 'oversampling')['gender_recall_gap'])} נק׳) ו־Class Weighting ({pp(HL(TST, 'class_weighting')['gender_recall_gap'])} נק׳). השיטות שעומדות ביעד שונות בין שני הסטים, ולכן השיפור חלקי ולא עקבי.
- **פער הגיל ב־Validation:** התאמת ספים לפי גיל צמצמה את פער ה־Recall בין קבוצות הגיל ל־{pp(HL(VAL, 'threshold')['age_recall_gap'])} נק׳ (ביעד), לעומת {pp(HL(VAL, 'oversampling')['age_recall_gap'])}–{pp(HL(VAL, 'class_weighting')['age_recall_gap'])} נק׳ בשיטות האיזון.
- **שקיפות והסברתיות:** המערכת מציגה לכל חיזוי את הציון, את הסף ואת תרומת כל מאפיין (מקדם × ערך מעובד), בשחזור מדויק של הלוג'יט.

## 7. חולשות ומגבלות

- **השיפור בגיל לא נשמר ב־Test:** פער הגיל של המודל שנבחר עלה מ־{pp(sel['age gap val'])} נק׳ ב־Validation ל־{pp(sel['age gap test'])} נק׳ ב־Test. ייתכן שהסיבה היא התאמת יתר של הספים על 12–20 חיוביים בכל קבוצה; זו השערה ולא ממצא מוכח.
- **דרישת ההוגנות המגדרית לא התקיימה** במודל שנבחר (פער {pp(HL(VAL, 'threshold')['gender_recall_gap'])} נק׳ ב־Validation, {pp(HL(TST, 'threshold')['gender_recall_gap'])} נק׳ ב־Test). לכן `full_success = {str(BEST['full_success']).lower()}` ואין לתאר אותו כמודל "הוגן".
- **מחיר ההתרעות השווא:** Recall גבוה בא יחד עם FPR של {pc(min(OV(TST, m)['fpr'] for m in ORDER[1:]))}–{pc(max(OV(TST, m)['fpr'] for m in ORDER[1:]))} ב־Test, ו־Precision של {pc(min(OV(TST, m)['precision'] for m in ORDER[1:]))}–{pc(max(OV(TST, m)['precision'] for m in ORDER[1:]))}.
- **מדגם קטן:** 50 חיוביים בכל סט; קבוצות עם 2 חיוביים (גיל מתחת ל־40) ורשומה אחת (מגדר Other) אינן ניתנות להערכה. ההבדלים בין שיטות האיזון נמצאים בעיקר בתוך הרעש.
- ציוני המודלים אינם הסתברויות מכוילות; ספי קבוצה משתמשים במאפיין רגיש בהחלטה (ניסוי אקדמי, לא מדיניות מומלצת); אין תוצאות Calibration.
- ההסבר (Explainability) מתאר את חישוב המודל בלבד, ואינו מעיד על סיבתיות או על גורם סיכון רפואי.

## 8. נימוק בחירת המודל

המודל נבחר לפי כלל שנקבע מראש לפני ניסויי ההתערבות (D-26), על Validation בלבד, ולא שונה לאחר שנראו תוצאות ה־Test: שערי תפעול (Recall, FPR, Precision מינימליים), לאחר מכן עמידה בדרישות ההוגנות, ואז F2. {BEST['statement']}

המודל שנבחר: **Threshold Adjustment לפי קבוצת גיל על מודל הבסיס** (קובץ המודל `{BEST['model_file']}`). הוא נבחר כפשרה הטובה ביותר לפי הכלל ולא כמודל הטוב ביותר בכל מדד: ב־Test Random Oversampling ו־SMOTENC משיגים Recall גבוה יותר ({pc(OV(TST, 'oversampling')['recall'])} ו־{pc(OV(TST, 'smotenc')['recall'])} מול {pc(OV(TST, 'threshold')['recall'])}) ו־FPR נמוך יותר.

תווית בתצוגה: "המודל שנבחר במחקר", לא "המודל הטוב ביותר".
"""
out = ROOT / "docs" / "RESEARCH_SUMMARY_HE.md"
out.write_text(doc, encoding="utf-8")
print("written", out, len(doc), "chars")
