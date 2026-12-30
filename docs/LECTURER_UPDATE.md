# עדכון לפי הערות המרצה (אחרי המצגת)

ענף: `lecturer-update`. המחקר הראשון (מודלים, פיצול, ספים, תוצאות Validation ו־Test) לא שונה. כל התוצאות החדשות נמצאות ב־`results/lecturer_update/`. החלטות: D-48 עד D-53 ב־`docs/DECISIONS.md`.

## הערות המרצה ומצב העמידה
| דרישה | מצב |
|---|---|
| הסבר הבעיה הרפואית (FN מול FP), המאגר והפילוחים | ✅ קיים במחקר הראשון |
| דרישות למודל: **Accuracy ≥85% ולפחות מדד הוגנות אחד** | ✅ הוגדרה ומוצגת (הוגנות, אודות, השוואת מודלים). Accuracy ≥85% היא דרישת המרצה; דרישות ההוגנות וה־Recall הן דרישות הצוות (D-14, D-26) |
| Baseline עם מטריצת בלבול | ✅ קיים |
| טבלת ביצועים לכל שיטה על כמה ערכים | ✅ Class Weighting (7 משקלים), Random Oversampling ו־SMOTENC (5 יחסים), Threshold (סריקה במעבדת הניסויים) |
| מודל שעומד בדרישות, עם מטריצת בלבול ומדדי הוגנות | ⚠️ לא לפי הפרוטוקול. ראו להלן |
| תוכנה עם המודל הסופי | ✅ עובדת עם המודל שנבחר במחקר |

## מה נמצא (בכנות)
- אין מודל שעומד בו־זמנית ב־Accuracy ≥85%, ב־Recall ≥50% ובהוגנות לפי מגדר וגיל, על Validation וגם על Test. המודל שנבחר במחקר (Threshold Adjustment לפי גיל) מגיע ל־Accuracy 74.5% ב־Test ולא עומד בהוגנות.
- Class Weighting עם ספי מגדר נבחר לפי כלל שנקבע מראש (D-49) על Validation, אך ב־Test קרס: Recall 36.0% ופער מגדר 21.5 נק׳. לא נבחר מחדש לפי ה־Test.
- **הערכה חוצה מקוננת (D-50), נספח מחקרי בלבד:** Class Weighting 1:2 עם ספי מגדר: Accuracy 85.4%, Recall 60.4%, פער מגדר 2.9 נק׳ בכל שלוש החזרות. היא משתמשת בכל 5,110 הרשומות כולל ה־Test, ואינה לפי פרוטוקול Train/Validation/Test (שיעור 7), ולכן היא לא המודל הרשמי ולא מופיעה בבחירת המודלים בחיזוי.
- הוגנות גיל (≤5 נק׳) לא מושגת ב־Accuracy ≥85%: שיעורי השבץ שונים בין הקבוצות (≈1.8% מתחת ל־60, ≈20% מגיל 75). פער גיל קטן מושג רק ב־Accuracy של 72%–79%.
- Gradient Boosting (D-52) נבדק: ROC-AUC 0.832 מול 0.820, מתחת לסף האימוץ שנקבע מראש (0.02). לא אומץ.

## מגבלות
249 חיוביים בלבד; ה־Test נחשף במחקר הראשון; ההערכה החוצה אופטימית ואינה מבחן סופי; הציונים אינם הסתברויות מכוילות; ספי מגדר משתמשים במאפיין רגיש בהחלטה (ניסוי אקדמי, עם מגבלות רגולטוריות אפשריות); אב־טיפוס אקדמי, לא כלי רפואי.

## קבצים
`ml/lecturer_update.py`, `ml/nested_cv.py`, `ml/gb_experiment.py`; `results/lecturer_update/*.json`; `backend/services/final.py` (`GET /api/final/summary`); `frontend/components/final-model.tsx`; בדיקות: `tests/test_lecturer_update.py`, `backend/tests/test_final.py`, `frontend/e2e/final-model.spec.ts`; חומרי גלם: `docs/submission-materials/lecturer_update_tables.md`.

## אם המרצה יענה (מה משתנה)
- **מגדר מספיק + מותר SMOTENC:** מעדכנים את בחירת המודל במסכים ובתיעוד ל־SMOTENC (דורש שינוי הצפוי בבדיקות `numbers` ו־`ethics`), ובדוח מציגים אותו כעומד בדרישה בצורה גבולית.
- **מקבל שהמודל הרשמי לא עומד ב־85%:** אין שינוי בקוד; הדוח מציג את הפשרה (טבלה מול הדרישה כלשונה ב־`docs/submission-materials/lecturer_update_tables.md`, סעיף 7).
- **נדרשת גם הוגנות גיל:** אין פתרון בפרוטוקול הנוכחי; מציגים את הפשרה כמגבלה מתועדת.
- הטיוטה לשליחה: `docs/submission-materials/lecturer_question.md`.

## עדכון סופי: המודל הנבחר (D-54 עד D-57)

- **ברירת המחדל באתר:** Logistic Regression + SMOTENC (יחס 0.5) + סף אחיד 0.525. פירוט בהחלטות D-54..D-57 (`docs/DECISIONS.md`).
- **Test (הערכה אחת לאחר הקפאה):** Accuracy 86.2%, Recall 70.0%, Precision 21.7%, F1 33.2%, F2 48.5%, FPR 13.0%; TP 35 / FN 15 / FP 126 / TN 846.
- **עמידה בדרישות:** Accuracy ≥85% — עומד. Disparate Impact מגדר ≥0.8 (0.95) — עומד. פער Recall מגדר ≤5 נק׳ — 5.2, חורג ב־0.2 נק׳. פער Recall גיל ≤5 נק׳ — 80.7, לא עומד. המודל אינו הוגן לחלוטין.
- **שקיפות:** DI נוסף לאחר ניסויי Validation (D-55); ה־Test נחשף בשלושה שלבים והשפיע על כיוון המחקר; אין הערכת Test עצמאית חדשה.
- **קבצי הוכחה:** `results/lecturer_update/model_final_global_{selection,test}.json`, `chosen_threshold_table.json`, `frozen_decisions_chosen.json`; `models/chosen_policy.json`.
