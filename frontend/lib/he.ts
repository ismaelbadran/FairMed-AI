// Hebrew display layer for the few prose strings the Backend returns in English.
// The API contract stays unchanged (machine-readable, English); only the text shown to the user is translated here.
// Unknown strings pass through unchanged, and e2e/hebrew.spec.ts fails if an English sentence reaches the screen.

const EXACT: Record<string, string> = {
  "Academic prototype - not a clinical tool and not a validated medical device.": "אב־טיפוס אקדמי — אינו כלי קליני ואינו מכשיר רפואי מאומת.",
  "Scores are NOT calibrated medical probabilities; do not read them as a % chance of stroke.": "הציונים אינם הסתברויות רפואיות מכוילות; אין לקרוא אותם כאחוז סיכוי לשבץ.",
  "No treatment recommendation is made. Do not rely on this output for medical decisions.": "אין כאן המלצת טיפול. אין להסתמך על הפלט להחלטות רפואיות.",
  "Group-specific thresholds are an academic experiment, not a validated medical policy.": "ספים ייעודיים לקבוצות הם ניסוי אקדמי ולא מדיניות רפואית מאומתת.",
  "Class imbalance is not the same as bias; a performance gap is not proof of discrimination.": "חוסר איזון בין מחלקות אינו הטיה; פער בביצועים אינו הוכחה לאפליה.",
  "Age is also a genuine clinical risk factor.": "גיל הוא גם גורם סיכון קליני אמיתי.",
  "Groups with too few records or positives (gender 'Other', age '<40') are shown as insufficient, not as 0.": "קבוצות עם מעט רשומות או מקרים חיוביים (מגדר Other, גיל <40) מסומנות כ\"לא מספיק נתונים\" ולא כ־0.",
  "Logistic Regression without mitigation, decision threshold 0.5.": "Logistic Regression ללא התערבות, סף החלטה 0.5.",
  "Pre-processing: Random Oversampling (ratio 0.5), threshold 0.5.": "Pre-processing: Random Oversampling (יחס 0.5), סף 0.5.",
  "Pre-processing: SMOTENC (ratio 0.5), threshold 0.5.": "Pre-processing: SMOTENC (יחס 0.5), סף 0.5.",
  "In-processing: balanced class weights, threshold 0.5.": "In-processing: משקלי מחלקות מאוזנים, סף 0.5.",
  "Post-processing: the Baseline model with age-group-specific decision thresholds (Threshold Adjustment).": "Post-processing: מודל ה־Baseline עם ספי החלטה ייעודיים לקבוצות גיל (Threshold Adjustment).",
  "Logistic Regression + SMOTENC (ratio 0.5, Pre-processing) + one global decision threshold 0.525 (Post-processing).": "Logistic Regression + SMOTENC (יחס 0.5, Pre-processing) + סף החלטה אחיד 0.525 (Post-processing). המודל הנבחר (D-56, D-57).",
  "groups without an entry (e.g. gender 'Other', unreliable or unseen groups) use `default`": "קבוצה ללא סף ייעודי (למשל מגדר Other, קבוצה לא אמינה או לא מוכרת) משתמשת בסף ברירת המחדל.",
  "No candidate meets all requirements; the winner is the best compromise under the pre-registered rule. Unmet: gender fairness requirement (gap<=5pp and min group recall>=50%). It must NOT be described as a 'fair' model.":
    "אף מועמד אינו עומד בכל הדרישות; המנצח הוא הפשרה הטובה ביותר לפי הכלל שנקבע מראש. לא הושגה: דרישת הוגנות מגדרית (פער ≤5 נק׳ ו־Recall מינימלי ≥50%). אין לתאר אותו כמודל \"הוגן\".",
  "gender fairness requirement (gap<=5pp and min group recall>=50%)": "דרישת הוגנות מגדרית (פער ≤5 נק׳ ו־Recall מינימלי ≥50% בכל קבוצה)",
  "age fairness requirement (gap<=5pp and min group recall>=50%)": "דרישת הוגנות גילאית (פער ≤5 נק׳ ו־Recall מינימלי ≥50% בכל קבוצה)",
  "Chosen by the pre-registered rule D-26 on validation data; not changed after seeing test results (D-33).": "נבחר לפי הכלל שנקבע מראש (D-26) על נתוני Validation; לא שונה לאחר צפייה בתוצאות ה־Test (D-33).",
  "50 positives in test (12-20 per age group): intervals are wide; differences between approaches are mostly within noise.": "ב־Test יש 50 מקרים חיוביים בלבד (12–20 בכל קבוצת גיל): רווחי הסמך רחבים, וההבדלים בין הגישות הם ברובם בתחום הרעש.",
  "Validation numbers of the chosen approach are optimistic (thresholds/ratios selected on the same validation set); test is the unbiased check.": "מספרי ה־Validation של הגישה שנבחרה אופטימיים (ספים ויחסי דגימה נבחרו על אותו סט); ה־Test הוא הבדיקה הבלתי מוטה.",
  "Gender 'Other' (n=1) and age group <40 (2 positives) cannot be evaluated; excluded from gaps.": "מגדר Other (רשומה אחת) וקבוצת הגיל <40 (2 מקרים חיוביים ב־Test) אינם ניתנים להערכה ומוחרגים מחישוב הפערים.",
  "Age-group gaps are not evidence of discrimination: age is a genuine clinical risk factor.": "פערים בין קבוצות גיל אינם ראיה לאפליה: גיל הוא גורם סיכון קליני אמיתי.",
  "Scores are not calibrated probabilities; academic prototype, not clinical use.": "הציונים אינם הסתברויות מכוילות; אב־טיפוס אקדמי, לא לשימוש קליני.",
  "recall=TP/(TP+FN); fpr=FP/(FP+TN); precision=TP/(TP+FP); f2=F-beta(beta=2); gaps = max-min across reliable groups; see docs/DECISIONS.md": "Recall = TP/(TP+FN); FPR = FP/(FP+TN); Precision = TP/(TP+FP); F2 = F-beta עם beta=2; פער = מקסימום−מינימום בין קבוצות אמינות; פירוט ב־docs/DECISIONS.md",
  "Threshold Adjustment (by age group)": "Threshold Adjustment (לפי קבוצת גיל)",
  "median imputation + a missing-indicator feature, fitted on train only (no leakage)": "השלמה בחציון + משתנה סימון חוסר, המותאמים על ה־Train בלבד (ללא Data Leakage)",
  "'Unknown' is kept as its own category; it is concentrated in young ages (likely children).": "Unknown נשמר כקטגוריה נפרדת; הוא מרוכז בגילאים צעירים (כנראה ילדים).",
  "Pearson (pairwise-complete); correlation is not causation": "פירסון (על זוגות תקינים); מתאם אינו סיבתיות",
  "recall-gap target and 50% floor are our own engineering requirements (D-14), not the lecturer's": "יעד פער ה־Recall ורצפת ה־50% הם דרישות הנדסיות שלנו (D-14) ולא דרישת המרצה",
  "Train: Pipeline fit on train only": "אימון (Train): התאמת Pipeline על נתוני האימון בלבד",
  "Validation: model/threshold selection": "אימות (Validation): בחירת מודל וספים",
  "Chosen on validation only (D-28/D-29); the lab never changes them.": "נבחרו על Validation בלבד (D-28/D-29); המעבדה לעולם אינה משנה אותם.",
  "Gaps are computed only over reliable groups (>=10 positives and >=30 records).": "הפערים מחושבים רק בין קבוצות אמינות (≥10 מקרים חיוביים ו־≥30 רשומות).",
  "Age gaps are not proof of discrimination.": "פערי גיל אינם הוכחה לאפליה.",
  "Curves are threshold-independent; Threshold Adjustment shares the Baseline score, so its curve equals the Baseline's - only the operating point differs.": "העקומות אינן תלויות בסף; ל־Threshold Adjustment אותו ציון כמו ל־Baseline ולכן העקומה זהה — רק נקודת ההפעלה שונה.",
  "Test-set scores were not stored (the test set was evaluated once and never re-opened); only scalar ROC-AUC / PR-AUC exist for test.": "ציוני ה־Test לא נשמרו (סט הבדיקה נבדק פעם אחת ולא נפתח מחדש), ולכן קיימים ל־Test רק ערכי ROC-AUC ו־PR-AUC בודדים ואין עקומות.",
  "no resampling; Threshold Adjustment changes only the decision rule after training": "ללא דגימה מחדש; Threshold Adjustment משנה רק את כלל ההחלטה לאחר האימון",
  "Random Oversampling + Logistic Regression": "Random Oversampling + Logistic Regression: שכפול מקרים חיוביים בנתוני האימון בלבד",
  "SMOTENC + Logistic Regression": "SMOTENC + Logistic Regression: יצירת מקרים חיוביים סינתטיים בנתוני האימון בלבד",
  "no resampling: errors on stroke cases are weighted ~19.6x higher in the loss": "ללא דגימה מחדש: טעות על מקרה שבץ שוקלת פי ~19.6 בפונקציית ההפסד",
  "Computed on saved validation scores only; the test set is never used. Experimental, not clinical policy.": "מחושב על ציוני Validation שמורים בלבד; סט הבדיקה לעולם אינו בשימוש. ניסוי אקדמי, לא מדיניות קלינית.",
  "Different approaches use different thresholds, so scores are not directly comparable; compare decisions.": "לגישות שונות ספים שונים, ולכן הציונים אינם ניתנים להשוואה ישירה; יש להשוות החלטות.",
  "Flagged by the research model (academic output, not a diagnosis)": "סומן על ידי המודל המחקרי (פלט אקדמי, לא אבחנה)",
  "Not flagged by the research model (not a guarantee of low risk)": "לא סומן על ידי המודל המחקרי (אין בכך הבטחה לסיכון נמוך)",
  "Raw CSV (5,110)": "קובץ CSV מקורי (5,110 רשומות)",
  "Split 60/20/20 (stratified)": "חלוקה 60/20/20 (מרובדת)",
  "Frozen decisions (hash)": "הקפאת ההחלטות (גיבוב)",
  "Test: one-time evaluation": "בדיקה (Test): הערכה חד־פעמית",
  "The request failed validation.": "הקלט לא עבר אימות.",
  "Internal server error.": "שגיאת שרת פנימית.",
  "gender 'Other' had a single training record: the average of the two gender thresholds was used; not evaluated for fairness": "למגדר Other הייתה רשומה אחת בלבד באימון: נעשה שימוש בממוצע שני ספי המגדר; לא נבדק מבחינת הוגנות.",
  "Field required": "שדה חובה",
};

const PATTERNS: [RegExp, (m: RegExpMatchArray) => string][] = [
  [/^The first-study selected model \(Threshold Adjustment by age group\) reduced the age-group recall gap to ([\d.]+) percentage points on Validation, but did not preserve it on Test, where the gap was ([\d.]+) percentage points\. It is not a fully fair model and not a validated medical model\.$/,
    (m) => `המודל שנבחר במחקר הראשון (Threshold Adjustment לפי קבוצת גיל) צמצם את פער ה־Recall בין קבוצות הגיל ל־${m[1]} נקודות אחוז ב־Validation, אך לא שימר זאת ב־Test, שם הפער היה ${m[2]} נקודות אחוז. זהו אינו מודל הוגן לחלוטין ואינו מודל רפואי מאומת.`],
  [/^fallback threshold ([\d.]+) used: no specific threshold for group '(.+)'$/, (m) => `נעשה שימוש בסף ברירת המחדל ${m[1]}: אין סף ייעודי לקבוצה '${m[2]}'.`],
  [/^age is outside the range seen in training \((.+)\): extrapolation, treat with extra caution$/, (m) => `הגיל מחוץ לטווח שנראה באימון (${m[1]}): אקסטרפולציה — יש להתייחס בזהירות יתרה.`],
  [/^gender 'Other' had a single training record: not evaluated for fairness$/, () => "למגדר Other הייתה רשומה אחת בלבד באימון: לא נבדק מבחינת הוגנות."],
  [/^only (\d+) positives \(<(\d+)\): recall\/FNR not reliable$/, (m) => `רק ${m[1]} מקרים חיוביים (פחות מ־${m[2]}): Recall ו־FNR אינם אמינים.`],
  [/^A group is evaluable only if the expected test positives \(20% of its positives\) >= (\d+) and n >= (\d+)$/, (m) => `קבוצה ניתנת להערכה רק אם מספר המקרים החיוביים הצפוי ב־Test (20% מהחיוביים שלה) ≥ ${m[1]} וגודלה ≥ ${m[2]}.`],
  [/^unknown model '(.+)'; available: .*$/, (m) => `מודל לא מוכר '${m[1]}'.`],
  [/^Input should be less than or equal to (.+)$/, (m) => `הערך חייב להיות קטן או שווה ל־${m[1]}`],
  [/^Input should be greater than or equal to (.+)$/, (m) => `הערך חייב להיות גדול או שווה ל־${m[1]}`],
  [/^Input should be a valid (number|integer).*$/, () => "יש להזין מספר תקין"],
  [/^Input should be .*$/, () => "ערך לא תקין"],
];

export function he(s: string): string {
  const hit = EXACT[s];
  if (hit) return hit;
  for (const [re, fn] of PATTERNS) {
    const m = s.match(re);
    if (m) return fn(m);
  }
  return s;
}

/** Recursively translates every known English string in an API payload (keys and numbers untouched). */
export function heDeep<T>(v: T): T {
  if (typeof v === "string") return he(v) as unknown as T;
  if (Array.isArray(v)) return v.map(heDeep) as unknown as T;
  if (v && typeof v === "object") return Object.fromEntries(Object.entries(v as Record<string, unknown>).map(([k, x]) => [k, heDeep(x)])) as T;
  return v;
}


