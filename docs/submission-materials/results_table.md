# טבלת תוצאות סופית — FairMed AI

כל הערכים נקראים מ־`results/final_comparison.json` (Validation) ו־`results/test_evaluation.json` (Test, הוערך פעם אחת לאחר ההקפאה). אין חישוב מחדש. ערך שאינו מוגדר מסומן "לא מוגדר" ולא 0.

## Validation (n=1,022; 50 חיוביים)

### מדדי ביצועים

| גישה | התערבות | Accuracy | Balanced Acc | Precision | Recall | F1 | F2 | Specificity | FPR | FNR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (Logistic Regression) | — | 95.2% | 51.0% | 100.0% | 2.0% | 3.9% | 0.025 | 100.0% | 0.0% | 98.0% | 0.819 | 0.210 |
| Random Oversampling | Pre-processing | 83.8% | 74.4% | 17.8% | 64.0% | 27.8% | 0.421 | 84.8% | 15.2% | 36.0% | 0.821 | 0.215 |
| SMOTENC | Pre-processing | 84.1% | 72.7% | 17.4% | 60.0% | 27.0% | 0.403 | 85.4% | 14.6% | 40.0% | 0.806 | 0.167 |
| Class Weighting | In-processing | 73.0% | 72.5% | 12.1% | 72.0% | 20.7% | 0.361 | 73.0% | 27.0% | 28.0% | 0.820 | 0.219 |
| Threshold Adjustment (Selected Research Model) | Post-processing | 71.9% | 67.2% | 10.4% | 62.0% | 17.8% | 0.311 | 72.4% | 27.6% | 38.0% | 0.819 | 0.210 |

### מדדי הוגנות

| גישה | פער Recall מגדר | פער Recall גיל (3 קבוצות) | Equalized Odds מגדר | Equalized Odds גיל | Demographic Parity מגדר | Demographic Parity גיל | Disparate Impact מגדר | Disparate Impact גיל |
|---|---|---|---|---|---|---|---|---|
| Baseline (Logistic Regression) | 3.1% | 5.0% | 3.1% | 5.0% | 0.2% | 1.0% | 0.000 | 0.000 |
| Random Oversampling | 12.8% | 87.9% | 12.8% | 93.8% | 0.4% | 93.7% | 0.977 | 0.015 |
| SMOTENC | 1.7% | 82.9% | 1.7% | 87.1% | 0.6% | 87.4% | 0.964 | 0.011 |
| Class Weighting | 9.0% | 92.9% | 9.0% | 92.9% | 0.6% | 92.6% | 0.979 | 0.074 |
| Threshold Adjustment (Selected Research Model) | 33.3% | 4.3% | 33.3% | 25.8% | 6.5% | 24.5% | 0.804 | 0.505 |

### מטריצות בלבול (TP / FN / FP / TN)

| גישה | TP (זוהו) | FN (הוחמצו) | FP (התרעות שווא) | TN |
|---|---|---|---|---|
| Baseline (Logistic Regression) | 1 | 49 | 0 | 972 |
| Random Oversampling | 32 | 18 | 148 | 824 |
| SMOTENC | 30 | 20 | 142 | 830 |
| Class Weighting | 36 | 14 | 262 | 710 |
| Threshold Adjustment (Selected Research Model) | 31 | 19 | 268 | 704 |

## Test (n=1,022; 50 חיוביים — הערכה חד־פעמית)

### מדדי ביצועים

| גישה | התערבות | Accuracy | Balanced Acc | Precision | Recall | F1 | F2 | Specificity | FPR | FNR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (Logistic Regression) | — | 95.2% | 51.0% | 100.0% | 2.0% | 3.9% | 0.025 | 100.0% | 0.0% | 98.0% | 0.855 | 0.207 |
| Random Oversampling | Pre-processing | 84.8% | 77.8% | 20.0% | 70.0% | 31.1% | 0.467 | 85.6% | 14.4% | 30.0% | 0.855 | 0.203 |
| SMOTENC | Pre-processing | 85.0% | 77.9% | 20.2% | 70.0% | 31.4% | 0.469 | 85.8% | 14.2% | 30.0% | 0.852 | 0.205 |
| Class Weighting | In-processing | 76.0% | 77.0% | 14.3% | 78.0% | 24.1% | 0.412 | 75.9% | 24.1% | 22.0% | 0.851 | 0.192 |
| Threshold Adjustment (Selected Research Model) | Post-processing | 74.5% | 65.7% | 10.5% | 56.0% | 17.7% | 0.300 | 75.4% | 24.6% | 44.0% | 0.855 | 0.207 |

### מדדי הוגנות

| גישה | פער Recall מגדר | פער Recall גיל (3 קבוצות) | Equalized Odds מגדר | Equalized Odds גיל | Demographic Parity מגדר | Demographic Parity גיל | Disparate Impact מגדר | Disparate Impact גיל |
|---|---|---|---|---|---|---|---|---|
| Baseline (Logistic Regression) | 3.1% | 5.0% | 3.1% | 5.0% | 0.2% | 1.0% | 0.000 | 0.000 |
| Random Oversampling | 3.5% | 87.9% | 3.5% | 90.5% | 1.0% | 91.0% | 0.943 | 0.013 |
| SMOTENC | 5.2% | 80.7% | 5.2% | 87.0% | 1.5% | 88.1% | 0.913 | 0.013 |
| Class Weighting | 0.3% | 78.6% | 1.5% | 95.6% | 1.0% | 95.3% | 0.962 | 0.047 |
| Threshold Adjustment (Selected Research Model) | 16.7% | 50.7% | 16.7% | 50.7% | 9.8% | 13.1% | 0.695 | 0.616 |

### מטריצות בלבול (TP / FN / FP / TN)

| גישה | TP (זוהו) | FN (הוחמצו) | FP (התרעות שווא) | TN |
|---|---|---|---|---|
| Baseline (Logistic Regression) | 1 | 49 | 0 | 972 |
| Random Oversampling | 35 | 15 | 140 | 832 |
| SMOTENC | 35 | 15 | 138 | 834 |
| Class Weighting | 39 | 11 | 234 | 738 |
| Threshold Adjustment (Selected Research Model) | 28 | 22 | 239 | 733 |

## ספי ההחלטה של המודל שנבחר (נקבעו על Validation בלבד)

| קבוצת גיל | סף |
|---|---|
| 60-74 | 0.13 |
| 75+ | 0.19 |
| <60 | 0.02 |
| Fallback (קבוצה ללא סף ייעודי) | 0.095 |

## הממצא המרכזי

פער Recall בין קבוצות גיל של המודל שנבחר: **4.3 נק׳ ב־Validation** מול **50.7 נק׳ ב־Test**. השיפור לא נשמר. המודל אינו עומד בדרישת ההוגנות המגדרית (דרישה הנדסית שלנו, לא של המרצה). פער ביצועים אינו הוכחה לאפליה.
