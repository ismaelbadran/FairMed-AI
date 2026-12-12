"""Builds docs/submission-materials/ from the SAVED research results only (no training, no tuning, no Test rows).
Writes tables (md + csv) and copies existing figures/screenshots. Usage: .venv\\Scripts\\python.exe scripts\\build_submission_materials.py
Narrative files (methods, selection rationale, conclusions, limitations, sources) are hand-written in the same folder and are not touched.
"""
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "submission-materials"
J = lambda p: json.load(open(ROOT / p, encoding="utf-8"))
VAL, TST = J("results/final_comparison.json")["approaches"], J("results/test_evaluation.json")["approaches"]
ORDER = ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"]
NAME = {"baseline": "Baseline (Logistic Regression)", "oversampling": "Random Oversampling", "smotenc": "SMOTENC", "class_weighting": "Class Weighting", "threshold": "Threshold Adjustment (Selected Research Model)"}
KIND = {"baseline": "—", "oversampling": "Pre-processing", "smotenc": "Pre-processing", "class_weighting": "In-processing", "threshold": "Post-processing"}
pc = lambda v: "לא מוגדר" if v is None else f"{v * 100:.1f}%"
nm = lambda v: "לא מוגדר" if v is None else f"{v:.3f}"
(OUT / "graphs").mkdir(parents=True, exist_ok=True); (OUT / "screenshots").mkdir(exist_ok=True)

METRICS = [("accuracy", "Accuracy", pc), ("balanced_accuracy", "Balanced Acc", pc), ("precision", "Precision", pc), ("recall", "Recall", pc), ("f1", "F1", pc), ("f2", "F2", nm),
           ("specificity", "Specificity", pc), ("fpr", "FPR", pc), ("fnr", "FNR", pc), ("roc_auc", "ROC-AUC", nm), ("pr_auc", "PR-AUC", nm)]
FAIR = [("gender_recall_gap", "פער Recall מגדר", pc), ("age_recall_gap", "פער Recall גיל (3 קבוצות)", pc), ("eq_odds_gender", "Equalized Odds מגדר", pc), ("eq_odds_age", "Equalized Odds גיל", pc),
        ("dp_diff_gender", "Demographic Parity מגדר", pc), ("dp_diff_age", "Demographic Parity גיל", pc), ("disp_impact_gender", "Disparate Impact מגדר", nm), ("disp_impact_age", "Disparate Impact גיל", nm)]

md = ["# טבלת תוצאות סופית — FairMed AI", "",
      "כל הערכים נקראים מ־`results/final_comparison.json` (Validation) ו־`results/test_evaluation.json` (Test, הוערך פעם אחת לאחר ההקפאה). אין חישוב מחדש. ערך שאינו מוגדר מסומן \"לא מוגדר\" ולא 0.", ""]
rows_csv = []
for split, src in (("Validation (n=1,022; 50 חיוביים)", VAL), ("Test (n=1,022; 50 חיוביים — הערכה חד־פעמית)", TST)):
    key = "validation" if split.startswith("Val") else "test"
    md += [f"## {split}", "", "### מדדי ביצועים", "", "| גישה | התערבות | " + " | ".join(m[1] for m in METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
    for m in ORDER:
        o = src[m]["evaluation"]["overall"]
        md.append(f"| {NAME[m]} | {KIND[m]} | " + " | ".join(f(o.get(k)) for k, _, f in METRICS) + " |")
        rows_csv.append({"split": key, "approach": NAME[m], "intervention": KIND[m], **{lbl: o.get(k) for k, lbl, _ in METRICS}, **{f"{n}_count": o[n] for n in ("tp", "fn", "fp", "tn")},
                         **{lbl: src[m]["headline"].get(k) for k, lbl, _ in FAIR}})
    md += ["", "### מדדי הוגנות", "", "| גישה | " + " | ".join(f[1] for f in FAIR) + " |", "|" + "---|" * (len(FAIR) + 1)]
    for m in ORDER:
        h = src[m]["headline"]; md.append(f"| {NAME[m]} | " + " | ".join(f(h.get(k)) for k, _, f in FAIR) + " |")
    md += ["", "### מטריצות בלבול (TP / FN / FP / TN)", "", "| גישה | TP (זוהו) | FN (הוחמצו) | FP (התרעות שווא) | TN |", "|---|---|---|---|---|"]
    for m in ORDER:
        o = src[m]["evaluation"]["overall"]; md.append(f"| {NAME[m]} | {o['tp']} | {o['fn']} | {o['fp']} | {o['tn']} |")
    md.append("")

p = J("models/threshold_policies.json")["baseline|age"]
md += ["## ספי ההחלטה של המודל שנבחר (נקבעו על Validation בלבד)", "", "| קבוצת גיל | סף |", "|---|---|"] + [f"| {g} | {v} |" for g, v in sorted(p["thresholds"].items())] + [f"| Fallback (קבוצה ללא סף ייעודי) | {p['default']} |", "",
       "## הממצא המרכזי", "",
       f"פער Recall בין קבוצות גיל של המודל שנבחר: **{VAL['threshold']['headline']['age_recall_gap'] * 100:.1f} נק׳ ב־Validation** מול **{TST['threshold']['headline']['age_recall_gap'] * 100:.1f} נק׳ ב־Test**. השיפור לא נשמר. המודל אינו עומד בדרישת ההוגנות המגדרית (דרישה הנדסית שלנו, לא של המרצה). פער ביצועים אינו הוכחה לאפליה.", ""]
(OUT / "results_table.md").write_text("\n".join(md), encoding="utf-8")
with open(OUT / "results_table.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys())); w.writeheader(); w.writerows(rows_csv)

GRAPHS = ["eda_target_distribution", "eda_age", "eda_gender", "eda_stroke_rate_by_features", "eda_correlation", "eda_intersectional", "baseline_curves", "baseline_recall_by_group", "oversampling_distribution",
          "smotenc_distribution", "class_weighting_weights", "threshold_tradeoff_pareto", "comparison_metrics", "comparison_gaps", "comparison_roc_pr", "comparison_confusion", "comparison_groups",
          "final_comparison_validation", "final_comparison_test", "final_confusion_validation", "final_confusion_test"]
copied = []
for g in GRAPHS:
    s = ROOT / "results" / "graphs" / f"{g}.png"
    if s.exists():
        shutil.copy2(s, OUT / "graphs" / s.name); copied.append(s.name)
for s in sorted((ROOT / "docs" / "screenshots").glob("*.png")):
    shutil.copy2(s, OUT / "screenshots" / s.name)
print("tables written; graphs:", len(copied), "of", len(GRAPHS), "; screenshots:", len(list((OUT / "screenshots").glob("*.png"))))
missing = [g for g in GRAPHS if g + ".png" not in copied]
if missing:
    print("missing graphs:", missing)
