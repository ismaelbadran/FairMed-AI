"""Builds notebooks/04b_smotenc_consistency.ipynb (sensitivity analysis, D-32)."""
import nbformat as nbf
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks"
HDR = '''
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from ml import config as C
from ml.experiments import *
from ml.fairness import bootstrap_fairness
from ml import mitigation as MT
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid"); pd.set_option("display.width", 200)
train, val = load_splits(); y_val = val[C.TARGET].to_numpy(); sens_val = sens_of(val)   # TEST set never loaded
orig = load_experiment("smotenc"); s_orig = load_predictions("smotenc")["score"].to_numpy()
'''
cells = [
 ("md", """# ניסוי רגישות — SMOTENC עם תיקון אי־העקביות `bmi_missing` ↔ BMI (D-32)
בניסוי המקורי נמצאו 38 מתוך 1,309 דוגמאות סינתטיות (2.9%) עם `bmi_missing=1` אך BMI מאונטרפל (שילוב לא הגיוני).
כאן מתקנים **רק** את זה: בשורות סינתטיות עם דגל חסר, ה־BMI נקבע לחציון המושלם (כמו בשורות המקוריות). אותם זרעים, אותו Logistic Regression, אותו כלל בחירת יחס (F2 על Validation, סף 0.5).

> **התוצאות המקוריות נשמרות בנפרד (`exp_smotenc.json`) ואינן מוחלפות.** הגרסה המתוקנת נשמרת ב־`exp_smotenc_consistent.json`. גישת SMOTENC הרשמית בהשוואה הסופית היא המקורית (נקבע מראש)."""),
 ("code", HDR),
 ("code", '''
rows, scores_by, models_by = ratio_search(lambda r: MT.smotenc_pipeline(r, fix_bmi=True), train, val)
st = pd.DataFrame(rows); SEL = select_ratio(rows)
show = ["ratio","predicted_pos","tp","fp","recall","precision","fpr","f2","balanced_accuracy","accuracy","roc_auc","pr_auc","gender_recall_gap","age_recall_gap"]
display(st[show].round(3)); print(">>> selected ratio (corrected):", SEL, "| original selected:", orig["params"]["selected_ratio"])
model, s_val = models_by[SEL], scores_by[SEL]
_, synth_fixed, chk_fixed = MT.smotenc_synthetic(train, SEL, fix_bmi=True)
_, synth_orig, chk_orig = MT.smotenc_synthetic(train, orig["params"]["selected_ratio"], fix_bmi=False)
rule = "bmi_missing=1 but bmi != imputed median"
print("inconsistent synthetic rows -> original:", chk_orig["rules"][rule]["synthetic"], "| corrected:", chk_fixed["rules"][rule]["synthetic"])
print({k: chk_fixed[k] for k in ["invalid_categorical_values","invalid_binary_values","rows_with_unseen_category_pair"]}, chk_fixed["numeric_outside_minority_range"])
'''),
 ("md", "## השוואה: מקורי מול מתוקן (Validation, סף 0.5)"),
 ("code", '''
ev = evaluate_scores(y_val, s_val, sens_val); eo = orig["evaluation"]
keys = ["accuracy","balanced_accuracy","precision","recall","f1","fpr","fnr","roc_auc","pr_auc","tp","fn","fp"]
cmp = pd.DataFrame({"SMOTENC original": {k: eo["overall"][k] for k in keys}, "SMOTENC corrected": {k: ev["overall"][k] for k in keys}})
g0, g1 = gap_summary(eo), gap_summary(ev)
for k in ["gender_recall_gap","age_recall_gap","eq_odds_gender","eq_odds_age","dp_diff_gender","dp_diff_age","disp_impact_gender","disp_impact_age","min_group_recall_gender","min_group_recall_age"]:
    cmp.loc[k] = [g0[k], g1[k]]
display(cmp.round(4))
pred_o, pred_c = (s_orig >= .5).astype(int), (s_val >= .5).astype(int)
print("validation rows whose decision changed:", int((pred_o != pred_c).sum()), "of", len(pred_o), "| max |score difference|:", float(np.abs(s_orig - s_val).max()))
BOOT = bootstrap_fairness(y_val, {"original": pred_o, "corrected": pred_c}, boot_groups(val), n_boot=1000, reference="original")
d = BOOT["overall"]["_delta_vs_ref"]["corrected"]
for k in ["overall_recall", "overall_fpr", "tp", "fp"]:
    print(f"corrected - original  {k}: mean {d[k]['mean']:+.3f}  interval [{d[k]['ci_low']:+.3f}, {d[k]['ci_high']:+.3f}]  (approximate, see ci_coverage.json)")
cv = cv_stability(lambda: MT.smotenc_pipeline(SEL, fix_bmi=True), train, 5, 5)
print("CV (train only) overall recall corrected:", {m: round(v, 3) for m, v in cv["summary"]["overall|all"]["recall"].items()}, "| original:", {m: round(v, 3) for m, v in orig["cv_train_only"]["summary"]["overall|all"]["recall"].items()})
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
plot_confusion(ax[0], eo["overall"], "SMOTENC original", "Greys"); plot_confusion(ax[1], ev["overall"], "SMOTENC corrected", "Blues")
plot_group_bars(ax[2], {"original": eo["fairness"], "corrected": ev["fairness"]}, C.SENSITIVE_AGE_ALT, "recall")
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "smotenc_consistency.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
 ("md", "**מסקנה** נקרא מהמספרים למעלה: אם ההבדלים נמצאים בתוך אי־הוודאות, התיקון אינו משנה את מסקנות SMOTENC. הרווחים מקורבים בלבד (כיסוי נבדק ב־`results/ci_coverage.json`)."),
 ("code", '''
joblib.dump(model, C.MODELS_DIR / "smotenc_consistent_logreg.joblib"); save_predictions("smotenc_consistent", val, s_val)
save_experiment("smotenc_consistent", {"name": "smotenc_consistent", "type": "Pre-processing (sensitivity analysis)", "method": "SMOTENC + BMI-consistency fix + Logistic Regression",
    "params": {"selected_ratio": SEL, "fix_bmi": True, "selection_rule": "max validation F2 @0.5, tie -> smaller ratio", "official_candidate": False},
    "threshold": C.DECISION_THRESHOLD, "evaluation": ev, "selection_table": rows, "synthetic_checks": chk_fixed, "original_synthetic_checks": chk_orig,
    "bootstrap_vs_original": BOOT, "cv_train_only": cv, "model_file": "models/smotenc_consistent_logreg.joblib",
    "val_predictions_file": "results/predictions/val_smotenc_consistent.csv"})
print("saved exp_smotenc_consistent.json (original exp_smotenc.json untouched)")
'''),
]
nb = nbf.v4.new_notebook()
nb["cells"] = [nbf.v4.new_markdown_cell(c.strip()) if t == "md" else nbf.v4.new_code_cell(c.strip()) for t, c in cells]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, NB / "04b_smotenc_consistency.ipynb"); print("wrote 04b")
