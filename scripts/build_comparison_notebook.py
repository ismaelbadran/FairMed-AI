"""Builds notebooks/07_comparison.ipynb (phase 10): validation-only comparison -> pre-registered selection -> freeze -> single test evaluation."""
import nbformat as nbf
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks"
cells = []
md = lambda s: cells.append(("md", s))
code = lambda s: cells.append(("code", s))

md("""# שלב 10 — השוואה סופית, בחירת מודל והערכה סופית על Test
**חלק א׳ (Validation בלבד):** השוואת 5 גישות + כל הווריאציות של Post-processing, ובחירת מנצח לפי הכלל שנקבע מראש (D-26).
**חלק ב׳ — הקפאה:** שמירת המודלים, הספים וכללי ההערכה עם גיבוב (`results/frozen_decisions.json`).
**חלק ג׳ — Test (פעם אחת):** `ml.final_evaluation.run_final_test()` מסרבת לרוץ בלי קובץ הקפאה תקין, ואינה מכווננת דבר. אם התוצאות שונות מה־Validation — מדווחים, **ולא משנים את המנצח בדיעבד**.""")
code('''
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from ml import config as C
from ml.experiments import *
from ml import thresholds as T, selection as SEL, final_evaluation as FE
from ml.fairness import bootstrap_fairness, newcombe_diff_ci
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid"); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
train, val = load_splits(); y = val[C.TARGET].to_numpy(); SENSV = T.sens_frame(val)       # TEST NOT LOADED in parts A/B
TE = json.load(open(C.RESULTS_DIR / "threshold_experiments.json", encoding="utf-8"))
CV = json.load(open(C.RESULTS_DIR / "comparison_phase6_8.json", encoding="utf-8"))["cv_train_only"]
APPROACH = {"baseline": "Baseline", "oversampling": "Random Oversampling", "smotenc": "SMOTENC", "class_weighting": "Class Weighting"}
MODEL_FILE = {m: f"models/{m}_logreg.joblib" for m in APPROACH}
# every candidate = (key, label, model, evaluation, resampled recall for the stability check, policy-dict)
CAND = {}
for m in APPROACH:
    ev = load_experiment(m)["evaluation"]
    CAND[m] = {"label": APPROACH[m], "model": m, "ev": ev, "resampled": CV[m]["summary"]["overall|all"]["recall"]["mean"], "policy": {"threshold": 0.5}, "kind": "balancing" if m != "baseline" else "reference"}
for k, lab in [("global", "Threshold: uniform (F2-optimal)"), ("gender", "Threshold: by gender"), ("age", "Threshold: by age group")]:
    rec = TE["variants"][f"baseline|{k}"]
    CAND[f"threshold_{k}"] = {"label": lab, "model": "baseline", "ev": rec["evaluation"], "resampled": TE["crossfit"][k]["mean"]["recall"], "policy": rec["policy"], "kind": "post-processing variant"}
print({k: round(v["ev"]["overall"]["recall"], 3) for k, v in CAND.items()})
''')
md("""## 1. בחירת הווריאציה שמייצגת את גישה 5 (Threshold Adjustment) — D-27
אותו כלל D-26 (שערים → הוגנות → פער → F2 → FPR → יציבות) על שלוש הווריאציות. וריאציות על מודלי האיזון נשארות חקרניות (בטבלה המפורטת בלבד).""")
code('''
VARS = ["threshold_global", "threshold_gender", "threshold_age"]
rk = SEL.rank([SEL.evaluate_candidate(k, CAND[k]["ev"], CAND[k]["resampled"]) for k in VARS])
display(pd.DataFrame([{"rank": r["rank"], "variant": r["name"], "admissible": r["admissible"], "fairness reqs met (of 2)": r["fairness_met"]["n"], "worst recall gap": r["worst_recall_gap"], "F2": r["f2"],
                       "FPR": r["fpr"], "stable": r["stable"], "unmet": "; ".join(r["unmet_requirements"])} for r in rk]).round(3))
TA = rk[0]["name"]; print(">>> variant representing 'Threshold Adjustment':", TA)
CAND["threshold"] = {**CAND[TA], "label": "Threshold Adjustment (" + CAND[TA]["label"].split(": ")[1] + ")"}
''')
md("""## 2. השוואה ראשית — 5 גישות (Validation, 50 חיוביים מתוך 1,022)""")
code('''
FIVE = ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"]
def row(k):
    c = CAND[k]; o = c["ev"]["overall"]; h = gap_summary(c["ev"])
    return {"approach": c["label"], "TP": o["tp"], "FN": o["fn"], "FP": o["fp"], "Recall": o["recall"], "Precision": o["precision"], "FPR": o["fpr"], "F2": o["f2"], "Accuracy": o["accuracy"], "Balanced Acc": o["balanced_accuracy"],
            "ROC-AUC (score)": o["roc_auc"], "PR-AUC (score)": o["pr_auc"], "gender recall gap": h["gender_recall_gap"], "gender min recall": h["min_group_recall_gender"], "EO gender": h["eq_odds_gender"], "DP gender": h["dp_diff_gender"],
            "age recall gap": h["age_recall_gap"], "age min recall": h["min_group_recall_age"], "EO age": h["eq_odds_age"], "DP age": h["dp_diff_age"], "meets gender req": h["meets_target_gender"], "meets age req": h["meets_target_age"]}
MAIN = pd.DataFrame([row(k) for k in FIVE]); display(MAIN.set_index("approach").T.round(3))
''')
code('''
# detailed table: ALL post-processing variants tested (4 models x {global, gender, age}) + threshold 0.5 of each model
det = []
for m in APPROACH:
    c = CAND[m]; h = gap_summary(c["ev"]); o = c["ev"]["overall"]
    det.append({"model": m, "variant": "threshold 0.5", "official_candidate": True, "thresholds": 0.5, "status": "-", "TP": o["tp"], "FP": o["fp"], "Recall": o["recall"], "Precision": o["precision"], "FPR": o["fpr"], "F2": o["f2"],
                "gender gap": h["gender_recall_gap"], "age gap": h["age_recall_gap"], "meets gender": h["meets_target_gender"], "meets age": h["meets_target_age"]})
for key, rec in TE["variants"].items():
    m, k = key.split("|"); o = rec["evaluation"]["overall"]; h = rec["headline"]
    det.append({"model": m, "variant": k + " thresholds", "official_candidate": m == "baseline", "thresholds": rec["policy"]["thresholds"] or rec["policy"]["default"], "status": rec["policy"]["status"], "TP": o["tp"], "FP": o["fp"], "Recall": o["recall"],
                "Precision": o["precision"], "FPR": o["fpr"], "F2": o["f2"], "gender gap": h["gender_recall_gap"], "age gap": h["age_recall_gap"], "meets gender": h["meets_target_gender"], "meets age": h["meets_target_age"]})
DET = pd.DataFrame(det); display(DET.round(3))
''')
md("""## 3. בחירת המנצח לפי הכלל שנקבע מראש (D-26)""")
code('''
ranked = SEL.rank([SEL.evaluate_candidate(k, CAND[k]["ev"], CAND[k]["resampled"]) for k in FIVE])
display(pd.DataFrame([{"rank": r["rank"], "approach": CAND[r["name"]]["label"], "admissible (gates)": r["admissible"], "gate recall/FPR/precision": "/".join("ok" if r["gates"][g] else "FAIL" for g in ["recall", "fpr", "precision"]),
                       "fairness reqs met": r["fairness_met"]["n"], "worst recall gap": r["worst_recall_gap"], "F2": r["f2"], "FPR": r["fpr"], "resampled recall": r["resampled_recall"], "stable": r["stable"],
                       "unmet requirements": "; ".join(r["unmet_requirements"])} for r in ranked]).round(3))
VERDICT = SEL.verdict(ranked); WIN = VERDICT["winner"]
print("WINNER (pre-registered rule):", CAND[WIN]["label"]); print(VERDICT["statement"])
''')
code('''
# sensitivity of the verdict to the engineering choices (the fairness target and the gates are NOT changed; this only shows how fragile the ranking is)
rows = []
for floor in C.RECALL_FLOOR_SENSITIVITY:
    r = {"min-recall floor": floor}
    for k in FIVE:
        h = gap_summary(CAND[k]["ev"]); r[CAND[k]["label"]] = f"gender {'Y' if (h['gender_recall_gap'] or 9) <= .05 and (h['min_group_recall_gender'] or 0) >= floor else 'n'} / age {'Y' if (h['age_recall_gap'] or 9) <= .05 and (h['min_group_recall_age'] or 0) >= floor else 'n'}"
    rows.append(r)
display(pd.DataFrame(rows).set_index("min-recall floor"))
# paired bootstrap of the five decisions (validation sampling uncertainty only; approximate - see ci_coverage.json)
S_ = {m: load_predictions(m).score.to_numpy() for m in APPROACH}
DEC = {m: (S_[m] >= .5).astype(int) for m in APPROACH}
pol = T.ThresholdPolicy.from_dict(CAND["threshold"]["policy"]); DEC["threshold"] = pol.decide_df(S_["baseline"], val)
BOOT = bootstrap_fairness(y, {k: DEC[k] for k in FIVE}, boot_groups(val), n_boot=1000, reference="baseline")
d = BOOT["overall"]["_delta_vs_ref"]
print(pd.DataFrame({k: {m: f"{d[k][m]['mean']:+.3f} [{d[k][m]['ci_low']:+.3f}, {d[k][m]['ci_high']:+.3f}]" for m in ["overall_recall", "overall_fpr"]} for k in FIVE[1:]}).T.to_string())
print("paired check: recomputed decisions reproduce saved counts:", all(int(DEC[k].sum()) == CAND[k]["ev"]["overall"]["tp"] + CAND[k]["ev"]["overall"]["fp"] for k in FIVE))
''')
code('''
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8)); labs = [CAND[k]["label"].replace(" (", "\\n(") for k in FIVE]; x = np.arange(5)
for off, col, c in [(-.27, "Recall", "#2563eb"), (0, "FPR", "#dc2626"), (.27, "F2", "#14b8a6")]:
    ax[0].bar(x + off, MAIN[col], .26, label=col, color=c)
ax[0].set_xticks(x); ax[0].set_xticklabels(labs, fontsize=7); ax[0].legend(); ax[0].set_title("Recall / FPR / F2 (validation)")
for off, col, c in [(-.2, "gender recall gap", "#7c3aed"), (.2, "age recall gap", "#f59e0b")]:
    ax[1].bar(x + off, MAIN[col] * 100, .38, label=col, color=c)
ax[1].axhline(5, color="k", ls="--", lw=1); ax[1].set_xticks(x); ax[1].set_xticklabels(labs, fontsize=7); ax[1].legend(); ax[1].set_title("Recall gaps (pp); dashed = 5pp target")
w = .16
for i, k in enumerate(FIVE):
    g = CAND[k]["ev"]["fairness"][C.SENSITIVE_AGE_ALT]["groups"]; ax[2].bar(np.arange(3) + (i - 2) * w, [g[a]["recall"] or 0 for a in ["<60", "60-74", "75+"]], w, label=CAND[k]["label"][:22])
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["<60", "60-74", "75+"]); ax[2].axhline(.5, color="k", ls=":", lw=1); ax[2].legend(fontsize=6.5); ax[2].set_title("Recall by age group (validation)")
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "final_comparison_validation.png", dpi=150, bbox_inches="tight"); plt.show()
fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
for a, k in zip(ax, FIVE): plot_confusion(a, CAND[k]["ev"]["overall"], CAND[k]["label"][:26], "Blues")
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "final_confusion_validation.png", dpi=150, bbox_inches="tight"); plt.show()
''')
md("""## 4. הקפאה (לפני כל מגע ב־Test)
נשמרים: המודלים (גיבוב SHA-256), הספים, כללי ההערכה והקונפיגורציה. כל שינוי אחרי ההקפאה יגרום לכישלון של ההערכה הסופית.""")
code('''
# integrity: saved models reproduce the saved validation scores (so test uses exactly the models whose validation results are reported)
import joblib
from ml.preprocessing import model_input
for m in APPROACH:
    s = joblib.load(C.ROOT / MODEL_FILE[m]).predict_proba(model_input(val))[:, 1]
    assert np.allclose(s, S_[m], atol=1e-9), m
print("saved models reproduce saved validation scores: OK")
WIN_POLICY = CAND[WIN]["policy"]
approaches = {m: {"model_file": MODEL_FILE[m], "policy": {"threshold": 0.5}} for m in APPROACH}
approaches["threshold"] = {"model_file": MODEL_FILE["baseline"], "policy": CAND["threshold"]["policy"]}
(C.MODELS_DIR / "final_threshold_policy.json").write_text(json.dumps(CAND["threshold"]["policy"], indent=2, ensure_ascii=False), encoding="utf-8")
frozen = FE.freeze(approaches, WIN, {"selection_rule": "docs/DECISIONS.md D-26", "verdict": VERDICT, "threshold_variant": TA,
                                      "ranking": [{k: r[k] for k in ["rank", "name", "admissible", "stable", "worst_recall_gap", "f2", "fpr", "unmet_requirements"]} for r in ranked]})
print("frozen:", FE.FROZEN.name, "| winner:", frozen["winner"], "| test used so far: NO")
''')
code('''
FINAL = {"dataset_split": "validation", "n": int(len(y)), "positives": int(y.sum()), "test_used": False, "rule": "D-26 (pre-registered before phase 9-10 experiments)", "metric_docs": TE["metric_docs"],
         "approaches": {k: {"label": CAND[k]["label"], "model_file": MODEL_FILE[CAND[k]["model"]], "policy": CAND[k]["policy"], "kind": CAND[k]["kind"], "evaluation": CAND[k]["ev"], "headline": gap_summary(CAND[k]["ev"]),
                           "resampled_recall": CAND[k]["resampled"], "resampled_source": "CV on train (5x5)" if k in APPROACH else "cross-fit on validation (5x5)"} for k in FIVE},
         "main_table": MAIN.to_dict("records"), "all_variants_table": DET.assign(thresholds=DET.thresholds.astype(str)).to_dict("records"), "threshold_variant_ranking": rk,
         "ranking": ranked, "verdict": VERDICT, "bootstrap_paired_vs_baseline": BOOT, "ci_note": "approximate; see results/ci_coverage.json"}
(C.RESULTS_DIR / "final_comparison.json").write_text(json.dumps(clean(FINAL), ensure_ascii=False, indent=2), encoding="utf-8")
FEATS = {"numeric": C.NUMERIC_FEATURES if hasattr(C, "NUMERIC_FEATURES") else None}
BEST = {"winner": WIN, "label": CAND[WIN]["label"], "selected_on": "validation only (D-26)", "full_success": VERDICT["full_success"], "unmet_requirements": VERDICT["unmet_requirements"], "statement": VERDICT["statement"],
        "model_file": MODEL_FILE[CAND[WIN]["model"]], "threshold_policy": CAND[WIN]["policy"],
        "serving": {"input_columns": list(model_input(val.head(1)).columns), "score": "model.predict_proba(X)[:,1]; decision = score >= threshold(group)",
                    "group_attribute": CAND[WIN]["policy"].get("attribute"), "age_bins": C.AGE_BINS_ALT, "age_labels": C.AGE_LABELS_ALT, "fallback": "groups without a threshold use `default`",
                    "disclaimers": ["Academic prototype, not a clinical tool.", "Scores are NOT calibrated medical probabilities.", "Group thresholds are an academic experiment, not validated medical policy.",
                                    "No treatment recommendations; do not collect personal medical data."]},
        "validation_summary": {k: v for k, v in row(WIN).items()}, "frozen_file": "results/frozen_decisions.json"}
(C.RESULTS_DIR / "best_model.json").write_text(json.dumps(clean(BEST), ensure_ascii=False, indent=2), encoding="utf-8"); print("saved final_comparison.json, best_model.json")
''')
md("""## 5. הערכה סופית על Test — פעם אחת, לאחר הקפאה
חמש הגישות המוגדרות מראש, ללא כוונון וללא אימון מחדש.""")
code('''
TEST = FE.run_final_test()          # reads data/processed/test.csv ONLY inside ml.final_evaluation, after verifying hashes
print("test rows:", TEST["n"], "positives:", TEST["positives"])
def trow(k, src):
    a = src["approaches"][k]; o = a["evaluation"]["overall"]; h = a["headline"]
    return {"approach": CAND[k]["label"], "TP": o["tp"], "FN": o["fn"], "FP": o["fp"], "Recall": o["recall"], "Precision": o["precision"], "FPR": o["fpr"], "F2": o["f2"], "Accuracy": o["accuracy"], "Balanced Acc": o["balanced_accuracy"],
            "ROC-AUC": o["roc_auc"], "PR-AUC": o["pr_auc"], "gender gap": h["gender_recall_gap"], "gender min recall": h["min_group_recall_gender"], "EO gender": h["eq_odds_gender"], "age gap": h["age_recall_gap"],
            "age min recall": h["min_group_recall_age"], "EO age": h["eq_odds_age"], "meets gender": h["meets_target_gender"], "meets age": h["meets_target_age"]}
TT = pd.DataFrame([trow(k, TEST) for k in FIVE]); display(TT.set_index("approach").T.round(3))
''')
code('''
def gtab(k, attr):
    g = TEST["approaches"][k]["evaluation"]["fairness"][attr]["groups"]
    return pd.DataFrame({a: {"n": v["n"], "pos": v["positives"], "TP": v.get("tp"), "FN": v.get("fn"), "FP": v.get("fp"), "Recall": v["recall"], "Recall 95% Wilson": None if v.get("recall_ci") is None else f"[{v['recall_ci'][0]:.2f}, {v['recall_ci'][1]:.2f}]",
                         "FPR": v["fpr"], "Precision": v["precision"], "reliable recall": v["reliable_tpr"]} for a, v in g.items()}).T
for k in FIVE:
    print("=====", CAND[k]["label"], "| TEST"); display(gtab(k, C.SENSITIVE_AGE_ALT).round(3)); display(gtab(k, C.SENSITIVE_GENDER).round(3))
    nd = TEST["approaches"][k]["gender_recall_diff_female_minus_male_newcombe"]
    if nd: print(f"gender recall diff F-M: {nd['diff']*100:+.1f}pp, 95% Newcombe [{nd['ci_low']*100:+.1f}, {nd['ci_high']*100:+.1f}]")
''')
code('''
fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
for a, k in zip(ax, FIVE): plot_confusion(a, TEST["approaches"][k]["evaluation"]["overall"], CAND[k]["label"][:26] + " (TEST)", "Greens")
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "final_confusion_test.png", dpi=150, bbox_inches="tight"); plt.show()
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6)); x = np.arange(5); labs = [CAND[k]["label"].replace(" (", "\\n(") for k in FIVE]
for off, col, c in [(-.27, "Recall", "#2563eb"), (0, "FPR", "#dc2626"), (.27, "F2", "#14b8a6")]:
    ax[0].bar(x + off - .0, MAIN[col], .13, color=c, alpha=.45, label=f"{col} val"); ax[0].bar(x + off + .13, TT[col], .13, color=c, label=f"{col} test")
ax[0].set_xticks(x); ax[0].set_xticklabels(labs, fontsize=7); ax[0].legend(fontsize=6.5, ncol=3); ax[0].set_title("Validation vs Test")
for off, col, c in [(-.2, "gender gap", "#7c3aed"), (.2, "age gap", "#f59e0b")]:
    ax[1].bar(x + off, TT[col] * 100, .38, color=c, label=col + " (test)")
ax[1].axhline(5, color="k", ls="--", lw=1); ax[1].set_xticks(x); ax[1].set_xticklabels(labs, fontsize=7); ax[1].legend(); ax[1].set_title("Recall gaps on TEST (pp)")
for i, k in enumerate(FIVE):
    g = TEST["approaches"][k]["evaluation"]["fairness"][C.SENSITIVE_AGE_ALT]["groups"]; ax[2].bar(np.arange(3) + (i - 2) * .16, [g[a]["recall"] or 0 for a in ["<60", "60-74", "75+"]], .16, label=CAND[k]["label"][:22])
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["<60", "60-74", "75+"]); ax[2].axhline(.5, color="k", ls=":", lw=1); ax[2].legend(fontsize=6.5); ax[2].set_title("Recall by age group (TEST)")
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "final_comparison_test.png", dpi=150, bbox_inches="tight"); plt.show()
''')
md("""### האם השיפורים החזיקו? Validation מול Test
ההשוואה מדווחת בלבד. **המנצח אינו משתנה** גם אם התוצאות ב־Test שונות.""")
code('''
rows = []
for k in FIVE:
    v, t = CAND[k]["ev"]["overall"], TEST["approaches"][k]["evaluation"]["overall"]; hv, ht = gap_summary(CAND[k]["ev"]), TEST["approaches"][k]["headline"]
    rows.append({"approach": CAND[k]["label"], "recall val": v["recall"], "recall test": t["recall"], "FPR val": v["fpr"], "FPR test": t["fpr"], "F2 val": v["f2"], "F2 test": t["f2"],
                 "gender gap val": hv["gender_recall_gap"], "gender gap test": ht["gender_recall_gap"], "age gap val": hv["age_recall_gap"], "age gap test": ht["age_recall_gap"],
                 "gates pass val": SEL.gates(v)["all"], "gates pass test": SEL.gates(t)["all"], "meets gender val/test": f"{hv['meets_target_gender']}/{ht['meets_target_gender']}", "meets age val/test": f"{hv['meets_target_age']}/{ht['meets_target_age']}"})
VT = pd.DataFrame(rows); display(VT.round(3))
dd = TEST["bootstrap_paired_vs_baseline"]["overall"]["_delta_vs_ref"]
print("paired bootstrap on TEST, difference vs baseline (approximate; test sampling uncertainty only):")
print(pd.DataFrame({k: {m: f"{dd[k][m]['mean']:+.3f} [{dd[k][m]['ci_low']:+.3f}, {dd[k][m]['ci_high']:+.3f}]" for m in ["overall_recall", "overall_fpr"]} for k in FIVE[1:]}).T.to_string())
w = VT[VT.approach == CAND[WIN]["label"]].iloc[0]
print(f"\\nWINNER {w.approach}: recall {w['recall val']:.3f}->{w['recall test']:.3f}, FPR {w['FPR val']:.3f}->{w['FPR test']:.3f}, age gap {w['age gap val']:.3f}->{w['age gap test']:.3f}, gender gap {w['gender gap val']:.3f}->{w['gender gap test']:.3f}")
''')
code('''
TEST["validation_vs_test"] = VT.to_dict("records"); TEST["winner_unchanged"] = WIN
TEST["limitations"] = ["50 positives in test (12-20 per age group): intervals are wide; differences between approaches are mostly within noise.",
                       "Validation numbers of the chosen approach are optimistic (thresholds/ratios selected on the same validation set); test is the unbiased check.",
                       "Gender 'Other' (n=1) and age group <40 (2 positives) cannot be evaluated; excluded from gaps.",
                       "Age-group gaps are not evidence of discrimination: age is a genuine clinical risk factor.",
                       "Scores are not calibrated probabilities; academic prototype, not clinical use."]
(C.RESULTS_DIR / "test_evaluation.json").write_text(json.dumps(clean(TEST), ensure_ascii=False, indent=2), encoding="utf-8")
print("test_evaluation.json updated with validation-vs-test comparison (no re-evaluation)")
''')
nb = nbf.v4.new_notebook()
nb["cells"] = [nbf.v4.new_markdown_cell(c.strip()) if t == "md" else nbf.v4.new_code_cell(c.strip()) for t, c in cells]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, NB / "07_comparison.ipynb"); print("wrote 07")
