"""Builds notebooks/02_baseline.ipynb (Phase 4 data prep + Phase 5 baseline)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# FairMed AI — שלבים 4–5: הכנת נתונים, מדדי הוגנות ומודל Baseline
**מודל:** Logistic Regression ללא שיטות איזון · **סף החלטה:** 0.5 · **הערכה:** סט האימות (Validation) בלבד.

> סט הבדיקה נשמר ולא נוגעים בו עד ההערכה הסופית של המודל המנצח.
""")
code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from ml import config as C
from ml.preprocessing import load_raw, split_data, build_preprocessor, model_input, add_age_group
from ml.evaluation import compute_metrics, predict_with_threshold
from ml.fairness import fairness_report, group_metrics, bootstrap_fairness
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid")
PAL = {"blue": "#2563EB", "teal": "#14B8A6", "red": "#DC2626", "amber": "#F59E0B"}
OUT = {}
def save(name): plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / f"baseline_{name}.png", dpi=150, bbox_inches="tight"); plt.show()
def fmt(x, pct=True): return "undefined" if x is None else (f"{x:.1%}" if pct else f"{x:.3f}")
SENS = [C.SENSITIVE_GENDER, C.SENSITIVE_AGE, C.SENSITIVE_AGE_ALT]
""")

md("## שלב 4א: חלוקת הנתונים 60/20/20 (Stratified לפי שבץ × קבוצת גיל)")
code("""
raw = load_raw(); train, val, test = split_data(raw)
C.DATA_PROCESSED.mkdir(exist_ok=True)
for n, d in [("train", train), ("val", val), ("test", test)]: d.to_csv(C.DATA_PROCESSED / f"{n}.csv", index=False)
rows = []
for n, d in [("train", train), ("val", val), ("test", test)]:
    r = {"split": n, "n": len(d), "positives": int(d.stroke.sum()), "pos_rate_%": round(d.stroke.mean()*100, 2)}
    for lab in C.AGE_LABELS: r[f"pos {lab}"] = int(((d.age_group == lab) & (d.stroke == 1)).sum())
    for lab in ["Female", "Male"]: r[f"pos {lab}"] = int(((d.gender == lab) & (d.stroke == 1)).sum())
    rows.append(r)
split_tbl = pd.DataFrame(rows); display(split_tbl)
OUT["split"] = split_tbl.to_dict(orient="records")
""")
md("""
**בדיקת Data Leakage:** כל מה שנלמד (חציון BMI, ממוצע/סטיית תקן, קטגוריות) נלמד מסט האימון בלבד. נוודא שהחציון שהמודל משתמש בו שונה מהחציון של כל המאגר.
""")
code("""
pre_chk = build_preprocessor().fit(model_input(train))
imp = pre_chk.named_transformers_["num"].named_steps["impute"]
bmi_median_train = float(imp.statistics_[C.NUMERIC_FEATURES.index("bmi")])
print(f"BMI median: train={bmi_median_train:.2f} | full data={raw.bmi.median():.2f} | val={val.bmi.median():.2f}")
assert bmi_median_train == train.bmi.median()
print("OK: preprocessing statistics come from the training split only.")
OUT["leakage_check"] = {"bmi_median_train": bmi_median_train, "bmi_median_full": float(raw.bmi.median())}
""")

md("""
## שלב 4ב: האם משתנים רגישים ייכללו כקלט?
**החלטה שנקבעה מראש (לפני ראיית התוצאות):** גם `age` וגם `gender` ייכללו כקלט במודל הראשי.
- `age` הוא גורם סיכון רפואי לגיטימי וחזק; הסרתו תפגע קשות ביכולת המודל.
- יש צורך במאפיינים הרגישים לצורך ביקורת הוגנות וספי החלטה לפי קבוצה (Post-processing).
- הסרת משתנה רגיש **אינה מבטיחה הוגנות** (Proxy: `ever_married`, `work_type`).

כניתוח רגישות בלבד נשווה 4 וריאנטים על ה-Validation (מדדים שאינם תלויי סף).
""")
code("""
def make_pipe(g=True, a=True, **lr):
    return Pipeline([("pre", build_preprocessor(g, a)), ("clf", LogisticRegression(max_iter=1000, random_state=C.RANDOM_STATE, **lr))])
rows = []
for g, a in [(True, True), (True, False), (False, True), (False, False)]:
    p = make_pipe(g, a).fit(model_input(train, g, a), train.stroke)
    s = p.predict_proba(model_input(val, g, a))[:, 1]
    m = compute_metrics(val.stroke, predict_with_threshold(s), s)
    rows.append({"gender_input": g, "age_input": a, "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "recall@0.5": m["recall"]})
variants = pd.DataFrame(rows).round(3); display(variants)
OUT["input_variants_validation"] = variants.to_dict(orient="records")
""")

md("## שלב 5: אימון מודל Baseline (Logistic Regression ללא איזון)")
code("""
baseline = make_pipe(True, True).fit(model_input(train), train.stroke)
y_val = val.stroke.to_numpy(); s_val = baseline.predict_proba(model_input(val))[:, 1]
y_hat = predict_with_threshold(s_val, 0.5)
M = compute_metrics(y_val, y_hat, s_val); OUT["overall_validation"] = M
print(f"Validation: n={M['n']}, positives={M['positives']}, predicted positive={int(y_hat.sum())}")
tbl = pd.DataFrame({k: [fmt(M[k], pct=k not in ('roc_auc','pr_auc'))] for k in
      ["accuracy","balanced_accuracy","precision","recall","f1","specificity","fpr","fnr","roc_auc","pr_auc"]}, index=["Baseline @0.5"]).T
display(tbl)
print("Confusion matrix [tn fp / fn tp]:", M["tn"], M["fp"], "/", M["fn"], M["tp"])
print("Majority-class reference accuracy:", f"{1 - y_val.mean():.1%}")
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.heatmap([[M["tn"], M["fp"]], [M["fn"], M["tp"]]], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[0],
            xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"]); ax[0].set_title("Baseline confusion matrix (validation, thr=0.5)")
fpr, tpr, _ = roc_curve(y_val, s_val); ax[1].plot(fpr, tpr, color=PAL["blue"], lw=2, label=f"AUC={M['roc_auc']:.3f}"); ax[1].plot([0,1],[0,1],"--",color="gray")
ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR (Recall)"); ax[1].set_title("ROC curve"); ax[1].legend()
pr, rc, _ = precision_recall_curve(y_val, s_val); ax[2].plot(rc, pr, color=PAL["teal"], lw=2, label=f"PR-AUC={M['pr_auc']:.3f}")
ax[2].axhline(y_val.mean(), ls="--", color="gray", label=f"prevalence={y_val.mean():.3f}"); ax[2].set_xlabel("Recall"); ax[2].set_ylabel("Precision"); ax[2].set_title("Precision-Recall curve"); ax[2].legend()
save("curves")
""")
md("""
### ביצועים והוגנות לפי קבוצות
כל מדד שמבוסס על מקרים חיוביים מוצג כ־`undefined`/מסומן כלא אמין כאשר בקבוצה פחות מ־10 חיוביים. פערים מחושבים **רק** על קבוצות אמינות.
""")
code("""
sens_val = val[SENS].reset_index(drop=True)
REP = fairness_report(y_val, y_hat, sens_val, s_val); OUT["fairness_validation_thr0.5"] = REP
def show(col):
    g = REP[col]["groups"]
    t = pd.DataFrame({k: {"n": v["n"], "positives": v["positives"], "Recall": fmt(v["recall"]) if v["reliable_tpr"] else "n/a (few positives)",
          "Precision": fmt(v["precision"]), "FPR": fmt(v["fpr"]) if v["reliable_fpr"] else "n/a", "FNR": fmt(v["fnr"]) if v["reliable_tpr"] else "n/a",
          "Selection rate": fmt(v["selection_rate"]), "ROC-AUC": fmt(v["roc_auc"], False) if v["reliable_tpr"] else "n/a"} for k, v in g.items()}).T
    display(t)
    gp = REP[col]["gaps"]; print({k: (None if v is None else (round(v, 3) if isinstance(v, float) else v)) for k, v in gp.items() if k in
          ["recall_gap","fpr_gap","equalized_odds_diff","demographic_parity_diff","disparate_impact","groups_excluded_tpr","meets_recall_gap_target"]})
for col in SENS: print("\\n=====", col); show(col)
""")
md("""
**שימו לב:** אם המודל כמעט אינו מנבא "חיובי" בסף 0.5, גם ה־Recall של כל הקבוצות יהיה כמעט 0 והפער ביניהן יהיה קטן — **זו אינה הוגנות** אלא כישלון אחיד. לכן בודקים גם מדד שאינו תלוי סף (ROC-AUC לפי קבוצה) ואת יציבות התוצאה.
""")
code("""
# Uncertainty (D-17): stratified-within-group bootstrap. Replaces the earlier biased record-level bootstrap.
from ml.experiments import SENS, boot_groups
BOOT = bootstrap_fairness(y_val, {"baseline": y_hat}, boot_groups(val), n_boot=1000)
OUT["bootstrap_fairness_thr0.5"] = {a: BOOT[a]["baseline"] for a in BOOT}
OUT["ci_note"] = "Stratified bootstrap (D-17). Coverage study: results/ci_coverage.json. Replaces 'bootstrap_recall_gap_thr0.5' of the earlier version (biased, removed)."
print({a: BOOT[a]["baseline"]["signed_recall_diff"] for a in ("gender",)})
""")
md("""
### יציבות: Repeated Stratified 5-Fold × 5 על סט האימון בלבד
קבוצות קטנות מניבות הערכות רועשות על סט אימות יחיד, ולכן חוזרים על האימון 25 פעמים (סט האימות והבדיקה לא נוגעים). מדווחים ממוצע וסטיית תקן. (גרסה קודמת הריצה על Train+Val; הוחלפה לאחידות עם שאר השיטות.)
""")
code("""
from ml.experiments import cv_stability
CV = cv_stability(lambda: make_pipe(True, True), train, 5, 5)      # TRAIN only: validation untouched, same as all other methods
display(pd.DataFrame({k: {m: f"{v[m]['mean']:.3f} ± {v[m]['std']:.3f}" for m in ["recall", "precision", "fpr", "roc_auc", "pr_auc"]} for k, v in CV["summary"].items()}).T)
OUT["cv_stability_train_only"] = CV
""")
md("""
### מבט משלים (אינפורמטיבי בלבד, **לא** ספי החלטה נבחרים)
כדי לראות אם קיים פער כשמודל כן מנבא חיוביים, נציג Recall לפי קבוצה בסף קבוע `0.05` (≈שכיחות המחלקה באימון). הסף אינו מכוונן ואינו נבחר — זהו רק איור. כוונון ספים אמיתי ייעשה בשלב 9 על ה־Validation.
""")
code("""
thr_illus = float(train.stroke.mean()); yh2 = predict_with_threshold(s_val, thr_illus)
REP2 = fairness_report(y_val, yh2, sens_val, s_val); OUT["fairness_validation_illustrative_thr"] = {"threshold": thr_illus, "report": REP2}
print(f"illustrative threshold = {thr_illus:.4f}; overall recall = {fmt(compute_metrics(y_val, yh2, s_val)['recall'])}, precision = {fmt(compute_metrics(y_val, yh2, s_val)['precision'])}")
for col in [C.SENSITIVE_GENDER, C.SENSITIVE_AGE_ALT, C.SENSITIVE_AGE]:
    g = REP2[col]["groups"]; print(col, {k: (fmt(v["recall"]) if v["reliable_tpr"] else "n/a") + f" (pos={v['positives']})" for k, v in g.items()}, "| recall gap:", fmt(REP2[col]["gaps"]["recall_gap"]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a_, col, t in zip(ax, [C.SENSITIVE_GENDER, C.SENSITIVE_AGE_ALT], ["gender", "age group (alt)"]):
    g = REP[col]["groups"]; g2 = REP2[col]["groups"]; ks = [k for k in g if g[k]["reliable_tpr"]]
    x = np.arange(len(ks)); a_.bar(x-.2, [g[k]["recall"] for k in ks], .4, label="thr=0.5", color=PAL["blue"]); a_.bar(x+.2, [g2[k]["recall"] for k in ks], .4, label=f"thr={thr_illus:.3f} (illustrative)", color=PAL["teal"])
    a_.set_xticks(x); a_.set_xticklabels(ks); a_.set_ylim(0, 1.25); a_.set_ylabel("Recall"); a_.set_title(f"Baseline recall by {t} (validation)"); a_.legend()
save("recall_by_group")
""")
code("""
import joblib
C.MODELS_DIR.mkdir(exist_ok=True); joblib.dump(baseline, C.MODELS_DIR / "baseline_logreg.joblib")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
(C.RESULTS_DIR / "baseline_validation.json").write_text(json.dumps(clean(OUT), ensure_ascii=False, indent=2), encoding="utf-8")
(C.RESULTS_DIR / "split_summary.json").write_text(json.dumps(clean(OUT["split"]), ensure_ascii=False, indent=2), encoding="utf-8")
print("saved baseline model + results/baseline_validation.json")
""")
nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parent.parent / "notebooks" / "02_baseline.ipynb"
nbf.write(nb, out); print("wrote", out)

