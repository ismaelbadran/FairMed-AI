"""Builds notebooks 03 (oversampling), 04 (SMOTENC), 05 (class weighting), 07 (initial comparison)."""
import nbformat as nbf
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks"

HDR = '''
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.metrics import roc_curve, precision_recall_curve
from ml import config as C
from ml.experiments import *
from ml.fairness import bootstrap_fairness
from ml.preprocessing import model_input, add_age_group
from ml import mitigation as MT
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid"); pd.set_option("display.width", 200)
train, val = load_splits()          # the approved split; the TEST set is never loaded in this notebook
y_val = val[C.TARGET].to_numpy(); sens_val = sens_of(val)
base = ensure_baseline(val); base_scores = load_predictions("baseline")["score"].to_numpy()
print("train", train.shape, "| val", val.shape, "| threshold fixed at", C.DECISION_THRESHOLD)
'''

COMMON = '''
pred = (s_val >= C.DECISION_THRESHOLD).astype(int); base_pred = (base_scores >= C.DECISION_THRESHOLD).astype(int)
ev = evaluate_scores(y_val, s_val, sens_val); ev_b = base["evaluation"]; o, ob = ev["overall"], ev_b["overall"]
keys = ["accuracy","balanced_accuracy","precision","recall","f1","specificity","fpr","fnr","roc_auc","pr_auc","tp","fn","fp","tn"]
cmp = pd.DataFrame({"Baseline": {k: ob[k] for k in keys}, "__LABEL__": {k: o[k] for k in keys}}); display(cmp.round(4))
print(f"Strokes detected: {o['tp']} of {o['positives']} (baseline: {ob['tp']}) | false alarms: {o['fp']} of {o['negatives']} non-stroke (baseline: {ob['fp']})")
print("NOTE: scores of this model are not calibrated probabilities (D-15 / lecture 6).")
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
plot_confusion(ax[0], ob, "Baseline (thr 0.5)", "Greys"); plot_confusion(ax[1], o, "__LABEL__ (thr 0.5)", "Blues")
for nm, s, col in [("Baseline", base_scores, PAL["navy"]), ("__LABEL__", s_val, PAL["blue"])]:
    f, t, _ = roc_curve(y_val, s); ax[2].plot(f, t, label=f"{nm} AUC={compute_metrics(y_val, s>=.5, s)['roc_auc']:.3f}", color=col)
    p, r, _ = precision_recall_curve(y_val, s); ax[3].plot(r, p, label=f"{nm} PR-AUC={compute_metrics(y_val, s>=.5, s)['pr_auc']:.3f}", color=col)
ax[2].plot([0,1],[0,1],"--",color="gray"); ax[2].set_title("ROC (validation)"); ax[2].set_xlabel("FPR"); ax[2].set_ylabel("TPR"); ax[2].legend()
ax[3].axhline(y_val.mean(), ls="--", color="gray"); ax[3].set_title("Precision-Recall (validation)"); ax[3].set_xlabel("Recall"); ax[3].set_ylabel("Precision"); ax[3].legend()
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "__KEY___curves.png", dpi=150, bbox_inches="tight"); plt.show()
'''

COMMON2 = '''
for col in [C.SENSITIVE_GENDER, C.SENSITIVE_AGE_ALT, C.SENSITIVE_AGE]:
    print(f"\\n===== __LABEL__ by {col} (threshold 0.5)"); display(group_table(ev["fairness"][col]))
    g = ev["fairness"][col]["gaps"]; gb = ev_b["fairness"][col]["gaps"]
    print({k: (None if g[k] is None else round(g[k], 3)) for k in ["recall_gap","fpr_gap","equalized_odds_diff","demographic_parity_diff","disparate_impact","min_group_recall"]}, "| meets target:", g["meets_recall_gap_target"])
    print("baseline:", {k: (None if gb[k] is None else round(gb[k], 3)) for k in ["recall_gap","fpr_gap","equalized_odds_diff","demographic_parity_diff","disparate_impact","min_group_recall"]}, "| meets target:", gb["meets_recall_gap_target"])
reps = {"Baseline": ev_b["fairness"], "__LABEL__": ev["fairness"]}; cols = {"Baseline": METHOD_COLORS["baseline"], "__LABEL__": METHOD_COLORS["__KEY__"]}
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
plot_group_bars(ax[0,0], reps, C.SENSITIVE_GENDER, "recall", cols); plot_group_bars(ax[0,1], reps, C.SENSITIVE_AGE_ALT, "recall", cols)
plot_group_bars(ax[1,0], reps, C.SENSITIVE_GENDER, "fpr", cols); plot_group_bars(ax[1,1], reps, C.SENSITIVE_AGE_ALT, "fpr", cols)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "__KEY___groups.png", dpi=150, bbox_inches="tight"); plt.show()
'''

COMMON3 = '''
BOOT = bootstrap_fairness(y_val, {"baseline": base_pred, "__KEY__": pred}, boot_groups(val), n_boot=1000, reference="baseline")
dt = delta_table(BOOT, "__KEY__"); display(dt)
sg = BOOT[C.SENSITIVE_GENDER]["__KEY__"]["signed_recall_diff"]
print("Female - Male recall difference (paired bootstrap, 95% CI):", None if sg is None else f"{sg['mean']:+.1%} [{sg['ci_low']:+.1%}, {sg['ci_high']:+.1%}]")
print("Intervals reflect validation-set sampling uncertainty only (stratified bootstrap, D-17).")
tv = train_vs_val(model, train, val); print("\\nOverfitting check (original rows, thr 0.5)"); display(pd.DataFrame(tv).T.round(3))
CV = cv_stability(__CV__, train, n_splits=5, n_repeats=5)
cvt = pd.DataFrame({k: {m: f"{v[m]['mean']:.3f} ± {v[m]['std']:.3f}" for m in ["recall","precision","fpr","roc_auc","pr_auc"]} for k, v in CV["summary"].items()}).T
print("\\nRepeated 5x5 CV on TRAIN only (mean ± sd across folds):"); display(cvt)
'''

SAVE = '''
joblib.dump(model, C.MODELS_DIR / "__MODELFILE__")
save_predictions("__KEY__", val, s_val)
payload = {"name": "__KEY__", "type": "__TYPE__", "method": "__METHOD__", "params": PARAMS, "threshold": C.DECISION_THRESHOLD,
           "evaluation": ev, "bootstrap_vs_baseline": BOOT, "train_vs_val": tv, "cv_train_only": CV,
           "model_file": "models/__MODELFILE__", "val_predictions_file": "results/predictions/val___KEY__.csv", **EXTRA}
print("saved:", save_experiment("__KEY__", payload))
'''


def fill(s, **kw):
    for k, v in kw.items():
        s = s.replace(f"__{k}__", v)
    return s


def make(fname, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(c.strip()) if t == "md" else nbf.v4.new_code_cell(c.strip()) for t, c in cells]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, NB / fname); print("wrote", fname)


PREREG = """
> **כללים שנקבעו מראש (לפני הניסוי):** (1) דרישת Recall מינימלי של 50% בכל קבוצה היא **דרישה הנדסית שהגדרנו אנחנו** ולא דרישת המרצה (D-14).
> (2) יחס האיזון נבחר לפי **F2 בסט האימות בלבד**, בסף 0.5; בשוויון — היחס הנמוך (D-15).
> (3) כל ההשוואות בסף קבוע **0.5**, כדי להפריד בין השפעת שיטת האימון להשפעת שינוי סף.
> (4) סט הבדיקה לא נטען. ציוני `predict_proba` לאחר איזון/שקלול **אינם הסתברויות מכוילות**.
> (5) "פער" = פער ביצועים מדוד; הוא אינו הוכחה להטיה אלגוריתמית או לאפליה (D-18).
"""

# ====================================================================== 03 oversampling
cells = [
 ("md", "# שלב 6 — Random Oversampling (Pre-processing)\nשכפול רשומות של מחלקת המיעוט (שבץ) **בסט האימון בלבד**, ואימון מחדש של אותו Logistic Regression כמו ב-Baseline." + PREREG),
 ("code", HDR),
 ("md", "## 1. התפלגות המחלקות לפני ואחרי האיזון (סט האימון)"),
 ("code", '''
n_neg = int((train.stroke == 0).sum()); n_pos = int((train.stroke == 1).sum())
rows = [{"setting": "original", "ratio": round(n_pos / n_neg, 3), "positives": n_pos, "negatives": n_neg, "total": len(train), "duplicates_added": 0, "positive_share_%": round(100 * n_pos / len(train), 1)}]
for r in C.SAMPLING_RATIOS:
    p = int(round(r * n_neg)); rows.append({"setting": f"ROS ratio={r}", "ratio": r, "positives": p, "negatives": n_neg, "total": p + n_neg, "duplicates_added": p - n_pos, "positive_share_%": round(100 * p / (p + n_neg), 1)})
dist = pd.DataFrame(rows); display(dist)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(dist.setting, dist.negatives, color=PAL["blue"], label="No stroke (0)"); ax.bar(dist.setting, dist.positives, bottom=dist.negatives, color=PAL["red"], label="Stroke (1)")
ax.set_title("Training-set class distribution before/after Random Oversampling"); ax.tick_params(axis="x", rotation=20); ax.legend(); plt.tight_layout()
plt.savefig(C.GRAPHS_DIR / "oversampling_distribution.png", dpi=150, bbox_inches="tight"); plt.show()
print("The validation set is NOT resampled: positives =", int(y_val.sum()), "of", len(y_val))
'''),
 ("md", "## 2. בחירת יחס האיזון על סט האימות בלבד\nכל יחס מאומן על Train ומוערך על Validation בסף 0.5. הבחירה: מקסימום F2."),
 ("code", '''
search_rows, scores_by, models_by = ratio_search(lambda r: MT.ros_pipeline(r), train, val)
st = pd.DataFrame(search_rows); SEL = select_ratio(search_rows)
b = base["evaluation"]["overall"]; print("Baseline reference: recall", round(b["recall"], 3), "precision", b["precision"], "fpr", round(b["fpr"], 4), "F2", round(b.get("f2", 0), 3) if "f2" in b else None)
show = ["ratio","n_pos_train_after","predicted_pos","tp","fp","recall","precision","fpr","f2","balanced_accuracy","accuracy","roc_auc","pr_auc","gender_recall_gap","age_recall_gap","min_group_recall_gender","min_group_recall_age"]
display(st[show].round(3)); print(">>> Selected ratio (max validation F2, tie -> smaller):", SEL)
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for k, c in [("recall", PAL["red"]), ("precision", PAL["blue"]), ("fpr", PAL["amber"]), ("f2", PAL["green"])]: ax[0].plot(st.ratio, st[k], marker="o", label=k, color=c)
ax[0].axvline(SEL, ls="--", color="gray"); ax[0].set_title("Metrics vs oversampling ratio (val, thr 0.5)"); ax[0].set_xlabel("minority/majority ratio"); ax[0].legend()
for k, c in [("roc_auc", PAL["blue"]), ("pr_auc", PAL["teal"]), ("balanced_accuracy", PAL["navy"])]: ax[1].plot(st.ratio, st[k], marker="o", label=k, color=c)
ax[1].axvline(SEL, ls="--", color="gray"); ax[1].set_title("Threshold-free / balanced metrics"); ax[1].set_xlabel("ratio"); ax[1].legend()
for k, c in [("gender_recall_gap", PAL["amber"]), ("age_recall_gap", PAL["red"])]: ax[2].plot(st.ratio, st[k], marker="o", label=k, color=c)
ax[2].axhline(C.RECALL_GAP_TARGET, ls=":", color="gray"); ax[2].set_title("Recall gaps vs ratio (5pp target dotted)"); ax[2].set_xlabel("ratio"); ax[2].legend()
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "oversampling_ratio_search.png", dpi=150, bbox_inches="tight"); plt.show()
model, s_val = models_by[SEL], scores_by[SEL]
'''),
 ("md", "## 3. הייצוג של הקבוצות הרגישות לפני ואחרי"),
 ("code", '''
after, is_dup = MT.resample_info_ros(train, SEL)
rep = representation(train, after); display(rep)
print("Duplicated rows:", int(is_dup.sum()), "| all are minority (stroke=1):", bool(after[is_dup].stroke.eq(1).all()), "| unique minority rows:", int(train.stroke.sum()))
dup_per_pos = after[after.stroke == 1].id.value_counts(); print("Copies per original positive: min", dup_per_pos.min(), "max", dup_per_pos.max(), "mean", round(dup_per_pos.mean(), 2))
rep_ros = rep
'''),
 ("md", "## 4. ביצועים והשוואה ל-Baseline (סף 0.5, סט אימות)"),
 ("code", fill(COMMON, LABEL="Oversampling", KEY="oversampling")),
 ("code", fill(COMMON2, LABEL="Oversampling", KEY="oversampling")),
 ("md", "## 5. אי־ודאות, Overfitting ויציבות"),
 ("code", fill(COMMON3, KEY="oversampling", CV="lambda: MT.ros_pipeline(SEL)")),
 ("md", """
## 6. יתרונות, חסרונות וסיכוני Overfitting
**יתרונות:** פשוט; לא משנה את המודל או את מרחב התכונות; לא יוצר ערכים סינתטיים או שילובים לא הגיוניים; מעלה את המשקל של המיעוט ומזיז את הציונים כך שחיוביים נוספים חוצים את הסף.
**חסרונות:** לא מוסיף מידע חדש — רק משכפל 149 חיוביים; ציוני המודל אינם מכוילים (הסתברות מנופחת); מגדיל את סט האימון ללא תועלת מידעית; כל החיוביים בקבוצות קטנות (למשל `<40`) משוכפלים ולא מגוונים; לא פותר ישירות פערי הוגנות.
**סיכוני Overfitting:** שכפול מדויק גורם למודל "לשנן" את הדוגמאות החיוביות; חמור במודלים בעלי קיבולת גבוהה, פחות ב-Logistic Regression (מודל לינארי), אך עדיין ניתן לראות זאת בהשוואת Train מול Validation למעלה ובשונות ב-CV. בנוסף: Cross-Validation שמשכפל לפני החלוקה היה מדליף — כאן האיזון בתוך Pipeline ומופעל רק על ה-fold של האימון.
"""),
 ("code", '''
PARAMS = {"sampler": "RandomOverSampler", "ratios_tested": C.SAMPLING_RATIOS, "selected_ratio": SEL, "selection_rule": "max validation F2 @0.5, tie -> smaller ratio", "seed": C.RANDOM_STATE}
EXTRA = {"selection_table": search_rows, "class_distribution_train": dist.to_dict(orient="records"), "representation_train": rep_ros.to_dict(orient="records"),
         "duplicates_added": int(is_dup.sum())}
''' + fill(SAVE, KEY="oversampling", MODELFILE="oversampling_logreg.joblib", TYPE="Pre-processing", METHOD="Random Oversampling + Logistic Regression")),
]
make("03_oversampling.ipynb", cells)

# ====================================================================== 04 SMOTENC
cells = [
 ("md", "# שלב 7 — SMOTENC (Pre-processing)\nיצירת דוגמאות סינתטיות למחלקת המיעוט, **בסט האימון בלבד**, בתוך `imblearn.Pipeline`. SMOTENC נבחר כי המאגר מכיל משתנים מספריים (גיל, גלוקוז, BMI) וקטגוריאליים (מגדר, נישואין, תעסוקה, מגורים, עישון) ובינאריים (יתר לחץ דם, מחלת לב)." + PREREG + """
**סדר הפעולות (ללא Data Leakage):** השלמת ערכים חסרים (חציון BMI מסט האימון) + נרמול → קידוד קטגוריות לקודים שלמים → **SMOTENC** → One-Hot → Logistic Regression. בזמן `predict` שלב ה-SMOTENC אינו פועל."""),
 ("code", HDR),
 ("md", "## 1. התפלגות המחלקות לפני ואחרי"),
 ("code", '''
n_neg = int((train.stroke == 0).sum()); n_pos = int((train.stroke == 1).sum())
rows = [{"setting": "original", "ratio": round(n_pos / n_neg, 3), "positives": n_pos, "negatives": n_neg, "total": len(train), "synthetic_added": 0, "positive_share_%": round(100 * n_pos / len(train), 1)}]
for r in C.SAMPLING_RATIOS:
    p = int(round(r * n_neg)); rows.append({"setting": f"SMOTENC ratio={r}", "ratio": r, "positives": p, "negatives": n_neg, "total": p + n_neg, "synthetic_added": p - n_pos, "positive_share_%": round(100 * p / (p + n_neg), 1)})
dist = pd.DataFrame(rows); display(dist)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar(dist.setting, dist.negatives, color=PAL["blue"], label="No stroke (0)"); ax.bar(dist.setting, dist.positives, bottom=dist.negatives, color=PAL["red"], label="Stroke (1)")
ax.set_title("Training-set class distribution before/after SMOTENC"); ax.tick_params(axis="x", rotation=20); ax.legend(); plt.tight_layout()
plt.savefig(C.GRAPHS_DIR / "smotenc_distribution.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
 ("md", "## 2. בחירת יחס האיזון על סט האימות בלבד"),
 ("code", '''
search_rows, scores_by, models_by = ratio_search(lambda r: MT.smotenc_pipeline(r), train, val)
st = pd.DataFrame(search_rows); SEL = select_ratio(search_rows)
show = ["ratio","n_pos_train_after","predicted_pos","tp","fp","recall","precision","fpr","f2","balanced_accuracy","accuracy","roc_auc","pr_auc","gender_recall_gap","age_recall_gap","min_group_recall_gender","min_group_recall_age"]
display(st[show].round(3)); print(">>> Selected ratio (max validation F2, tie -> smaller):", SEL)
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for k, c in [("recall", PAL["red"]), ("precision", PAL["blue"]), ("fpr", PAL["amber"]), ("f2", PAL["green"])]: ax[0].plot(st.ratio, st[k], marker="o", label=k, color=c)
ax[0].axvline(SEL, ls="--", color="gray"); ax[0].set_title("Metrics vs SMOTENC ratio (val, thr 0.5)"); ax[0].set_xlabel("minority/majority ratio"); ax[0].legend()
for k, c in [("roc_auc", PAL["blue"]), ("pr_auc", PAL["teal"]), ("balanced_accuracy", PAL["navy"])]: ax[1].plot(st.ratio, st[k], marker="o", label=k, color=c)
ax[1].axvline(SEL, ls="--", color="gray"); ax[1].set_title("Threshold-free / balanced metrics"); ax[1].set_xlabel("ratio"); ax[1].legend()
for k, c in [("gender_recall_gap", PAL["amber"]), ("age_recall_gap", PAL["red"])]: ax[2].plot(st.ratio, st[k], marker="o", label=k, color=c)
ax[2].axhline(C.RECALL_GAP_TARGET, ls=":", color="gray"); ax[2].set_title("Recall gaps vs ratio (5pp target dotted)"); ax[2].set_xlabel("ratio"); ax[2].legend()
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "smotenc_ratio_search.png", dpi=150, bbox_inches="tight"); plt.show()
model, s_val = models_by[SEL], scores_by[SEL]
'''),
 ("md", """
## 3. בדיקת תקינות הדוגמאות הסינתטיות (ביחס שנבחר)
נבדוק: (א) שמשתנים קטגוריאליים ובינאריים אינם מקבלים ערכים לא חוקיים; (ב) שערכים מספריים נשארים בטווח של המיעוט; (ג) שאין זוגות קטגוריות שלא הופיעו אף פעם בנתונים המקוריים; (ד) כללי היגיון (ילד מועסק, נשוי בגיל צעיר וכד'); (ה) עקביות בין `bmi_missing` לערך ה-BMI.
"""),
 ("code", '''
orig, synth, chk = MT.smotenc_synthetic(train, SEL)
print({k: chk[k] for k in ["n_original","n_synthetic","n_pos_before","n_pos_after","n_neg_after","invalid_categorical_values","invalid_binary_values","rows_with_unseen_category_pair"]})
print("numeric values outside minority range:", chk["numeric_outside_minority_range"])
display(pd.DataFrame(chk["rules"]).T)
inc = chk["rules"]["bmi_missing=1 but bmi != imputed median"]["synthetic"]
print(f"\\nInconsistent synthetic rows (bmi_missing=1 but BMI interpolated instead of the imputed median {chk['bmi_imputed_median']}): {inc} of {chk['n_synthetic']} ({inc / max(chk['n_synthetic'],1):.1%})")
display(synth.head(8).round(2))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a_, c in zip(ax, ["age", "avg_glucose_level", "bmi"]):
    sns.kdeplot(orig[orig.stroke == 1][c], ax=a_, label="original positives", color=PAL["red"], fill=True, alpha=.3); sns.kdeplot(synth[c], ax=a_, label="synthetic", color=PAL["teal"], fill=True, alpha=.3); a_.set_title(c); a_.legend()
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "smotenc_synthetic_vs_original.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
 ("md", "## 4. הייצוג של הקבוצות הרגישות לפני ואחרי"),
 ("code", '''
after = add_age_group(pd.concat([orig, synth], ignore_index=True))
rep = representation(train, after); display(rep)
print("Synthetic positives per age group:", add_age_group(synth)[C.SENSITIVE_AGE].value_counts().to_dict(), "| per gender:", synth.gender.value_counts().to_dict())
'''),
 ("md", "## 5. ביצועים והשוואה ל-Baseline (סף 0.5, סט אימות)"),
 ("code", fill(COMMON, LABEL="SMOTENC", KEY="smotenc")),
 ("code", fill(COMMON2, LABEL="SMOTENC", KEY="smotenc")),
 ("md", "## 6. אי־ודאות, Overfitting ויציבות"),
 ("code", fill(COMMON3, KEY="smotenc", CV="lambda: MT.smotenc_pipeline(SEL)")),
 ("md", """
## 7. יתרונות, חסרונות ומגבלות
**יתרונות:** יוצר דוגמאות חדשות במקום שכפול מדויק, ולכן מפחית שינון של רשומות בודדות; SMOTENC (בניגוד ל-SMOTE רגיל) שומר על קטגוריות חוקיות (הצבעת רוב של שכנים).
**חסרונות ומגבלות:** האינטרפולציה מתבצעת במרחב עם 149 חיוביים בלבד — היא מרחיבה את הנתונים הקיימים ואינה מוסיפה מידע אמיתי; **ציוני המודל אינם מכוילים**; ניתן לקבל שילובים לא עקביים בין משתנים (כאן: `bmi_missing` מול ערך ה-BMI — ראו סעיף 3) כיוון שכל משתנה מטופל בנפרד; רגיש לבחירת k ולסקאלה; הקבוצות הצעירות (`<40`, 4 חיוביים באימון) כמעט חסרות שכנים ולכן אי אפשר ליצור בהן ייצוג אמין.
**לגבי ההוגנות:** הדוגמאות הסינתטיות נוצרות סביב המקרים החיוביים הקיימים — הן משכפלות את התפלגות הקבוצות של החיוביים (מבוגרים) ולא מוסיפות ידע על קבוצות שבהן אין כמעט חיוביים.
"""),
 ("code", '''
PARAMS = {"sampler": "SMOTENC", "k_neighbors": 5, "categorical_features": "bmi_missing flag + binaries + categoricals (ordinal codes)", "ratios_tested": C.SAMPLING_RATIOS,
          "selected_ratio": SEL, "selection_rule": "max validation F2 @0.5, tie -> smaller ratio", "seed": C.RANDOM_STATE}
EXTRA = {"selection_table": search_rows, "class_distribution_train": dist.to_dict(orient="records"), "representation_train": rep.to_dict(orient="records"), "synthetic_checks": chk}
''' + fill(SAVE, KEY="smotenc", MODELFILE="smotenc_logreg.joblib", TYPE="Pre-processing", METHOD="SMOTENC + Logistic Regression")),
]
make("04_smote.ipynb", cells)

# ====================================================================== 05 class weighting
cells = [
 ("md", "# שלב 8 — Class Weighting (In-processing)\nאותו Logistic Regression עם `class_weight=\"balanced\"`. **מספר הרשומות אינו משתנה** — משתנה רק המשקל של כל טעות בפונקציית ההפסד." + PREREG),
 ("code", HDR),
 ("md", """
## 1. משקלי המחלקות לפי הנוסחה מהרצאה 6
\\( w_j = \\dfrac{N}{K \\cdot n_j} \\) כאשר N = מספר הדוגמאות באימון, K = מספר המחלקות (2), n_j = מספר הדוגמאות במחלקה j.
"""),
 ("code", '''
from sklearn.utils.class_weight import compute_class_weight
y_tr = train[C.TARGET].to_numpy(); N = len(y_tr); K = 2; n0, n1 = int((y_tr == 0).sum()), int((y_tr == 1).sum())
W = MT.balanced_class_weights(y_tr)
sk = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
print(f"N={N}, K={K}, n0={n0}, n1={n1}")
print(f"w0 = N/(K*n0) = {N}/({K}*{n0}) = {W[0]:.4f}")
print(f"w1 = N/(K*n1) = {N}/({K}*{n1}) = {W[1]:.4f}")
print("sklearn compute_class_weight('balanced'):", sk.round(4), "-> identical:", bool(np.allclose([W[0], W[1]], sk)))
print(f"w1/w0 = {W[1]/W[0]:.2f} (= n0/n1 = {n0/n1:.2f}) | total weight w0*n0 + w1*n1 = {W[0]*n0 + W[1]*n1:.1f} (= N, so overall loss scale and regularization balance are preserved)")
print("Rows in training set:", len(train), "(unchanged)")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].bar(["Class 0", "Class 1"], [n0, n1], color=[PAL["blue"], PAL["red"]]); ax[0].set_title("Rows per class (unchanged)")
ax[1].bar(["Class 0", "Class 1"], [W[0], W[1]], color=[PAL["blue"], PAL["red"]]); ax[1].set_title("Class weights w_j"); [ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom") for i, v in enumerate([W[0], W[1]])]
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "class_weighting_weights.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
 ("md", """
## 2. איך המשקלים משפיעים על פונקציית ההפסד
פונקציית המטרה של Logistic Regression ב-scikit-learn היא \\( \\tfrac12\\lVert\\beta\\rVert^2 + C\\sum_i s_i\\,\\ell_i \\) כאשר \\( \\ell_i \\) הוא ה-log-loss של דוגמה i ו-\\( s_i = w_{y_i} \\).
במקום שכל דוגמה תתרום באופן שווה, טעות על דוגמה חיובית תוכפל פי \\( w_1 \\) וטעות על שלילית פי \\( w_0 \\).
כיוון ש-\\( \\sum_i s_i = N \\), הסכום הכולל של המשקלים נשמר ולכן עוצמת הרגולריזציה היחסית אינה משתנה. המודל "משלם" יותר על פספוס שבץ, ולכן ההפרדה הנלמדת נעה לכיוון זיהוי חיוביים — בדרך כלל על חשבון התרעות שווא.
"""),
 ("code", '''
Xtr = model_input(train); base_model = joblib.load(C.MODELS_DIR / "baseline_logreg.joblib")
p = np.clip(base_model.predict_proba(Xtr)[:, 1], 1e-12, 1 - 1e-12); ll = -(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p))
w = np.where(y_tr == 1, W[1], W[0])
print("Illustration at the BASELINE model's parameters (training set):")
print(f"  share of total log-loss coming from stroke rows: unweighted = {ll[y_tr==1].sum()/ll.sum():.1%} -> weighted = {(w*ll)[y_tr==1].sum()/(w*ll).sum():.1%}")
print(f"  mean loss per stroke row = {ll[y_tr==1].mean():.3f} vs per non-stroke row = {ll[y_tr==0].mean():.3f}")
'''),
 ("md", "## 3. אימון והערכה (סף 0.5, סט אימות)"),
 ("code", '''
model = MT.class_weight_pipeline("balanced").fit(model_input(train), train[C.TARGET])
assert model.named_steps["clf"].class_weight == "balanced" and len(train) == N      # row count unchanged
s_val = model.predict_proba(model_input(val))[:, 1]
'''),
 ("code", fill(COMMON, LABEL="Class weighting", KEY="class_weighting")),
 ("md", "### האם שיפור ה-Recall מלווה בעלייה ב-FPR?"),
 ("code", '''
d = pd.DataFrame({"Baseline": {"Recall": ob["recall"], "FPR": ob["fpr"], "Precision": ob["precision"], "TP": ob["tp"], "FP": ob["fp"]}, "Class weighting": {"Recall": o["recall"], "FPR": o["fpr"], "Precision": o["precision"], "TP": o["tp"], "FP": o["fp"]}})
display(d.round(4)); print(f"Recall change: {o['recall']-ob['recall']:+.1%} | FPR change: {o['fpr']-ob['fpr']:+.1%} | extra strokes detected: {o['tp']-ob['tp']} | extra false alarms: {o['fp']-ob['fp']}")
print(f"False alarms per additional detected stroke: {(o['fp']-ob['fp'])/max(o['tp']-ob['tp'],1):.1f}")
'''),
 ("md", "### ביצועים לפי קבוצות והשפעה על פערי ההוגנות"),
 ("code", fill(COMMON2, LABEL="Class weighting", KEY="class_weighting")),
 ("md", "## 4. אי־ודאות, Overfitting ויציבות"),
 ("code", fill(COMMON3, KEY="class_weighting", CV='lambda: MT.class_weight_pipeline("balanced")')),
 ("md", """
## 5. יתרונות וחסרונות
**יתרונות:** אינו משנה את הנתונים (אין שכפול או יצירת ערכים סינתטיים, אין סיכון לשילובים לא הגיוניים); פשוט ושקוף; אין Data Leakage; ניתן לשליטה ולהסבר דרך הנוסחה.
**חסרונות:** ציוני המודל אינם הסתברויות מכוילות; הוא מגביר התרעות שווא (FPR/FP) בעת העלאת ה-Recall; המשקל אחיד לכל החיוביים ואינו מתחשב בקבוצות (אין בו התחייבות להוגנות בין קבוצות); עם 149 חיוביים המשקל הגבוה מגביר שונות ורגישות לדוגמאות בודדות.
"""),
 ("code", '''
PARAMS = {"class_weight": "balanced", "weights": {str(k): v for k, v in W.items()}, "formula": "w_j = N / (K * n_j)", "N": N, "K": K, "n0": n0, "n1": n1, "seed": C.RANDOM_STATE}
EXTRA = {"class_weights": W}
''' + fill(SAVE, KEY="class_weighting", MODELFILE="class_weighting_logreg.joblib", TYPE="In-processing", METHOD="Logistic Regression with class_weight='balanced'")),
]
make("05_class_weighting.ipynb", cells)

# ====================================================================== 07 initial comparison
cells = [
 ("md", "# השוואה ראשונית — Baseline מול שלוש שיטות (סף קבוע 0.5)\nטרם בוצע Post-processing, ולכן **לא נבחר מודל מנצח**." + PREREG),
 ("code", '''
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve
from ml import config as C
from ml.experiments import *
from ml.fairness import bootstrap_fairness
from ml import mitigation as MT
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid"); pd.set_option("display.width", 220)
train, val = load_splits(); y_val = val[C.TARGET].to_numpy()
NAMES = ["baseline", "oversampling", "smotenc", "class_weighting"]
LABEL = {"baseline": "Baseline", "oversampling": "Random Oversampling", "smotenc": "SMOTENC", "class_weighting": "Class Weighting"}
EX = {n: load_experiment(n) for n in NAMES}; EV = {n: EX[n]["evaluation"] for n in NAMES}
SC = {n: load_predictions(n)["score"].to_numpy() for n in NAMES}; PR = {n: (SC[n] >= C.DECISION_THRESHOLD).astype(int) for n in NAMES}
assert all(len(v) == len(val) for v in SC.values()) and all((load_predictions(n)["id"].to_numpy() == val["id"].to_numpy()).all() for n in NAMES)
print({n: EX[n].get("params", {}).get("selected_ratio") for n in NAMES})
'''),
 ("md", "## 1. טבלת ההשוואה המרכזית (סט אימות, סף 0.5)"),
 ("code", '''
rows = {}
for n in NAMES:
    o = EV[n]["overall"]; g = gap_summary(EV[n])
    rows[LABEL[n]] = {"Accuracy": o["accuracy"], "Balanced Acc": o["balanced_accuracy"], "Precision": o["precision"], "Recall": o["recall"], "F1": o["f1"], "FPR": o["fpr"], "FNR": o["fnr"],
        "ROC-AUC": o["roc_auc"], "PR-AUC": o["pr_auc"], "Gender Recall Gap": g["gender_recall_gap"], "Age Recall Gap": g["age_recall_gap"],
        "EqOdds Diff (gender)": g["eq_odds_gender"], "EqOdds Diff (age)": g["eq_odds_age"], "DP Diff (gender)": g["dp_diff_gender"], "DP Diff (age)": g["dp_diff_age"],
        "Disp. Impact (gender)": g["disp_impact_gender"], "Disp. Impact (age)": g["disp_impact_age"],
        "Min group recall (gender)": g["min_group_recall_gender"], "Min group recall (age)": g["min_group_recall_age"],
        "Meets target (gender)": g["meets_target_gender"], "Meets target (age)": g["meets_target_age"]}
main = pd.DataFrame(rows); display(main.T.round(4))
print("Age gap = 3 groups (<60 / 60-74 / 75+, decision D-02); 'Meets target' = gap <= 5pp AND every reliable group's recall >= 50% (our own requirement, D-14).")
'''),
 ("md", "## 2. כמה מקרי שבץ זוהו וכמה התרעות שווא"),
 ("code", '''
cnt = pd.DataFrame({LABEL[n]: {"Strokes in validation": EV[n]["overall"]["positives"], "Detected (TP)": EV[n]["overall"]["tp"], "Missed (FN)": EV[n]["overall"]["fn"],
     "False alarms (FP)": EV[n]["overall"]["fp"], "True negatives (TN)": EV[n]["overall"]["tn"], "Total flagged": EV[n]["overall"]["tp"] + EV[n]["overall"]["fp"]} for n in NAMES}); display(cnt)
cnt.to_csv(C.RESULTS_DIR / "comparison_counts_phase6_8.csv")
'''),
 ("md", "## 3. ביצועים לפי קבוצה (עם רווחי סמך Wilson 95%)"),
 ("code", '''
for col in [C.SENSITIVE_GENDER, C.SENSITIVE_AGE_ALT, C.SENSITIVE_AGE]:
    for n in NAMES:
        print(f"\\n=== {LABEL[n]} | {col}"); display(group_table(EV[n]["fairness"][col]))
'''),
 ("md", "## 4. הבדלים מול Baseline עם רווחי סמך (Bootstrap מרובד ומזווג)\nכאשר רווח הסמך כולל 0, אין מספיק ראיות לכך שההבדל אינו רעש דגימה."),
 ("code", '''
BOOT = bootstrap_fairness(y_val, {n: PR[n] for n in NAMES}, boot_groups(val), n_boot=1000, reference="baseline")
for n in NAMES[1:]:
    print(f"\\n=== {LABEL[n]} minus Baseline"); display(delta_table(BOOT, n))
'''),
 ("md", "## 5. רגישות לרף ה-Recall המינימלי (D-14)\nהרף 50% הוא דרישה הנדסית שלנו. הטבלה מראה כיצד המסקנה משתנה עם רף שונה (הרף לא הותאם לפי התוצאות)."),
 ("code", '''
sens = []
for n in NAMES:
    g = gap_summary(EV[n]); r = {"model": LABEL[n]}
    for attr, gk, mk in [("gender", "gender_recall_gap", "min_group_recall_gender"), ("age", "age_recall_gap", "min_group_recall_age")]:
        for fl in C.RECALL_FLOOR_SENSITIVITY:
            ok = g[gk] is not None and g[gk] <= C.RECALL_GAP_TARGET and g[mk] is not None and g[mk] >= fl
            r[f"{attr}: gap<=5pp & min recall>={fl:.0%}"] = bool(ok)
    sens.append(r)
display(pd.DataFrame(sens).set_index("model"))
'''),
 ("md", "## 6. יציבות (Repeated 5×5 CV על סט האימון בלבד)"),
 ("code", '''
cv_base = cv_stability(MT.baseline_pipeline, train, 5, 5)
CVS = {"baseline": cv_base, **{n: EX[n]["cv_train_only"] for n in NAMES[1:]}}
tab = {}
for n in NAMES:
    s = CVS[n]["summary"]; ov = s["overall|all"]
    r = {m: f"{ov[m]['mean']:.3f} ± {ov[m]['std']:.3f}" for m in ["recall", "precision", "fpr", "roc_auc", "pr_auc"]}
    for k in ["gender|Female", "gender|Male", "age_group_alt|<60", "age_group_alt|60-74", "age_group_alt|75+"]:
        r[f"recall {k.split('|')[1]}"] = f"{s[k]['recall']['mean']:.3f} ± {s[k]['recall']['std']:.3f}"
    tab[LABEL[n]] = r
display(pd.DataFrame(tab).T)
'''),
 ("md", "## 7. גרפי השוואה"),
 ("code", '''
cols = [METHOD_COLORS[n] for n in NAMES]
fig, ax = plt.subplots(2, 4, figsize=(18, 7))
for a_, (k, t) in zip(ax.ravel(), [("accuracy","Accuracy"),("balanced_accuracy","Balanced Accuracy"),("precision","Precision"),("recall","Recall"),("f1","F1"),("fpr","FPR"),("roc_auc","ROC-AUC"),("pr_auc","PR-AUC")]):
    v = [EV[n]["overall"][k] or 0 for n in NAMES]; a_.bar([LABEL[n].replace(" ", "\\n") for n in NAMES], v, color=cols); a_.set_title(t)
    for i, x in enumerate(v): a_.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "comparison_metrics.png", dpi=150, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
tp = [EV[n]["overall"]["tp"] for n in NAMES]; fn = [EV[n]["overall"]["fn"] for n in NAMES]; fp = [EV[n]["overall"]["fp"] for n in NAMES]; lab = [LABEL[n].replace(" ", "\\n") for n in NAMES]
ax[0].bar(lab, tp, color=PAL["green"], label="Detected (TP)"); ax[0].bar(lab, fn, bottom=tp, color=PAL["red"], label="Missed (FN)"); ax[0].set_title(f"Strokes in validation: {EV['baseline']['overall']['positives']}"); ax[0].legend()
ax[1].bar(lab, fp, color=PAL["amber"]); ax[1].set_title("False alarms (FP)"); [ax[1].text(i, v, str(v), ha="center", va="bottom") for i, v in enumerate(fp)]
for n in NAMES:
    ax[2].scatter(EV[n]["overall"]["fpr"], EV[n]["overall"]["recall"], s=120, color=METHOD_COLORS[n], label=LABEL[n])
ax[2].set_xlabel("FPR"); ax[2].set_ylabel("Recall"); ax[2].set_title("Recall vs FPR at threshold 0.5"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "comparison_detections.png", dpi=150, bbox_inches="tight"); plt.show()

reps = {LABEL[n]: EV[n]["fairness"] for n in NAMES}; cmap = {LABEL[n]: METHOD_COLORS[n] for n in NAMES}
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
plot_group_bars(ax[0,0], reps, C.SENSITIVE_GENDER, "recall", cmap); plot_group_bars(ax[0,1], reps, C.SENSITIVE_AGE_ALT, "recall", cmap)
plot_group_bars(ax[1,0], reps, C.SENSITIVE_GENDER, "fpr", cmap); plot_group_bars(ax[1,1], reps, C.SENSITIVE_AGE_ALT, "fpr", cmap)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "comparison_groups.png", dpi=150, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for a_, n in zip(ax, NAMES): plot_confusion(a_, EV[n]["overall"], LABEL[n], "Blues")
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "comparison_confusion.png", dpi=150, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for n in NAMES:
    f, t, _ = roc_curve(y_val, SC[n]); ax[0].plot(f, t, color=METHOD_COLORS[n], label=f"{LABEL[n]} ({EV[n]['overall']['roc_auc']:.3f})")
    p, r, _ = precision_recall_curve(y_val, SC[n]); ax[1].plot(r, p, color=METHOD_COLORS[n], label=f"{LABEL[n]} ({EV[n]['overall']['pr_auc']:.3f})")
ax[0].plot([0,1],[0,1],"--",color="gray"); ax[0].set_title("ROC (validation)"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend(fontsize=8)
ax[1].axhline(y_val.mean(), ls="--", color="gray"); ax[1].set_title("Precision-Recall (validation)"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "comparison_roc_pr.png", dpi=150, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for a_, (k, t) in zip(ax, [("gender_recall_gap", "Gender recall gap"), ("age_recall_gap", "Age recall gap (3 groups)"), ("eq_odds_age", "Equalized-odds diff (age)")]):
    v = [gap_summary(EV[n])[k] or 0 for n in NAMES]; a_.bar(lab, v, color=cols); a_.set_title(t); a_.axhline(C.RECALL_GAP_TARGET, ls=":", color="gray")
    for i, x in enumerate(v): a_.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "comparison_gaps.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
 ("code", '''
out = {"threshold": C.DECISION_THRESHOLD, "split": "validation", "note": "Initial comparison at fixed threshold 0.5. No winner selected (post-processing pending).",
       "table": main.T.to_dict(orient="index"), "counts": cnt.to_dict(), "bootstrap_paired_vs_baseline": BOOT, "cv_train_only": CVS,
       "selected_ratios": {n: EX[n].get("params", {}).get("selected_ratio") for n in NAMES}}
(C.RESULTS_DIR / "comparison_phase6_8.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=2), encoding="utf-8")
print("saved results/comparison_phase6_8.json")
'''),
]
# 07 is now built by scripts/build_comparison_notebook.py (phase 10); phase 6-8 comparison is saved in results/comparison_phase6_8.json

