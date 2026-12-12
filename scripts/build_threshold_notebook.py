"""Builds notebooks/06_threshold.ipynb (phase 9). Validation data only; the test set is never loaded."""
import nbformat as nbf
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks"
cells = []
md = lambda s: cells.append(("md", s))
code = lambda s: cells.append(("code", s))

md("""# שלב 9 — Post-processing: התאמת סף החלטה (Threshold Adjustment)
**אין אימון מחדש.** משתמשים בציונים השמורים של סט האימות (`results/predictions/val_<model>.csv`) ומשנים רק את כלל ההחלטה `ציון ≥ סף`.
כללי הבחירה נקבעו **לפני** הרצת הניסויים (`docs/DECISIONS.md` D-26…D-33): סף אחיד = מקסימום F2; ספים לקבוצות = חיפוש ממצה בתוך "שערי תפעול" (Recall ≥50%, FPR ≤30%, Precision ≥10%, FPR בכל קבוצה ≤60%); קבוצה לא אמינה (<10 חיוביים או <30 רשומות, או `Other`) → **Fallback** לסף האחיד.
סט הבדיקה (Test) **אינו נטען** במחברת זו.

> ⚠️ ספים לקבוצות הם **ניסוי אקדמי** בלבד — אינם מדיניות רפואית מאומתת ואינם המלצה קלינית. גיל הוא גם גורם סיכון קליני אמיתי.""")
code('''
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from ml import config as C
from ml.experiments import *
from ml import thresholds as T
from ml.fairness import newcombe_diff_ci, wilson_ci
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid"); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
train, val = load_splits(); y = val[C.TARGET].to_numpy(); SENSV = T.sens_frame(val)       # train+val only; TEST NOT LOADED
MODELS = ["baseline", "oversampling", "smotenc", "class_weighting"]
SC = {m: load_predictions(m) for m in MODELS}
for m in MODELS: assert (SC[m][C.ID_COL].to_numpy() == val[C.ID_COL].to_numpy()).all()      # predictions line up with the validation rows
S = {m: SC[m].score.to_numpy() for m in MODELS}
OUT = {"dataset_split": "validation", "n": int(len(y)), "positives": int(y.sum()), "test_used": False,
       "metric_docs": "recall=TP/(TP+FN); fpr=FP/(FP+TN); precision=TP/(TP+FP); f2=F-beta(beta=2); gaps = max-min across reliable groups; see docs/DECISIONS.md"}
print(len(y), y.sum())
''')
md("""## ניסוי 1 — סף אחיד (Global threshold)
סריקה שיטתית 0.005…0.995 לכל ארבעת המודלים. לכל סף: Recall, Precision, FPR, FNR, F2 ומדדי הוגנות. ה־Baseline כמעט אינו מנבא חיובי ב־0.5 כי הציונים שלו נמוכים (המודל לא מכויל לשכיחות 4.9%).""")
code('''
SW = {m: T.sweep_global(S[m], y, SENSV) for m in MODELS}
THR_F2 = {m: T.select_global_threshold(S[m], y) for m in MODELS}
rows = []
for m in MODELS:
    for lab, t in [("0.5 (default)", 0.5), ("F2-optimal (validation)", THR_F2[m])]:
        r = SW[m].iloc[(SW[m].threshold - t).abs().argmin()]
        rows.append({"model": m, "rule": lab, "threshold": r.threshold, "TP": int(r.tp), "FN": int(r.fn), "FP": int(r.fp), "recall": r.recall, "precision": r.precision,
                     "FPR": r.fpr, "FNR": r.fnr, "F2": r.f2, "gender_gap": r.gender_recall_gap, "age_gap": r.age_recall_gap, "flag_rate": r.selection_rate})
E1 = pd.DataFrame(rows); display(E1.round(3))
OUT["exp1_global"] = {"table": E1.to_dict("records"), "f2_optimal_thresholds": THR_F2}
''')
code('''
fig, ax = plt.subplots(2, 2, figsize=(14, 8.5))
for a, m in zip(ax.ravel(), MODELS):
    d = SW[m]
    for col, lab, ls in [("recall", "Recall", "-"), ("precision", "Precision", "-"), ("fpr", "FPR", "--"), ("fnr", "FNR", ":"), ("f2", "F2", "-")]:
        a.plot(d.threshold, d[col], ls, label=lab, lw=2)
    a.axvline(0.5, color="gray", lw=1); a.axvline(THR_F2[m], color="crimson", lw=1.2, ls="--")
    a.set_title(f"{m}: threshold vs metrics (validation)"); a.set_xlabel("threshold"); a.set_ylim(0, 1.02)
ax[0, 0].legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "threshold_sweep_metrics.png", dpi=150, bbox_inches="tight"); plt.show()
''')
md("""### האם שינוי סף בלבד יכול להשיג את מה ש"שיטות האיזון" משיגות?
לכל שיטת איזון לוקחים את מספר החיוביים שזוהו ב־0.5 (TP), ומחפשים את **הסף הגבוה ביותר** על ה־Baseline שמזהה לפחות אותו מספר. משווים התרעות שווא (FP) והוגנות.""")
code('''
rows = []
for m in ["oversampling", "smotenc", "class_weighting"]:
    tp_t = int(((S[m] >= .5) & (y == 1)).sum()); fp_t = int(((S[m] >= .5) & (y == 0)).sum())
    t = T.threshold_matching_tp(S["baseline"], y, tp_t)
    d = (S["baseline"] >= t).astype(int); ev = T.evaluate_decisions(y, S["baseline"], d, SENSV); g = gap_summary(ev)
    rows.append({"target method @0.5": m, "TP (method)": tp_t, "FP (method)": fp_t, "baseline threshold needed": t, "TP (baseline@thr)": ev["overall"]["tp"], "FP (baseline@thr)": ev["overall"]["fp"],
                 "gender gap (method)": gap_summary(load_experiment(m)["evaluation"])["gender_recall_gap"], "gender gap (baseline@thr)": g["gender_recall_gap"],
                 "age gap (method)": gap_summary(load_experiment(m)["evaluation"])["age_recall_gap"], "age gap (baseline@thr)": g["age_recall_gap"]})
MATCH = pd.DataFrame(rows); display(MATCH.round(3)); OUT["exp1_matching"] = MATCH.to_dict("records")
''')
md("""## ניסוי 2 — ספים לפי מגדר
הספים נמצאים על Validation בלבד; משווים לסף אחיד. **`Other` (n=1)** אינו אמין → Fallback לסף האחיד ואינו נכלל בפערים.""")
code('''
VAR = {}      # label -> record
for m in MODELS:
    for kind in ["global", "gender", "age"]:
        pol, res = T.fit_policy(kind, S[m], y, val, keep_grid=(m == "baseline"))
        VAR[(m, kind)] = {"policy": pol, "search": res}
        VAR[(m, kind)]["record"] = T.variant_record(f"{m} + {kind} thresholds", m, pol, val, S[m], y)
def tab(kind_list, models=("baseline",)):
    rows = []
    for m in models:
        for k in kind_list:
            rec = VAR[(m, k)]["record"]; o = rec["evaluation"]["overall"]; h = rec["headline"]
            rows.append({"model": m, "variant": k, "status": rec["policy"]["status"], "thresholds": rec["policy"]["thresholds"] or rec["policy"]["default"], "TP": o["tp"], "FN": o["fn"], "FP": o["fp"], "recall": o["recall"],
                         "precision": o["precision"], "FPR": o["fpr"], "F2": o["f2"], "gender_gap": h["gender_recall_gap"], "min_recall_gender": h["min_group_recall_gender"], "EO_gender": h["eq_odds_gender"],
                         "age_gap": h["age_recall_gap"], "min_recall_age": h["min_group_recall_age"], "EO_age": h["eq_odds_age"], "meets_gender": h["meets_target_gender"], "meets_age": h["meets_target_age"]})
    return pd.DataFrame(rows)
G = tab(["global", "gender"]); display(G.round(3))
pg = VAR[("baseline", "gender")]; print("group reliability:", json.dumps(pg["search"]["group_counts"])); print("unreliable (fallback):", pg["search"]["unreliable_groups"])
print({k: pg["search"][k] for k in ["n_candidates", "n_pass_gates", "n_meet_target", "n_meet_target_ignoring_gates"]})
''')
code('''
def group_table(rec, attr):
    g = rec["evaluation"]["fairness"][attr]["groups"]
    return pd.DataFrame({k: {"n": v["n"], "pos": v["positives"], "TP": v.get("tp"), "FN": v.get("fn"), "FP": v.get("fp"), "recall": v["recall"], "FPR": v["fpr"], "precision": v["precision"], "reliable_recall": v["reliable_tpr"]} for k, v in g.items()}).T
for k in ["global", "gender"]:
    print(f"--- baseline, {k}"); display(group_table(VAR[("baseline", k)]["record"], C.SENSITIVE_GENDER).round(3))
# uncertainty of the gender recall difference (Newcombe hybrid score; coverage verified >= 94% in results/ci_coverage.json)
for k in ["global", "gender"]:
    g = VAR[("baseline", k)]["record"]["evaluation"]["fairness"][C.SENSITIVE_GENDER]["groups"]
    F, M = g["Female"], g["Male"]; d = newcombe_diff_ci(int(round(F["recall"] * F["positives"])), F["positives"], int(round(M["recall"] * M["positives"])), M["positives"])
    print(f"{k}: Female-Male recall diff {d[0]*100:+.1f}pp, 95% Newcombe [{d[1]*100:+.1f}, {d[2]*100:+.1f}]")
''')
md("""## ניסוי 3 — ספים לפי גיל (<60 / 60–74 / 75+)
חיפוש ממצה על רשת 0.01…0.99 לכל קבוצה (99³ צירופים). מטרה: האם אפשר לשפר Recall בקבוצה הצעירה **בלי** לסמן כמעט את כל האוכלוסייה. נבדקת מטרת ההוגנות (פער ≤5pp **וגם** Recall ≥50% בכל קבוצה) בתוך שערי התפעול.""")
code('''
pa = VAR[("baseline", "age")]; sr = pa["search"]
print("status:", sr["status"], "| thresholds:", sr["thresholds"], "| default:", sr["default"])
print({k: sr[k] for k in ["n_candidates", "n_pass_gates", "n_meet_target", "n_meet_target_ignoring_gates"]})
print("-> combos meeting the fairness target IGNORING the operational gates:", sr["n_meet_target_ignoring_gates"], "| meeting it AND the gates:", sr["n_meet_target"])
A = tab(["global", "age"]); display(A.round(3))
for k in ["global", "age"]:
    print(f"--- baseline, {k}"); display(group_table(VAR[("baseline", k)]["record"], C.SENSITIVE_AGE_ALT).round(3))
''')
code('''
# what would "meet the target ignoring the gates" look like? (to show the price of equal recall)
gr = sr.get("_grid") or T.search_group_thresholds(S["baseline"], y, T.ThresholdPolicy("age", 0).groups_of(val), THR_F2["baseline"], keep_grid=True)["_grid"]
meets = gr["meets"]
if meets.any():
    i = np.flatnonzero(meets)[np.argmin(gr["fp"][meets])]
    print(f"cheapest combination meeting the 5pp/50% target (ignoring gates): FP={gr['fp'][i]:.0f}, FPR={gr['fpr'][i]:.1%}, recall={gr['recall'][i]:.1%}, precision={gr['precision'][i]:.1%}, passes gates={bool(gr['gates'][i])}")
else:
    print("no combination meets the fairness target at all")
OUT["exp3_cheapest_target_solution_ignoring_gates"] = None if not meets.any() else {"fp": float(gr["fp"][i]), "fpr": float(gr["fpr"][i]), "recall": float(gr["recall"][i]), "precision": float(gr["precision"][i]), "passes_gates": bool(gr["gates"][i])}
''')
md("""## ניסוי 4 — ניתוח Trade-off ו־Pareto
קו Pareto על ה־Baseline: מינימום FPR מול מקסימום Recall (סף אחיד), ונקודות הווריאציות: סף 0.5, סף אחיד מכוון, ספים לפי מגדר, ספים לפי גיל; וגם שלוש שיטות האיזון ב־0.5 לשם הפניה.""")
code('''
d = SW["baseline"]; pf = T.pareto_front(d.fpr, 1 - d.recall)
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
a = ax[0]; a.plot(d.fpr, d.recall, "-", color="#94a3b8", lw=1.5, label="baseline, global threshold sweep"); a.scatter(d.fpr.iloc[pf], d.recall.iloc[pf], s=6, color="#64748b", label="Pareto frontier (global)")
pts = {"baseline @0.5": (SW["baseline"].iloc[(SW["baseline"].threshold - .5).abs().argmin()]), "baseline global-F2": SW["baseline"].iloc[(SW["baseline"].threshold - THR_F2["baseline"]).abs().argmin()]}
for lab, r in pts.items(): a.scatter(r.fpr, r.recall, s=90, label=lab, zorder=5)
for k, mk, col in [("gender", "s", "#14b8a6"), ("age", "D", "#dc2626")]:
    o = VAR[("baseline", k)]["record"]["evaluation"]["overall"]; a.scatter(o["fpr"], o["recall"], s=110, marker=mk, color=col, label=f"baseline + {k} thresholds ({VAR[('baseline', k)]['policy'].status})", zorder=6)
for m, col in [("oversampling", "#2563eb"), ("smotenc", "#7c3aed"), ("class_weighting", "#f59e0b")]:
    o = load_experiment(m)["evaluation"]["overall"]; a.scatter(o["fpr"], o["recall"], s=70, marker="^", color=col, label=f"{m} @0.5", zorder=5)
a.axhline(C.GATE_MIN_RECALL, color="gray", ls=":"); a.axvline(C.GATE_MAX_FPR, color="gray", ls=":")
a.set_xlabel("FPR (false alarms among healthy)"); a.set_ylabel("Recall"); a.set_title("Recall vs FPR trade-off (validation)"); a.legend(fontsize=7.5, loc="lower right")
# fairness vs false alarms among all gate-passing age-threshold combinations
b = ax[1]; ok = gr["gates"]
b.scatter(gr["fp"][ok], gr["gap"][ok] * 100, s=2, alpha=.25, color="#64748b", label="age-threshold combos passing gates")
pf2 = T.pareto_front(gr["fp"][ok], gr["gap"][ok]); b.scatter(gr["fp"][ok][pf2], gr["gap"][ok][pf2] * 100, s=14, color="#dc2626", label="Pareto (FP vs recall gap)")
b.axhline(5, color="k", ls="--", lw=1, label="target gap 5pp"); b.set_xlabel("false alarms (FP)"); b.set_ylabel("age recall gap (pp)"); b.set_title("Fairness vs false alarms, age-specific thresholds"); b.legend(fontsize=8)
plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / "threshold_tradeoff_pareto.png", dpi=150, bbox_inches="tight"); plt.show()
print("min FP among gate-passing combos:", gr["fp"][ok].min() if ok.any() else None, "| min age gap among gate-passing combos (pp):", (gr["gap"][ok].min() * 100) if ok.any() else None)
''')
code('''
# Overall comparison of all post-processing variants (baseline score) + exploratory variants on the balancing models
ALL = pd.concat([tab(["global", "gender", "age"], models=MODELS)]); ALL["official_candidate"] = ALL.model == "baseline"
base05 = load_experiment("baseline")["evaluation"]; h0 = gap_summary(base05); o0 = base05["overall"]
ref = {"model": "baseline", "variant": "threshold 0.5 (no post-processing)", "status": "-", "thresholds": 0.5, "TP": o0["tp"], "FN": o0["fn"], "FP": o0["fp"], "recall": o0["recall"], "precision": o0["precision"], "FPR": o0["fpr"], "F2": o0["f2"],
       "gender_gap": h0["gender_recall_gap"], "min_recall_gender": h0["min_group_recall_gender"], "EO_gender": h0["eq_odds_gender"], "age_gap": h0["age_recall_gap"], "min_recall_age": h0["min_group_recall_age"], "EO_age": h0["eq_odds_age"],
       "meets_gender": h0["meets_target_gender"], "meets_age": h0["meets_target_age"], "official_candidate": True}
ALL = pd.concat([pd.DataFrame([ref]), ALL], ignore_index=True); display(ALL.drop(columns=["thresholds"]).round(3))
OUT["exp4_all_variants"] = ALL.assign(thresholds=ALL.thresholds.astype(str)).to_dict("records")
''')
md("""## הערכת אופטימיות הבחירה — Cross-fitting (D-30)
הספים נבחרו והוערכו על אותו סט אימות (50 חיוביים בלבד), ולכן המספרים שלמעלה **אופטימיים**. כאן הספים נבחרים על 80% מה־Validation ומוערכים על ה־20% שלא נראו (5×5). זו הערכה מציאותית יותר של מה שציפה בנתונים חדשים.""")
code('''
CF = {}
for k in ["global", "gender", "age"]:
    CF[k] = T.cross_fit(S["baseline"], y, val, k, SENSV)
rows = []
for k in CF:
    mu, sd, ins = CF[k]["mean"], CF[k]["std"], VAR[("baseline", k)]["record"]["headline"]; o = VAR[("baseline", k)]["record"]["evaluation"]["overall"]
    rows.append({"variant": k, "recall in-sample": o["recall"], "recall cross-fit": f"{mu['recall']:.3f} ± {sd['recall']:.3f}", "FPR in-sample": o["fpr"], "FPR cross-fit": f"{mu['fpr']:.3f} ± {sd['fpr']:.3f}",
                 "gender gap in-sample": ins["gender_recall_gap"], "gender gap cross-fit": f"{mu['gender_recall_gap']:.3f} ± {sd['gender_recall_gap']:.3f}",
                 "age gap in-sample": ins["age_recall_gap"], "age gap cross-fit": f"{mu['age_recall_gap']:.3f} ± {sd['age_recall_gap']:.3f}",
                 "recall <60 cross-fit": f"{mu.get('recall_age_<60', float('nan')):.3f}", "met age target (share of repeats)": mu["meets_age"], "met gender target (share)": mu["meets_gender"]})
display(pd.DataFrame(rows).round(3)); OUT["crossfit"] = CF
for k in CF: print(k, CF[k]["policy_status_counts"], {g: (round(v["mean"], 2), round(v["sd"], 2)) for g, v in CF[k]["thresholds_mean_sd"].items()})
''')
md("""## ניתוח אתי
**יתרונות של ספים לפי קבוצה:** מאפשרים לשפר Recall בקבוצה שבה המודל מפספס יותר (בגיל צעיר, בעיקר), ו"מפרקים" את התלות של ההחלטה בגיל בלבד. שקוף ופשוט לפרשנות.
**חסרונות וסיכונים:**
1. **הפליה מפורשת לפי מאפיין רגיש:** עצם השימוש במאפיין רגיש (מגדר/גיל) בכלל ההחלטה עלול להיות בעייתי משפטית ואתית, וגם כשהכוונה טובה — אנשים בקבוצות שונות מקבלים "מדרגת רגישות" שונה.
2. **מחיר בהתרעות שווא:** שיפור Recall בקבוצה אחת מגדיל את ה־FPR שלה (בדיקות מיותרות, חרדה, עלות). שוויון ב־Recall (Equal Opportunity) אינו מבטיח שוויון ב־FPR (Equalized Odds) — ייתכן שיפור בציר אחד והחמרה בציר השני. ראו `EO_gender` / `EO_age` למעלה.
3. **שוויון במדד אחד ≠ הוגנות מלאה:** גם אם פער ה־Recall קטן, ה־Precision, ה־FPR והכיול יכולים להיות שונים בין קבוצות; הוגנות היא מושג רב־ממדי.
4. **קבוצות קטנות:** 12–20 חיוביים לקבוצה → הספים נבחרו על מדגם קטן ועלולים להיות Overfit (ראו Cross-fitting). קבוצות לא אמינות (`Other`, `<40`) מקבלות Fallback ולא מוערכות.
5. **גיל הוא גם גורם סיכון קליני.** פער בין קבוצות גיל **אינו הוכחה להפליה**; אין לפרש אותו כך. הניסוי בודק רק אם אפשר להקטין פער ב־Recall בלי להציף באזעקות שווא.
6. **ספים אלה הם ניסוי אקדמי**, אינם מדיניות רפואית מאומתת, ואין להשתמש בהם להחלטות קליניות. הציונים אינם הסתברויות רפואיות מכוילות.""")
code('''
# ---- save: website-ready JSON + policies for future serving
OUT["variants"] = {f"{m}|{k}": VAR[(m, k)]["record"] for m in MODELS for k in ["global", "gender", "age"]}
OUT["search_summaries"] = {f"{m}|{k}": {kk: vv for kk, vv in VAR[(m, k)]["search"].items() if kk != "_grid"} for m in MODELS for k in ["gender", "age"] for _ in [0] if VAR[(m, k)]["search"]}
OUT["policies"] = {f"{m}|{k}": VAR[(m, k)]["policy"].to_dict() for m in MODELS for k in ["global", "gender", "age"]}
OUT["official_variants"] = {"threshold_global_f2": "baseline|global", "threshold_gender": "baseline|gender", "threshold_age": "baseline|age"}
OUT["notes"] = ["Thresholds selected on validation only (D-28/D-29); validation numbers are optimistic - see crossfit.", "Group thresholds are an academic experiment, not clinical policy.",
                "Score != calibrated probability. Gender 'Other' (n=1) and unreliable groups use the fallback (global) threshold."]
(C.RESULTS_DIR / "threshold_experiments.json").write_text(json.dumps(clean(OUT), ensure_ascii=False, indent=2), encoding="utf-8")
(C.MODELS_DIR / "threshold_policies.json").write_text(json.dumps({k: v for k, v in OUT["policies"].items()}, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved results/threshold_experiments.json and models/threshold_policies.json")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = [nbf.v4.new_markdown_cell(c.strip()) if t == "md" else nbf.v4.new_code_cell(c.strip()) for t, c in cells]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, NB / "06_threshold.ipynb"); print("wrote 06")
