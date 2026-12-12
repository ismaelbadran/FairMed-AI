"""Builds notebooks/01_data_analysis.ipynb (run once; then execute with nbconvert)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# FairMed AI — שלב א': ניתוח נתונים ראשוני (EDA)
**מאגר:** Stroke Prediction Dataset (Kaggle, fedesoriano) · **משתנה מטרה:** `stroke` · **משתנים רגישים:** `gender`, `age`

> המערכת היא אב־טיפוס אקדמי בלבד. `stroke` הוא **תווית קיימת במאגר** ולא הסתברות רפואית מאומתת לשבץ עתידי.

המחברת עונה על: מה יש במאגר? מה איכות הנתונים? כמה חוסר איזון קיים (Class Imbalance)? האם יש ייצוג חסר של קבוצות?
ומה **אפשר ומה אי אפשר** להסיק מכך על הטיה (Bias). חוסר איזון כשלעצמו אינו הוכחה להטיה.
""")

code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from ml import config as C
from ml.preprocessing import load_raw, add_age_group
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
PAL = {"blue": "#2563EB", "teal": "#14B8A6", "navy": "#0F172A", "amber": "#F59E0B", "red": "#DC2626", "green": "#16A34A"}
C.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY = {}   # collected numbers -> results/eda_summary.json (consumed later by the backend)
def save(name):
    plt.tight_layout(); plt.savefig(C.GRAPHS_DIR / f"eda_{name}.png", dpi=150, bbox_inches="tight"); plt.show()
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c-h, c+h)
df = load_raw(); df = add_age_group(df)
print(df.shape)
""")

md("## 1. טעינה ואימות מבנה")
code("""
print("rows, cols:", df.shape[0], df.shape[1]-1, "(without derived age_group)")
display(df.drop(columns="age_group").dtypes.to_frame("dtype").T)
display(df.head())
SUMMARY["n_rows"] = int(len(df)); SUMMARY["n_columns"] = int(df.shape[1]-1)
assert len(df) == 5110, "expected 5,110 rows"
assert df.stroke.sum() == 249, "expected 249 positives"
print("Verified against the source file: 5,110 rows, 249 positive (stroke=1).")
""")

md("## 2. סטטיסטיקה תיאורית, ערכים חסרים וכפילויות")
code("""
display(df.drop(columns=["id","age_group"]).describe(include="all").T)
miss = df.isna().sum(); miss = miss[miss>0]
print("Missing values:\\n", miss, "\\n")
print("Duplicate rows:", df.drop(columns="id").duplicated().sum(), "| duplicate ids:", df.id.duplicated().sum())
SUMMARY["missing"] = {k:int(v) for k,v in miss.items()}
SUMMARY["missing_pct_total_cells"] = float(df.drop(columns="age_group").isna().sum().sum() / df.drop(columns="age_group").size * 100)
SUMMARY["duplicates"] = int(df.drop(columns="id").duplicated().sum())
""")

md("""
### האם `bmi` חסר באופן אקראי?
ערכי BMI חסרים לא בהכרח אקראיים. נבדוק אם שיעור החסרים שונה בין מקרי שבץ לאחרים ובין קבוצות — אם כן, השלמת ערכים (Imputation) עלולה להכניס הטיה.
""")
code("""
df["bmi_missing"] = df.bmi.isna().astype(int)
t = df.groupby("stroke").bmi_missing.agg(["sum","size","mean"]).rename(columns={"sum":"missing","size":"n","mean":"rate"})
display(t)
chi = stats.chi2_contingency(pd.crosstab(df.stroke, df.bmi_missing))
print(f"chi2 p-value (BMI missingness vs stroke): {chi[1]:.2e}")
display(df.groupby("age_group").bmi_missing.mean().reindex(C.AGE_LABELS).to_frame("bmi_missing_rate"))
display(df.groupby("gender").bmi_missing.mean().to_frame("bmi_missing_rate"))
SUMMARY["bmi_missing_by_stroke"] = {int(k): float(v) for k,v in t["rate"].items()}
SUMMARY["bmi_missing_vs_stroke_pvalue"] = float(chi[1])
print("\\nsmoking_status == 'Unknown':", (df.smoking_status=="Unknown").sum(), f"({(df.smoking_status=='Unknown').mean():.1%}) — a hidden 'missing' category, not NaN")
print(pd.crosstab(df.age_group, df.smoking_status=="Unknown", normalize="index").reindex(C.AGE_LABELS).round(3).rename(columns={True:"Unknown share"})["Unknown share"])
""")

md("## 3. ערכים חריגים ובעיות איכות")
code("""
def iqr_out(s):
    q1,q3 = s.quantile([.25,.75]); i = q3-q1; return int(((s<q1-1.5*i)|(s>q3+1.5*i)).sum())
for c in ["age","avg_glucose_level","bmi"]:
    print(f"{c:20s} min={df[c].min():7.2f} max={df[c].max():7.2f}  IQR-outliers={iqr_out(df[c].dropna())}")
print("\\nbmi > 60:", (df.bmi>60).sum(), "| bmi < 12:", (df.bmi<12).sum(), "| age < 2 (infants):", (df.age<2).sum())
print("\\nwork_type='children' and age>=18:", ((df.work_type=="children")&(df.age>=18)).sum())
print("gender == 'Other':", (df.gender=="Other").sum(), " -> single record, cannot support any group statistic")
fig, ax = plt.subplots(1,3, figsize=(13,3.6))
for a,c,col in zip(ax, ["age","avg_glucose_level","bmi"], [PAL["blue"],PAL["teal"],PAL["amber"]]):
    sns.boxplot(x=df[c], ax=a, color=col); a.set_title(f"Outliers: {c}")
save("outliers")
SUMMARY["outliers_iqr"] = {c: iqr_out(df[c].dropna()) for c in ["age","avg_glucose_level","bmi"]}
""")

md("""
**הערות איכות:** ערכי BMI וגלוקוז גבוהים הם ערכים אפשריים קלינית (לא בהכרח שגיאה), ולכן **לא נמחק** אותם אלא נשתמש בנרמול עמיד.
קבוצת `Other` במגדר מכילה רשומה אחת בלבד ולכן אי אפשר לנתח אותה סטטיסטית (נתעד זאת כהחלטה).
""")

md("## 4. התפלגות משתנה המטרה — Class Imbalance")
code("""
vc = df.stroke.value_counts().sort_index()
pos, neg = int(vc[1]), int(vc[0])
print(f"Negative (0): {neg} ({neg/len(df):.2%}) | Positive (1): {pos} ({pos/len(df):.2%}) | ratio 1:{neg/pos:.1f}")
SUMMARY.update(positives=pos, negatives=neg, positive_rate=pos/len(df), imbalance_ratio=neg/pos)
print("A trivial model that always predicts 0 gets accuracy =", f"{neg/len(df):.2%}", "with recall = 0%")
fig, ax = plt.subplots(1,2, figsize=(10,3.8))
sns.barplot(x=["No stroke (0)","Stroke (1)"], y=[neg,pos], ax=ax[0], palette=[PAL["blue"],PAL["red"]])
for i,v in enumerate([neg,pos]): ax[0].text(i, v+40, f"{v:,}", ha="center")
ax[0].set_title("Target distribution (counts)")
ax[1].pie([neg,pos], labels=["No stroke","Stroke"], autopct="%1.1f%%", colors=[PAL["blue"],PAL["red"]], startangle=90)
ax[1].set_title("Target distribution (share)")
save("target_distribution")
""")

md("""
**מסקנה:** כ־4.9% בלבד מהרשומות חיוביות. מודל שמחזיר תמיד "אין שבץ" מקבל Accuracy של כ־95% ו־Recall של 0 — לכן Accuracy לבדו הוא מדד מטעה בפרויקט זה.
""")

md("## 5. התפלגות מגדר ומקרי שבץ לפי מגדר")
code("""
g = df.groupby("gender").stroke.agg(n="size", positives="sum"); g["rate_%"] = g.positives/g.n*100
g["ci_low_%"] = [wilson(k,n)[0]*100 for k,n in zip(g.positives,g.n)]; g["ci_high_%"] = [wilson(k,n)[1]*100 for k,n in zip(g.positives,g.n)]
g["share_of_dataset_%"] = g.n/len(df)*100
display(g.round(2))
d2 = df[df.gender.isin(["Female","Male"])]
ct = pd.crosstab(d2.gender, d2.stroke); chi = stats.chi2_contingency(ct)
print(f"chi-square Female vs Male stroke rate: p = {chi[1]:.3f}  ->", "significant" if chi[1]<0.05 else "NOT statistically significant", "at alpha=0.05")
SUMMARY["gender"] = {k: {"n": int(r.n), "positives": int(r.positives), "rate": float(r.positives/r.n)} for k,r in g.iterrows()}
SUMMARY["gender_chi2_pvalue"] = float(chi[1])
fig, ax = plt.subplots(1,2, figsize=(11,3.8))
sns.countplot(data=df, x="gender", ax=ax[0], palette=[PAL["teal"],PAL["blue"],PAL["amber"]], order=["Female","Male","Other"]); ax[0].set_title("Gender distribution")
r = g.loc[["Female","Male"]]
ax[1].bar(r.index, r["rate_%"], yerr=[r["rate_%"]-r["ci_low_%"], r["ci_high_%"]-r["rate_%"]], capsize=6, color=[PAL["teal"],PAL["blue"]])
ax[1].set_ylabel("Stroke rate (%)"); ax[1].set_title("Stroke rate by gender (95% Wilson CI)")
save("gender")
""")

md("## 6. התפלגות גילאים וקבוצות גיל")
code("""
a = df.groupby("age_group").stroke.agg(n="size", positives="sum").reindex(C.AGE_LABELS)
a["rate_%"] = a.positives/a.n*100; a["share_of_dataset_%"] = a.n/len(df)*100; a["share_of_positives_%"] = a.positives/a.positives.sum()*100
a["ci_low_%"] = [wilson(k,n)[0]*100 for k,n in zip(a.positives,a.n)]; a["ci_high_%"] = [wilson(k,n)[1]*100 for k,n in zip(a.positives,a.n)]
display(a.round(2))
SUMMARY["age_groups"] = {k: {"n": int(r.n), "positives": int(r.positives), "rate": float(r.positives/r.n)} for k,r in a.iterrows()}
fig, ax = plt.subplots(1,3, figsize=(16,3.8))
sns.histplot(data=df, x="age", hue="stroke", bins=30, multiple="stack", ax=ax[0], palette=[PAL["blue"],PAL["red"]]); ax[0].set_title("Age distribution by stroke label")
sns.countplot(data=df, x="age_group", order=C.AGE_LABELS, ax=ax[1], color=PAL["teal"]); ax[1].set_title("Records per age group")
ax[2].bar(a.index, a["rate_%"], yerr=[a["rate_%"]-a["ci_low_%"], a["ci_high_%"]-a["rate_%"]], capsize=5, color=PAL["blue"])
ax[2].set_title("Stroke rate by age group (95% Wilson CI)"); ax[2].set_ylabel("%")
save("age")
""")

md("""
### בדיקת ייצוג חסר ויכולת הערכה סטטיסטית
בפרויקט הוגנות לא מספיק לדעת כמה רשומות יש בכל קבוצה — צריך לדעת **כמה מקרים חיוביים**, כי Recall מחושב רק עליהם.
נחשב כמה מקרים חיוביים צפויים בכל קבוצה בסט הבדיקה (20%) ובסט האימות (20%).
""")
code("""
rows = []
for col, labels in [("gender", ["Female","Male","Other"]), ("age_group", C.AGE_LABELS)]:
    for lab in labels:
        sub = df[df[col]==lab]; n, p = len(sub), int(sub.stroke.sum())
        rows.append(dict(attribute=col, group=lab, n=n, positives=p, expected_test_n=round(n*.2,1), expected_test_positives=round(p*.2,1),
                         status="OK" if p*.2>=C.MIN_POSITIVES_FOR_METRIC else ("LOW (<10 test positives)" if p*.2>=3 else "INSUFFICIENT")))
rep = pd.DataFrame(rows); display(rep)
SUMMARY["representation"] = rep.to_dict(orient="records")
""")

md("""
**ממצא מהותי:** לקבוצת הגיל `<40` יש 8 מקרים חיוביים בלבד בכל המאגר (≈1.6 בסט בדיקה). Recall עבורה יהיה לא יציב ולא ניתן להסקה.
לכן נשתמש בהמשך ב־(א) הערכה חוזרת (Cross-Validation / Bootstrap) ו־(ב) חלוקת גילאים חלופית מתועדת (לדוגמה `<60`, `60–74`, `75+`) לצד החלוקה המקורית. ההחלטה תתועד ב־`docs/DECISIONS.md`.
""")

md("## 7. ניתוח חיתוכי (Intersectional): מגדר × קבוצת גיל")
code("""
inter = df[df.gender.isin(["Female","Male"])].groupby(["age_group","gender"]).stroke.agg(n="size", positives="sum").reset_index()
inter["rate_%"] = (inter.positives/inter.n*100).round(2)
inter["age_group"] = pd.Categorical(inter.age_group, C.AGE_LABELS, ordered=True); inter = inter.sort_values(["age_group","gender"])
display(inter)
SUMMARY["intersectional"] = inter.assign(age_group=inter.age_group.astype(str)).to_dict(orient="records")
fig, ax = plt.subplots(1,2, figsize=(11,3.8))
for a_, v, t in zip(ax, ["n","positives"], ["Records","Positive cases"]):
    sns.heatmap(inter.pivot(index="age_group", columns="gender", values=v), annot=True, fmt="d", cmap="Blues", ax=a_, cbar=False); a_.set_title(f"{t}: age group × gender")
save("intersectional")
""")

md("""
## 8. קשרים בין משתנים
נבדוק את הקשר בין תכונות לבין משתנה המטרה, ובין התכונות לבין עצמן. הקשר בין גיל לשבץ יהיה בולט — וגיל הוא גם משתנה רגיש, ולכן חשוב לזכור שגיל הוא **גם גורם סיכון רפואי לגיטימי וגם מאפיין רגיש**.
""")
code("""
num = df[["age","hypertension","heart_disease","avg_glucose_level","bmi","stroke"]]
plt.figure(figsize=(7,5.5)); sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1); plt.title("Correlation heatmap (Pearson; numeric + binary)")
save("correlation")
SUMMARY["corr_with_stroke"] = {k: float(v) for k,v in num.corr()["stroke"].drop("stroke").items()}
print(num.corr()["stroke"].drop("stroke").sort_values(ascending=False).round(3))
rate_rows = []
for c in ["hypertension","heart_disease","ever_married","work_type","Residence_type","smoking_status"]:
    t = df.groupby(c).stroke.agg(n="size", positives="sum"); t["rate_%"] = (t.positives/t.n*100).round(2); t.insert(0,"feature",c); rate_rows.append(t.reset_index().rename(columns={c:"value"}))
rr = pd.concat(rate_rows); display(rr)
SUMMARY["stroke_rate_by_feature"] = rr.to_dict(orient="records")
fig, ax = plt.subplots(2,3, figsize=(15,7))
for a_, c in zip(ax.ravel(), ["hypertension","heart_disease","ever_married","work_type","Residence_type","smoking_status"]):
    s = df.groupby(c).stroke.mean()*100; s.plot.bar(ax=a_, color=PAL["blue"]); a_.set_title(f"Stroke rate % by {c}"); a_.set_xlabel(""); a_.tick_params(axis="x", rotation=30)
save("stroke_rate_by_features")
""")

md("""
### תובנת Confounding
`ever_married` ו־`work_type` נראים קשורים לשבץ, אך סביר מאוד שהקשר נובע מהגיל (ילדים לא נשואים ולא עובדים). נבדוק זאת על ידי שליטה בגיל.
""")
code("""
adults = df[df.age>=18]
print("ever_married stroke rate, ALL ages:"); print((df.groupby("ever_married").stroke.mean()*100).round(2).to_dict())
print("ever_married stroke rate, within age_group:"); print((df.groupby(["age_group","ever_married"]).stroke.mean().unstack()*100).round(2).reindex(C.AGE_LABELS))
print("\\nmean age by ever_married:", df.groupby("ever_married").age.mean().round(1).to_dict())
""")

md("""
## 9. מקורות אפשריים להטיה במאגר (ולא הוכחה להטיה)
| מקור אפשרי | ממצא מהנתונים | משמעות |
|---|---|---|
| **Class imbalance** | ≈4.9% חיוביים | מודל יעדיף את מחלקת הרוב; Recall נמוך. זו בעיית איזון, לא בהכרח הטיה. |
| **ייצוג חסר לפי גיל** | `<40`: 8 חיוביים | אי־אפשר למדוד הוגנות בקבוצה זו באופן מהימן. |
| **ייצוג חסר לפי מגדר** | `Other`: רשומה אחת | לא ניתן לנתח; נתעד החלטה. |
| **נתונים חסרים לא אקראיים** | BMI חסר שונה בין חיוביים לשליליים | השלמה עלולה להטות; נבדוק רגישות. |
| **`Unknown` בעישון** | ≈30% מהרשומות | קטגוריה חבויה של חוסר מידע; מרוכזת בקבוצות גיל מסוימות. |
| **איכות תוויות** | אין תיעוד לאופן קביעת `stroke` | אין ודאות האם התווית משקפת אבחון אמיתי או היסטוריה בלבד. |
| **מקור הנתונים** | Kaggle, ללא מדינה/בית חולים/תקופה | אי־אפשר להכליל לאוכלוסייה כלשהי. |
| **Proxy features** | `ever_married`, `work_type` קשורים לגיל | יכולים להוות תחליף לגיל גם אם הוא יוסר מהקלט. |

> **חשוב:** נתונים אלה מתארים את **המאגר**. ההטיה האלגוריתמית (אם קיימת) תימדד בשלבים הבאים מתוך ביצועי המודל לפי קבוצה, ולא נניח אותה מראש.
""")

code("""
(C.RESULTS_DIR).mkdir(exist_ok=True)
with open(C.RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
    json.dump(SUMMARY, f, ensure_ascii=False, indent=2)
print("Saved results/eda_summary.json with", len(SUMMARY), "entries")
print("Graphs:", sorted(p.name for p in C.GRAPHS_DIR.glob("eda_*.png")))
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parent.parent / "notebooks" / "01_data_analysis.ipynb"
nbf.write(nb, out)
print("wrote", out)
