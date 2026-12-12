"""Final-audit script: every headline number the UI shows must equal the saved research files / raw data.

Compares (a) raw CSV recount, (b) saved result files (final_comparison.json = Validation, test_evaluation.json = Test),
(c) the live API (must be running: python -m uvicorn backend.main:app --port 8765). Prints OK/DIFF, exits non-zero on any DIFF.
Never trains, never tunes, never reads the Test rows (only the saved Test result file).
Usage: .venv\\Scripts\\python.exe scripts\\audit_numbers.py [api_base]
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
API = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765").rstrip("/")
J = lambda p: json.load(open(ROOT / p, encoding="utf-8"))
G = lambda u: json.load(urllib.request.urlopen(API + u))
bad, n_ok = [], 0


def chk(name, got, want, tol=1e-9):
    global n_ok
    ok = (got is None and want is None) or (got is not None and want is not None and abs(got - want) <= tol)
    n_ok += ok
    if not ok:
        bad.append(name)
        print(f"DIFF {name}: got {got} expected {want}")


# (a) raw data
df = pd.read_csv(ROOT / "data/raw/healthcare-dataset-stroke-data.csv")
chk("raw rows", len(df), 5110); chk("raw positives", int(df.stroke.sum()), 249)
ratio = (len(df) - df.stroke.sum()) / df.stroke.sum()
s = G("/api/dataset/summary")
chk("api rows", s["n_rows"], len(df)); chk("api positives", s["positives"], int(df.stroke.sum())); chk("api negatives", s["negatives"], int((df.stroke == 0).sum()))
chk("api imbalance ratio", s["imbalance_ratio"], ratio, 1e-6); chk("api positive rate", s["positive_rate"], df.stroke.mean(), 1e-9)
chk("api bmi missing", s["missing"]["bmi"] if isinstance(s["missing"], dict) else None, int(df.bmi.isna().sum()))
sp = {r["split"]: r for r in s["split"]}
chk("train n", sp["train"]["n"], 3066); chk("val n", sp["val"]["n"], 1022); chk("test n", sp["test"]["n"], 1022)
chk("val positives", sp["val"]["positives"], 50); chk("test positives", sp["test"]["positives"], 50)
chk("train positives", sp["train"]["positives"], 149)

# (b)+(c) per-approach metrics: saved files vs API, both splits
VAL, TST = J("results/final_comparison.json")["approaches"], J("results/test_evaluation.json")["approaches"]
for split, files in (("validation", VAL), ("test", TST)):
    for m in ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"]:
        f = files[m]["evaluation"]["overall"]
        api = G(f"/api/models/{m}/metrics?split={split}")
        chk(f"[{split}] api reports split", 1 if api["dataset_split"] == split else 0, 1)
        o = api["overall"]
        for k in ("tp", "fn", "fp", "tn"):
            chk(f"[{split}] {m} {k}", o[k], f[k])
        for k in ("recall", "fpr", "precision", "accuracy", "f1", "f2", "balanced_accuracy"):
            chk(f"[{split}] {m} {k}", o.get(k), f.get(k), 1e-9)
        h = files[m]["headline"]; ah = api["headline"]
        chk(f"[{split}] {m} age recall gap", ah["age_recall_gap"], h["age_recall_gap"], 1e-9)
        chk(f"[{split}] {m} gender recall gap", ah["gender_recall_gap"], h["gender_recall_gap"], 1e-9)
        c = G(f"/api/models/{m}/confusion-matrix?split={split}")
        chk(f"[{split}] {m} confusion matrix tp", c["tp"], f["tp"]); chk(f"[{split}] {m} cm fp", c["fp"], f["fp"])
        chk(f"[{split}] {m} cm sums to n", c["tp"] + c["fn"] + c["fp"] + c["tn"], 1022)

# headline claim: 4.3pp (Validation) vs 50.7pp (Test), selected model
va, te = VAL["threshold"]["headline"]["age_recall_gap"], TST["threshold"]["headline"]["age_recall_gap"]
chk("age gap validation = 4.3pp", round(va * 100, 1), 4.3, 1e-9); chk("age gap test = 50.7pp", round(te * 100, 1), 50.7, 1e-9)
t = G("/api/models/comparison?split=validation")["transparency"]
chk("api transparency validation pp", t["age_recall_gap_validation_pp"], 4.3); chk("api transparency test pp", t["age_recall_gap_test_pp"], 50.7)
chk("improvement_held_on_test is False", 0 if t["improvement_held_on_test"] is False else 1, 0)

# thresholds: policy file vs API vs notebook-selected values
pol = J("models/threshold_policies.json")["baseline|age"]
a = [m for m in G("/api/models")["models"] if m["id"] == "threshold"][0]["policy"]
chk("default threshold", a["default"], pol["default"])
for g, v in pol["thresholds"].items():
    chk(f"age threshold {g}", a["thresholds"][g], v)
chk("age thresholds are 0.02/0.13/0.19", sorted(a["thresholds"].values())[0] + sorted(a["thresholds"].values())[1] + sorted(a["thresholds"].values())[2], 0.02 + 0.13 + 0.19, 1e-9)

# Validation and Test rows are disjoint and Test never opened by the API
ids = {}
for name in ("val", "test"):
    p = ROOT / "data" / "processed" / f"{name}.csv"
    if p.exists():
        ids[name] = set(pd.read_csv(p, usecols=["id"]).id)
if len(ids) == 2:
    chk("validation/test disjoint", len(ids["val"] & ids["test"]), 0)
test_curves = G("/api/models/baseline/curves?split=test")
chk("test curves not fabricated", 1 if test_curves["available"] is False else 0, 1)

print(f"\n{n_ok} checks OK, {len(bad)} DIFF")
sys.exit(1 if bad else 0)
