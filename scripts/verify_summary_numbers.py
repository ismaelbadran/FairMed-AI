"""Recomputes the headline numbers quoted in the phase 9-10 summary directly from saved results and checks the fallback policy."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml import config as C
from ml.thresholds import ThresholdPolicy

R = lambda n: json.load(open(C.RESULTS_DIR / n, encoding="utf-8"))
TE, FC, TS = R("threshold_experiments.json"), R("final_comparison.json"), R("test_evaluation.json")
bad = []


def chk(name, got, want, tol=0.0006):
    ok = abs(got - want) <= tol
    print(("OK   " if ok else "DIFF ") + f"{name}: got {got:.4f} expected {want}")
    if not ok:
        bad.append(name)


v = TE["variants"]
for key, rec_want, fpr_want, gg, ag in [("baseline|global", .68, .141, .153, .879), ("baseline|gender", .50, .092, 0.0, .850), ("baseline|age", .62, .276, .333, .043)]:
    o, h = v[key]["evaluation"]["overall"], v[key]["headline"]
    chk(key + " recall", o["recall"], rec_want); chk(key + " fpr", o["fpr"], fpr_want, 0.001)
    chk(key + " gender gap", h["gender_recall_gap"], gg, 0.001); chk(key + " age gap", h["age_recall_gap"], ag, 0.001)
age = v["baseline|age"]
chk("age policy flag rate (~29%)", age["flag_rate"], .293, 0.002)
chk("age policy FP", age["evaluation"]["overall"]["fp"], 268, 0); chk("global-thr FP", v["baseline|global"]["evaluation"]["overall"]["fp"], 137, 0)
w = TS["approaches"]["threshold"]
chk("TEST winner recall", w["evaluation"]["overall"]["recall"], .56, 0.001); chk("TEST winner FPR", w["evaluation"]["overall"]["fpr"], .246, 0.001)
chk("TEST winner age gap", w["headline"]["age_recall_gap"], .507, 0.001); chk("TEST winner gender gap", w["headline"]["gender_recall_gap"], .167, 0.001)
chk("TEST winner F2", w["evaluation"]["overall"]["f2"], .300, 0.001)
for k, rc, fp in [("oversampling", .70, .144), ("smotenc", .70, .142), ("class_weighting", .78, .241)]:
    o = TS["approaches"][k]["evaluation"]["overall"]; chk(f"TEST {k} recall", o["recall"], rc, 0.001); chk(f"TEST {k} fpr", o["fpr"], fp, 0.001)
cf = TE["crossfit"]["age"]["mean"]; chk("crossfit age target share", cf["meets_age"], .6, 0.001)

# ---- fallback policy
pol = ThresholdPolicy.from_dict(R("best_model.json")["threshold_policy"])
print("policy:", pol.to_dict()["thresholds"], "default", pol.default)
import pandas as pd
df = pd.DataFrame({"age": [np.nan, 59.99, 60, 74.99, 75, 250, 0.5]})
print("groups:", pol.groups_of(df).tolist())
print("thr  :", [pol.threshold_for(g) for g in pol.groups_of(df)])
for g in ["nan", "40-59", "Other"]:
    assert pol.threshold_for(g) == pol.default
print("DISCREPANCIES:", bad or "none")
