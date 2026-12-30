"""D-57 (Validation only): search for the configuration closest to ALL requirements at once:
Accuracy>=85%, Recall>=50%, gender Recall gap<=5pp, age Recall gap<=5pp.
Methods: class weight / SMOTENC / Oversampling / none, then Threshold Adjustment on the intersection of age group x gender (grid over
three age thresholds and a gender shift). Closeness = total shortfall = max(0,.85-acc)+max(0,.5-recall)+max(0,g_gap-.05)+max(0,a_gap-.05).
Test is not read here."""
from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np

from . import config as C
from . import experiments as E
from . import model_search as MS
from .preprocessing import model_input

OUT = Path("results/lecturer_update")
AGES = ("<60", "60-74", "75+")


def _gap(rec):
    v = [x for x in rec if x is not None]
    return max(v) - min(v) if len(v) > 1 else 0.0


def search(model: str, method: str, tr, va):
    s = MS._scores(model, method, tr, va)
    if s is None:
        return []
    y = va[C.TARGET].to_numpy(); ag = va[C.SENSITIVE_AGE_ALT].to_numpy(); ge = va[C.SENSITIVE_GENDER].to_numpy()
    q = np.unique(np.quantile(s, np.linspace(0.5, 0.995, 40)))
    am = {a: ag == a for a in AGES}; gm = {g: ge == g for g in ("Female", "Male")}
    P, N = y.sum(), (1 - y).sum(); rows = []
    for t1, t2, t3 in itertools.product(q[::2], q[::2], q[::2]):
        base = np.where(am["<60"], t1, np.where(am["60-74"], t2, t3))
        for shift in (-0.08, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08):
            thr = base + np.where(gm["Male"], shift, 0.0); d = (s >= thr)
            tp = int((d & (y == 1)).sum()); fp = int((d & (y == 0)).sum()); acc = 1 - ((P - tp) + fp) / len(y); rec = tp / P
            gr = [ (d[gm[g] & (y == 1)].mean() if (gm[g] & (y == 1)).any() else None) for g in gm]
            ar = [ (d[am[a] & (y == 1)].mean() if (am[a] & (y == 1)).sum() >= 10 else None) for a in AGES]
            gg, ag_ = _gap(gr), _gap(ar)
            sf = max(0, .85 - acc) + max(0, .5 - rec) + max(0, gg - .05) + max(0, ag_ - .05)
            rows.append((sf, acc, rec, gg, ag_, tp, fp, float(t1), float(t2), float(t3), shift))
    rows.sort(key=lambda r: r[0])
    return rows[:3]


def run():
    warnings.filterwarnings("ignore")
    tr, va = E.load_splits(); out = []
    for model in ("LogisticRegression", "RandomForest", "MLP(32,16)", "SVM(rbf)"):
        for method in ("none", "classweight", "smotenc", "oversampling"):
            for r in search(model, method, tr, va)[:1]:
                out.append({"model": model, "method": method, "shortfall": r[0], "accuracy": r[1], "recall": r[2], "gender_gap": r[3], "age_gap": r[4], "tp": r[5], "fp": r[6],
                            "thr_lt60": r[7], "thr_60_74": r[8], "thr_75p": r[9], "male_shift": r[10]})
    out.sort(key=lambda r: r["shortfall"])
    (OUT / "model_balanced.json").write_text(json.dumps(E.clean({"rule": "D-57", "test_used": False, "rows": out}), ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    for r in run(): print(f"{r['model']:19s}{r['method']:13s} sf{r['shortfall']:.2f} acc{r['accuracy']*100:5.1f} rec{r['recall']*100:5.1f} gG{r['gender_gap']*100:5.1f} aG{r['age_gap']*100:5.1f}")
