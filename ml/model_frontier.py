"""D-57b (Validation only): accuracy/fairness frontier. For each tolerance on BOTH gaps (gender, age), the highest Accuracy with Recall>=50%.
Reuses the age x gender threshold grid of ml/model_balanced.py. Test is not read."""
from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np

from . import config as C
from . import experiments as E
from . import model_balanced as MB
from . import model_search as MS

OUT = Path("results/lecturer_update")
TOL = (0.05, 0.075, 0.10, 0.15, 0.20, 0.30)


def run():
    warnings.filterwarnings("ignore")
    tr, va = E.load_splits(); y = va[C.TARGET].to_numpy(); ag = va[C.SENSITIVE_AGE_ALT].to_numpy(); ge = va[C.SENSITIVE_GENDER].to_numpy()
    am = {a: ag == a for a in MB.AGES}; gm = {g: ge == g for g in ("Female", "Male")}; P = y.sum(); best = {t: None for t in TOL}
    for model in ("LogisticRegression", "RandomForest", "MLP(32,16)"):
        for method in ("none", "classweight", "smotenc", "oversampling"):
            s = MS._scores(model, method, tr, va)
            if s is None:
                continue
            q = np.unique(np.quantile(s, np.linspace(0.5, 0.995, 40)))
            for t1, t2, t3 in itertools.product(q[::2], q[::2], q[::2]):
                base = np.where(am["<60"], t1, np.where(am["60-74"], t2, t3))
                for shift in (-0.08, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08):
                    d = s >= base + np.where(gm["Male"], shift, 0.0)
                    tp = int((d & (y == 1)).sum()); fp = int((d & (y == 0)).sum()); rec = tp / P
                    if rec < .5:
                        continue
                    acc = 1 - ((P - tp) + fp) / len(y)
                    gg = MB._gap([d[gm[g] & (y == 1)].mean() for g in gm])
                    ga = MB._gap([(d[am[a] & (y == 1)].mean() if (am[a] & (y == 1)).sum() >= 10 else None) for a in MB.AGES])
                    for t in TOL:
                        if max(gg, ga) <= t + 1e-12 and (best[t] is None or acc > best[t]["accuracy"]):
                            best[t] = {"model": model, "method": method, "accuracy": acc, "recall": rec, "gender_gap": gg, "age_gap": ga, "precision": tp / max(1, tp + fp)}
    (OUT / "model_frontier.json").write_text(json.dumps(E.clean({"rule": "D-57b", "test_used": False, "frontier": {str(k): v for k, v in best.items()}}), ensure_ascii=False, indent=1), encoding="utf-8")
    return best


if __name__ == "__main__":
    for t, r in run().items():
        print(f"both gaps<={t*100:.1f}:", None if r is None else f"{r['model']} {r['method']} acc{r['accuracy']*100:.1f} rec{r['recall']*100:.0f} gG{r['gender_gap']*100:.1f} aG{r['age_gap']*100:.1f}")
