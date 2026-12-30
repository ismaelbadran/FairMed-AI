"""D-56: single global threshold (no gender-specific thresholds), Logistic Regression + SMOTENC/Oversampling.
PRE-REGISTERED (before Test): grid = {SMOTENC, Oversampling} x 8 ratios x thresholds 0.30..0.775 (step 0.025), Validation only.
Requirements: Accuracy>=85%, Recall>=50%, gender Recall gap<=5pp, Disparate Impact(gender)>=0.8. Selection: max F2 among those meeting all.
The selection is written to results/lecturer_update/model_final_global_selection.json BEFORE Test is read; Test is read once."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from . import config as C
from . import experiments as E
from . import mitigation as M
from .preprocessing import model_input

OUT = E.Path("results/lecturer_update") if hasattr(E, "Path") else None
from pathlib import Path  # noqa: E402
OUT = Path("results/lecturer_update")
RATIOS = (0.1, 0.25, 0.33, 0.4, 0.5, 0.6, 0.75, 1.0)
MK = {"smotenc": M.smotenc_pipeline, "oversampling": M.ros_pipeline}


def _row(ev):
    o, h = ev["overall"], E.gap_summary(ev)
    return {"accuracy": o["accuracy"], "recall": o["recall"], "precision": o["precision"], "f2": o.get("f2"), "fpr": o["fpr"], "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"],
            "gender_gap": h["gender_recall_gap"], "di_gender": h["disp_impact_gender"], "dp_diff_gender": h["dp_diff_gender"], "age_gap": h["age_recall_gap"]}


def select() -> dict:
    warnings.filterwarnings("ignore")
    tr, va = E.load_splits(); y = va[C.TARGET].to_numpy(); sens = E.sens_of(va); rows = []
    for meth, mk in MK.items():
        for ratio in RATIOS:
            p = mk(ratio).fit(model_input(tr), tr[C.TARGET].to_numpy()); s = p.predict_proba(model_input(va))[:, 1]
            for thr in np.arange(0.30, 0.80, 0.025):
                r = _row(E.evaluate_scores(y, s, sens, float(thr))); r.update(method=meth, ratio=ratio, threshold=round(float(thr), 3))
                r["meets"] = bool(r["accuracy"] >= .85 and r["recall"] >= .5 and r["gender_gap"] <= .05 and (r["di_gender"] or 0) >= .8); rows.append(r)
    ok = [r for r in rows if r["meets"]]
    best = max(ok, key=lambda r: r["f2"] or 0)
    res = {"rule": "D-56", "test_used": False, "n_configs": len(rows), "n_meets": len(ok), "selected": best, "meeting": ok}
    (OUT / "model_final_global_selection.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def test_once() -> dict:
    warnings.filterwarnings("ignore")
    sel = json.loads((OUT / "model_final_global_selection.json").read_text(encoding="utf-8"))["selected"]
    tr = E.load_splits()[0]; te = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    p = MK[sel["method"]](sel["ratio"]).fit(model_input(tr), tr[C.TARGET].to_numpy())
    s = p.predict_proba(model_input(te))[:, 1]
    m = _row(E.evaluate_scores(te[C.TARGET].to_numpy(), s, E.sens_of(te), sel["threshold"]))
    d = (s >= sel["threshold"]).astype(int); y = te[C.TARGET].to_numpy(); g = {}
    for k in ("Female", "Male"):
        mk = (te.gender == k).to_numpy(); g[k] = {"n": int(mk.sum()), "pos": int(y[mk].sum()), "recall": float(((d[mk] == 1) & (y[mk] == 1)).sum() / y[mk].sum())}
    res = {"selected": sel, "test": m, "gender_recall_test": g, "note": "single Test evaluation after freeze; Test was exposed in earlier studies (not independent)"}
    (OUT / "model_final_global_test.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = select(); b = r["selected"]; print("selected:", b["method"], b["ratio"], b["threshold"], "n_meets", r["n_meets"])
    t = test_once(); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t["test"].items()}); print(t["gender_recall_test"])
