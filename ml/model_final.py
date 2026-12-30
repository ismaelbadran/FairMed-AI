"""D-55: lecturer's clarified requirements, applied to the model x method search (ml/model_search.py).
PRE-REGISTERED (before Test is read): two fairness metrics on GENDER = Equal Opportunity (Recall gap <= 5pp) and Disparate Impact >= 0.8.
Requirements: Accuracy >= 85%, Recall >= 50%, both fairness metrics. Selection on Validation only: highest F2 among configurations meeting all;
if none, the smallest shortfall. Age gap is reported, not a gate (documented: not attainable together with Accuracy >= 85%).
Test is read ONCE, after the selection is written to results/lecturer_update/model_final_selection.json."""
from __future__ import annotations

import json

import pandas as pd

from . import config as C
from . import experiments as E
from . import model_search as MS
from . import thresholds as T
from .preprocessing import model_input

OUT = MS.OUT


def _eval(ev):
    o, h = ev["overall"], E.gap_summary(ev)
    return o, h


def _fit_and_eval(model, method, rule, tr, va, other=None):
    s = MS._scores(model, method, tr, va)
    y = va[C.TARGET].to_numpy()
    kind = rule.split("_")[1] if rule != "thr0.5" else None
    pol = None
    if kind:
        pol, _ = T.fit_policy(kind, s, y, va)
    return s, pol


def _metrics(y, s, df, pol):
    sens = E.sens_of(df)
    ev = E.evaluate_scores(y, s, sens, 0.5) if pol is None else T.evaluate_decisions(y, s, pol.decide_df(s, df), T.sens_frame(df))
    o, h = _eval(ev)
    return {"accuracy": o["accuracy"], "recall": o["recall"], "precision": o["precision"], "f2": o.get("f2"), "fpr": o["fpr"], "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"],
            "gender_gap": h["gender_recall_gap"], "age_gap": h["age_recall_gap"], "di_gender": h["disp_impact_gender"], "dp_diff_gender": h["dp_diff_gender"]}


def select():
    tr, va = E.load_splits(); y = va[C.TARGET].to_numpy(); rows = []
    for r in json.loads((OUT / "model_search.json").read_text(encoding="utf-8"))["rows"]:
        s, pol = _fit_and_eval(r["model"], r["method"], r["threshold_rule"], tr, va)
        m = _metrics(y, s, va, pol)
        m.update(model=r["model"], method=r["method"], threshold_rule=r["threshold_rule"])
        m["meets"] = bool(m["accuracy"] >= .85 and m["recall"] >= .5 and m["gender_gap"] <= .05 and (m["di_gender"] or 0) >= .8)
        m["shortfall"] = max(0, .85 - m["accuracy"]) + max(0, .5 - m["recall"]) + max(0, m["gender_gap"] - .05) + max(0, .8 - (m["di_gender"] or 0))
        rows.append(m)
    ok = [r for r in rows if r["meets"]]
    best = max(ok, key=lambda r: (r["f2"] or 0)) if ok else min(rows, key=lambda r: r["shortfall"])
    res = {"rule": "D-55", "test_used": False, "n_meets": len(ok), "selected": best, "meeting": ok}
    (OUT / "model_final_selection.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def test_once():
    sel = json.loads((OUT / "model_final_selection.json").read_text(encoding="utf-8"))["selected"]
    tr, va = E.load_splits(); te = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    s_va, pol = _fit_and_eval(sel["model"], sel["method"], sel["threshold_rule"], tr, va)
    # refit model once more on Train to score Test (deterministic, same seed)
    p = MS._scores.__globals__  # noqa
    X, ytr = model_input(tr), tr[C.TARGET].to_numpy()
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.pipeline import Pipeline
    from . import mitigation as M
    from .preprocessing import build_preprocessor
    if sel["method"] in ("none", "classweight"):
        pipe = Pipeline([("pre", build_preprocessor()), ("clf", MS.MODELS[sel["model"]]("balanced" if sel["method"] == "classweight" else None))])
    else:
        pipe = M.smotenc_pipeline(0.5) if sel["method"] == "smotenc" else M.ros_pipeline(0.5)
        pipe.set_params(clf=MS.MODELS[sel["model"]](None))
    pipe.fit(X, ytr)
    st = pipe.predict_proba(model_input(te))[:, 1]
    m = _metrics(te[C.TARGET].to_numpy(), st, te, pol)
    res = {"selected": sel, "test": m, "thresholds": getattr(pol, "thresholds", None), "note": "single Test evaluation after selection on Validation; Test was exposed in the first study"}
    (OUT / "model_final_test.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = select(); print("meeting:", r["n_meets"])
    for x in r["meeting"]: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k in ("model", "method", "threshold_rule", "accuracy", "recall", "f2", "gender_gap", "di_gender", "age_gap")})
    print("SELECTED", r["selected"]["model"], r["selected"]["method"], r["selected"]["threshold_rule"])
