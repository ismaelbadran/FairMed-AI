"""Model x method search (docs/DECISIONS.md D-54), following the lecturer's clarification (30.12.2026):
MODEL = the learner (LR, tree, forest, MLP, SVM); METHOD = Oversampling / SMOTENC / Class Weighting / Threshold Adjustment.

PRE-REGISTERED RULE (written before the first run). Train fits, Validation selects, Test is never read here.
Requirements: Accuracy >= 85%, Recall >= 50%, gender Recall gap <= 5pp, age Recall gap <= 5pp (two fairness metrics).
Selection: if some configuration meets all four, take the highest F2 among them; otherwise take the one with the smallest total
shortfall = max(0,.85-acc) + max(0,.50-recall) + max(0,gender_gap-.05) + max(0,age_gap-.05). Every configuration is reported."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import experiments as E
from . import mitigation as M
from . import thresholds as T
from .preprocessing import build_preprocessor, model_input

OUT = Path(C.RESULTS_DIR) / "lecturer_update" if hasattr(C, "RESULTS_DIR") else Path("results/lecturer_update")
S = C.RANDOM_STATE
MODELS = {
    "LogisticRegression": lambda cw: LogisticRegression(max_iter=2000, class_weight=cw, random_state=S),
    "DecisionTree(d3)": lambda cw: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight=cw, random_state=S),
    "DecisionTree(d5)": lambda cw: DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight=cw, random_state=S),
    "RandomForest": lambda cw: RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5, class_weight=cw, random_state=S, n_jobs=1),
    "SVM(rbf)": lambda cw: SVC(probability=True, class_weight=cw, random_state=S),
    "MLP(32,16)": lambda cw: MLPClassifier((32, 16), alpha=1e-2, max_iter=600, random_state=S),
}
NO_CW = {"MLP(32,16)"}


def _scores(model: str, method: str, tr, va):
    X, y = model_input(tr), tr[C.TARGET].to_numpy()
    if method in ("none", "classweight"):
        if method == "classweight" and model in NO_CW:
            return None
        p = Pipeline([("pre", build_preprocessor()), ("clf", MODELS[model]("balanced" if method == "classweight" else None))])
    else:
        p = (M.smotenc_pipeline(0.5) if method == "smotenc" else M.ros_pipeline(0.5))
        p.set_params(clf=MODELS[model](None))
    return p.fit(X, y).predict_proba(model_input(va))[:, 1]


def _shortfall(o, h):
    return max(0, .85 - o["accuracy"]) + max(0, .5 - o["recall"]) + max(0, h["gender_recall_gap"] - .05) + max(0, h["age_recall_gap"] - .05)


def run() -> dict:
    warnings.filterwarnings("ignore")
    tr, va = E.load_splits(); y = va[C.TARGET].to_numpy(); sens = E.sens_of(va); rows = []
    for model in MODELS:
        for method in ("none", "classweight", "oversampling", "smotenc"):
            s = _scores(model, method, tr, va)
            if s is None:
                continue
            for rule in ("thr0.5", "threshold_gender", "threshold_age"):
                if rule == "thr0.5":
                    ev = E.evaluate_scores(y, s, sens, 0.5)
                else:
                    pol, _ = T.fit_policy(rule.split("_")[1], s, y, va)
                    ev = T.evaluate_decisions(y, s, pol.decide_df(s, va), T.sens_frame(va))
                o, h = ev["overall"], E.gap_summary(ev)
                row = {"model": model, "method": method, "threshold_rule": rule, "accuracy": o["accuracy"], "recall": o["recall"], "precision": o["precision"],
                       "f2": o.get("f2"), "fpr": o["fpr"], "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"],
                       "gender_gap": h["gender_recall_gap"], "age_gap": h["age_recall_gap"], "roc_auc": o.get("roc_auc")}
                row["meets_all"] = bool(row["accuracy"] >= .85 and row["recall"] >= .5 and row["gender_gap"] <= .05 and row["age_gap"] <= .05)
                row["meets_acc_recall_gender"] = bool(row["accuracy"] >= .85 and row["recall"] >= .5 and row["gender_gap"] <= .05)
                row["shortfall"] = _shortfall(o, h); rows.append(row)
    full = [r for r in rows if r["meets_all"]]
    best = max(full, key=lambda r: r["f2"] or 0) if full else min(rows, key=lambda r: r["shortfall"])
    res = {"rule": "D-54", "test_used": False, "n_configs": len(rows), "n_meets_all": len(full),
           "n_meets_acc_recall_gender": sum(r["meets_acc_recall_gender"] for r in rows), "selected": best, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_search.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run(); print(r["n_configs"], r["n_meets_all"], r["n_meets_acc_recall_gender"]); print(r["selected"])
