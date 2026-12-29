"""Gradient Boosting experiment (docs/DECISIONS.md D-52). Train fits, Validation decisions only; the Test split is never read."""
from __future__ import annotations

import json
from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from . import config as C
from . import experiments as E
from . import lecturer_update as LU
from . import thresholds as T
from .preprocessing import build_preprocessor, model_input

GRID = [{"max_depth": d, "max_iter": n, "class_weight": cw} for d, n, cw in product([2, 3], [50, 150], [None, "balanced"])]


def _pipe(p):
    return Pipeline([("pre", build_preprocessor()), ("clf", HistGradientBoostingClassifier(learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=20,
                                                                                           random_state=C.RANDOM_STATE, **p))])


def run() -> dict:
    tr, va = E.load_splits(); ytr, y = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy(); sens = E.sens_of(va); N, P = len(y), int(y.sum())
    lr_auc = max(E.evaluate_scores(y, LU.pd.read_csv(LU.PRED / f"val_cw_{l.replace(':', '_')}.csv").score.to_numpy(), sens, 0.5)["overall"]["roc_auc"] for l, _ in LU.WEIGHTS[1:])
    rows = []
    for p in GRID:
        s = _pipe(p).fit(model_input(tr), ytr).predict_proba(model_input(va))[:, 1]
        for rule in LU.RULES:
            if rule == "thr0.5":
                ev = E.evaluate_scores(y, s, sens, 0.5)
            else:
                pol, _ = T.fit_policy({"global_f2": "global"}.get(rule, rule), s, y, va)
                ev = T.evaluate_decisions(y, s, pol.decide_df(s, va), T.sens_frame(va))
            o, h = ev["overall"], E.gap_summary(ev)
            gates = {"accuracy": o["accuracy"] >= LU.MIN_ACCURACY - 1e-12, "recall": o["recall"] >= C.GATE_MIN_RECALL - 1e-12, "fpr": o["fpr"] <= C.GATE_MAX_FPR + 1e-12,
                     "precision": (o["precision"] or 0) >= C.GATE_MIN_PRECISION - 1e-12, "group_fpr": LU._group_fpr_ok(ev, rule)}
            gates["all"] = all(gates.values()); gates = {k: bool(v) for k, v in gates.items()}
            r = {"config": p, "rule": rule, "validation": LU._row_metrics(ev), "gates": gates}
            if gates["all"] and rule != "thr0.5":
                cf = T.cross_fit(s, y, va, {"global_f2": "global"}.get(rule, rule), T.sens_frame(va)); m = cf["mean"]
                r["stability"] = {"mean_accuracy": float(1 - (P - m["tp"] + m["fp"]) / N), "mean_recall": m["recall"], "meets_gender_rate": m["meets_gender"], "gender_gap_mean": m["gender_recall_gap"], "age_gap_mean": m["age_recall_gap"]}
                r["stable"] = bool(r["stability"]["mean_accuracy"] >= LU.MIN_ACCURACY - 1e-12 and r["stability"]["mean_recall"] >= o["recall"] - C.STABILITY_MAX_DROP - 1e-12)
            rows.append(r)
    best_auc = max(r["validation"]["roc_auc"] for r in rows)
    ok = [r for r in rows if r["gates"]["all"] and r.get("stable") and r["stability"]["meets_gender_rate"] >= LU.CROSSFIT_MIN_MEET_RATE]
    res = {"rule": "D-52", "test_used": False, "lr_best_roc_auc_val": lr_auc, "gb_best_roc_auc_val": best_auc, "adoption_auc_margin": 0.02,
           "auc_improves_by_margin": bool(best_auc >= lr_auc + 0.02), "n_configs": len(GRID), "n_candidates": len(rows), "n_pass_gates": sum(r["gates"]["all"] for r in rows),
           "n_pass_all_for_gender_fairness": len(ok), "rows": rows}
    (LU.OUT / "gb_experiment.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res
