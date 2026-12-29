"""Lecturer-update study (docs/DECISIONS.md D-48 / D-49). Validation + cross-fitting only: the TEST set is never read here.

(1) class_weight_grid(): Class Weighting with several weights (trained on Train, evaluated on Validation, threshold 0.5).
(2) selection():         the D-49 candidate pool (8 score models x 4 decision rules) -> gates -> stability -> ranking.
Outputs go to results/lecturer_update/. The first-study results are never modified."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import experiments as E
from . import mitigation as M
from . import thresholds as T
from .preprocessing import model_input

OUT = C.RESULTS_DIR / "lecturer_update"
PRED = OUT / "predictions"
MIN_ACCURACY = 0.85                      # lecturer requirement (D-48)
CROSSFIT_MIN_MEET_RATE = 0.6             # fairness requirement must hold in >=3 of 5 cross-fit repeats (D-49 stage 3a)
WEIGHTS = [("1:1", {0: 1.0, 1: 1.0}), ("1:2", {0: 1.0, 1: 2.0}), ("1:5", {0: 1.0, 1: 5.0}), ("1:10", {0: 1.0, 1: 10.0}),
           ("1:15", {0: 1.0, 1: 15.0}), ("1:20", {0: 1.0, 1: 20.0}), ("balanced", "balanced")]
RULES = ["thr0.5", "global_f2", "gender", "age"]


def _row_metrics(ev: dict) -> dict:
    o, h = ev["overall"], E.gap_summary(ev)
    keep = ["tp", "fn", "fp", "tn", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f2", "fpr", "fnr", "roc_auc", "pr_auc"]
    return {**{k: o[k] for k in keep}, **h}


def _flags(ev: dict) -> dict:
    o, h = ev["overall"], E.gap_summary(ev)
    return {"accuracy_ge_85": bool(o["accuracy"] >= MIN_ACCURACY - 1e-12), "recall_ge_50": bool(o["recall"] >= C.GATE_MIN_RECALL - 1e-12),
            "fairness_gender": bool(h["meets_target_gender"]), "fairness_age": bool(h["meets_target_age"])}


# ------------------------------------------------------------------ (1) Class Weighting grid
def class_weight_grid() -> dict:
    tr, va = E.load_splits()
    Xtr, ytr, Xva, yva = model_input(tr), tr[C.TARGET].to_numpy(), model_input(va), va[C.TARGET].to_numpy()
    sens = E.sens_of(va)
    PRED.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, w in WEIGHTS:
        m = M.class_weight_pipeline(w).fit(Xtr, ytr)
        s = m.predict_proba(Xva)[:, 1]
        pd.DataFrame({"id": va[C.ID_COL], C.TARGET: yva, "score": s}).to_csv(PRED / f"val_cw_{label.replace(':', '_')}.csv", index=False)
        weights = M.balanced_class_weights(ytr) if w == "balanced" else {str(k): float(v) for k, v in w.items()}
        ev = E.evaluate_scores(yva, s, sens)
        r = {"label": label, "class_weight": {str(k): float(v) for k, v in weights.items()}, "threshold": C.DECISION_THRESHOLD, **_row_metrics(ev), **_flags(ev)}
        r["meets_all_gates"] = bool(r["accuracy_ge_85"] and r["recall_ge_50"] and r["fpr"] <= C.GATE_MAX_FPR and (r["precision"] or 0) >= C.GATE_MIN_PRECISION)
        rows.append(r)
    # consistency checks against the first study's saved scores (same model, same data => identical scores)
    chk = {}
    for name, label in [("baseline", "1:1"), ("class_weighting", "balanced")]:
        a = E.load_predictions(name).score.to_numpy(); b = pd.read_csv(PRED / f"val_cw_{label.replace(':', '_')}.csv").score.to_numpy()
        chk[f"{name}_vs_{label}"] = float(np.abs(a - b).max())
    out = {"dataset_split": "validation", "trained_on": "train", "threshold": C.DECISION_THRESHOLD, "n": int(len(yva)), "positives": int(yva.sum()),
           "min_accuracy_requirement": MIN_ACCURACY, "rows": rows, "consistency_max_abs_score_diff": chk,
           "note": "1:1 is mathematically the Baseline; 'balanced' is the first study's Class Weighting. Test set not used."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "class_weighting_grid.json").write_text(json.dumps(E.clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------ (4) resampling ratio grids (Oversampling / SMOTENC), Validation only
RATIOS = [0.1, 0.25, 0.5, 0.75, 1.0]          # the ratios the first study already tested (results/exp_oversampling.json); only the reporting is extended


def resampling_grid() -> dict:
    tr, va = E.load_splits()
    Xtr, ytr, Xva, yva = model_input(tr), tr[C.TARGET].to_numpy(), model_input(va), va[C.TARGET].to_numpy()
    sens = E.sens_of(va)
    out = {"dataset_split": "validation", "trained_on": "train", "threshold": C.DECISION_THRESHOLD, "n": int(len(yva)), "positives": int(yva.sum()),
           "min_accuracy_requirement": MIN_ACCURACY, "ratios": RATIOS, "methods": {}, "consistency_max_abs_score_diff": {},
           "note": "minority/majority ratio after resampling (training data only); first-study ratio list; Test set not used."}
    for name, make in [("oversampling", M.ros_pipeline), ("smotenc", M.smotenc_pipeline)]:
        rows = []
        for ratio in RATIOS:
            s = make(ratio).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
            ev = E.evaluate_scores(yva, s, sens)
            r = {"ratio": ratio, "threshold": C.DECISION_THRESHOLD, **_row_metrics(ev), **_flags(ev)}
            rows.append(r)
            if ratio == 0.5:                                          # the first study selected ratio 0.5: scores must be identical
                out["consistency_max_abs_score_diff"][name] = float(np.abs(s - E.load_predictions(name).score.to_numpy()).max())
        out["methods"][name] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resampling_grid.json").write_text(json.dumps(E.clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------ (2) candidate pool + D-49 selection
def _score_models(va: pd.DataFrame) -> dict:
    s = {"baseline": E.load_predictions("baseline"), "oversampling": E.load_predictions("oversampling"), "smotenc": E.load_predictions("smotenc")}
    out = {k: v.score.to_numpy() for k, v in s.items()}
    for label, _ in WEIGHTS[1:]:
        out[f"cw_{label}"] = pd.read_csv(PRED / f"val_cw_{label.replace(':', '_')}.csv").score.to_numpy()
    for k, v in s.items():                                           # saved score files must be in the same row order as val
        assert (v[C.ID_COL].to_numpy() == va[C.ID_COL].to_numpy()).all(), k
    return out


def _group_fpr_ok(ev: dict, kind: str) -> bool:
    if kind not in ("gender", "age"):
        return True
    attr = C.SENSITIVE_GENDER if kind == "gender" else C.SENSITIVE_AGE_ALT
    return all((g["fpr"] is None) or (not g["reliable_fpr"]) or g["fpr"] <= C.GATE_MAX_GROUP_FPR + 1e-12 for g in ev["fairness"][attr]["groups"].values())


def selection() -> dict:
    tr, va = E.load_splits()
    y = va[C.TARGET].to_numpy(); sens = E.sens_of(va); N, P = len(y), int(y.sum())
    scores = _score_models(va)
    cands = []
    for model, s in scores.items():
        for rule in RULES:
            if rule == "thr0.5":
                ev, pol = E.evaluate_scores(y, s, sens, 0.5), None
                cf = None
            else:
                pol, _ = T.fit_policy({"global_f2": "global"}.get(rule, rule), s, y, va)
                ev = T.evaluate_decisions(y, s, pol.decide_df(s, va), T.sens_frame(va))
            o, h = ev["overall"], E.gap_summary(ev)
            gates = {"accuracy": bool(o["accuracy"] >= MIN_ACCURACY - 1e-12), "recall": bool(o["recall"] >= C.GATE_MIN_RECALL - 1e-12),
                     "fpr": bool(o["fpr"] <= C.GATE_MAX_FPR + 1e-12), "precision": bool((o["precision"] or 0) >= C.GATE_MIN_PRECISION - 1e-12),
                     "group_fpr": _group_fpr_ok(ev, rule)}
            gates["all"] = all(gates.values())
            c = {"id": f"{model}|{rule}", "model": model, "rule": rule, "policy": None if pol is None else pol.to_dict(), "validation": _row_metrics(ev),
                 "gates": gates, "fairness_val": {"gender": bool(h["meets_target_gender"]), "age": bool(h["meets_target_age"])}}
            cands.append((c, s, rule))
    # stability (D-49 stage 2) only for candidates that pass the gates (cross-fitting = repeated re-selection on 80% of Validation)
    for c, s, rule in cands:
        if not c["gates"]["all"]:
            c["stability"] = None; continue
        if rule == "thr0.5":                                          # fixed rule: nothing is fitted, so there is nothing to cross-fit
            v = c["validation"]
            c["stability"] = {"method": "fixed rule (no fitting)", "mean_accuracy": v["accuracy"], "mean_recall": v["recall"],
                              "meets_gender_rate": float(c["fairness_val"]["gender"]), "meets_age_rate": float(c["fairness_val"]["age"]),
                              "gender_gap_mean": v["gender_recall_gap"], "age_gap_mean": v["age_recall_gap"]}
        else:
            r = T.cross_fit(s, y, va, {"global_f2": "global"}.get(rule, rule), T.sens_frame(va))
            m = r["mean"]
            c["stability"] = {"method": "cross-fit 5x5 on validation scores", "mean_accuracy": float(1 - (P - m["tp"] + m["fp"]) / N), "mean_recall": m["recall"],
                              "meets_gender_rate": m["meets_gender"], "meets_age_rate": m["meets_age"],
                              "gender_gap_mean": m["gender_recall_gap"], "age_gap_mean": m["age_recall_gap"], "std": r["std"], "n_repeats": r["n_repeats"]}
        st, v = c["stability"], c["validation"]
        c["stable"] = bool(st["mean_accuracy"] >= MIN_ACCURACY - 1e-12 and st["mean_recall"] >= v["recall"] - C.STABILITY_MAX_DROP - 1e-12)
        c["fair_stable"] = {"gender": bool(c["fairness_val"]["gender"] and st["meets_gender_rate"] >= CROSSFIT_MIN_MEET_RATE - 1e-12),
                            "age": bool(c["fairness_val"]["age"] and st["meets_age_rate"] >= CROSSFIT_MIN_MEET_RATE - 1e-12)}
        c["lecturer_requirement_met"] = bool(c["gates"]["all"] and c["stable"] and (c["fair_stable"]["gender"] or c["fair_stable"]["age"]))
    flat = [c for c, _, _ in cands]
    for c in flat:
        v = c["validation"]
        c["worst_gap"] = max(x if x is not None else 9 for x in (v["gender_recall_gap"], v["age_recall_gap"]))
        c.setdefault("stable", False); c.setdefault("lecturer_requirement_met", False); c.setdefault("fair_stable", {"gender": False, "age": False})
    full_ok = [c for c in flat if c["lecturer_requirement_met"]]
    if full_ok:
        stage = "stage3"
        key = lambda c: (-(int(c["fair_stable"]["gender"]) + int(c["fair_stable"]["age"])), c["worst_gap"], -c["validation"]["f2"], c["validation"]["fpr"])
        ranked = sorted(full_ok, key=key)
    else:
        passing = [c for c in flat if c["gates"]["all"]]
        if passing:
            stage = "stage4_compromise_gates_passed"
            ranked = sorted(passing, key=lambda c: (0 if c["stable"] else 1, min(c["stability"]["gender_gap_mean"] or 9, c["stability"]["age_gap_mean"] or 9),
                                                    -c["validation"]["f2"]))
        else:
            stage = "stage4_no_candidate_passes_gates"; ranked = sorted(flat, key=lambda c: -c["validation"]["f2"])
    winner = ranked[0]
    a, g = winner["validation"]["accuracy"], winner
    res = {"rule": "D-49", "dataset_split": "validation", "test_used": False, "n": int(N), "positives": P, "min_accuracy_requirement": MIN_ACCURACY,
           "crossfit_min_meet_rate": CROSSFIT_MIN_MEET_RATE, "n_candidates": len(flat), "n_pass_gates": sum(c["gates"]["all"] for c in flat),
           "n_stable": sum(bool(c["stable"]) for c in flat), "n_lecturer_requirement_met": len(full_ok), "stage": stage, "winner": winner["id"],
           "winner_all_requirements_met": bool(winner["lecturer_requirement_met"] and winner["fair_stable"]["gender"] and winner["fair_stable"]["age"]),
           "ranked_top": [c["id"] for c in ranked[:10]], "candidates": flat}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------ (3) freeze the selected model, then a single descriptive Test evaluation (D-49)
import hashlib  # noqa: E402

FROZEN = OUT / "frozen_decisions_update.json"


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze_selected() -> dict:
    """Retrain the winner on Train only, check its Validation scores equal the ones used for selection, save model + policy + hashes."""
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    win = next(c for c in sel["candidates"] if c["id"] == sel["winner"])
    assert win["model"].startswith("cw_") and win["rule"] == "gender", "freeze_selected currently supports the class-weighting + gender-threshold winner"
    label = win["model"][3:]
    w = dict(WEIGHTS)[label]
    tr, va = E.load_splits()
    m = M.class_weight_pipeline(w).fit(model_input(tr), tr[C.TARGET].to_numpy())
    s = m.predict_proba(model_input(va))[:, 1]
    saved = pd.read_csv(PRED / f"val_cw_{label.replace(':', '_')}.csv").score.to_numpy()
    assert np.abs(s - saved).max() < 1e-12
    mp = C.MODELS_DIR / "lecturer_update_model.joblib"
    joblib.dump(m, mp)
    pol = T.ThresholdPolicy.from_dict(win["policy"])
    pp = C.MODELS_DIR / "lecturer_update_policy.json"
    pp.write_text(json.dumps({"id": win["id"], "display_name": f"Class Weighting {label} + ספי מגדר", "class_weight": {str(k): float(v) for k, v in w.items()},
                              "trained_on": "train", "policy": pol.to_dict()}, ensure_ascii=False, indent=1), encoding="utf-8")
    frozen = {"decision": "D-49", "winner": win["id"], "model_file": "models/lecturer_update_model.joblib", "model_sha256": _sha(mp),
              "policy_file": "models/lecturer_update_policy.json", "policy_sha256": _sha(pp), "selection_sha256": _sha(OUT / "selection.json"),
              "min_accuracy_requirement": MIN_ACCURACY, "test_read_before_freeze": False}
    FROZEN.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    return frozen


def final_test() -> dict:
    """ONE descriptive evaluation on Test, only after freeze. Test was already exposed in the first study (D-33): not an independent set."""
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    mp, pp = C.ROOT / fz["model_file"], C.ROOT / fz["policy_file"]
    assert _sha(mp) == fz["model_sha256"] and _sha(pp) == fz["policy_sha256"], "frozen files changed"
    if (OUT / "test_evaluation.json").exists():
        raise RuntimeError("test_evaluation.json exists: the Test evaluation is done once only (D-33/D-49)")
    te = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    m = joblib.load(mp)
    pol = T.ThresholdPolicy.from_dict(json.loads(pp.read_text(encoding="utf-8"))["policy"])
    s = m.predict_proba(model_input(te))[:, 1]
    rec = T.variant_record(fz["winner"], fz["winner"], pol, te, s, te[C.TARGET].to_numpy(), split="test")
    ev = rec["evaluation"]
    rec["requirements"] = {**_flags(ev), "all_four_lecturer_and_team_requirements": None}
    f = rec["requirements"]
    f["all_four_lecturer_and_team_requirements"] = bool(f["accuracy_ge_85"] and f["recall_ge_50"] and f["fairness_gender"] and f["fairness_age"])
    rec["note"] = "Descriptive only. The Test set was already exposed in the first study (D-33); it is not an independent confirmation. Selection was frozen before reading it."
    (OUT / "test_evaluation.json").write_text(json.dumps(E.clean(rec), ensure_ascii=False, indent=1), encoding="utf-8")
    return rec
