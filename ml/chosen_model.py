"""D-57: the chosen model = the saved first-study SMOTENC (ratio 0.5) Logistic Regression + ONE global decision threshold 0.525.
This module never trains anything for serving and never reads the Test set. It (1) proves that the saved model file is identical to the model
used to produce the D-56 results, (2) saves the full Validation threshold table (0.30-0.775) for that configuration, (3) writes the decision
policy and the SHA-256 freeze record that the backend verifies at startup."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from . import config as C
from . import experiments as E
from . import mitigation as M
from .preprocessing import model_input

LU = C.RESULTS_DIR / "lecturer_update"
MODEL_FILE = "models/smotenc_logreg.joblib"
POLICY_FILE = "models/chosen_policy.json"
THRESHOLD = 0.525
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_identity() -> dict:
    tr, va = E.load_splits()
    saved = joblib.load(C.ROOT / MODEL_FILE)
    fresh = M.smotenc_pipeline(0.5).fit(model_input(tr), tr[C.TARGET].to_numpy())      # exactly what ml/model_final_global.py fitted
    s_saved = saved.predict_proba(model_input(va))[:, 1]
    s_fresh = fresh.predict_proba(model_input(va))[:, 1]
    s_file = E.load_predictions("smotenc").score.to_numpy()
    cs, cf = saved.steps[-1][1], fresh.steps[-1][1]
    return {"val_score_max_abs_diff_saved_vs_refit": float(np.abs(s_saved - s_fresh).max()), "val_score_max_abs_diff_saved_vs_first_study_file": float(np.abs(s_saved - s_file).max()),
            "coef_max_abs_diff": float(np.abs(cs.coef_ - cf.coef_).max()), "intercept_abs_diff": float(abs(cs.intercept_[0] - cf.intercept_[0])), "n_val": int(len(s_saved))}


def threshold_table() -> dict:
    tr, va = E.load_splits(); y = va[C.TARGET].to_numpy(); sens = E.sens_of(va)
    s = joblib.load(C.ROOT / MODEL_FILE).predict_proba(model_input(va))[:, 1]
    rows = []
    for thr in np.round(np.arange(0.30, 0.7751, 0.025), 3):
        ev = E.evaluate_scores(y, s, sens, float(thr)); o, h = ev["overall"], E.gap_summary(ev)
        rows.append({"threshold": float(thr), "accuracy": o["accuracy"], "precision": o["precision"], "recall": o["recall"], "f1": o["f1"], "f2": o["f2"], "fpr": o["fpr"], "fnr": o["fnr"],
                     "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"], "gender_gap": h["gender_recall_gap"], "di_gender": h["disp_impact_gender"], "age_gap": h["age_recall_gap"]})
        r = rows[-1]
        r["meets"] = {"accuracy": bool(r["accuracy"] >= .85 - 1e-12), "recall": bool(r["recall"] >= .5 - 1e-12), "gender_gap": bool(r["gender_gap"] <= .05 + 1e-12),
                      "di_gender": bool((r["di_gender"] or 0) >= .8 - 1e-12), "age_gap": bool(r["age_gap"] <= .05 + 1e-12)}
        r["meets_selection_rule"] = all(r["meets"][k] for k in ("accuracy", "recall", "gender_gap", "di_gender"))
        r["selected"] = bool(abs(thr - THRESHOLD) < 1e-9)
    res = {"dataset_split": "validation", "test_used": False, "model": "Logistic Regression + SMOTENC (ratio 0.5)", "n": int(len(y)), "positives": int(y.sum()),
           "selection_rule": "Accuracy>=85%, Recall>=50%, gender Recall gap<=5pp, gender Disparate Impact>=0.8; highest F2 among all 320 configurations (2 methods x 8 ratios x 20 thresholds) that meet them (D-56).",
           "rows": rows}
    (LU / "chosen_threshold_table.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def freeze() -> dict:
    sel = json.loads((LU / "model_final_global_selection.json").read_text(encoding="utf-8"))["selected"]
    assert sel["method"] == "smotenc" and sel["ratio"] == 0.5 and abs(sel["threshold"] - THRESHOLD) < 1e-12
    pol = {"display_name": "Logistic Regression + SMOTENC 0.5 + סף 0.525", "model_file": MODEL_FILE, "model_family": "LogisticRegression", "method": "SMOTENC (Pre-processing, ratio 0.5) + single global decision threshold (Post-processing)",
           "policy": {"kind": "global", "attribute": None, "default": THRESHOLD, "thresholds": {}, "status": "chosen_D56", "fallback_rule": "one threshold for everyone",
                      "meta": {"rule": "D-56: max F2 on validation among configurations meeting the requirements"}},
           "selection_file": "results/lecturer_update/model_final_global_selection.json", "test_file": "results/lecturer_update/model_final_global_test.json"}
    Path(C.ROOT / POLICY_FILE).write_text(json.dumps(pol, ensure_ascii=False, indent=1), encoding="utf-8")
    fz = {"model_file": MODEL_FILE, "model_sha256": sha(C.ROOT / MODEL_FILE), "policy_file": POLICY_FILE, "policy_sha256": sha(C.ROOT / POLICY_FILE), "threshold": THRESHOLD,
          "selection_sha256": sha(LU / "model_final_global_selection.json"), "test_result_sha256": sha(LU / "model_final_global_test.json"), "threshold_table_sha256": sha(LU / "chosen_threshold_table.json")}
    (LU / "frozen_decisions_chosen.json").write_text(json.dumps(fz, indent=1), encoding="utf-8")
    return fz


if __name__ == "__main__":
    print(json.dumps(verify_identity(), indent=1)); t = threshold_table(); print(sum(r["meets_selection_rule"] for r in t["rows"]), "of", len(t["rows"]), "thresholds meet the rule on Validation (SMOTENC 0.5)")
    print(json.dumps(freeze(), indent=1))
