"""Loads the frozen models, threshold policy and saved results ONCE at startup. No training happens here."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml import config as C
from ml import final_evaluation as FE
from ml.experiments import gap_summary, load_predictions
from ml.preprocessing import add_age_group, load_raw, model_input
from ml.thresholds import ThresholdPolicy, evaluate_decisions, sens_frame

APPROACH_IDS = ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"]
ALIASES = {"selected": "threshold"}
DISPLAY = {"baseline": "Baseline (Logistic Regression)", "oversampling": "Random Oversampling", "smotenc": "SMOTENC",
           "class_weighting": "Class Weighting", "threshold": "Selected Research Model"}
DESCRIPTION = {"baseline": "Logistic Regression without mitigation, decision threshold 0.5.",
               "oversampling": "Pre-processing: Random Oversampling (ratio 0.5), threshold 0.5.",
               "smotenc": "Pre-processing: SMOTENC (ratio 0.5), threshold 0.5.",
               "class_weighting": "In-processing: balanced class weights, threshold 0.5.",
               "threshold": "Post-processing: the Baseline model with age-group-specific decision thresholds (Threshold Adjustment)."}
DISCLAIMERS = ["Academic prototype - not a clinical tool and not a validated medical device.",
               "Scores are NOT calibrated medical probabilities; do not read them as a % chance of stroke.",
               "No treatment recommendation is made. Do not rely on this output for medical decisions.",
               "Group-specific thresholds are an academic experiment, not a validated medical policy."]
SPLITS = {"validation": "final_comparison.json", "test": "test_evaluation.json"}


def canonical(model_id: str) -> str:
    return ALIASES.get(model_id, model_id)


class Registry:
    def __init__(self):
        self.frozen = FE.verify_frozen()                    # refuse to serve if a model / policy changed after freezing
        self.models: dict[str, object] = {}
        self.policies: dict[str, ThresholdPolicy | None] = {}
        self.thresholds: dict[str, float] = {}
        cache: dict[str, object] = {}
        for k, a in self.frozen["approaches"].items():
            f = a["model_file"]
            cache.setdefault(f, joblib.load(C.ROOT / f))
            self.models[k] = cache[f]
            if a["policy"].get("kind"):
                self.policies[k] = ThresholdPolicy.from_dict(a["policy"]); self.thresholds[k] = self.policies[k].default
            else:
                self.policies[k] = None; self.thresholds[k] = float(a["policy"]["threshold"])
        self.final = self._json("final_comparison.json")
        self.test = self._json("test_evaluation.json")
        self.best = self._json("best_model.json")
        self.eda = self._json("eda_summary.json")
        self.split_summary = self._json("split_summary.json")
        self.val_scores = {m: load_predictions(m) for m in ["baseline", "oversampling", "smotenc", "class_weighting"]}
        raw = add_age_group(load_raw())
        self.distributions = {
            "target": raw[C.TARGET].value_counts().sort_index().rename({0: "no_stroke", 1: "stroke"}).to_dict(),
            "gender": raw["gender"].value_counts().to_dict(),
            "age_group": raw["age_group"].astype(str).value_counts().reindex(C.AGE_LABELS).to_dict(),
            "stroke_rate_by_age_group_pct": (raw.groupby("age_group", observed=True)[C.TARGET].mean() * 100).round(2).to_dict(),
            "stroke_rate_by_gender_pct": (raw.groupby("gender")[C.TARGET].mean() * 100).round(2).to_dict(),
        }

    @staticmethod
    def _json(name: str) -> dict:
        return json.loads((C.RESULTS_DIR / name).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ prediction
    def predict(self, model_id: str, patient: dict) -> dict:
        k = canonical(model_id)
        df = pd.DataFrame([{**patient, "bmi": np.nan if patient.get("bmi") is None else patient["bmi"]}])
        score = float(self.models[k].predict_proba(model_input(df))[:, 1][0])
        pol = self.policies[k]
        if pol is None:
            thr, group, positive = self.thresholds[k], None, score >= self.thresholds[k]
        else:
            grp = pol.groups_of(df)[0]
            thr, group = pol.threshold_for(grp), grp
            positive = bool(pol.decide_df(np.array([score]), df)[0])
        notes = []
        if pol is not None and group not in pol.thresholds:
            notes.append(f"fallback threshold {pol.default} used: no specific threshold for group '{group}'")
        if patient["age"] > 82 or patient["age"] < 0.08:
            notes.append("age is outside the range seen in training (0.08-82): extrapolation, treat with extra caution")
        if patient["gender"] == "Other":
            notes.append("gender 'Other' had a single training record: not evaluated for fairness")
        return {"model_id": k, "display_name": DISPLAY[k], "is_default": k == "threshold", "score": round(score, 4), "threshold_used": round(float(thr), 4),
                "age_group": group, "flagged": bool(positive),
                "result": "Flagged by the research model (academic output, not a diagnosis)" if positive else "Not flagged by the research model (not a guarantee of low risk)",
                "notes": notes, "disclaimers": DISCLAIMERS}

    # ------------------------------------------------------------------ stored results
    def block(self, model_id: str, split: str) -> dict:
        k = canonical(model_id)
        src = self.final if split == "validation" else self.test
        a = src["approaches"][k]
        return {"model_id": k, "display_name": DISPLAY[k], "dataset_split": split, "model_file": a["model_file"], "policy": a["policy"],
                "n": src["n"], "positives": src["positives"], "evaluation": a["evaluation"], "headline": a["headline"]}

    def comparison(self, split: str) -> dict:
        rows = []
        for k in APPROACH_IDS:
            b = self.block(k, split); o = b["evaluation"]["overall"]; h = b["headline"]
            rows.append({"model_id": k, "display_name": DISPLAY[k], "dataset_split": split, "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"], "recall": o["recall"], "precision": o["precision"],
                         "fpr": o["fpr"], "f2": o["f2"], "accuracy": o["accuracy"], "balanced_accuracy": o["balanced_accuracy"], "gender_recall_gap": h["gender_recall_gap"],
                         "age_recall_gap": h["age_recall_gap"], "meets_gender_requirement": h["meets_target_gender"], "meets_age_requirement": h["meets_target_age"]})
        return {"dataset_split": split, "rows": rows}

    def transparency(self) -> dict:
        v, t = self.block("threshold", "validation")["headline"], self.block("threshold", "test")["headline"]
        return {"model": DISPLAY["threshold"], "age_recall_gap_validation_pp": round(v["age_recall_gap"] * 100, 1), "age_recall_gap_test_pp": round(t["age_recall_gap"] * 100, 1),
                "improvement_held_on_test": bool(t["meets_target_age"]),
                "statement": (f"The Selected Research Model reduced the age-group recall gap to {v['age_recall_gap'] * 100:.1f} percentage points on Validation, "
                              f"but did not preserve it on Test, where the gap was {t['age_recall_gap'] * 100:.1f} percentage points. It is not a fully fair model and not a validated medical model."),
                "selection": "Chosen by the pre-registered rule D-26 on validation data; not changed after seeing test results (D-33)."}

    # ------------------------------------------------------------------ what-if on validation
    def threshold_experiment(self, model_id: str, kind: str, threshold, default_threshold, group_thresholds) -> dict:
        k = canonical(model_id)
        base = "baseline" if k == "threshold" else k
        p = self.val_scores[base]
        s, y = p.score.to_numpy(), p[C.TARGET].to_numpy()
        val = p.copy()
        if kind == "global":
            pol = ThresholdPolicy("global", float(threshold))
        else:
            pol = ThresholdPolicy(kind, float(default_threshold), {g: float(v) for g, v in group_thresholds.items()})
        dec = pol.decide_df(s, val)
        ev = evaluate_decisions(y, s, dec, sens_frame(val))
        return {"dataset_split": "validation", "score_source_model": base, "policy": pol.to_dict(), "n": int(len(y)), "positives": int(y.sum()),
                "overall": ev["overall"], "headline": gap_summary(ev), "fairness": ev["fairness"], "n_flagged": int(dec.sum()),
                "note": "Computed on saved validation scores only; the test set is never used. Experimental, not clinical policy.", "disclaimers": DISCLAIMERS}
