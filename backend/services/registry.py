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
CHOSEN = "chosen"                                         # D-57: Logistic Regression + SMOTENC 0.5 + threshold 0.525 (default model)
PREDICT_IDS = [CHOSEN] + APPROACH_IDS
RESULT_IDS = [CHOSEN] + APPROACH_IDS                 # models with stored/derived result blocks (comparison, fairness, confusion)
ALIASES = {"selected": "threshold"}              # first-study alias (kept for backward compatibility); the default model is "chosen"
DISPLAY = {"baseline": "Baseline (Logistic Regression)", "oversampling": "Random Oversampling", "smotenc": "SMOTENC",
           "class_weighting": "Class Weighting", "threshold": "Threshold Adjustment (first study)", CHOSEN: "Chosen Model (LR + SMOTENC + threshold 0.525)"}
DESCRIPTION = {"baseline": "Logistic Regression without mitigation, decision threshold 0.5.",
               "oversampling": "Pre-processing: Random Oversampling (ratio 0.5), threshold 0.5.",
               "smotenc": "Pre-processing: SMOTENC (ratio 0.5), threshold 0.5.",
               "class_weighting": "In-processing: balanced class weights, threshold 0.5.",
               "threshold": "Post-processing: the Baseline model with age-group-specific decision thresholds (Threshold Adjustment).",
               CHOSEN: "Logistic Regression + SMOTENC (ratio 0.5, Pre-processing) + one global decision threshold 0.525 (Post-processing)."}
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
        self._load_chosen()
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

    def _load_chosen(self):
        """The chosen model re-uses the saved SMOTENC model file; its policy and hashes are verified (refuse to serve on mismatch)."""
        import hashlib
        fz = json.loads((C.RESULTS_DIR / "lecturer_update" / "frozen_decisions_chosen.json").read_text(encoding="utf-8"))
        h = lambda p: hashlib.sha256((C.ROOT / p).read_bytes()).hexdigest()
        if h(fz["model_file"]) != fz["model_sha256"] or h(fz["policy_file"]) != fz["policy_sha256"]:
            raise RuntimeError("chosen model/policy does not match its recorded SHA-256; refusing to serve")
        pol = json.loads((C.ROOT / fz["policy_file"]).read_text(encoding="utf-8"))
        if self.frozen["approaches"]["smotenc"]["model_file"] != fz["model_file"]:
            raise RuntimeError("chosen model file is not the frozen SMOTENC model")
        self.chosen_meta, self.chosen_frozen = pol, fz
        self.models[CHOSEN] = self.models["smotenc"]
        self.policies[CHOSEN] = None
        self.thresholds[CHOSEN] = float(pol["policy"]["default"])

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
        return {"model_id": k, "display_name": DISPLAY[k], "is_default": k == CHOSEN, "score": round(score, 4), "threshold_used": round(float(thr), 4),
                "age_group": group, "flagged": bool(positive),
                "result": "Flagged by the research model (academic output, not a diagnosis)" if positive else "Not flagged by the research model (not a guarantee of low risk)",
                "notes": notes, "disclaimers": DISCLAIMERS}

    # ------------------------------------------------------------------ stored results
    def _chosen_block(self, split: str) -> dict:
        """Result block of the chosen model. Validation: recomputed from the SAVED validation scores (threshold 0.525; same code as the lab).
        Test: only the numbers of the single frozen evaluation (model_final_global_test.json); per-age-group Test details were not saved and the
        Test set is not re-opened."""
        base = {"model_id": CHOSEN, "display_name": DISPLAY[CHOSEN], "dataset_split": split, "model_file": self.chosen_meta["model_file"],
                "policy": {**self.chosen_meta["policy"], "threshold": self.thresholds[CHOSEN]}}
        if split == "validation":
            ex = self.threshold_experiment("smotenc", "global", 0.525, None, {})
            return {**base, "n": ex["n"], "positives": ex["positives"], "evaluation": {"overall": ex["overall"], "fairness": ex["fairness"]}, "headline": ex["headline"]}
        t = json.loads((C.RESULTS_DIR / "lecturer_update" / "model_final_global_test.json").read_text(encoding="utf-8"))
        m, gr = t["test"], t["gender_recall_test"]
        ref = self.test["approaches"]["smotenc"]["evaluation"]["overall"]            # same scores -> same ROC-AUC / PR-AUC (threshold independent)
        p, r = m["precision"], m["recall"]
        overall = {"n": ref["n"], "positives": ref["positives"], "negatives": ref["negatives"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
                   "accuracy": m["accuracy"], "balanced_accuracy": (r + 1 - m["fpr"]) / 2, "precision": p, "recall": r, "f1": 2 * p * r / (p + r), "specificity": 1 - m["fpr"],
                   "fpr": m["fpr"], "fnr": 1 - r, "selection_rate": (m["tp"] + m["fp"]) / ref["n"], "roc_auc": ref["roc_auc"], "pr_auc": ref["pr_auc"], "f2": m["f2"]}
        groups = {g: {"n": v["n"], "positives": v["pos"], "negatives": v["n"] - v["pos"], "tn": None, "fp": None, "fn": v["pos"] - round(v["recall"] * v["pos"]),
                      "tp": round(v["recall"] * v["pos"]), "recall": v["recall"], "reliable_tpr": True, "reliable_fpr": False, "reliable_rate": False,
                      "note": "Test: only recall per group was saved for the chosen model"} for g, v in gr.items()}
        gaps_g = {"groups_used_tpr": list(gr), "groups_used_fpr": [], "groups_used_rate": [], "groups_excluded_tpr": [], "recall_gap": m["gender_gap"],
                  "equal_opportunity_diff": m["gender_gap"], "fnr_gap": m["gender_gap"], "fpr_gap": None, "equalized_odds_diff": None,
                  "demographic_parity_diff": m["dp_diff_gender"], "disparate_impact": m["di_gender"], "min_group_recall": min(v["recall"] for v in gr.values()),
                  "meets_recall_gap_target": bool(m["gender_gap"] <= 0.05 + 1e-12)}
        gaps_a = {"groups_used_tpr": [], "groups_used_fpr": [], "groups_used_rate": [], "groups_excluded_tpr": [], "recall_gap": m["age_gap"], "equal_opportunity_diff": m["age_gap"],
                  "fnr_gap": m["age_gap"], "fpr_gap": None, "equalized_odds_diff": None, "demographic_parity_diff": None, "disparate_impact": None,
                  "min_group_recall": None, "meets_recall_gap_target": False}
        fairness = {"gender": {"groups": groups, "gaps": gaps_g}, "age_group": {"groups": {}, "gaps": {**gaps_a, "recall_gap": None, "equal_opportunity_diff": None, "fnr_gap": None}},
                    "age_group_alt": {"groups": {}, "gaps": gaps_a}}
        headline = {"gender_recall_gap": m["gender_gap"], "age_recall_gap": m["age_gap"], "age4_recall_gap": None, "eq_odds_gender": None, "eq_odds_age": None,
                    "dp_diff_gender": m["dp_diff_gender"], "dp_diff_age": None, "disp_impact_gender": m["di_gender"], "disp_impact_age": None,
                    "min_group_recall_gender": gaps_g["min_group_recall"], "min_group_recall_age": None, "meets_target_gender": gaps_g["meets_recall_gap_target"], "meets_target_age": False}
        return {**base, "n": ref["n"], "positives": ref["positives"], "evaluation": {"overall": overall, "fairness": fairness}, "headline": headline}

    def block(self, model_id: str, split: str) -> dict:
        k = canonical(model_id)
        if k == CHOSEN:
            return self._chosen_block(split)
        src = self.final if split == "validation" else self.test
        a = src["approaches"][k]
        return {"model_id": k, "display_name": DISPLAY[k], "dataset_split": split, "model_file": a["model_file"], "policy": a["policy"],
                "n": src["n"], "positives": src["positives"], "evaluation": a["evaluation"], "headline": a["headline"]}

    def comparison(self, split: str) -> dict:
        rows = []
        for k in RESULT_IDS:
            b = self.block(k, split); o = b["evaluation"]["overall"]; h = b["headline"]
            rows.append({"model_id": k, "display_name": DISPLAY[k], "dataset_split": split, "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"], "recall": o["recall"], "precision": o["precision"],
                         "fpr": o["fpr"], "f2": o["f2"], "accuracy": o["accuracy"], "balanced_accuracy": o["balanced_accuracy"], "gender_recall_gap": h["gender_recall_gap"],
                         "age_recall_gap": h["age_recall_gap"], "meets_gender_requirement": h["meets_target_gender"], "meets_age_requirement": h["meets_target_age"]})
        return {"dataset_split": split, "rows": rows}

    def transparency(self) -> dict:
        v, t = self.block("threshold", "validation")["headline"], self.block("threshold", "test")["headline"]
        return {"model": DISPLAY["threshold"], "age_recall_gap_validation_pp": round(v["age_recall_gap"] * 100, 1), "age_recall_gap_test_pp": round(t["age_recall_gap"] * 100, 1),
                "improvement_held_on_test": bool(t["meets_target_age"]),
                "statement": (f"The first-study selected model (Threshold Adjustment by age group) reduced the age-group recall gap to {v['age_recall_gap'] * 100:.1f} percentage points on Validation, "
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
