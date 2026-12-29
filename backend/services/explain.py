"""Exact per-prediction explanation of the Logistic Regression models (no training, read-only).

For every approach the score is  sigmoid(intercept + sum_j coef_j * x_j)  where x_j are the values AFTER the model's own
preprocessing (median imputation + missing indicator, standardisation, one-hot). The contribution of feature j is coef_j * x_j
(a contribution to the LOG-ODDS, not to the probability). One-hot columns are summed back per original feature. The sum of all
contributions plus the intercept reproduces the model's logit exactly (verified on every call and returned in `reconstruction`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml import config as C
from ml.preprocessing import model_input
from . import registry as R

CATEGORICAL = list(C.CATEGORICAL_FEATURES)
BINARY = list(C.BINARY_FEATURES)
NUMERIC = list(C.NUMERIC_FEATURES)


def _transform(model, X: pd.DataFrame):
    """Apply every fitted transformer of the pipeline; samplers (fit-time only) are skipped. Returns (x, feature_names)."""
    x, names, prep = X, None, None
    for _, step in model.steps[:-1]:
        if hasattr(step, "transform"):
            x = step.transform(x)
            prep = step if names is None else prep
            try:
                names = list(step.get_feature_names_out())
            except Exception:                                    # noqa: BLE001 - the SMOTENC encoder has generic names
                names = None
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    if names is None or any(n.startswith(("keep__", "ohe__")) for n in names):
        names = _smotenc_names(model)
    return np.asarray(x, dtype=float)[0], names


def _smotenc_names(model) -> list[str]:
    """Readable names for the SMOTENC pipeline (prep -> smote -> encode): decoded through the fitted encoders."""
    prep, enc = model.named_steps["prep"], model.named_steps["encode"]
    ordinal = prep.named_transformers_["cat"]
    ohe = enc.named_transformers_["ohe"]
    n_keep = len(NUMERIC) + 1 + len(BINARY)
    names = NUMERIC + ["missingindicator_bmi"] + BINARY
    for col_i, cats in enumerate(ohe.categories_):
        col = CATEGORICAL[col_i]
        drop = None if ohe.drop_idx_ is None else ohe.drop_idx_[col_i]
        for ci, code in enumerate(cats):
            if drop is not None and ci == drop:
                continue
            names.append(f"{col}_{ordinal.categories_[col_i][int(code)]}")
    assert len(names) >= n_keep
    return names


def _split(name: str) -> tuple[str, str | None]:
    """'work_type_Private' -> ('work_type', 'Private'); 'missingindicator_bmi' -> ('bmi', '__missing__')."""
    if name == "missingindicator_bmi":
        return "bmi", "__missing__"
    for c in sorted(CATEGORICAL, key=len, reverse=True):
        if name.startswith(c + "_"):
            return c, name[len(c) + 1:]
    return name, None


def explain(reg: "R.Registry", model_id: str, patient: dict) -> dict:
    k = R.canonical(model_id)
    model = reg.models[k]
    df = pd.DataFrame([{**patient, "bmi": np.nan if patient.get("bmi") is None else patient["bmi"]}])
    X = model_input(df)
    x, names = _transform(model, X)
    clf = model.steps[-1][1]
    coef, intercept = clf.coef_[0], float(clf.intercept_[0])
    if len(names) != len(coef):
        raise RuntimeError("feature/coefficient mismatch")
    contrib = coef * x
    logit = float(contrib.sum() + intercept)
    model_logit = float(model.decision_function(X)[0])
    score_from_logit = float(1.0 / (1.0 + np.exp(-logit)))
    score_model = float(model.predict_proba(X)[0, 1])

    groups: dict[str, dict] = {}
    for n, xv, cv, bv in zip(names, x, coef, contrib):
        orig, cat = _split(n)
        g = groups.setdefault(orig, {"feature": orig, "kind": "numeric" if orig in NUMERIC else "binary" if orig in BINARY else "categorical",
                                     "input_value": patient.get(orig) if orig != "bmi" or patient.get("bmi") is not None else None,
                                     "contribution": 0.0, "components": []})
        g["contribution"] += float(bv)
        g["components"].append({"name": n, "category": cat, "processed_value": float(xv), "coefficient": float(cv), "contribution": float(bv)})
    rows = []
    for g in groups.values():
        comps = g["components"]
        if g["kind"] == "categorical":      # show the active category (value 1) and note the reference (all-zero) case
            active = [c for c in comps if c["processed_value"] != 0.0]
            g["active_category"] = active[0]["category"] if active else None
            g["is_reference_category"] = not active
        g["contribution"] = round(g["contribution"], 6)
        g["direction"] = "up" if g["contribution"] > 1e-9 else "down" if g["contribution"] < -1e-9 else "neutral"
        rows.append(g)
    rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)

    pred = reg.predict(k, patient)
    pol = reg.policies[k]
    decision = {"score": pred["score"], "threshold_used": pred["threshold_used"], "flagged": pred["flagged"], "age_group": pred["age_group"],
                "kind": "group_thresholds" if pol is not None else "single_threshold",
                "separate_from_feature_contributions": True}
    if pol is not None:
        decision |= {"group_thresholds": {g: float(v) for g, v in pol.thresholds.items()}, "default_threshold": float(pol.default),
                     "flagged_at_threshold_0_5": bool(score_model >= 0.5),
                     "note": ("הסף תלוי במגדר בלבד ואינו משנה את הציון או את תרומות המאפיינים; הוא קובע רק אם הציון נחשב 'מסומן'." if pol.kind == "gender" else
                  "The threshold depends on the age group only and does not change the score or the feature contributions; it only changes whether the score counts as 'flagged'.")}
    return {"model_id": k, "display_name": R.DISPLAY[k], "intercept": round(intercept, 6), "logit": round(logit, 6), "score": round(score_model, 4),
            "contributions": rows, "decision": decision,
            "reconstruction": {"sum_of_contributions": float(contrib.sum()), "intercept": intercept, "logit_from_sum": logit, "logit_from_model": model_logit,
                               "abs_error_logit": abs(logit - model_logit), "score_from_logistic": score_from_logit, "score_from_model": score_model,
                               "abs_error_score": abs(score_from_logit - score_model)},
            "method": "contribution = model coefficient x value after the model's own preprocessing (log-odds scale); one-hot columns summed per original feature; no retraining",
            "notes": ["Contributions are on the log-odds scale of an academic model; they are not changes in probability and not % risk.",
                      "A model coefficient reflects a statistical association in this dataset, not a cause; a large contribution is not proof of a medical risk factor.",
                      "Numeric features are standardised, so their coefficients are per standard deviation and are not directly comparable to binary features' coefficients.",
                      "The explanation describes this model's computation; it does not show that the model is fair or clinically valid.",
                      "The input is processed in memory only and is not stored."] + pred["notes"],
            "disclaimers": R.DISCLAIMERS}
