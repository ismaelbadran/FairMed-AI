"""Read-only DISPLAY extensions (phase 13). They aggregate saved research outputs or the raw dataset; they never change a model,
a result file or a threshold, and never touch the test set's raw rows (no test curves: test scores were not stored)."""
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from sklearn.metrics import precision_recall_curve, roc_curve

from ml import config as C
from ml.fairness import newcombe_diff_ci
from ml.preprocessing import add_age_group, load_raw
from ml.thresholds import sweep_global

from ..services import registry as R
from .api import _model, reg

router = APIRouter(prefix="/api")
Split = Literal["validation", "test"]

COLUMNS = [
    ("id", "מזהה", "identifier", "מזהה שורה; לא משמש כמאפיין"),
    ("gender", "מגדר", "sensitive", "Female / Male / Other (רשומה אחת)"),
    ("age", "גיל", "feature+sensitive", "בשנים; גם גורם סיכון קליני אמיתי"),
    ("hypertension", "יתר לחץ דם", "feature", "0/1"),
    ("heart_disease", "מחלת לב", "feature", "0/1"),
    ("ever_married", "נישאו אי פעם", "feature", "Yes/No"),
    ("work_type", "סוג תעסוקה", "feature", "5 קטגוריות"),
    ("Residence_type", "אזור מגורים", "feature", "Urban/Rural"),
    ("avg_glucose_level", "גלוקוז ממוצע", "feature", "mg/dL"),
    ("bmi", "BMI", "feature", "חסר ב־201 רשומות"),
    ("smoking_status", "מצב עישון", "feature", "כולל Unknown"),
    ("stroke", "שבץ", "target", "1 = שבץ, 0 = ללא"),
]


def _raw() -> pd.DataFrame:
    return add_age_group(load_raw())


@router.get("/dataset/schema")
def dataset_schema():
    d = _raw()
    return {"source_url": "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset", "aggregates_only": True,
            "columns": [{"name": n, "label_he": he, "role": role, "note": note, "dtype": str(d[n].dtype), "missing": int(d[n].isna().sum()), "unique": int(d[n].nunique())} for n, he, role, note in COLUMNS]}


@router.get("/dataset/correlation")
def dataset_correlation():
    cols = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "stroke"]
    c = _raw()[cols].corr(numeric_only=True)
    return {"labels": cols, "matrix": [[None if pd.isna(v) else round(float(v), 4) for v in row] for row in c.values],
            "method": "Pearson (pairwise-complete); correlation is not causation", "aggregates_only": True}


@router.get("/dataset/groups")
def dataset_groups(request: Request):
    d = _raw()

    def tab(col):
        out = []
        for g, s in d.groupby(col, observed=True):
            pos = int(s[C.TARGET].sum()); exp = pos * 0.2
            out.append({"group": str(g), "n": int(len(s)), "positives": pos, "negatives": int(len(s) - pos), "rate_pct": round(100 * pos / len(s), 2),
                        "expected_test_positives": round(exp, 1), "status": "OK" if exp >= C.MIN_POSITIVES_FOR_METRIC else "INSUFFICIENT"})
        return out
    return {"age_group_4": tab("age_group"), "age_group_3": tab("age_group_alt"), "gender": tab("gender"),
            "rule": f"A group is evaluable only if the expected test positives (20% of its positives) >= {C.MIN_POSITIVES_FOR_METRIC} and n >= {C.MIN_GROUP_SIZE}", "aggregates_only": True}


@router.get("/dataset/missing")
def dataset_missing(request: Request):
    d = _raw(); e = reg(request).eda
    miss = d["bmi"].isna()
    unk = d["smoking_status"].eq("Unknown")
    return {"missing_by_column": {c: int(n) for c, n in d.isna().sum().items() if n > 0},
            "bmi": {"missing": int(miss.sum()), "missing_pct": round(100 * miss.mean(), 2), "stroke_rate_when_missing_pct": round(100 * d.loc[miss, C.TARGET].mean(), 2),
                    "stroke_rate_when_present_pct": round(100 * d.loc[~miss, C.TARGET].mean(), 2), "p_value": e["bmi_missing_vs_stroke_pvalue"],
                    "treatment": "median imputation + a missing-indicator feature, fitted on train only (no leakage)"},
            "smoking_unknown": {"n": int(unk.sum()), "pct": round(100 * unk.mean(), 2), "stroke_rate_pct": round(100 * d.loc[unk, C.TARGET].mean(), 2),
                                "pct_by_age_group": {str(g): round(100 * s.mean(), 1) for g, s in unk.groupby(d["age_group"], observed=True)},
                                "note": "'Unknown' is kept as its own category; it is concentrated in young ages (likely children)."}, "aggregates_only": True}


@router.get("/models/{model_id}/curves")
def model_curves(model_id: str, request: Request, split: Split = Query("validation")):
    k = _model(model_id); r = reg(request)
    if split != "validation":
        return {"model_id": k, "dataset_split": split, "available": False, "reason": "Test-set scores were not stored (the test set was evaluated once and never re-opened); only scalar ROC-AUC / PR-AUC exist for test."}
    base = {"threshold": "baseline", R.CHOSEN: "smotenc"}.get(k, k)
    p = r.val_scores[base]; y, s = p[C.TARGET].to_numpy(), p.score.to_numpy()
    fpr, tpr, _ = roc_curve(y, s); prec, rec, _ = precision_recall_curve(y, s)
    idx = lambda n, m=200: np.unique(np.linspace(0, n - 1, min(n, m)).astype(int))
    i, j = idx(len(fpr)), idx(len(prec))
    o = r.block(k, "validation")["evaluation"]["overall"]
    return {"model_id": k, "display_name": R.DISPLAY[k], "dataset_split": "validation", "available": True, "score_source_model": base,
            "roc": [{"fpr": round(float(fpr[a]), 5), "tpr": round(float(tpr[a]), 5)} for a in i], "pr": [{"recall": round(float(rec[a]), 5), "precision": round(float(prec[a]), 5)} for a in j],
            "operating_point": {"fpr": o["fpr"], "recall": o["recall"], "precision": o["precision"]}, "roc_auc": o["roc_auc"], "pr_auc": o["pr_auc"], "positive_rate": float(y.mean()),
            "note": "Curves are threshold-independent; Threshold Adjustment shares the Baseline score, so its curve equals the Baseline's - only the operating point differs."}


@router.get("/models/{model_id}/training-distribution")
def training_distribution(model_id: str, request: Request):
    k = _model(model_id); name = {"threshold": "baseline", R.CHOSEN: "smotenc"}.get(k, k)
    e = reg(request)._json(f"exp_{name}.json")
    orig = {"setting": "original (train)", "positives": 149, "negatives": 2917, "total": 3066, "positive_share_pct": 4.9}
    if name in ("oversampling", "smotenc"):
        return {"model_id": k, "dataset_split": "train", "rows": e["class_distribution_train"], "selected_ratio": e["params"]["selected_ratio"], "mechanism": e["method"]}
    if name == "class_weighting":
        return {"model_id": k, "dataset_split": "train", "rows": [orig], "class_weights": e["class_weights"], "mechanism": "no resampling: errors on stroke cases are weighted ~19.6x higher in the loss"}
    return {"model_id": k, "dataset_split": "train", "rows": [orig], "mechanism": "no resampling; Threshold Adjustment changes only the decision rule after training"}


@router.get("/models/{model_id}/fairness-ci")
def fairness_ci(model_id: str, request: Request, split: Split = Query("validation")):
    b = reg(request).block(_model(model_id), split); g = b["evaluation"]["fairness"][C.SENSITIVE_GENDER]["groups"]
    out = None
    if {"Female", "Male"} <= set(g) and g["Female"]["recall"] is not None and g["Male"]["recall"] is not None:
        F, M = g["Female"], g["Male"]
        d = newcombe_diff_ci(round(F["recall"] * F["positives"]), F["positives"], round(M["recall"] * M["positives"]), M["positives"])
        out = {"diff": d[0], "ci_low": d[1], "ci_high": d[2], "method": "Newcombe hybrid-score 95%", "verified": True}
    return {"model_id": b["model_id"], "dataset_split": split, "gender_recall_diff_female_minus_male": out}


@router.get("/experiments/sweep")
def experiments_sweep(request: Request, model_id: str = "baseline"):
    k = _model(model_id); r = reg(request); base = "baseline" if k == "threshold" else k
    if not hasattr(r, "_sweeps"):
        r._sweeps = {}
    if base not in r._sweeps:
        p = r.val_scores[base]
        d = sweep_global(p.score.to_numpy(), p[C.TARGET].to_numpy(), p[[C.SENSITIVE_GENDER, C.SENSITIVE_AGE, C.SENSITIVE_AGE_ALT]].reset_index(drop=True), grid=np.round(np.arange(0.01, 1.0, 0.01), 2))
        cols = ["threshold", "tp", "fn", "fp", "tn", "recall", "precision", "fpr", "fnr", "f2", "gender_recall_gap", "age_recall_gap"]
        r._sweeps[base] = [{c: (None if pd.isna(row[c]) else float(row[c])) for c in cols} for _, row in d.iterrows()]
    return {"dataset_split": "validation", "score_source_model": base, "points": r._sweeps[base]}


@router.get("/experiments/presets")
def experiments_presets():
    """Thresholds chosen in the research (read from models/threshold_policies.json) - used by the lab's 'restore original' button."""
    import json
    pol = json.loads((C.MODELS_DIR / "threshold_policies.json").read_text(encoding="utf-8"))
    out = {}
    for key, p in pol.items():
        m, kind = key.split("|")
        out.setdefault(m, {})[kind] = {"default": p["default"], "thresholds": p["thresholds"], "status": p["status"]}
    return {"presets": out, "selected_research_model": {"score_source": "baseline", "kind": "age"}, "note": "Chosen on validation only (D-28/D-29); the lab never changes them."}


@router.get("/research/summary")
def research_summary(request: Request):
    r = reg(request); f = r.final
    return {"verdict": f["verdict"], "ranking": [{k: x[k] for k in ["rank", "name", "admissible", "stable", "worst_recall_gap", "f2", "fpr", "unmet_requirements"]} for x in f["ranking"]],
            "transparency": r.transparency(), "sensitive_attributes": ["gender", "age_group"], "n_approaches": len(R.APPROACH_IDS),
            "requirements": {"recall_gap_target_pp": C.RECALL_GAP_TARGET * 100, "min_group_recall": C.MIN_USEFUL_RECALL, "min_positives_per_group": C.MIN_POSITIVES_FOR_METRIC, "min_group_size": C.MIN_GROUP_SIZE,
                             "gates": {"min_recall": C.GATE_MIN_RECALL, "max_fpr": C.GATE_MAX_FPR, "min_precision": C.GATE_MIN_PRECISION}, "origin": "recall-gap target and 50% floor are our own engineering requirements (D-14), not the lecturer's"},
            "ci_coverage": r._json("ci_coverage.json")["summary"], "ci_coverage_bar": C.CI_COVERAGE_MIN,
            "crossfit": r._json("threshold_experiments.json")["crossfit"], "limitations": r.test.get("limitations"), "split_summary": r.split_summary,
            "pipeline": ["Raw CSV (5,110)", "Split 60/20/20 (stratified)", "Train: Pipeline fit on train only", "Validation: model/threshold selection", "Frozen decisions (hash)", "Test: one-time evaluation"]}
