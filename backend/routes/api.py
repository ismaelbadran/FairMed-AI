"""All REST routes (/api/...). Handlers are thin: logic lives in services.registry."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from ..schemas.models import CompareRequest, PredictRequest, ThresholdExperimentRequest
from ..services import registry as R
from ..services.explain import explain

router = APIRouter(prefix="/api")
Split = Literal["validation", "test"]


def reg(request: Request) -> R.Registry:
    return request.app.state.registry


def _model(model_id: str) -> str:
    """Result blocks: the five first-study approaches plus the chosen model (Validation recomputed from saved scores; Test from its single frozen evaluation)."""
    k = R.canonical(model_id)
    if k not in R.RESULT_IDS:
        raise HTTPException(404, f"unknown model '{model_id}'; available: {R.RESULT_IDS + list(R.ALIASES)}")
    return k


def _pmodel(model_id: str) -> str:
    k = R.canonical(model_id)
    if k not in R.PREDICT_IDS:
        raise HTTPException(404, f"unknown model '{model_id}'; available: {R.PREDICT_IDS + list(R.ALIASES)}")
    return k


@router.get("/health")
def health(request: Request):
    r = reg(request)
    return {"status": "ok", "models_loaded": sorted(r.models), "default_model": R.CHOSEN, "frozen_decisions_verified": True,
            "research_prototype": True, "disclaimers": R.DISCLAIMERS}


@router.get("/dataset/summary")
def dataset_summary(request: Request):
    r = reg(request); e = r.eda
    return {"source": "Kaggle Stroke Prediction Dataset (fedesoriano)", "n_rows": e["n_rows"], "n_columns": e["n_columns"], "positives": e["positives"], "negatives": e["negatives"],
            "positive_rate": e["positive_rate"], "imbalance_ratio": e["imbalance_ratio"], "missing": e["missing"], "duplicates": e["duplicates"],
            "representation": e["representation"], "split": r.split_summary,
            "notes": ["Class imbalance is not the same as bias; a performance gap is not proof of discrimination.", "Age is also a genuine clinical risk factor.",
                      "Groups with too few records or positives (gender 'Other', age '<40') are shown as insufficient, not as 0."]}


@router.get("/dataset/distributions")
def dataset_distributions(request: Request):
    r = reg(request)
    return {**r.distributions, "stroke_rate_by_feature": r.eda["stroke_rate_by_feature"], "intersectional": r.eda["intersectional"], "aggregates_only": True}


@router.get("/models")
def list_models(request: Request):
    r = reg(request)
    chosen = {"id": R.CHOSEN, "display_name": R.DISPLAY[R.CHOSEN], "description": R.DESCRIPTION[R.CHOSEN], "is_default": True, "model_file": r.chosen_meta["model_file"],
              "policy": {**r.chosen_meta["policy"], "threshold": r.thresholds[R.CHOSEN]}}
    return {"default": R.CHOSEN, "alias": R.ALIASES, "models": [chosen] + [
        {"id": k, "display_name": R.DISPLAY[k], "description": R.DESCRIPTION[k], "is_default": False, "model_file": r.frozen["approaches"][k]["model_file"],
         "policy": r.frozen["approaches"][k]["policy"]} for k in R.APPROACH_IDS], "disclaimers": R.DISCLAIMERS}


@router.get("/models/comparison")
def models_comparison(request: Request, split: Split = Query("validation")):
    r = reg(request)
    return {**r.comparison(split), "verdict": r.final["verdict"], "transparency": r.transparency(),
            "validation_vs_test": r.test.get("validation_vs_test"), "limitations": r.test.get("limitations"),
            "metric_docs": r.final["metric_docs"], "disclaimers": R.DISCLAIMERS}


@router.get("/models/{model_id}/metrics")
def model_metrics(model_id: str, request: Request, split: Split = Query("validation")):
    b = reg(request).block(_model(model_id), split)
    return {k: b[k] for k in ["model_id", "display_name", "dataset_split", "model_file", "policy", "n", "positives"]} | {"overall": b["evaluation"]["overall"], "headline": b["headline"]}


@router.get("/models/{model_id}/fairness")
def model_fairness(model_id: str, request: Request, split: Split = Query("validation")):
    r = reg(request); b = r.block(_model(model_id), split)
    return {k: b[k] for k in ["model_id", "display_name", "dataset_split", "model_file", "policy"]} | {"fairness": b["evaluation"]["fairness"], "headline": b["headline"],
            "transparency": r.transparency() if b["model_id"] == "threshold" else None,
            "notes": ["Gaps are computed only over reliable groups (>=10 positives and >=30 records).", "Age gaps are not proof of discrimination."]}


@router.get("/models/{model_id}/confusion-matrix")
def model_confusion(model_id: str, request: Request, split: Split = Query("validation")):
    b = reg(request).block(_model(model_id), split); o = b["evaluation"]["overall"]
    return {"model_id": b["model_id"], "display_name": b["display_name"], "dataset_split": split, "tp": o["tp"], "fn": o["fn"], "fp": o["fp"], "tn": o["tn"],
            "matrix": [[o["tn"], o["fp"]], [o["fn"], o["tp"]]], "labels": {"rows": ["actual: no stroke", "actual: stroke"], "cols": ["predicted: not flagged", "predicted: flagged"]}}


@router.post("/predict")
def predict(body: PredictRequest, request: Request):
    if body.model_id == "final":                      # lecturer-update final model (docs/DECISIONS.md D-50)
        return request.app.state.final.predict(body.patient.model_dump())
    return reg(request).predict(_pmodel(body.model_id), body.patient.model_dump())


@router.post("/predict/explain")
def predict_explain(body: PredictRequest, request: Request):
    """Exact per-feature log-odds contributions of the chosen model for the entered input (read-only, nothing stored)."""
    if body.model_id == "final":
        return explain(request.app.state.final, "final", body.patient.model_dump())
    return explain(reg(request), _pmodel(body.model_id), body.patient.model_dump())


@router.get("/chosen/summary")
def chosen_summary(request: Request):
    return request.app.state.chosen.summary()


@router.get("/final/summary")
def final_summary(request: Request):
    return request.app.state.final.summary()


@router.post("/predict/compare")
def predict_compare(body: CompareRequest, request: Request):
    r = reg(request); ids = [_pmodel(m) for m in (body.model_ids or R.PREDICT_IDS)]
    ids = list(dict.fromkeys(ids))
    out = [r.predict(m, body.patient.model_dump()) for m in ids]
    n = sum(o["flagged"] for o in out)
    return {"results": out, "n_models": len(out), "n_flagged": n, "agreement": "all agree" if n in (0, len(out)) else "models disagree",
            "note": "Different approaches use different thresholds, so scores are not directly comparable; compare decisions.", "disclaimers": R.DISCLAIMERS}


@router.post("/experiments/threshold")
def experiments_threshold(body: ThresholdExperimentRequest, request: Request):
    return reg(request).threshold_experiment(_model(body.model_id), body.kind, body.threshold, body.default_threshold, body.group_thresholds)
