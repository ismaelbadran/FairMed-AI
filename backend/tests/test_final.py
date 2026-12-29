import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient

from backend.main import app
from ml import config as C
from ml.preprocessing import model_input

P = {"age": 67, "gender": "Female", "hypertension": 0, "heart_disease": 0, "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
     "avg_glucose_level": 105, "bmi": 28, "smoking_status": "never smoked"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_requirements_include_accuracy_85(client):
    j = client.get("/api/final/summary").json()
    assert "נספח" in j["limitations"][0]
    assert j["requirements"]["min_accuracy"] == 0.85 and j["requirements_text"][0]["label"].startswith("Accuracy")


def test_final_model_meets_requirements_in_nested_cv_and_age_is_not_met(client):
    j = client.get("/api/final/summary").json()
    fm = j["final_model"]["mean"]
    assert fm["accuracy"] >= 0.85 and fm["recall"] >= 0.5 and fm["gender_recall_gap"] <= 0.05 and fm["min_group_recall_gender"] >= 0.5
    assert all(j["final_model"]["passes_requirements_each_repeat"]) and fm["age_recall_gap"] > 0.05      # age fairness honestly not met
    rows = {(r["model_id"], r["evaluation"]): r for r in j["assessment"]}
    assert rows[("final", "nested_cv")]["meets"] == {"accuracy": True, "recall": True, "gender_gap": True, "gender_min": True}
    assert not rows[("threshold", "test")]["meets"]["accuracy"]            # the first-study selected model never reached 85% accuracy


def test_nested_cv_numbers_are_internally_consistent(client):
    j = client.get("/api/final/summary").json()
    fm = j["final_model"]["mean"]
    n = fm["tp"] + fm["fn"] + fm["fp"] + fm["tn"]
    assert abs(n - 5110) < 1e-6 and abs(fm["tp"] + fm["fn"] - 249) < 1e-6
    assert abs(fm["accuracy"] - (fm["tp"] + fm["tn"]) / n) < 1e-9
    d = j["nested_cv"]
    assert d["positives"] == 249 and len(d["candidates"]) == 21 and sum(c["winner"] for c in d["candidates"]) == 1


def test_selection_follows_the_d50_rule(client):
    c = client.get("/api/final/summary").json()["nested_cv"]["candidates"]
    elig = [x for x in c if x["rule"] in ("global", "gender") and x["passes_all_repeats"]]
    best = sorted(elig, key=lambda x: (-x["f2"], x["fpr"]))[0]
    assert best["winner"] and best["id"] == "cw_1:2|gender"


def test_class_weighting_grid_has_all_weights(client):
    g = client.get("/api/final/summary").json()["class_weighting_grid"]
    assert [r["label"] for r in g["rows"]] == ["1:1", "1:2", "1:5", "1:10", "1:15", "1:20", "balanced"] and g["positives"] == 50
    assert all(r["roc_auc"] > 0.8 for r in g["rows"])


def test_resampling_grids_cover_all_first_study_ratios_and_match_saved_scores(client):
    g = client.get("/api/final/summary").json()["resampling_grid"]
    for m in ("oversampling", "smotenc"):
        rows = g["methods"][m]
        assert [r["ratio"] for r in rows] == [0.1, 0.25, 0.5, 0.75, 1.0]
        for r in rows:
            assert r["tp"] + r["fn"] == 50 and r["tp"] + r["fn"] + r["fp"] + r["tn"] == 1022 and r["accuracy_ge_85"] == (r["accuracy"] >= 0.85)
    saved = json.loads((C.RESULTS_DIR / "lecturer_update" / "resampling_grid.json").read_text(encoding="utf-8"))
    assert max(saved["consistency_max_abs_score_diff"].values()) == 0.0


def test_predict_with_final_model_matches_local_and_uses_gender_threshold(client):
    pol = json.loads((C.MODELS_DIR / "final_policy.json").read_text(encoding="utf-8"))
    local = joblib.load(C.MODELS_DIR / "final_model.joblib").predict_proba(model_input(pd.DataFrame([P])))[0, 1]
    r = client.post("/api/predict", json={"model_id": "final", "patient": P}).json()
    assert r["model_id"] == "final" and abs(r["score"] - local) < 1e-4 and r["threshold_used"] == pol["policy"]["thresholds"]["Female"]
    assert r["flagged"] == (r["score"] >= r["threshold_used"])
    m = client.post("/api/predict", json={"model_id": "final", "patient": {**P, "gender": "Male"}}).json()
    assert m["threshold_used"] == pol["policy"]["thresholds"]["Male"]


def test_explain_reconstructs_final_model_exactly(client):
    e = client.post("/api/predict/explain", json={"model_id": "final", "patient": P}).json()
    assert e["model_id"] == "final" and e["reconstruction"]["abs_error_logit"] < 1e-9 and e["reconstruction"]["abs_error_score"] < 1e-9
    assert e["decision"]["kind"] == "group_thresholds"


def test_first_study_unchanged(client):
    h = client.get("/api/health").json()
    assert h["default_model"] == "threshold" and len(h["models_loaded"]) == 5
    assert client.post("/api/predict", json={"model_id": "nonsense", "patient": P}).status_code == 422
    assert client.get("/api/models/final/metrics").status_code == 404           # final has no validation/test block by design
