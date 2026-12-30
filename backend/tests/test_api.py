import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import registry as R
from ml import config as C
from ml.experiments import load_predictions
from ml.preprocessing import model_input

OK = {"age": 67, "gender": "Female", "hypertension": 1, "heart_disease": 0, "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
      "avg_glucose_level": 228.7, "bmi": 36.6, "smoking_status": "formerly smoked"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_default_model(client):
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and j["default_model"] == "chosen" and len(j["models_loaded"]) == 6
    m = client.get("/api/models").json()
    assert [x["id"] for x in m["models"]] == R.PREDICT_IDS and m["default"] == "chosen"
    d = [x for x in m["models"] if x["is_default"]]
    assert len(d) == 1 and d[0]["id"] == "chosen" and d[0]["policy"]["threshold"] == 0.525


def test_predict_default_is_chosen_model(client):
    j = client.post("/api/predict", json={"patient": OK}).json()
    assert j["model_id"] == "chosen" and j["is_default"] and j["age_group"] is None and j["threshold_used"] == 0.525
    k = client.post("/api/predict", json={"patient": OK, "model_id": "threshold"}).json()       # first-study model unchanged
    assert k["display_name"] == "Threshold Adjustment (first study)" and k["age_group"] == "60-74" and k["threshold_used"] == 0.13
    assert any("not a clinical tool" in d.lower() for d in j["disclaimers"])


def test_every_model_predicts_and_compare_returns_five(client):
    for m in ["selected", *R.PREDICT_IDS]:
        j = client.post("/api/predict", json={"model_id": m, "patient": OK}).json()
        assert 0 <= j["score"] <= 1 and isinstance(j["flagged"], bool)
    c = client.post("/api/predict/compare", json={"patient": OK}).json()
    assert [x["model_id"] for x in c["results"]] == R.PREDICT_IDS and c["n_models"] == 6
    sub = client.post("/api/predict/compare", json={"patient": OK, "model_ids": ["baseline", "selected", "baseline"]}).json()
    assert [x["model_id"] for x in sub["results"]] == ["baseline", "threshold"]


def test_api_prediction_equals_offline_pipeline_and_saved_validation_scores(client):
    """Integration: API decision on real validation rows == saved scores/decisions (no train/serve skew)."""
    val = pd.read_csv(C.DATA_PROCESSED / "val.csv").head(60)
    s_saved = load_predictions("baseline").set_index("id").loc[val.id, "score"].to_numpy()
    for (_, row), s in zip(val.iterrows(), s_saved):
        patient = {k: (None if pd.isna(row[k]) else (int(row[k]) if k in ("hypertension", "heart_disease") else row[k])) for k in OK}
        patient["age"] = float(patient["age"]); patient["avg_glucose_level"] = float(patient["avg_glucose_level"])
        if patient["bmi"] is not None:
            patient["bmi"] = float(patient["bmi"])
        j = client.post("/api/predict", json={"model_id": "baseline", "patient": patient}).json()
        assert abs(j["score"] - s) < 5e-5
        t = client.post("/api/predict", json={"model_id": "threshold", "patient": patient}).json()
        thr = {"<60": .02, "60-74": .13, "75+": .19}["<60" if row.age < 60 else "60-74" if row.age < 75 else "75+"]
        assert t["flagged"] == (s >= thr - 1e-12) or abs(s - thr) < 5e-5


def test_missing_bmi_is_accepted(client):
    r = client.post("/api/predict", json={"patient": {**OK, "bmi": None}})
    assert r.status_code == 200
    r2 = client.post("/api/predict", json={"patient": {k: v for k, v in OK.items() if k != "bmi"}})
    assert r2.status_code == 200


@pytest.mark.parametrize("patch", [{"age": -1}, {"age": 121}, {"age": "abc"}, {"gender": "X"}, {"hypertension": 2}, {"avg_glucose_level": 5}, {"bmi": 500}, {"work_type": "Pilot"},
                                   {"smoking_status": ""}, {"age": float("nan")}, {"extra_field": 1}, {"name": "John"}])
def test_invalid_input_rejected_with_structured_error_and_no_echo(client, patch):
    body = {"patient": {**OK, **patch}}
    r = client.post("/api/predict", content=__import__("json").dumps(body, allow_nan=True), headers={"content-type": "application/json"})
    assert r.status_code == 422
    e = r.json()["error"]
    assert e["code"] == "invalid_input" and e["details"] and all({"field", "problem"} <= set(d) for d in e["details"])
    assert "John" not in r.text and "abc" not in r.text           # submitted values are never echoed


def test_missing_required_field_and_bad_model_id(client):
    bad = {k: v for k, v in OK.items() if k != "age"}
    assert client.post("/api/predict", json={"patient": bad}).status_code == 422
    assert client.post("/api/predict", json={"model_id": "gpt", "patient": OK}).status_code == 422
    r = client.get("/api/models/nope/metrics")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert client.get("/api/models/baseline/metrics?split=train").status_code == 422


def test_displayed_results_equal_saved_json(client):
    import json
    final = json.load(open(C.RESULTS_DIR / "final_comparison.json", encoding="utf-8")); test = json.load(open(C.RESULTS_DIR / "test_evaluation.json", encoding="utf-8"))
    for split, src in [("validation", final), ("test", test)]:
        comp = client.get(f"/api/models/comparison?split={split}").json()
        assert comp["rows"][0]["model_id"] == "chosen" and len(comp["rows"]) == 6
        for row in comp["rows"][1:]:                      # the chosen model is checked in test_chosen.py
            o = src["approaches"][row["model_id"]]["evaluation"]["overall"]
            assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (o["tp"], o["fp"], o["fn"], o["tn"]) and row["recall"] == o["recall"] and row["dataset_split"] == split
        for m in R.APPROACH_IDS:
            cm = client.get(f"/api/models/{m}/confusion-matrix?split={split}").json()
            o = src["approaches"][m]["evaluation"]["overall"]
            assert cm["matrix"] == [[o["tn"], o["fp"]], [o["fn"], o["tp"]]] and cm["dataset_split"] == split
            f = client.get(f"/api/models/{m}/fairness?split={split}").json()
            assert f["headline"]["age_recall_gap"] == src["approaches"][m]["headline"]["age_recall_gap"]
            me = client.get(f"/api/models/{m}/metrics?split={split}").json()
            assert me["overall"]["recall"] == o["recall"] and me["model_file"].endswith(".joblib")


def test_transparency_statement_shows_both_validation_and_test(client):
    comp = client.get("/api/models/comparison").json()
    t = comp["transparency"]
    assert t["age_recall_gap_validation_pp"] == 4.3 and t["age_recall_gap_test_pp"] == 50.7 and t["improvement_held_on_test"] is False
    assert "not a fully fair model" in t["statement"] and "not a validated medical model" in t["statement"]
    assert comp["verdict"]["full_success"] is False
    f = client.get("/api/models/selected/fairness").json()
    assert f["transparency"] is not None


def test_threshold_experiment_uses_validation_only_and_matches_notebook(client):
    r = client.post("/api/experiments/threshold", json={"model_id": "baseline", "kind": "global", "threshold": 0.095}).json()
    assert r["dataset_split"] == "validation" and r["n"] == 1022 and r["overall"]["tp"] == 34 and r["overall"]["fp"] == 137
    a = client.post("/api/experiments/threshold", json={"model_id": "baseline", "kind": "age", "default_threshold": 0.095, "group_thresholds": {"<60": 0.02, "60-74": 0.13, "75+": 0.19}}).json()
    assert (a["overall"]["tp"], a["overall"]["fp"]) == (31, 268) and abs(a["headline"]["age_recall_gap"] - 0.0429) < 1e-3
    g = client.post("/api/experiments/threshold", json={"model_id": "baseline", "kind": "gender", "default_threshold": 0.095, "group_thresholds": {"Female": .12, "Male": .17}}).json()
    assert g["headline"]["gender_recall_gap"] == 0.0 and g["overall"]["tp"] == 25


@pytest.mark.parametrize("body", [{"kind": "global"}, {"kind": "global", "threshold": 1.5}, {"kind": "global", "threshold": -0.1}, {"kind": "age"},
                                  {"kind": "age", "group_thresholds": {"teen": 0.1}}, {"kind": "age", "group_thresholds": {"<60": 2}}, {"kind": "global", "threshold": 0.5, "split": "test"}])
def test_threshold_experiment_rejects_bad_input_and_test_split(client, body):
    assert client.post("/api/experiments/threshold", json=body).status_code == 422


def test_dataset_endpoints_return_aggregates_only(client):
    s = client.get("/api/dataset/summary").json()
    assert s["n_rows"] == 5110 and s["positives"] == 249 and s["split"]
    d = client.get("/api/dataset/distributions").json()
    assert d["target"] == {"no_stroke": 4861, "stroke": 249} and d["aggregates_only"] is True
    assert sum(d["age_group"].values()) == 5110


def test_registry_refuses_changed_frozen_files(tmp_path, monkeypatch):
    from ml import final_evaluation as FE
    monkeypatch.setattr(FE, "FROZEN", tmp_path / "missing.json")
    with pytest.raises(RuntimeError):
        R.Registry()


def test_cors_only_allows_configured_origin(client):
    r = client.options("/api/health", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in r.headers
    r = client.options("/api/health", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"
