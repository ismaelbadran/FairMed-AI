"""The chosen model (D-56/D-57): Logistic Regression + SMOTENC 0.5 + threshold 0.525 is connected, identical to the evaluated model, and reported honestly."""
import hashlib
import json

import joblib
import pytest

from ml import config as C
from backend.services import registry as R

LU = C.RESULTS_DIR / "lecturer_update"
OK = {"age": 58, "gender": "Female", "hypertension": 1, "heart_disease": 0, "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
      "avg_glucose_level": 110, "bmi": 28, "smoking_status": "never smoked"}
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as c:
        yield c


J = lambda f: json.loads((LU / f).read_text(encoding="utf-8"))


def test_default_model_and_threshold(client):
    assert client.get("/api/health").json()["default_model"] == "chosen"
    j = client.post("/api/predict", json={"patient": OK}).json()
    assert j["model_id"] == "chosen" and j["threshold_used"] == 0.525 and j["is_default"] is True


def test_chosen_uses_the_saved_smotenc_model_file_with_matching_hash(client):
    fz = J("frozen_decisions_chosen.json"); first = json.loads((C.RESULTS_DIR / "frozen_decisions.json").read_text(encoding="utf-8"))
    assert fz["model_file"] == first["approaches"]["smotenc"]["model_file"]
    assert hashlib.sha256((C.ROOT / fz["model_file"]).read_bytes()).hexdigest() == fz["model_sha256"]
    assert hashlib.sha256((C.ROOT / fz["policy_file"]).read_bytes()).hexdigest() == fz["policy_sha256"]
    assert fz["threshold"] == 0.525


def test_api_prediction_equals_offline_model_and_threshold(client):
    import numpy as np, pandas as pd
    from ml.preprocessing import model_input
    m = joblib.load(C.ROOT / "models/smotenc_logreg.joblib")
    s = float(m.predict_proba(model_input(pd.DataFrame([{**OK}])))[:, 1][0])
    j = client.post("/api/predict", json={"patient": OK, "model_id": "chosen"}).json()
    assert abs(j["score"] - round(s, 4)) < 1e-9 and j["flagged"] == (s >= 0.525)


def test_explain_reconstructs_the_chosen_model(client):
    e = client.post("/api/predict/explain", json={"patient": OK, "model_id": "chosen"}).json()
    assert e["model_id"] == "chosen" and e["decision"]["threshold_used"] == 0.525 and e["decision"]["kind"] == "single_threshold"
    assert e["reconstruction"]["abs_error_logit"] < 1e-9 and e["reconstruction"]["abs_error_score"] < 1e-9


def test_compare_includes_chosen_first(client):
    c = client.post("/api/predict/compare", json={"patient": OK}).json()
    assert c["results"][0]["model_id"] == "chosen" and c["n_models"] == 6


def test_summary_numbers_equal_result_files_and_verified_values(client):
    s = client.get("/api/chosen/summary").json(); t = s["test"]
    assert (t["tp"], t["fn"], t["fp"], t["tn"]) == (35, 15, 126, 846)
    assert round(t["accuracy"] * 100, 1) == 86.2 and round(t["recall"] * 100) == 70 and round(t["precision"] * 100, 1) == 21.7
    assert round(t["f1"] * 100, 1) == 33.2 and round(t["f2"] * 100, 1) == 48.5 and round(t["fpr"] * 100) == 13
    assert round(t["gender_gap"] * 100, 1) == 5.2 and round(t["di_gender"], 2) == 0.95 and round(t["age_gap"] * 100, 1) == 80.7
    assert t["meets"] == {"accuracy": True, "recall": True, "gender_gap": False, "di_gender": True, "age_gap": False}
    raw = J("model_final_global_test.json")["test"]
    assert abs(t["accuracy"] - raw["accuracy"]) < 1e-12 and t["tp"] == raw["tp"]


def test_requirements_timeline_and_limitations_are_transparent(client):
    s = client.get("/api/chosen/summary").json()
    di = next(r for r in s["requirements"] if r["id"] == "di_gender")
    assert di["threshold"] == 0.8 and "D-55" in di["set"] and "לפני כל הניסויים" in di["set"]            # states that it was NOT pre-registered from the start
    lim = " ".join(s["limitations"])
    assert "שלושה שלבים" in lim and "אין הערכת בדיקה עצמאית" in lim and "אינו הוגן לחלוטין" in lim
    assert s["selection"]["test_used_for_selection"] is False and s["selection"]["n_configs"] == 320


def test_threshold_table_covers_range_and_highlights_the_chosen_value(client):
    rows = client.get("/api/chosen/summary").json()["threshold_table"]["rows"]
    assert rows[0]["threshold"] == 0.3 and rows[-1]["threshold"] == 0.775 and len(rows) == 20
    sel = [r for r in rows if r["selected"]]
    assert len(sel) == 1 and sel[0]["threshold"] == 0.525 and sel[0]["meets_selection_rule"]
    assert all(set(r["meets"]) == {"accuracy", "recall", "gender_gap", "di_gender", "age_gap"} for r in rows)


def test_first_study_results_are_preserved(client):
    fc = json.loads((C.RESULTS_DIR / "final_comparison.json").read_text(encoding="utf-8"))
    assert round(fc["approaches"]["threshold"]["headline"]["age_recall_gap"] * 100, 1) == 4.3        # first-study Validation result kept
    te = json.loads((C.RESULTS_DIR / "test_evaluation.json").read_text(encoding="utf-8"))
    assert round(te["approaches"]["threshold"]["headline"]["age_recall_gap"] * 100, 1) == 50.7
    assert R.APPROACH_IDS == ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"]


def test_chosen_rows_in_comparison_equal_saved_files(client):
    sel, tst = J("model_final_global_selection.json")["selected"], J("model_final_global_test.json")["test"]
    for split, ref in (("validation", sel), ("test", tst)):
        row = client.get(f"/api/models/comparison?split={split}").json()["rows"][0]
        assert row["model_id"] == "chosen" and (row["tp"], row["fn"], row["fp"], row["tn"]) == (ref["tp"], ref["fn"], ref["fp"], ref["tn"])
        assert abs(row["accuracy"] - ref["accuracy"]) < 1e-9 and abs(row["recall"] - ref["recall"]) < 1e-9
        assert abs(row["gender_recall_gap"] - ref["gender_gap"]) < 1e-9 and abs(row["age_recall_gap"] - ref["age_gap"]) < 1e-9
        for ep in ("metrics", "fairness", "confusion-matrix", "curves", "training-distribution", "fairness-ci"):
            assert client.get(f"/api/models/chosen/{ep}?split={split}").status_code == 200
