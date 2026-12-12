import hashlib
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import registry as R
from ml import config as C

BASE = {"age": 67, "gender": "Female", "hypertension": 1, "heart_disease": 0, "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
        "avg_glucose_level": 228.7, "bmi": 36.6, "smoking_status": "formerly smoked"}
PATIENTS = [
    BASE,
    {**BASE, "bmi": None},                                                                           # missing value
    {**BASE, "age": 25, "gender": "Male", "ever_married": "No", "work_type": "children", "Residence_type": "Rural", "smoking_status": "Unknown", "hypertension": 0},
    {**BASE, "age": 80, "gender": "Other", "work_type": "Never_worked", "smoking_status": "never smoked", "heart_disease": 1},
    {**BASE, "age": 50, "work_type": "Self-employed", "smoking_status": "smokes"},
    {**BASE, "age": 70, "work_type": "Govt_job", "avg_glucose_level": 60.0, "bmi": 18.0},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def ex(client, model, patient):
    r = client.post("/api/predict/explain", json={"model_id": model, "patient": patient})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("model", R.APPROACH_IDS)
def test_contributions_plus_intercept_reproduce_logit_and_score(client, model):
    for p in PATIENTS:
        j = ex(client, model, p)
        rc = j["reconstruction"]
        assert rc["abs_error_logit"] < 1e-9 and rc["abs_error_score"] < 1e-9
        assert abs(sum(c["contribution"] for c in j["contributions"]) + j["intercept"] - j["logit"]) < 1e-5     # grouped, rounded values
        assert abs(rc["score_from_logistic"] - client.post("/api/predict", json={"model_id": model, "patient": p}).json()["score"]) < 1e-4
        assert abs(1 / (1 + np.exp(-j["logit"])) - j["score"]) < 1e-4


@pytest.mark.parametrize("model", R.APPROACH_IDS)
def test_one_hot_columns_are_grouped_per_original_feature(client, model):
    j = ex(client, model, PATIENTS[2])
    feats = [c["feature"] for c in j["contributions"]]
    assert len(feats) == len(set(feats))
    assert set(feats) == {"age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "gender", "ever_married", "work_type", "Residence_type", "smoking_status"}
    wt = next(c for c in j["contributions"] if c["feature"] == "work_type")
    assert wt["active_category"] == "children" and sum(1 for c in wt["components"] if c["processed_value"] != 0) == 1
    assert abs(wt["contribution"] - sum(c["contribution"] for c in wt["components"])) < 1e-5
    # every component is coefficient x processed value; coefficients are the real fitted ones
    for c in j["contributions"]:
        for comp in c["components"]:
            assert abs(comp["contribution"] - comp["coefficient"] * comp["processed_value"]) < 1e-12


def test_coefficients_equal_the_saved_model(client):
    import joblib
    m = joblib.load(C.ROOT / "models/baseline_logreg.joblib")
    j = ex(client, "baseline", BASE)
    coefs = {comp["name"]: comp["coefficient"] for c in j["contributions"] for comp in c["components"]}
    assert abs(coefs["age"] - m.named_steps["clf"].coef_[0][0]) < 1e-12 and len(coefs) == 20
    assert abs(j["intercept"] - float(m.named_steps["clf"].intercept_[0])) < 1e-6


def test_missing_bmi_is_explained_through_indicator(client):
    j = ex(client, "baseline", PATIENTS[1])
    b = next(c for c in j["contributions"] if c["feature"] == "bmi")
    assert b["input_value"] is None
    ind = next(c for c in b["components"] if c["category"] == "__missing__")
    assert ind["processed_value"] > 0 and ind["contribution"] == pytest.approx(ind["coefficient"] * ind["processed_value"])   # the pipeline standardises the indicator too
    full = next(c for c in ex(client, "baseline", BASE)["contributions"] if c["feature"] == "bmi")
    assert next(c for c in full["components"] if c["category"] == "__missing__")["processed_value"] < 0


def test_threshold_effect_is_separate_from_feature_contributions(client):
    sel, base = ex(client, "threshold", BASE), ex(client, "baseline", BASE)
    assert sel["contributions"] == base["contributions"] and sel["score"] == base["score"] and sel["logit"] == base["logit"]   # same scorer
    d = sel["decision"]
    assert d["kind"] == "group_thresholds" and d["age_group"] == "60-74" and d["threshold_used"] == 0.13 and d["separate_from_feature_contributions"]
    assert d["group_thresholds"] == {"<60": 0.02, "60-74": 0.13, "75+": 0.19} and d["default_threshold"] == 0.095
    assert d["flagged"] == (sel["score"] >= 0.13) and d["flagged_at_threshold_0_5"] == (sel["score"] >= 0.5)
    b = base["decision"]
    assert b["kind"] == "single_threshold" and b["threshold_used"] == 0.5 and "group_thresholds" not in b
    # a patient whose score lies between the age-specific threshold and 0.5: the decision differs while contributions do not
    young = ex(client, "threshold", {**BASE, "age": 30, "avg_glucose_level": 120.0, "hypertension": 0, "bmi": 28.0})
    assert young["decision"]["age_group"] == "<60" and young["decision"]["threshold_used"] == 0.02


def test_explain_matches_predict_decision_for_all_models(client):
    for model, p in product(R.APPROACH_IDS, PATIENTS):
        pr = client.post("/api/predict", json={"model_id": model, "patient": p}).json()
        d = ex(client, model, p)["decision"]
        assert d["flagged"] == pr["flagged"] and d["threshold_used"] == pr["threshold_used"] and d["score"] == pr["score"]


def test_explain_never_stores_input_and_does_not_change_models_or_results(client):
    def digest():
        h = hashlib.sha256()
        for d in ("models", "results"):
            for f in sorted((C.ROOT / d).rglob("*")):
                if f.is_file() and f.suffix in (".joblib", ".json", ".csv"):
                    h.update(f.read_bytes())
        return h.hexdigest()
    before = digest()
    marker = {**BASE, "age": 61.37, "avg_glucose_level": 123.456}
    ex(client, "threshold", marker)
    assert digest() == before
    assert "61.37" not in "".join(p.read_text(encoding="utf-8", errors="ignore") for p in (C.ROOT / "results").glob("*.json"))


def test_explain_validates_input_and_has_cautions(client):
    assert client.post("/api/predict/explain", json={"patient": {**BASE, "age": -1}}).status_code == 422
    assert client.post("/api/predict/explain", json={"patient": {**BASE, "extra": 1}}).status_code == 422
    j = ex(client, "selected", BASE)
    assert j["model_id"] == "threshold"
    text = " ".join(j["notes"]).lower()
    assert "not changes in probability" in text and "not a cause" in text and "not stored" in text and "does not show that the model is fair" in text
