import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import registry as R
from ml import config as C


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_schema_correlation_groups_missing(client):
    s = client.get("/api/dataset/schema").json()
    assert [c["name"] for c in s["columns"]][0] == "id" and len(s["columns"]) == 12 and [c for c in s["columns"] if c["name"] == "bmi"][0]["missing"] == 201
    c = client.get("/api/dataset/correlation").json()
    assert len(c["matrix"]) == 6 and c["matrix"][0][0] == 1.0 and 0 < c["matrix"][0][5] < 1
    g = client.get("/api/dataset/groups").json()
    assert sum(x["n"] for x in g["age_group_4"]) == 5110 and sum(x["n"] for x in g["age_group_3"]) == 5110 and sum(x["positives"] for x in g["age_group_3"]) == 249
    assert {x["group"]: x["status"] for x in g["age_group_4"]}["<40"] == "INSUFFICIENT" and {x["group"]: x["status"] for x in g["gender"]}["Other"] == "INSUFFICIENT"
    m = client.get("/api/dataset/missing").json()
    assert m["bmi"]["missing"] == 201 and m["bmi"]["stroke_rate_when_missing_pct"] > m["bmi"]["stroke_rate_when_present_pct"]


@pytest.mark.parametrize("m", R.APPROACH_IDS)
def test_curves_validation_and_training_distribution(client, m):
    j = client.get(f"/api/models/{m}/curves").json()
    assert j["available"] and j["roc"][0] == {"fpr": 0.0, "tpr": 0.0} and abs(j["roc"][-1]["tpr"] - 1) < 1e-9 and len(j["pr"]) > 10
    o = client.get(f"/api/models/{m}/metrics").json()["overall"]
    assert j["operating_point"]["recall"] == o["recall"] and j["roc_auc"] == o["roc_auc"]
    d = client.get(f"/api/models/{m}/training-distribution").json()
    assert d["dataset_split"] == "train" and d["rows"][0]["positives"] == 149


def test_test_curves_are_not_fabricated(client):
    j = client.get("/api/models/baseline/curves?split=test").json()
    assert j["available"] is False and "roc" not in j


def test_resampled_distribution_matches_saved(client):
    rows = client.get("/api/models/oversampling/training-distribution").json()["rows"]
    assert rows[0]["positives"] == 149 and any(r["positives"] > 149 for r in rows)


def test_sweep_matches_notebook_values(client):
    pts = client.get("/api/experiments/sweep?model_id=selected").json()["points"]
    p = [x for x in pts if abs(x["threshold"] - 0.1) < 1e-9][0]
    assert p["tp"] + p["fn"] == 50 and p["tp"] + p["fp"] + p["fn"] + p["tn"] == 1022 and len(pts) == 99


def test_research_summary_and_fairness_ci(client):
    s = client.get("/api/research/summary").json()
    assert s["verdict"]["full_success"] is False and s["n_approaches"] == 5 and s["sensitive_attributes"] == ["gender", "age_group"]
    assert s["ci_coverage"]["Newcombe hybrid-score 95% (recall difference)"]["verified_all"] is True
    assert s["ci_coverage"]["Percentile bootstrap 95% (max-min recall gap)"]["verified_all"] is False
    assert s["requirements"]["recall_gap_target_pp"] == 5
    ci = client.get("/api/models/baseline/fairness-ci?split=test").json()["gender_recall_diff_female_minus_male"]
    saved = json.load(open(C.RESULTS_DIR / "test_evaluation.json", encoding="utf-8"))["approaches"]["baseline"]["gender_recall_diff_female_minus_male_newcombe"]
    assert abs(ci["diff"] - saved["diff"]) < 1e-9 and abs(ci["ci_low"] - saved["ci_low"]) < 1e-9
