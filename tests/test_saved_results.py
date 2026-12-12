"""Consistency between saved models, saved validation predictions and saved JSON results."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml import config as C
from ml.evaluation import compute_metrics
from ml.experiments import load_experiment, load_predictions, load_splits, select_ratio
from ml.preprocessing import model_input

NAMES = ["baseline", "oversampling", "smotenc", "class_weighting"]
MODEL_FILES = {"baseline": "baseline_logreg", "oversampling": "oversampling_logreg",
               "smotenc": "smotenc_logreg", "class_weighting": "class_weighting_logreg"}


@pytest.fixture(scope="module")
def val():
    return load_splits()[1]


@pytest.mark.parametrize("name", NAMES)
def test_saved_predictions_match_validation_ids_and_json_metrics(name, val):
    p = load_predictions(name)
    assert (p["id"].to_numpy() == val["id"].to_numpy()).all()
    m = compute_metrics(p["stroke"], (p["score"] >= C.DECISION_THRESHOLD).astype(int), p["score"])
    saved = load_experiment(name)["evaluation"]["overall"]
    for k in ["tp", "fp", "fn", "tn", "recall", "accuracy", "roc_auc", "pr_auc"]:
        assert m[k] == pytest.approx(saved[k]), k
    assert load_experiment(name)["evaluation"]["threshold"] == C.DECISION_THRESHOLD


@pytest.mark.parametrize("name", NAMES)
def test_saved_model_reproduces_saved_scores(name, val):
    model = joblib.load(C.MODELS_DIR / f"{MODEL_FILES[name]}.joblib")
    s = model.predict_proba(model_input(val))[:, 1]
    assert np.allclose(s, load_predictions(name)["score"].to_numpy(), atol=1e-9)


@pytest.mark.parametrize("name", ["oversampling", "smotenc"])
def test_selected_ratio_follows_preregistered_rule(name):
    e = load_experiment(name)
    assert e["params"]["selected_ratio"] == select_ratio(e["selection_table"])
    assert e["params"]["selected_ratio"] in C.SAMPLING_RATIOS


def test_class_weights_saved_match_formula():
    e = load_experiment("class_weighting")
    w = e["class_weights"]
    n0, n1 = e["params"]["n0"], e["params"]["n1"]
    N = n0 + n1
    assert w["0"] == pytest.approx(N / (2 * n0)) and w["1"] == pytest.approx(N / (2 * n1))


def test_test_set_was_not_used_in_results():
    for f in C.RESULTS_DIR.glob("exp_*.json"):
        assert '"split": "test"' not in f.read_text(encoding="utf-8")
    assert not list((C.RESULTS_DIR / "predictions").glob("test_*.csv"))


def test_comparison_json_has_all_models_and_no_winner():
    d = json.loads((C.RESULTS_DIR / "comparison_phase6_8.json").read_text(encoding="utf-8"))
    assert set(d["table"]) == {"Baseline", "Random Oversampling", "SMOTENC", "Class Weighting"}
    assert "winner" not in d and "No winner" in d["note"]
