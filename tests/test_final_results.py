"""Consistency of the saved phase 9-10 result files (website-ready JSON)."""
import json

import pytest

from ml import config as C
from ml import final_evaluation as FE


def J(name):
    return json.load(open(C.RESULTS_DIR / name, encoding="utf-8"))


def test_frozen_record_still_valid_and_winner_never_changed():
    frozen = FE.verify_frozen()                      # hashes of models / policies / config unchanged
    best, test, final = J("best_model.json"), J("test_evaluation.json"), J("final_comparison.json")
    assert frozen["winner"] == best["winner"] == test["winner_unchanged"] == final["verdict"]["winner"]


def test_results_declare_split_and_model():
    for f in ["final_comparison.json", "test_evaluation.json", "threshold_experiments.json"]:
        assert J(f)["dataset_split"] in ("validation", "test"), f
    assert J("final_comparison.json")["test_used"] is False and J("threshold_experiments.json")["test_used"] is False
    for a in J("test_evaluation.json")["approaches"].values():
        assert a["dataset_split"] == "test" and a["model_file"].endswith(".joblib")


def test_test_confusion_matrices_add_up_and_use_the_test_split():
    t = J("test_evaluation.json")
    assert t["n"] == 1022 and t["positives"] == 50
    for a in t["approaches"].values():
        o = a["evaluation"]["overall"]
        assert o["tp"] + o["fn"] == 50 and o["tp"] + o["fp"] + o["fn"] + o["tn"] == 1022


def test_validation_and_test_use_disjoint_rows():
    import pandas as pd
    val = pd.read_csv(C.DATA_PROCESSED / "val.csv"); te = pd.read_csv(C.DATA_PROCESSED / "test.csv"); tr = pd.read_csv(C.DATA_PROCESSED / "train.csv")
    assert not set(val.id) & set(te.id) and not set(tr.id) & set(te.id) and not set(tr.id) & set(val.id)


def test_no_unverified_claim_of_full_success():
    v = J("final_comparison.json")["verdict"]
    if v["unmet_requirements"]:
        assert v["full_success"] is False and "NOT" in v["statement"]
    best = J("best_model.json")
    assert any("not a clinical tool" in d.lower() for d in best["serving"]["disclaimers"])


def test_best_model_policy_is_loadable_and_matches_frozen():
    from ml.thresholds import ThresholdPolicy
    best = J("best_model.json"); pol = ThresholdPolicy.from_dict(best["threshold_policy"])
    frozen = J("frozen_decisions.json")["approaches"]["threshold"]["policy"]
    assert pol.to_dict() == ThresholdPolicy.from_dict(frozen).to_dict()
    assert (C.ROOT / best["model_file"]).exists()
