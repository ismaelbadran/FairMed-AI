"""Lecturer-update study (D-48..D-50): saved results are internally consistent and the declared rules were applied as written."""
import json

import numpy as np
import pytest

from ml import config as C
from ml import nested_cv as N

LU = C.RESULTS_DIR / "lecturer_update"


def load(name):
    return json.loads((LU / name).read_text(encoding="utf-8"))


def test_class_weighting_grid_is_consistent_with_first_study():
    g = load("class_weighting_grid.json")
    assert [r["label"] for r in g["rows"]] == ["1:1", "1:2", "1:5", "1:10", "1:15", "1:20", "balanced"]
    assert max(g["consistency_max_abs_score_diff"].values()) == 0.0          # 1:1 == Baseline, balanced == first-study Class Weighting
    for r in g["rows"]:
        assert r["tp"] + r["fn"] == 50 and r["tp"] + r["fn"] + r["fp"] + r["tn"] == 1022
        assert abs(r["accuracy"] - (r["tp"] + r["tn"]) / 1022) < 1e-12
        assert r["accuracy_ge_85"] == (r["accuracy"] >= 0.85)
    bal = [r for r in g["rows"] if r["label"] == "balanced"][0]
    assert abs(bal["class_weight"]["1"] / bal["class_weight"]["0"] - 19.58) < 0.01


def test_d49_selection_applies_accuracy_gate_and_never_reads_test():
    s = load("selection.json")
    assert s["test_used"] is False and s["min_accuracy_requirement"] == 0.85
    for c in s["candidates"]:
        assert c["gates"]["accuracy"] == (c["validation"]["accuracy"] >= 0.85)
        if c["gates"]["all"]:
            assert c["validation"]["accuracy"] >= 0.85 and c["validation"]["recall"] >= 0.5 and c["validation"]["fpr"] <= 0.30
    assert s["winner"] in s["ranked_top"] and not s["winner_all_requirements_met"]


def test_d50_winner_is_best_f2_among_candidates_passing_every_repeat():
    n = load("nested_cv.json")
    assert n["n"] == 5110 and n["positives"] == 249 and n["strict_requirements"]["accuracy"] == 0.85
    elig = [c for c in n["candidates"] if c["rule"] in ("global", "gender") and c["passes_all_repeats"]]
    elig.sort(key=lambda c: (-c["mean"]["f2"], c["mean"]["fpr"]))
    assert n["winner"] == elig[0]["id"] and n["eligible_ranked"] == [c["id"] for c in elig]
    for c in n["candidates"]:                                              # passes flag recomputed from the per-repeat metrics
        for p, ok in zip(c["per_repeat"], c["passes_requirements_each_repeat"]):
            assert ok == bool(p["accuracy"] >= 0.85 and p["recall"] >= 0.5 and p["gender_recall_gap"] <= 0.05 + 1e-12 and p["min_group_recall_gender"] >= 0.5)


def test_age_fairness_is_not_met_by_any_85_percent_candidate():
    n = load("nested_cv.json")
    for c in n["candidates"]:
        if c["mean"]["accuracy"] >= 0.85:
            assert c["mean"]["age_recall_gap"] > 0.05                        # documented trade-off, not hidden


def test_fit_gender_respects_constraints_and_is_deterministic():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.06).astype(int); g = np.where(rng.random(4000) < 0.55, "Female", "Male")
    s = np.clip(0.04 + 0.35 * y + rng.normal(0, 0.12, 4000), 0, 1)
    r = N.fit_gender(s, y, g)
    assert r == N.fit_gender(s, y, g)
    if r is not None:
        t = np.where(g == "Female", r[0], r[1]); d = s >= t
        rec = lambda m: (d & (y == 1) & m).sum() / ((y == 1) & m).sum()
        assert abs(rec(g == "Female") - rec(g == "Male")) <= N.MARGIN["gender_gap"] + 1e-9 and (d == y).mean() >= N.MARGIN["accuracy"] - 1e-9


def test_final_model_files_match_frozen_hashes():
    import hashlib
    fz = load("frozen_decisions_final.json")
    for f, h in [("model_file", "model_sha256"), ("policy_file", "policy_sha256")]:
        assert hashlib.sha256((C.ROOT / fz[f]).read_bytes()).hexdigest() == fz[h]
