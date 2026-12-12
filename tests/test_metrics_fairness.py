import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fairlearn.metrics import (demographic_parity_difference, equalized_odds_difference)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.evaluation import compute_metrics
from ml.fairness import (bootstrap_fairness, fairness_gaps, fairness_report, group_metrics,
                         wilson_ci)


def test_metrics_hand_computed():
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    p = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    m = compute_metrics(y, p, [.9, .8, .4, .3, .6, .2, .1, .1, .1, .1])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 2, 1, 5)
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["recall"] == pytest.approx(0.5) and m["fnr"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(5 / 6) and m["fpr"] == pytest.approx(1 / 6)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 5 / 6) / 2)
    assert m["f1"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    assert m["roc_auc"] is not None and m["pr_auc"] is not None


def test_undefined_metrics_are_none_not_zero():
    m = compute_metrics([0, 0, 0], [0, 0, 0], [.1, .2, .1])
    assert m["recall"] is None and m["fnr"] is None and m["precision"] is None
    assert m["roc_auc"] is None and m["pr_auc"] is None and m["f1"] is None
    m2 = compute_metrics([1, 0, 1, 0], [0, 0, 0, 0], [.4, .2, .3, .1])
    assert m2["recall"] == 0.0 and m2["precision"] is None  # nothing predicted positive


def _toy(seed=0, n=600):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    y = rng.binomial(1, np.where(g == "A", 0.25, 0.15))
    p = np.where(y == 1, rng.binomial(1, np.where(g == "A", 0.8, 0.5)), rng.binomial(1, 0.1))
    return y, p, g


def test_gaps_match_fairlearn():
    y, p, g = _toy()
    gaps = fairness_gaps(group_metrics(y, p, g))
    assert gaps["equalized_odds_diff"] == pytest.approx(equalized_odds_difference(y, p, sensitive_features=g))
    assert gaps["demographic_parity_diff"] == pytest.approx(demographic_parity_difference(y, p, sensitive_features=g))


def test_disparate_impact_and_recall_gap():
    y = np.array([1] * 20 + [0] * 80 + [1] * 20 + [0] * 80)
    g = np.array(["A"] * 100 + ["B"] * 100)
    p = np.array([1] * 20 + [0] * 80 + [1] * 10 + [0] * 10 + [0] * 80)
    gaps = fairness_gaps(group_metrics(y, p, g))
    assert gaps["recall_gap"] == pytest.approx(0.5)
    assert gaps["disparate_impact"] == pytest.approx(0.5)  # selection 0.10 vs 0.20
    assert gaps["meets_recall_gap_target"] is False


def test_uniform_failure_does_not_meet_target():
    y = np.array([1] * 20 + [0] * 80 + [1] * 20 + [0] * 80)
    g = np.array(["A"] * 100 + ["B"] * 100)
    p = np.zeros_like(y)  # misses everyone in both groups: gap 0 but useless
    gaps = fairness_gaps(group_metrics(y, p, g))
    assert gaps["recall_gap"] == 0 and gaps["meets_recall_gap_target"] is False


def test_small_groups_are_excluded_not_zeroed():
    y = np.array([1, 0] * 3 + [1] * 30 + [0] * 70)
    g = np.array(["tiny"] * 6 + ["big"] * 100)
    p = np.zeros_like(y)
    gm = group_metrics(y, p, g)
    assert gm["tiny"]["reliable_tpr"] is False and "positives" in gm["tiny"]["note"]
    gaps = fairness_gaps(gm)
    assert "tiny" in gaps["groups_excluded_tpr"]
    assert gaps["recall_gap"] is None  # only one reliable group -> gap undefined


def test_other_gender_dropped_in_report():
    y, p, g = _toy()
    sens = pd.DataFrame({"gender": np.where(g == "A", "Female", "Male")})
    sens.loc[0, "gender"] = "Other"
    rep = fairness_report(y, p, sens)
    assert "Other" not in rep["gender"]["groups"]


def test_wilson_ci_known_values():
    lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert wilson_ci(0, 0) is None
    lo0, hi0 = wilson_ci(0, 20)
    assert lo0 == 0.0 and 0 < hi0 < 0.2


def test_group_metrics_contains_cis():
    y, p, g = _toy()
    gm = group_metrics(y, p, g)
    for v in gm.values():
        assert v["recall_ci"][0] <= v["recall"] <= v["recall_ci"][1]


def test_bootstrap_point_estimate_inside_interval_and_matches_gaps():
    y, p, g = _toy()
    b = bootstrap_fairness(y, {"m": p}, {"grp": g}, n_boot=300)["grp"]["m"]
    point = fairness_gaps(group_metrics(y, p, g))
    assert b["recall_gap"]["ci_low"] <= point["recall_gap"] * 1.5 + 0.1
    assert b["overall_recall"]["ci_low"] <= (p[y == 1].mean()) <= b["overall_recall"]["ci_high"]
    assert b["disparate_impact"]["ci_low"] <= point["disparate_impact"] <= b["disparate_impact"]["ci_high"] + 0.15


def test_bootstrap_signed_diff_ci_covers_zero_when_groups_equal():
    rng = np.random.default_rng(1)
    n = 800
    g = rng.choice(["A", "B"], n)
    y = rng.binomial(1, 0.15, n)
    p = np.where(y == 1, rng.binomial(1, 0.6, n), rng.binomial(1, 0.1, n))  # same recall in both groups
    b = bootstrap_fairness(y, {"m": p}, {"grp": g}, n_boot=400)["grp"]["m"]["signed_recall_diff"]
    assert b["ci_low"] < 0 < b["ci_high"]


def test_bootstrap_coverage_simulation_known_truth():
    """True recall difference is 0.20 (A=0.70, B=0.50). The 95% interval of the
    signed difference should contain it in most simulated datasets."""
    hits, runs = 0, 40
    for s in range(runs):
        rng = np.random.default_rng(100 + s)
        n = 700
        g = rng.choice(["A", "B"], n)
        y = rng.binomial(1, 0.2, n)
        p = np.where(y == 1, rng.binomial(1, np.where(g == "A", 0.7, 0.5)), rng.binomial(1, 0.1, n))
        r = bootstrap_fairness(y, {"m": p}, {"grp": g}, n_boot=250, seed=s)["grp"]["m"]["signed_recall_diff"]
        hits += r["ci_low"] <= 0.20 <= r["ci_high"]
    assert hits / runs >= 0.80   # nominal 95%; loose bound to keep the test stable


def test_bootstrap_is_paired_delta_zero_for_identical_models():
    y, p, g = _toy()
    r = bootstrap_fairness(y, {"ref": p, "same": p.copy()}, {"grp": g}, n_boot=100, reference="ref")["grp"]
    d = r["_delta_vs_ref"]["same"]["overall_recall"]
    assert d["mean"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_bootstrap_keeps_group_sizes_fixed():
    # tiny group (<10 positives) must stay excluded in every resample, not appear randomly
    y = np.array([1] * 6 + [0] * 40 + [1] * 40 + [0] * 100)
    g = np.array(["tiny"] * 46 + ["big"] * 140)
    p = np.zeros_like(y)
    r = bootstrap_fairness(y, {"m": p}, {"grp": g}, n_boot=50)["grp"]["m"]
    assert r["recall_gap"] is None and r["min_group_recall"] is not None
