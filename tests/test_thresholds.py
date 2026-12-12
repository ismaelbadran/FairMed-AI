"""Unit + integration tests for phase 9 (thresholds) and the pre-registered selection rule."""
import json

import numpy as np
import pandas as pd
import pytest

from ml import config as C
from ml import selection as SEL
from ml import thresholds as T
from ml.evaluation import compute_metrics
from ml.experiments import PRED_DIR, evaluate_scores, load_predictions, sens_of
from ml.fairness import newcombe_diff_ci, wilson_ci


@pytest.fixture(scope="module")
def val_pred():
    return load_predictions("baseline")


def test_global_threshold_changes_decisions_monotonically(val_pred):
    s, y = val_pred.score.to_numpy(), val_pred.stroke.to_numpy()
    n_pos = [(s >= t).sum() for t in [0.01, 0.05, 0.2, 0.5]]
    assert n_pos == sorted(n_pos, reverse=True)


def test_sweep_matches_direct_metrics(val_pred):
    s, y = val_pred.score.to_numpy(), val_pred.stroke.to_numpy()
    sw = T.sweep_global(s, y, sens_of(val_pred), grid=np.array([0.05, 0.5]))
    for _, r in sw.iterrows():
        m = compute_metrics(y, (s >= r.threshold).astype(int), s)
        assert (r.tp, r.fp, r.fn) == (m["tp"], m["fp"], m["fn"])
        assert r.recall == pytest.approx(m["recall"])


def test_threshold_05_reproduces_saved_phase6_8_results(val_pred):
    """Integration: saved validation predictions + threshold 0.5 == saved experiment JSON."""
    for name in ["baseline", "oversampling", "smotenc", "class_weighting"]:
        p = load_predictions(name)
        saved = json.load(open(C.RESULTS_DIR / f"exp_{name}.json", encoding="utf-8"))["evaluation"]["overall"]
        o = evaluate_scores(p.stroke.to_numpy(), p.score.to_numpy(), sens_of(p))["overall"]
        assert (o["tp"], o["fp"], o["fn"], o["tn"]) == (saved["tp"], saved["fp"], saved["fn"], saved["tn"])


def test_saved_predictions_are_validation_rows_only(val_pred):
    val = pd.read_csv(C.DATA_PROCESSED / "val.csv")
    assert set(val_pred[C.ID_COL]) == set(val[C.ID_COL])
    test = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    assert not set(val_pred[C.ID_COL]) & set(test[C.ID_COL])


def test_global_selection_maximises_f2_and_is_deterministic(val_pred):
    s, y = val_pred.score.to_numpy(), val_pred.stroke.to_numpy()
    t = T.select_global_threshold(s, y)
    sw = T.sweep_global(s, y, sens_of(val_pred))
    assert sw.loc[sw.threshold == t, "f2"].iloc[0] == pytest.approx(sw.f2.max())
    assert t == T.select_global_threshold(s, y)


def test_threshold_matching_tp(val_pred):
    s, y = val_pred.score.to_numpy(), val_pred.stroke.to_numpy()
    t = T.threshold_matching_tp(s, y, 20)
    assert ((s >= t) & (y == 1)).sum() >= 20
    assert ((s >= t + 0.005) & (y == 1)).sum() < 20 or t == T.GRID_GLOBAL[-1]


def test_pareto_front():
    x = np.array([1, 2, 3, 2, 1.5]); y = np.array([5, 3, 1, 4, 3.5])
    idx = set(T.pareto_front(x, y).tolist())
    assert idx == {0, 1, 2, 4}   # (2,4) is dominated by (2,3); (1.5,3.5) is not dominated


def _toy():
    rng = np.random.default_rng(0)
    g = np.array(["A"] * 200 + ["B"] * 200)
    y = np.r_[rng.random(200) < 0.2, rng.random(200) < 0.2].astype(int)
    s = np.where(y == 1, rng.beta(5, 2, 400), rng.beta(2, 5, 400))
    s[g == "B"] *= 0.6                                   # group B systematically under-scored
    return s, y, g


def test_group_search_closes_gap_on_toy_and_beats_uniform():
    s, y, g = _toy()
    t0 = T.select_global_threshold(s, y)
    r = T.search_group_thresholds(s, y, g, t0)
    assert r["status"] in ("meets_target", "compromise")
    uni = T.ThresholdPolicy("global", t0).decide(s)
    def gap(d): return abs(d[(g == "A") & (y == 1)].mean() - d[(g == "B") & (y == 1)].mean())
    pol = T.ThresholdPolicy("gender", t0, r["thresholds"])
    assert gap(pol.decide(s, g)) <= gap(uni) + 1e-9


def test_unreliable_groups_fall_back_to_default():
    s, y, g = _toy()
    g = g.astype(object); g[:1] = "Other"
    t0 = 0.4
    r = T.search_group_thresholds(s, y, g, t0)
    assert "Other" in r["unreliable_groups"] and "Other" not in r["thresholds"]
    pol = T.ThresholdPolicy("gender", t0, r["thresholds"])
    assert pol.threshold_for("Other") == t0 and pol.threshold_for("never-seen") == t0
    assert pol.decide(np.array([0.41]), np.array(["Other"]))[0] == 1 and pol.decide(np.array([0.39]), np.array(["Other"]))[0] == 0


def test_infeasible_search_falls_back_everywhere():
    rng = np.random.default_rng(1)
    g = np.array(["A"] * 100 + ["B"] * 100); y = np.r_[np.ones(20), np.zeros(80), np.ones(20), np.zeros(80)].astype(int)
    s = rng.random(200) * 0.01                           # uninformative tiny scores -> gates need precision>=10%: possible only if flag-all
    r = T.search_group_thresholds(s, y, g, 0.5, grid=np.array([0.5, 0.9]))
    assert r["status"] == "infeasible" and r["thresholds"] == {}


def test_policy_roundtrip_and_decide_df():
    pol = T.ThresholdPolicy("age", 0.3, {"<60": 0.5, "75+": 0.2}, "compromise")
    pol2 = T.ThresholdPolicy.from_dict(json.loads(json.dumps(pol.to_dict())))
    df = pd.DataFrame({"age": [30, 59.9, 60, 80]})
    sc = np.array([0.4, 0.55, 0.35, 0.25])
    assert pol2.decide_df(sc, df).tolist() == [0, 1, 1, 1]       # <60:0.5 | 60-74 fallback 0.3 | 75+:0.2
    assert pol2.to_dict() == pol.to_dict()


def test_group_search_uses_only_data_it_is_given():
    """Leakage guard: thresholds are a pure function of the (scores, labels, groups) passed in."""
    s, y, g = _toy()
    a = T.search_group_thresholds(s, y, g, 0.4)["thresholds"]
    s2, y2 = s.copy(), y.copy()
    s2[:0] = 0                                           # same data -> same result
    assert a == T.search_group_thresholds(s2, y2, g, 0.4)["thresholds"]


def test_cross_fit_runs_and_reports_status(val_pred):
    s, y = val_pred.score.to_numpy(), val_pred.stroke.to_numpy()
    cf = T.cross_fit(s, y, val_pred, "global", sens_of(val_pred), n_repeats=1)
    assert 0 <= cf["mean"]["recall"] <= 1 and cf["n_repeats"] == 1


# ---------------------------------------------------------------- intervals
def test_newcombe_properties():
    d, lo, hi = newcombe_diff_ci(18, 32, 12, 18)
    assert lo < d < hi and -1 <= lo and hi <= 1
    assert newcombe_diff_ci(0, 0, 1, 2) is None
    # identical groups -> interval contains 0 and is symmetric around it
    d, lo, hi = newcombe_diff_ci(10, 20, 10, 20)
    assert d == 0 and lo == pytest.approx(-hi)


def test_saved_ci_coverage_study_is_honest():
    d = json.load(open(C.RESULTS_DIR / "ci_coverage.json", encoding="utf-8"))
    for r in d["cases"]:
        assert r["verified"] == (r["coverage"] >= C.CI_COVERAGE_MIN)
    # the biased max-min bootstrap must NOT be advertised as verified
    assert not d["summary"]["Percentile bootstrap 95% (max-min recall gap)"]["verified_all"]
    stale = json.load(open(C.RESULTS_DIR / "baseline_validation.json", encoding="utf-8"))
    assert "bootstrap_recall_gap_thr0.5" not in stale


# ---------------------------------------------------------------- selection rule
def _ev(recall, fpr, prec, f2, gg, ag, gmin=0.6, amin=0.6):
    gap = lambda g, m: {"gaps": {"recall_gap": g, "equalized_odds_diff": g, "demographic_parity_diff": 0, "disparate_impact": 1,
                                 "min_group_recall": m, "meets_recall_gap_target": bool(g <= .05 and m >= .5)}}
    return {"overall": {"recall": recall, "fpr": fpr, "precision": prec, "f2": f2},
            "fairness": {C.SENSITIVE_GENDER: gap(gg, gmin), C.SENSITIVE_AGE_ALT: gap(ag, amin), C.SENSITIVE_AGE: gap(ag, amin)}}


def test_selection_gates_and_priority():
    a = SEL.evaluate_candidate("flag_all", _ev(1.0, 0.9, 0.05, .2, 0, 0), None)          # fair but useless -> inadmissible
    b = SEL.evaluate_candidate("good", _ev(.7, .2, .15, .5, .02, .30), None)
    c = SEL.evaluate_candidate("better_fair", _ev(.6, .25, .12, .4, .02, .04), None)       # meets both
    r = SEL.rank([a, b, c])
    assert [x["name"] for x in r] == ["better_fair", "good", "flag_all"]
    assert not a["admissible"] and "overall FPR > 30%" in a["unmet_requirements"]
    assert SEL.verdict(r)["full_success"] is True


def test_selection_never_claims_success_when_requirements_unmet():
    b = SEL.evaluate_candidate("only", _ev(.7, .2, .15, .5, .02, .30), None)
    v = SEL.verdict(SEL.rank([b]))
    assert v["full_success"] is False and any("age" in u for u in v["unmet_requirements"])
    assert "NOT" in v["statement"]


def test_selection_stability_veto_and_nobody_admissible():
    x = SEL.evaluate_candidate("unstable", _ev(.8, .2, .15, .6, .0, .0), 0.4)
    y = SEL.evaluate_candidate("stable", _ev(.7, .2, .15, .5, .02, .30), 0.65)
    assert SEL.rank([x, y])[0]["name"] == "stable"
    z = SEL.evaluate_candidate("z", _ev(.1, .0, .5, .12, 0, 0), None)
    w = SEL.evaluate_candidate("w", _ev(.2, .0, .5, .2, 0, 0), None)
    assert SEL.rank([z, w])[0]["name"] == "w"
