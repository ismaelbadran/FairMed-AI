import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml import config as C
from ml.experiments import clean, evaluate_scores, fbeta, load_splits, sens_of
from ml.mitigation import (balanced_class_weights, baseline_pipeline, class_weight_pipeline,
                           make_lr, resample_info_ros, ros_pipeline, smotenc_pipeline, smotenc_synthetic)
from ml.preprocessing import build_preprocessor, model_input


@pytest.fixture(scope="module")
def data():
    return load_splits()


# ------------------------------------------------------------ split integrity
def test_experiments_use_the_approved_split(data):
    tr, va = data
    assert (len(tr), len(va)) == (3066, 1022)
    assert tr.stroke.sum() == 149 and va.stroke.sum() == 50
    assert not set(tr.id) & set(va.id)


# ------------------------------------------------------------ Random Oversampling
@pytest.mark.parametrize("ratio", [0.25, 0.5, 1.0])
def test_ros_reaches_ratio_and_only_duplicates_minority(data, ratio):
    tr, _ = data
    res, is_dup = resample_info_ros(tr, ratio)
    n_neg = int((tr.stroke == 0).sum())
    assert int((res.stroke == 0).sum()) == n_neg                      # majority untouched
    assert int((res.stroke == 1).sum()) == int(round(ratio * n_neg))  # target ratio
    assert set(res.id) == set(tr.id)                                   # no new / foreign rows (no val leakage)
    assert res[is_dup].stroke.eq(1).all()                              # only minority rows are duplicated
    assert is_dup.sum() == len(res) - len(tr)


def test_ros_sampler_acts_only_in_fit(data):
    tr, va = data
    p = ros_pipeline(1.0).fit(model_input(tr), tr.stroke)
    assert len(p.predict_proba(model_input(va))) == len(va)           # no resampling at predict time
    assert p.named_steps["sampler"].sample_indices_.max() < len(tr)   # indices refer to train only


def test_ros_changes_scores_vs_baseline(data):
    tr, va = data
    b = baseline_pipeline().fit(model_input(tr), tr.stroke).predict_proba(model_input(va))[:, 1]
    r = ros_pipeline(1.0).fit(model_input(tr), tr.stroke).predict_proba(model_input(va))[:, 1]
    assert r.mean() > b.mean()          # shifting the prior raises the average score


# ------------------------------------------------------------ SMOTENC
@pytest.fixture(scope="module")
def synth(data):
    tr, _ = data
    return smotenc_synthetic(tr, 0.5)


def test_smotenc_counts_and_original_rows_kept(data, synth):
    tr, _ = data
    orig, s, chk = synth
    n_neg = int((tr.stroke == 0).sum())
    assert chk["n_neg_after"] == n_neg
    assert chk["n_pos_after"] == int(round(0.5 * n_neg))
    assert chk["n_synthetic"] == chk["n_pos_after"] - chk["n_pos_before"]
    assert len(orig) == len(tr)


def test_smotenc_categoricals_are_valid(synth):
    _, s, chk = synth
    assert chk["invalid_categorical_values"] == 0
    assert chk["invalid_binary_values"] == 0
    assert set(s.gender) <= {"Female", "Male", "Other"}
    assert set(s.smoking_status) <= {"never smoked", "Unknown", "formerly smoked", "smokes"}
    assert set(s.hypertension) <= {0.0, 1.0} and set(s.heart_disease) <= {0.0, 1.0}


def test_smotenc_numeric_values_stay_in_minority_range(synth):
    _, s, chk = synth
    assert all(v == 0 for v in chk["numeric_outside_minority_range"].values())
    assert (s.age > 0).all() and (s.avg_glucose_level > 0).all() and (s.bmi > 0).all()
    assert not s.isna().any().any()


def test_smotenc_pipeline_handles_missing_bmi_and_is_leak_free(data):
    tr, va = data
    p = smotenc_pipeline(0.5).fit(model_input(tr), tr.stroke)
    assert va.bmi.isna().any()
    s = p.predict_proba(model_input(va))[:, 1]
    assert len(s) == len(va) and not np.isnan(s).any()                # NaN bmi imputed, no resampling at predict
    prep = p.named_steps["prep"]
    med = prep.named_transformers_["num"].named_steps["impute"].statistics_[C.NUMERIC_FEATURES.index("bmi")]
    assert med == pytest.approx(tr.bmi.median())                       # statistics from train only


def test_smotenc_unseen_category_does_not_crash(data):
    tr, va = data
    p = smotenc_pipeline(0.5).fit(model_input(tr), tr.stroke)
    row = model_input(va).iloc[:1].copy(); row["work_type"] = "NewType"
    assert p.predict_proba(row).shape == (1, 2)


# ------------------------------------------------------------ SMOTENC BMI-consistency sensitivity variant (D-32)
def test_bmi_fix_removes_inconsistency_but_keeps_everything_else(data, synth):
    tr, _ = data
    _, s0, chk0 = synth
    _, s1, chk1 = smotenc_synthetic(tr, 0.5, fix_bmi=True)
    rule = "bmi_missing=1 but bmi != imputed median"
    assert chk0["rules"][rule]["synthetic"] > 0          # the original experiment had the problem
    assert chk1["rules"][rule]["synthetic"] == 0         # corrected variant has none
    assert chk1["n_synthetic"] == chk0["n_synthetic"]    # same random draws, same count
    assert chk1["invalid_categorical_values"] == 0 and chk1["rows_with_unseen_category_pair"] == 0
    changed = (s0.bmi - s1.bmi).abs() > 1e-9
    assert changed.sum() == chk0["rules"][rule]["synthetic"]         # only the inconsistent rows moved
    assert (s0.loc[~changed].drop(columns="bmi").equals(s1.loc[~changed].drop(columns="bmi")))


def test_bmi_fix_pipeline_is_leak_free_and_picklable(data, tmp_path):
    tr, va = data
    p = smotenc_pipeline(0.5, fix_bmi=True).fit(model_input(tr), tr.stroke)
    s = p.predict_proba(model_input(va))[:, 1]
    assert len(s) == len(va) and not np.isnan(s).any()
    import joblib
    joblib.dump(p, tmp_path / "m.joblib")
    assert np.allclose(joblib.load(tmp_path / "m.joblib").predict_proba(model_input(va))[:, 1], s)


# ------------------------------------------------------------ Class weighting
def test_class_weights_formula_matches_lecture_and_sklearn():
    y = np.array([0] * 9000 + [1] * 1000)           # lecture-6 example
    w = balanced_class_weights(y)
    assert w[0] == pytest.approx(10000 / (2 * 9000)) and w[1] == pytest.approx(10000 / (2 * 1000))
    sk = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    assert [w[0], w[1]] == pytest.approx(list(sk))
    assert w[0] * 9000 + w[1] * 1000 == pytest.approx(10000)   # weighted N is preserved


def test_class_weighting_does_not_change_row_count_and_equals_dict(data):
    tr, va = data
    w = balanced_class_weights(tr.stroke)
    assert w[1] / w[0] == pytest.approx((tr.stroke == 0).sum() / (tr.stroke == 1).sum())
    X, y = model_input(tr), tr.stroke
    a = class_weight_pipeline("balanced").fit(X, y)
    b = class_weight_pipeline(w).fit(X, y)
    assert np.allclose(a.named_steps["clf"].coef_, b.named_steps["clf"].coef_, atol=1e-6)
    assert a.named_steps["clf"].n_features_in_ == baseline_pipeline().fit(X, y).named_steps["clf"].n_features_in_


def test_class_weighting_raises_recall_vs_baseline(data):
    tr, va = data
    X, y = model_input(tr), tr.stroke
    sb = baseline_pipeline().fit(X, y).predict_proba(model_input(va))[:, 1]
    sw = class_weight_pipeline().fit(X, y).predict_proba(model_input(va))[:, 1]
    assert (sw >= 0.5).sum() > (sb >= 0.5).sum()


# ------------------------------------------------------------ common
def test_same_lr_everywhere():
    ref = make_lr().get_params()
    for p in (baseline_pipeline(), ros_pipeline(0.5), smotenc_pipeline(0.5), class_weight_pipeline()):
        clf = p.named_steps["clf"]
        assert isinstance(clf, LogisticRegression)
        params = clf.get_params()
        params.pop("class_weight"); ref_wo = {k: v for k, v in ref.items() if k != "class_weight"}
        assert params == ref_wo                     # identical hyper-parameters (only class_weight may differ)


def test_fbeta_and_clean():
    assert fbeta(None, 0.5) == 0.0
    assert fbeta(0.5, 0.5) == pytest.approx(0.5)
    assert clean({"a": np.float64(1.5), "b": np.int64(2), "c": float("nan")}) == {"a": 1.5, "b": 2, "c": None}


def test_evaluate_scores_shape(data):
    _, va = data
    s = np.random.default_rng(0).random(len(va))
    ev = evaluate_scores(va.stroke.to_numpy(), s, sens_of(va), 0.5)
    assert set(ev["fairness"]) == {C.SENSITIVE_GENDER, C.SENSITIVE_AGE, C.SENSITIVE_AGE_ALT}
    assert "f2" in ev["overall"]
