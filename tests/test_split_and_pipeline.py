import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml import config as C
from ml.preprocessing import (build_preprocessor, load_raw, model_input, split_data)


@pytest.fixture(scope="module")
def splits():
    return split_data(load_raw())


def test_sizes_60_20_20(splits):
    tr, va, te = splits
    n = len(tr) + len(va) + len(te)
    assert n == 5110
    assert abs(len(tr) / n - 0.6) < 0.005 and abs(len(va) / n - 0.2) < 0.005 and abs(len(te) / n - 0.2) < 0.005


def test_disjoint_and_complete(splits):
    tr, va, te = splits
    ids = [set(d[C.ID_COL]) for d in splits]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(ids[0] | ids[1] | ids[2]) == 5110


def test_stratification_preserves_positive_rate(splits):
    for d in splits:
        assert abs(d[C.TARGET].mean() - 249 / 5110) < 0.004


def test_every_age_group_has_positives_in_every_split(splits):
    for d in splits:
        pos = d[d[C.TARGET] == 1].groupby(C.SENSITIVE_AGE).size()
        assert (pos.reindex(C.AGE_LABELS).fillna(0) >= 1).all()


def test_split_is_deterministic():
    a = split_data(load_raw())[2][C.ID_COL].tolist()
    b = split_data(load_raw())[2][C.ID_COL].tolist()
    assert a == b


def test_id_and_target_never_in_features(splits):
    X = model_input(splits[0])
    assert C.ID_COL not in X.columns and C.TARGET not in X.columns
    assert C.SENSITIVE_AGE not in X.columns


def test_no_leakage_preprocessor_learns_from_train_only(splits):
    tr, va, te = splits
    pre = build_preprocessor().fit(model_input(tr))
    imputer = pre.named_transformers_["num"].named_steps["impute"]
    bmi_idx = C.NUMERIC_FEATURES.index("bmi")
    assert imputer.statistics_[bmi_idx] == pytest.approx(tr["bmi"].median())
    # statistics must not change when transforming other splits
    before = imputer.statistics_.copy()
    pre.transform(model_input(va)); pre.transform(model_input(te))
    assert np.array_equal(before, imputer.statistics_)


def test_missing_values_are_imputed_and_flagged(splits):
    tr, va, _ = splits
    pre = build_preprocessor().fit(model_input(tr))
    Xv = pre.transform(model_input(va))
    assert not np.isnan(Xv).any()
    assert "missingindicator_bmi" in pre.get_feature_names_out()


def test_unseen_category_does_not_crash(splits):
    tr, va, _ = splits
    pre = build_preprocessor().fit(model_input(tr))
    row = model_input(va).iloc[:1].copy()
    row["work_type"] = "SomethingNew"
    assert pre.transform(row).shape[0] == 1


def test_sensitive_inputs_can_be_excluded(splits):
    tr = splits[0]
    pre = build_preprocessor(include_gender=False, include_age=False).fit(model_input(tr, False, False))
    names = " ".join(pre.get_feature_names_out())
    assert "gender" not in names and "age" not in names.replace("avg", "")
