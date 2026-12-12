import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml import config as C
from ml.preprocessing import add_age_group, load_raw, validate_schema


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_shape_and_positives(df):
    assert df.shape == (5110, 12)
    assert int(df[C.TARGET].sum()) == 249


def test_only_bmi_has_missing(df):
    miss = df.isna().sum()
    assert miss[miss > 0].to_dict() == {"bmi": 201}


def test_no_duplicates(df):
    assert df[C.ID_COL].is_unique
    assert df.drop(columns=C.ID_COL).duplicated().sum() == 0


def test_age_groups_cover_everyone_and_match_expected_counts(df):
    g = add_age_group(df)
    assert g[C.SENSITIVE_AGE].isin(C.AGE_LABELS).all()
    counts = g[C.SENSITIVE_AGE].value_counts().to_dict()
    assert counts == {"<40": 2170, "40-59": 1564, "60-74": 858, "75+": 518}
    assert g.groupby(C.SENSITIVE_AGE)[C.TARGET].sum()["<40"] == 8


def test_schema_validation_rejects_bad_data(df):
    with pytest.raises(ValueError):
        validate_schema(df.drop(columns="age"))
    bad = df.copy()
    bad.loc[0, C.TARGET] = 2
    with pytest.raises(ValueError):
        validate_schema(bad)
