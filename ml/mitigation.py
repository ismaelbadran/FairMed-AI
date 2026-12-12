"""Mitigation methods. All use the SAME Logistic Regression as the Baseline.

Leakage policy: samplers live inside an imblearn Pipeline, so they act only
during `fit` (on the training data passed to fit) and never during
`predict`/`predict_proba`. Imputation/scaling statistics are learned before
sampling, from the training data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C
from .preprocessing import build_preprocessor, feature_columns, model_input


def make_lr(**kwargs) -> LogisticRegression:
    """The one Logistic Regression configuration used by every experiment."""
    return LogisticRegression(max_iter=1000, random_state=C.RANDOM_STATE, **kwargs)


# ------------------------------------------------------------------ baseline
def baseline_pipeline() -> Pipeline:
    return Pipeline([("pre", build_preprocessor()), ("clf", make_lr())])


# ------------------------------------------------------------------ method 1: Random Oversampling
def ros_pipeline(ratio: float, seed: int = C.RANDOM_STATE) -> ImbPipeline:
    """Duplicate minority rows (training data only) up to minority/majority = ratio."""
    return ImbPipeline([
        ("pre", build_preprocessor()),
        ("sampler", RandomOverSampler(sampling_strategy=ratio, random_state=seed)),
        ("clf", make_lr()),
    ])


# ------------------------------------------------------------------ method 2: SMOTENC
def _bmi_missing_flag(X):
    """1.0 where bmi is missing. Module-level (picklable)."""
    return pd.DataFrame(X).isna().astype(float).to_numpy()


def _smotenc_layout():
    numeric, binary, categorical = feature_columns()
    n_num = len(numeric)                          # scaled numerics
    n_flag = 1                                    # bmi-missing indicator
    cat_idx = list(range(n_num, n_num + n_flag + len(binary) + len(categorical)))
    ohe_idx = list(range(n_num + n_flag + len(binary), n_num + n_flag + len(binary) + len(categorical)))
    return numeric, binary, categorical, n_num, cat_idx, ohe_idx


def smotenc_prep() -> ColumnTransformer:
    """Stage A: make the data SMOTENC-ready (imputed, scaled numerics; categoricals
    as integer codes). Layout: [numeric(3) | bmi_missing | binary(2) | categorical(5)]."""
    numeric, binary, categorical, *_ = _smotenc_layout()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("flag", FunctionTransformer(_bmi_missing_flag), ["bmi"]),
        ("bin", "passthrough", binary),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical),
    ], verbose_feature_names_out=False)


def fix_bmi_consistency(X, y):
    """Sensitivity-analysis correction (D-32). SMOTENC interpolates BMI and takes the
    `bmi_missing` flag by neighbour vote independently, so a synthetic row can have
    flag=1 with an interpolated BMI. Here every row with flag=1 gets exactly the
    imputed (scaled) median BMI shared by all ORIGINAL missing rows. Module-level so
    it is picklable; used inside the pipeline as a FunctionSampler (fit-time only)."""
    X = np.array(X, dtype=float, copy=True)
    numeric, _, _, n_num, _, _ = _smotenc_layout()
    bmi_i, flag_i = numeric.index("bmi"), n_num
    miss = X[:, flag_i] == 1.0
    if miss.any():
        vals, counts = np.unique(X[miss, bmi_i], return_counts=True)
        X[miss, bmi_i] = vals[np.argmax(counts)]     # the value held by the original (unmodified) rows
    return X, y


def smotenc_pipeline(ratio: float, seed: int = C.RANDOM_STATE, k_neighbors: int = 5,
                     fix_bmi: bool = False) -> ImbPipeline:
    """impute+scale -> SMOTENC (cat. columns = flag, binaries, categoricals)
    [-> BMI consistency fix if fix_bmi] -> one-hot -> LR."""
    _, _, _, n_num, cat_idx, ohe_idx = _smotenc_layout()
    encode = ColumnTransformer([
        ("keep", "passthrough", list(range(0, ohe_idx[0]))),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), ohe_idx),
    ])
    steps = [("prep", smotenc_prep()),
             ("smote", SMOTENC(categorical_features=cat_idx, sampling_strategy=ratio,
                               k_neighbors=k_neighbors, random_state=seed))]
    if fix_bmi:
        steps.append(("fix_bmi", FunctionSampler(func=fix_bmi_consistency, validate=False)))
    return ImbPipeline(steps + [("encode", encode), ("clf", make_lr())])


# ------------------------------------------------------------------ method 3: class weighting
def balanced_class_weights(y) -> dict:
    """w_j = N / (K * n_j)  (lecture 6 formula; identical to sklearn 'balanced')."""
    y = np.asarray(y).astype(int)
    classes, counts = np.unique(y, return_counts=True)
    N, K = len(y), len(classes)
    return {int(c): float(N / (K * n)) for c, n in zip(classes, counts)}


def class_weight_pipeline(weights="balanced") -> Pipeline:
    return Pipeline([("pre", build_preprocessor()), ("clf", make_lr(class_weight=weights))])


# ------------------------------------------------------------------ diagnostics
def resample_info_ros(train: pd.DataFrame, ratio: float, seed: int = C.RANDOM_STATE):
    """Return the training dataframe AFTER random oversampling (with sensitive
    columns) and a mask of rows that are duplicates of earlier minority rows."""
    s = RandomOverSampler(sampling_strategy=ratio, random_state=seed)
    s.fit_resample(model_input(train), train[C.TARGET])
    idx = np.asarray(s.sample_indices_)
    res = train.iloc[idx].reset_index(drop=True)
    first = ~pd.Series(idx).duplicated().to_numpy()
    return res, ~first


def smotenc_synthetic(train: pd.DataFrame, ratio: float, seed: int = C.RANDOM_STATE, k_neighbors: int = 5,
                      fix_bmi: bool = False):
    """Run stage A + SMOTENC on `train` and decode everything back to readable
    columns. Returns (original_df, synthetic_df, checks) where `checks` is a
    dict of validity statistics for the synthetic rows."""
    numeric, binary, categorical, n_num, cat_idx, ohe_idx = _smotenc_layout()
    X, y = model_input(train), train[C.TARGET].to_numpy()
    prep = smotenc_prep().fit(X, y)
    Xa = prep.transform(X)
    sm = SMOTENC(categorical_features=cat_idx, sampling_strategy=ratio, k_neighbors=k_neighbors, random_state=seed)
    Xr, yr = sm.fit_resample(Xa, y)
    n0 = len(Xa)
    if not np.allclose(Xr[:n0], Xa):
        raise AssertionError("SMOTENC changed the original rows")
    if fix_bmi:
        Xr, yr = fix_bmi_consistency(Xr, yr)
        if not np.allclose(Xr[:n0], Xa):
            raise AssertionError("BMI fix changed original rows")
    S = Xr[n0:]
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    imputer = prep.named_transformers_["num"].named_steps["impute"]
    enc = prep.named_transformers_["cat"]

    def decode(M):
        d = pd.DataFrame(scaler.inverse_transform(M[:, :n_num]), columns=numeric)
        d["bmi_missing"] = M[:, n_num]
        for j, c in enumerate(binary):
            d[c] = M[:, n_num + 1 + j]
        codes = M[:, n_num + 1 + len(binary):]
        for j, c in enumerate(categorical):
            ok = (codes[:, j] >= 0) & (codes[:, j] < len(enc.categories_[j])) & (codes[:, j] == np.round(codes[:, j]))
            d[c] = np.where(ok, np.array(enc.categories_[j], dtype=object)[np.clip(np.round(codes[:, j]).astype(int), 0, len(enc.categories_[j]) - 1)], "INVALID")
        return d

    orig, synth = decode(Xa), decode(S)
    orig[C.TARGET] = y
    synth[C.TARGET] = 1
    pos = orig[orig[C.TARGET] == 1]
    bmi_median = float(imputer.statistics_[numeric.index("bmi")])
    checks = {"n_original": int(n0), "n_synthetic": int(len(S)),
              "n_pos_before": int((y == 1).sum()), "n_pos_after": int((yr == 1).sum()),
              "n_neg_after": int((yr == 0).sum())}
    # 1) categorical validity
    checks["invalid_categorical_values"] = int(sum((synth[c] == "INVALID").sum() for c in categorical))
    checks["invalid_binary_values"] = int(sum((~synth[c].isin([0.0, 1.0])).sum() for c in binary + ["bmi_missing"]))
    # 2) numeric values inside the minority range (SMOTE = convex combinations)
    tol = 1e-6
    checks["numeric_outside_minority_range"] = {
        c: int(((synth[c] < pos[c].min() - tol) | (synth[c] > pos[c].max() + tol)).sum()) for c in numeric}
    # 3) category pairs never seen in the ORIGINAL training data
    cols = categorical + binary
    unseen = np.zeros(len(synth), bool)
    pair_counts = {}
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            seen = set(zip(orig[a].astype(str), orig[b].astype(str)))
            bad = np.array([(x, z) not in seen for x, z in zip(synth[a].astype(str), synth[b].astype(str))])
            unseen |= bad
            if bad.any():
                pair_counts[f"{a}x{b}"] = int(bad.sum())
    checks["rows_with_unseen_category_pair"] = int(unseen.sum())
    checks["unseen_pair_breakdown"] = pair_counts
    # 4) domain rules (compare synthetic rate with the original training rate)
    rules = {
        "work_type=children & age>=18": lambda d: (d.work_type == "children") & (d.age >= 18),
        "ever_married=Yes & age<16": lambda d: (d.ever_married == "Yes") & (d.age < 16),
        "age<14 & employed(Private/Self-employed/Govt_job)": lambda d: (d.age < 14) & d.work_type.isin(["Private", "Self-employed", "Govt_job"]),
        "bmi_missing=1 but bmi != imputed median": lambda d: (d.bmi_missing == 1) & ((d.bmi - bmi_median).abs() > 1e-6),
        "bmi_missing=0 but bmi == imputed median": lambda d: (d.bmi_missing == 0) & ((d.bmi - bmi_median).abs() <= 1e-9),
    }
    checks["rules"] = {k: {"original_all_train": int(f(orig).sum()), "original_positives": int(f(pos).sum()),
                           "synthetic": int(f(synth).sum()), "synthetic_rate": float(f(synth).mean()) if len(synth) else None}
                       for k, f in rules.items()}
    checks["bmi_imputed_median"] = bmi_median
    return orig, synth, checks
