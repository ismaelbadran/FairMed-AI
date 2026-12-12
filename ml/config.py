"""Central configuration for the FairMed AI research pipeline.

All notebooks, training scripts and the backend import constants from here so
that every experiment uses exactly the same settings.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
RAW_CSV = DATA_RAW / "healthcare-dataset-stroke-data.csv"

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42

# ---------------------------------------------------------------- split (60/20/20)
TRAIN_SIZE = 0.60
VAL_SIZE = 0.20
TEST_SIZE = 0.20

# ---------------------------------------------------------------- columns
TARGET = "stroke"
ID_COL = "id"
NUMERIC_FEATURES = ["age", "avg_glucose_level", "bmi"]
BINARY_FEATURES = ["hypertension", "heart_disease"]
CATEGORICAL_FEATURES = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
SENSITIVE_GENDER = "gender"
SENSITIVE_AGE = "age_group"

# ---------------------------------------------------------------- age groups
# Initial grouping required by the brief. The "<40" group holds only 8 positive
# cases in the whole dataset, which makes per-group recall statistically
# meaningless on a 20% test split (see docs/DECISIONS.md, decision D-02).
AGE_BINS = [0, 40, 60, 75, 200]
AGE_LABELS = ["<40", "40-59", "60-74", "75+"]
# Documented alternative grouping (decision D-02) used in the main fairness analysis.
SENSITIVE_AGE_ALT = "age_group_alt"
AGE_BINS_ALT = [0, 60, 75, 200]
AGE_LABELS_ALT = ["<60", "60-74", "75+"]

# Minimum number of *positive* cases in a group before a recall-type metric is
# reported. Below this the metric is shown as "undefined / insufficient data".
MIN_POSITIVES_FOR_METRIC = 10
# Minimum group size before any metric is reported.
MIN_GROUP_SIZE = 30

# ---------------------------------------------------------------- fairness goal
# Proposed engineering target (not a lecturer requirement): recall gap <= 5 pp.
RECALL_GAP_TARGET = 0.05

# Engineering requirement defined by US (not by the lecturer), fixed on 2026-12-11
# BEFORE running the mitigation experiments: a recall gap only counts as "met"
# if every reliable group also reaches this minimum recall. Rationale in
# docs/DECISIONS.md (D-14). Sensitivity to the floor is reported (0.3/0.5/0.7).
MIN_USEFUL_RECALL = 0.50
RECALL_FLOOR_SENSITIVITY = [0.30, 0.50, 0.70]

# Mitigation experiments: imbalance ratios (minority/majority after resampling).
# Selected on the VALIDATION set only, by the pre-registered rule in D-15.
SAMPLING_RATIOS = [0.10, 0.25, 0.50, 0.75, 1.00]
SELECTION_BETA = 2.0          # F-beta used to pick the ratio (recall-weighted)
DECISION_THRESHOLD = 0.5      # fixed threshold for phases 6-8

# ---------------------------------------------------------------- phase 9-10: frozen BEFORE running threshold experiments
# (docs/DECISIONS.md D-26..D-31). Operational "admissibility gates": a candidate
# that flags too much / finds too little is not a usable screening configuration.
# These are NOT fairness requirements (those stay unchanged: D-14, 5pp, 50%).
GATE_MIN_RECALL = 0.50          # overall recall >= 50%
GATE_MAX_FPR = 0.30             # overall FPR  <= 30% (<= ~3 in 10 healthy people flagged)
GATE_MIN_PRECISION = 0.10       # >= 2x the base rate (4.9%)
GATE_MAX_GROUP_FPR = 0.60       # no group may be flagged mostly-positive among its negatives
STABILITY_MAX_DROP = 0.15       # CV / cross-fit recall may not fall > 15pp below validation recall
CI_COVERAGE_MIN = 0.93          # an interval is called "verified" only if simulated coverage >= 93% (nominal 95%)

# Threshold grids (validation scores only).
THRESHOLD_GRID_GLOBAL = [round(0.005 * i, 3) for i in range(1, 200)]   # 0.005 .. 0.995
THRESHOLD_GRID_GROUP = [round(0.01 * i, 2) for i in range(1, 100)]      # 0.01 .. 0.99
CROSSFIT_FOLDS, CROSSFIT_REPEATS = 5, 5

SENSITIVE_LABELS_HE = {"gender": "מגדר", "age_group": "קבוצת גיל"}
