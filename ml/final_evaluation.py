"""One-time, frozen evaluation on the TEST set (D-33).

This is the ONLY module allowed to read data/processed/test.csv. It refuses to run
unless results/frozen_decisions.json exists and every hash in it still matches the
files on disk (models, threshold policies, selection config). It never tunes anything,
never refits, and never changes the winner. The result is written once; if it already
exists it is returned as-is (no repeated peeking).
"""
from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .experiments import boot_groups, clean, gap_summary
from .fairness import bootstrap_fairness, newcombe_diff_ci
from .preprocessing import add_age_group, model_input
from .thresholds import ThresholdPolicy, evaluate_decisions, sens_frame

FROZEN = C.RESULTS_DIR / "frozen_decisions.json"
TEST_OUT = C.RESULTS_DIR / "test_evaluation.json"


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def config_snapshot() -> dict:
    keys = ["RANDOM_STATE", "DECISION_THRESHOLD", "RECALL_GAP_TARGET", "MIN_USEFUL_RECALL", "MIN_POSITIVES_FOR_METRIC", "MIN_GROUP_SIZE", "GATE_MIN_RECALL",
            "GATE_MAX_FPR", "GATE_MIN_PRECISION", "GATE_MAX_GROUP_FPR", "STABILITY_MAX_DROP", "SELECTION_BETA"]
    return {k: getattr(C, k) for k in keys}


def freeze(approaches: dict, winner: str, extra: dict) -> dict:
    """approaches: name -> {"model_file": rel path, "policy": ThresholdPolicy dict or None}. Writes the frozen record."""
    rec = {"frozen_before_test": True, "approaches": {}, "winner": winner, "config": config_snapshot(),
           "raw_csv_sha256": sha256(C.RAW_CSV), "val_predictions_sha256": {}, **extra}
    for n, a in approaches.items():
        rec["approaches"][n] = {"model_file": a["model_file"], "model_sha256": sha256(C.ROOT / a["model_file"]),
                                "policy": a["policy"], "policy_sha256": hashlib.sha256(json.dumps(a["policy"], sort_keys=True).encode()).hexdigest()}
    FROZEN.write_text(json.dumps(clean(rec), indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def verify_frozen() -> dict:
    if not FROZEN.exists():
        raise RuntimeError("results/frozen_decisions.json missing: freeze the model, thresholds and evaluation rules BEFORE touching the test set")
    rec = json.loads(FROZEN.read_text(encoding="utf-8"))
    for n, a in rec["approaches"].items():
        if sha256(C.ROOT / a["model_file"]) != a["model_sha256"]:
            raise RuntimeError(f"model file changed after freezing: {a['model_file']}")
        if hashlib.sha256(json.dumps(a["policy"], sort_keys=True).encode()).hexdigest() != a["policy_sha256"]:
            raise RuntimeError(f"threshold policy changed after freezing: {n}")
    if rec["config"] != json.loads(json.dumps(config_snapshot())):
        raise RuntimeError("evaluation configuration changed after freezing")
    if rec["raw_csv_sha256"].upper() != sha256(C.RAW_CSV).upper():
        raise RuntimeError("dataset changed after freezing")
    return rec


def _load_test() -> pd.DataFrame:
    df = pd.read_csv(C.DATA_PROCESSED / "test.csv")
    return df if "age_group_alt" in df else add_age_group(df)


def run_final_test(force: bool = False) -> dict:
    """Evaluate the frozen approaches on test once. Returns the saved result if it already exists."""
    if TEST_OUT.exists() and not force:
        return json.loads(TEST_OUT.read_text(encoding="utf-8"))
    frozen = verify_frozen()
    test = _load_test()
    y = test[C.TARGET].to_numpy(); sens = sens_frame(test)
    res = {"dataset_split": "test", "n": int(len(y)), "positives": int(y.sum()), "frozen_file": "results/frozen_decisions.json",
           "protocol": "evaluated once after freezing; no tuning, no refit, winner not changed retroactively (D-33)",
           "metric_docs": "recall=TP/(TP+FN); fpr=FP/(FP+TN); f2=F-beta(2); gaps=max-min across reliable groups; scores are NOT calibrated probabilities",
           "approaches": {}}
    decisions = {}
    for name, a in frozen["approaches"].items():
        model = joblib.load(C.ROOT / a["model_file"])
        s = model.predict_proba(model_input(test))[:, 1]
        pol = ThresholdPolicy.from_dict(a["policy"]) if a["policy"] and a["policy"].get("kind") else None
        if pol is None:
            thr = float(a["policy"]["threshold"]) if a["policy"] else C.DECISION_THRESHOLD
            d = (s >= thr).astype(int); pol_d = {"kind": "fixed", "threshold": thr}
        else:
            d = pol.decide_df(s, test); pol_d = pol.to_dict()
        ev = evaluate_decisions(y, s, d, sens)
        decisions[name] = d
        g = ev["fairness"][C.SENSITIVE_GENDER]["groups"]
        nd = None
        if {"Female", "Male"} <= set(g) and all(g[k]["positives"] > 0 for k in ("Female", "Male")):
            F, M = g["Female"], g["Male"]
            nd = newcombe_diff_ci(int(round(F["recall"] * F["positives"])), F["positives"], int(round(M["recall"] * M["positives"])), M["positives"]) \
                if F["recall"] is not None and M["recall"] is not None else None
        res["approaches"][name] = {"model_file": a["model_file"], "policy": pol_d, "dataset_split": "test", "evaluation": ev, "headline": gap_summary(ev),
                                   "n_flagged": int(d.sum()), "flag_rate": float(d.mean()),
                                   "gender_recall_diff_female_minus_male_newcombe": None if nd is None else {"diff": nd[0], "ci_low": nd[1], "ci_high": nd[2], "interval": "Newcombe 95%, coverage checked in ci_coverage.json"}}
    res["bootstrap_paired_vs_baseline"] = bootstrap_fairness(y, decisions, boot_groups(test), n_boot=1000, reference="baseline")
    res["bootstrap_note"] = "stratified paired bootstrap of TEST sampling uncertainty only; approximate (see results/ci_coverage.json); max-min gap intervals are not verified"
    TEST_OUT.write_text(json.dumps(clean(res), indent=2, ensure_ascii=False), encoding="utf-8")
    return res
