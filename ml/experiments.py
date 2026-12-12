"""Shared experiment infrastructure (loading, evaluation, saving, plots, CV)."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config as C
from .evaluation import compute_metrics, predict_with_threshold
from .fairness import fairness_report, group_metrics
from .preprocessing import load_raw, model_input, split_data

SENS = [C.SENSITIVE_GENDER, C.SENSITIVE_AGE, C.SENSITIVE_AGE_ALT]
PRED_DIR = C.RESULTS_DIR / "predictions"
PAL = {"blue": "#2563EB", "teal": "#14B8A6", "red": "#DC2626", "amber": "#F59E0B", "navy": "#0F172A", "green": "#16A34A"}
METHOD_COLORS = {"baseline": "#64748B", "oversampling": "#2563EB", "smotenc": "#14B8A6",
                 "class_weighting": "#F59E0B", "threshold": "#DC2626"}


# ------------------------------------------------------------------ data
def load_splits():
    """Load the approved split from data/processed and verify it equals the
    deterministic split (the split must never change, D-19). Test is NOT returned."""
    tr = pd.read_csv(C.DATA_PROCESSED / "train.csv")
    va = pd.read_csv(C.DATA_PROCESSED / "val.csv")
    ref_tr, ref_va, _ = split_data(load_raw())
    if set(tr[C.ID_COL]) != set(ref_tr[C.ID_COL]) or set(va[C.ID_COL]) != set(ref_va[C.ID_COL]):
        raise AssertionError("Saved split differs from the approved deterministic split")
    return tr, va


# ------------------------------------------------------------------ evaluation
def clean(o):
    """Make nested results JSON-serialisable."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def fbeta(precision, recall, beta=C.SELECTION_BETA):
    """F-beta for model selection; undefined precision (no positive predictions) -> 0."""
    if not precision or not recall:
        return 0.0
    return (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)


def evaluate_scores(y_true, scores, sens: pd.DataFrame, thr: float = C.DECISION_THRESHOLD) -> dict:
    y_pred = predict_with_threshold(scores, thr)
    overall = compute_metrics(y_true, y_pred, scores)
    overall["f2"] = fbeta(overall["precision"], overall["recall"])
    return {"threshold": thr, "overall": overall,
            "fairness": fairness_report(y_true, y_pred, sens.reset_index(drop=True), scores)}


def gap_summary(ev: dict) -> dict:
    """Flat headline numbers used in comparison tables."""
    f = ev["fairness"]
    g, a, a4 = f[C.SENSITIVE_GENDER]["gaps"], f[C.SENSITIVE_AGE_ALT]["gaps"], f[C.SENSITIVE_AGE]["gaps"]
    return {
        "gender_recall_gap": g["recall_gap"], "age_recall_gap": a["recall_gap"],
        "age4_recall_gap": a4["recall_gap"],
        "eq_odds_gender": g["equalized_odds_diff"], "eq_odds_age": a["equalized_odds_diff"],
        "dp_diff_gender": g["demographic_parity_diff"], "dp_diff_age": a["demographic_parity_diff"],
        "disp_impact_gender": g["disparate_impact"], "disp_impact_age": a["disparate_impact"],
        "min_group_recall_gender": g["min_group_recall"], "min_group_recall_age": a["min_group_recall"],
        "meets_target_gender": g["meets_recall_gap_target"], "meets_target_age": a["meets_recall_gap_target"],
    }


def sens_of(df: pd.DataFrame) -> pd.DataFrame:
    return df[SENS].reset_index(drop=True)


# ------------------------------------------------------------------ persistence
def save_predictions(name: str, df: pd.DataFrame, scores, split: str = "val") -> Path:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = df[[C.ID_COL, C.TARGET] + SENS + ["age"]].copy().reset_index(drop=True)
    out["score"] = np.asarray(scores)
    p = PRED_DIR / f"{split}_{name}.csv"
    out.to_csv(p, index=False)
    return p


def load_predictions(name: str, split: str = "val") -> pd.DataFrame:
    return pd.read_csv(PRED_DIR / f"{split}_{name}.csv")


def save_experiment(name: str, payload: dict) -> Path:
    p = C.RESULTS_DIR / f"exp_{name}.json"
    p.write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_experiment(name: str) -> dict:
    return json.loads((C.RESULTS_DIR / f"exp_{name}.json").read_text(encoding="utf-8"))


def ensure_baseline(val: pd.DataFrame) -> dict:
    """Re-evaluate the saved Baseline model in the common experiment format."""
    model = joblib.load(C.MODELS_DIR / "baseline_logreg.joblib")
    scores = model.predict_proba(model_input(val))[:, 1]
    ev = evaluate_scores(val[C.TARGET].to_numpy(), scores, sens_of(val))
    save_predictions("baseline", val, scores)
    payload = {"name": "baseline", "type": "Baseline", "method": "Logistic Regression, no balancing",
               "params": {"threshold": C.DECISION_THRESHOLD}, "evaluation": ev, "model_file": "models/baseline_logreg.joblib"}
    save_experiment("baseline", payload)
    return payload


# ------------------------------------------------------------------ repeated CV (train only)
def cv_stability(build_fn, train: pd.DataFrame, n_splits=5, n_repeats=5, thr=C.DECISION_THRESHOLD) -> dict:
    """Repeated stratified CV on the TRAINING split only (validation untouched).
    Returns mean/std of overall and per-group metrics across folds."""
    strat = train[C.TARGET].astype(str) + "_" + train[C.SENSITIVE_AGE]
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=C.RANDOM_STATE)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, (a, b) in enumerate(rskf.split(train, strat)):
            m = build_fn().fit(model_input(train.iloc[a]), train[C.TARGET].iloc[a])
            s = m.predict_proba(model_input(train.iloc[b]))[:, 1]
            yt = train[C.TARGET].iloc[b].to_numpy(); yp = predict_with_threshold(s, thr)
            o = compute_metrics(yt, yp, s)
            rows.append({"fold": i, "scope": "overall", "group": "all", "recall": o["recall"], "precision": o["precision"],
                         "fpr": o["fpr"], "roc_auc": o["roc_auc"], "pr_auc": o["pr_auc"], "accuracy": o["accuracy"]})
            for col in (C.SENSITIVE_GENDER, C.SENSITIVE_AGE_ALT):
                gv = train[col].iloc[b].to_numpy()
                for g, gm in group_metrics(yt, yp, gv, s, min_positives=3).items():
                    if g != "Other":
                        rows.append({"fold": i, "scope": col, "group": g, "recall": gm["recall"], "precision": gm["precision"],
                                     "fpr": gm["fpr"], "roc_auc": gm["roc_auc"], "pr_auc": gm["pr_auc"], "accuracy": gm["accuracy"]})
    df = pd.DataFrame(rows)
    summ = df.groupby(["scope", "group"])[["recall", "precision", "fpr", "roc_auc", "pr_auc", "accuracy"]].agg(["mean", "std"])
    out = {}
    for (scope, group), r in summ.iterrows():
        out[f"{scope}|{group}"] = {m: {"mean": float(r[(m, "mean")]), "std": float(r[(m, "std")])}
                                   for m in ["recall", "precision", "fpr", "roc_auc", "pr_auc", "accuracy"]}
    return {"n_folds": int(df.fold.nunique()), "summary": out}


# ------------------------------------------------------------------ plots
def plot_confusion(ax, m: dict, title: str, cmap="Blues"):
    sns.heatmap([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], annot=True, fmt="d", cmap=cmap, cbar=False, ax=ax,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"])
    ax.set_title(title, fontsize=10)


def plot_group_bars(ax, reports: dict, attr: str, metric: str = "recall", colors=None):
    """Grouped bars with Wilson CIs. Groups whose metric is unreliable are skipped."""
    first = next(iter(reports.values()))[attr]["groups"]
    key = "reliable_tpr" if metric == "recall" else "reliable_fpr"
    groups = [g for g in first if first[g][key]]
    w = 0.8 / len(reports)
    for i, (name, rep) in enumerate(reports.items()):
        vals, lo, hi = [], [], []
        for g in groups:
            v = rep[attr]["groups"][g]
            ci = v[f"{metric}_ci"]
            vals.append(v[metric] or 0)
            lo.append(max(0.0, (v[metric] or 0) - (ci[0] if ci else 0))); hi.append(max(0.0, (ci[1] if ci else 0) - (v[metric] or 0)))
        x = np.arange(len(groups)) + i * w - 0.4 + w / 2
        ax.bar(x, vals, w, yerr=[lo, hi], capsize=3, label=name, color=(colors or {}).get(name, None))
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(groups)
    ax.set_ylabel(metric.upper()); ax.set_ylim(0, 1.05)
    ax.set_title(f"{metric} by {attr} (95% Wilson CI)", fontsize=10); ax.legend(fontsize=8)


# ------------------------------------------------------------------ tables / search helpers
def _ci(c):
    return "" if c is None else f" [{c[0]:.0%}-{c[1]:.0%}]"


def group_table(rep_attr: dict) -> pd.DataFrame:
    """Readable per-group table (counts + metrics with Wilson CIs). Unreliable
    metrics are shown as n/a, never as 0."""
    rows = {}
    for g, v in rep_attr["groups"].items():
        rows[g] = {
            "n": v["n"], "positives": v["positives"], "TP": v["tp"], "FN": v["fn"], "FP": v["fp"],
            "Recall [95% CI]": f"{v['recall']:.1%}{_ci(v['recall_ci'])}" if v["reliable_tpr"] and v["recall"] is not None else f"n/a (<{C.MIN_POSITIVES_FOR_METRIC} positives)",
            "Precision [95% CI]": "undefined" if v["precision"] is None else f"{v['precision']:.1%}{_ci(v['precision_ci'])}",
            "FPR [95% CI]": f"{v['fpr']:.1%}{_ci(v['fpr_ci'])}" if v["reliable_fpr"] and v["fpr"] is not None else "n/a",
            "Selection rate": f"{v['selection_rate']:.1%}" if v["reliable_rate"] and v["selection_rate"] is not None else "n/a",
            "ROC-AUC": f"{v['roc_auc']:.3f}" if v["reliable_tpr"] and v["roc_auc"] is not None else "n/a",
        }
    return pd.DataFrame(rows).T


def representation(before: pd.DataFrame, after: pd.DataFrame, cols=SENS) -> pd.DataFrame:
    """Representation of sensitive groups before/after resampling (training data)."""
    rows = []
    for col in cols:
        for g in sorted(set(before[col].astype(str)) | set(after[col].astype(str))):
            b, a = before[before[col].astype(str) == g], after[after[col].astype(str) == g]
            bp, ap = int((b[C.TARGET] == 1).sum()), int((a[C.TARGET] == 1).sum())
            rows.append({
                "attribute": col, "group": g, "n_before": len(b), "n_after": len(a),
                "share_all_before_%": round(100 * len(b) / len(before), 1), "share_all_after_%": round(100 * len(a) / len(after), 1),
                "positives_before": bp, "positives_after": ap,
                "share_of_positives_before_%": round(100 * bp / (before[C.TARGET] == 1).sum(), 1),
                "share_of_positives_after_%": round(100 * ap / (after[C.TARGET] == 1).sum(), 1),
                "pos_rate_before_%": round(100 * bp / len(b), 2) if len(b) else None,
                "pos_rate_after_%": round(100 * ap / len(a), 2) if len(a) else None,
            })
    return pd.DataFrame(rows)


def ratio_search(builder, train: pd.DataFrame, val: pd.DataFrame, ratios=C.SAMPLING_RATIOS):
    """Fit one model per ratio on TRAIN, evaluate on VALIDATION at the fixed
    threshold. Returns (rows, scores_by_ratio, models_by_ratio)."""
    X, y = model_input(train), train[C.TARGET]
    Xv, yv, sens = model_input(val), val[C.TARGET].to_numpy(), sens_of(val)
    n_neg = int((y == 0).sum())
    rows, scores, models = [], {}, {}
    for r in ratios:
        m = builder(r).fit(X, y)
        s = m.predict_proba(Xv)[:, 1]
        ev = evaluate_scores(yv, s, sens)
        o = ev["overall"]
        rows.append({"ratio": r, "n_pos_train_after": int(round(r * n_neg)), "predicted_pos": o["tp"] + o["fp"],
                     "tp": o["tp"], "fp": o["fp"], "fn": o["fn"], "recall": o["recall"], "precision": o["precision"],
                     "fpr": o["fpr"], "f2": o["f2"], "balanced_accuracy": o["balanced_accuracy"], "accuracy": o["accuracy"],
                     "roc_auc": o["roc_auc"], "pr_auc": o["pr_auc"], **gap_summary(ev)})
        scores[r], models[r] = s, m
    return rows, scores, models


def select_ratio(rows: list) -> float:
    """Pre-registered rule D-15: max validation F2; ties -> the smaller ratio."""
    return max(rows, key=lambda d: (round(d["f2"], 12), -d["ratio"]))["ratio"]


def train_vs_val(model, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Overfitting check: metrics on the ORIGINAL (non-resampled) training rows vs validation."""
    out = {}
    for nm, d in (("train_original", train), ("validation", val)):
        s = model.predict_proba(model_input(d))[:, 1]
        m = compute_metrics(d[C.TARGET], predict_with_threshold(s, C.DECISION_THRESHOLD), s)
        out[nm] = {k: m[k] for k in ("recall", "precision", "fpr", "roc_auc", "pr_auc", "accuracy")}
    return out


def delta_table(boot: dict, name: str) -> pd.DataFrame:
    """Paired-bootstrap differences (method - baseline) with 95% intervals."""
    def row(label, s, pct=True):
        if s is None:
            return {"metric": label, "delta vs baseline": "undefined", "95% CI": "", "CI excludes 0": ""}
        f = (lambda v: f"{v:+.1%}") if pct else (lambda v: f"{v:+.1f}")
        return {"metric": label, "delta vs baseline": f(s["mean"]), "95% CI": f"[{f(s['ci_low'])}, {f(s['ci_high'])}]",
                "CI excludes 0": "yes" if (s["ci_low"] > 0 or s["ci_high"] < 0) else "no"}
    rows = []
    d = boot["overall"]["_delta_vs_ref"][name]
    for k, lab, pct in [("overall_recall", "Recall", True), ("overall_fpr", "FPR", True), ("overall_precision", "Precision", True),
                        ("tp", "Extra strokes detected (TP)", False), ("fp", "Extra false alarms (FP)", False)]:
        rows.append(row(lab, d[k], pct))
    for attr in (C.SENSITIVE_GENDER, C.SENSITIVE_AGE_ALT):
        da = boot[attr]["_delta_vs_ref"][name]
        for k, lab in [("recall_gap", "Recall gap"), ("fpr_gap", "FPR gap"),
                       ("equalized_odds_diff", "Equalized-odds diff"), ("demographic_parity_diff", "Demographic-parity diff")]:
            rows.append(row(f"{lab} [{attr}]", da[k]))
    return pd.DataFrame(rows)


def boot_groups(df: pd.DataFrame) -> dict:
    g = {a: df[a].to_numpy() for a in SENS}
    g["overall"] = np.array(["all"] * len(df))
    return g
