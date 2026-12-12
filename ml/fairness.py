"""Group metrics, fairness gaps and uncertainty (Wilson + stratified bootstrap).

Terminology (see docs/DECISIONS.md D-18): a *gap* here is a measured
performance difference between groups. It is NOT by itself proof of
algorithmic bias or discrimination.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .evaluation import compute_metrics


# ------------------------------------------------------------------ intervals
def wilson_ci(k: int, n: int, z: float = 1.96):
    """Wilson 95% interval for a proportion k/n (None if n == 0)."""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = 1.96):
    """Newcombe hybrid-score 95% interval for p1 - p2 (independent samples).
    Built from the two Wilson intervals; far better small-sample coverage than a
    percentile bootstrap of the difference. Returns (diff, low, high) or None."""
    a, b = wilson_ci(k1, n1, z), wilson_ci(k2, n2, z)
    if a is None or b is None:
        return None
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    low = d - np.sqrt((p1 - a[0]) ** 2 + (b[1] - p2) ** 2)
    high = d + np.sqrt((a[1] - p1) ** 2 + (p2 - b[0]) ** 2)
    return float(d), float(low), float(high)


# ------------------------------------------------------------------ group metrics
def group_metrics(y_true, y_pred, groups, y_score=None,
                  min_positives=C.MIN_POSITIVES_FOR_METRIC, min_size=C.MIN_GROUP_SIZE) -> dict:
    """Metrics per group with reliability flags and Wilson intervals.

      reliable_tpr  -> positives >= min_positives (recall/FNR)
      reliable_fpr  -> negatives >= min_size       (FPR/specificity)
      reliable_rate -> n >= min_size               (selection rate)
    Unsupported metrics are still computed (transparency) but are excluded from
    gaps and must not be presented as real numbers.
    """
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    groups = np.asarray(groups).astype(str)
    score = None if y_score is None else np.asarray(y_score)
    out = {}
    for g in sorted(set(groups)):
        m = groups == g
        res = compute_metrics(y_true[m], y_pred[m], None if score is None else score[m])
        res["reliable_tpr"] = bool(res["positives"] >= min_positives)
        res["reliable_fpr"] = bool(res["negatives"] >= min_size)
        res["reliable_rate"] = bool(res["n"] >= min_size)
        res["recall_ci"] = wilson_ci(res["tp"], res["positives"])
        res["fpr_ci"] = wilson_ci(res["fp"], res["negatives"])
        res["precision_ci"] = wilson_ci(res["tp"], res["tp"] + res["fp"])
        reasons = []
        if not res["reliable_tpr"]:
            reasons.append(f"only {res['positives']} positives (<{min_positives}): recall/FNR not reliable")
        if not res["reliable_rate"]:
            reasons.append(f"only {res['n']} records (<{min_size})")
        res["note"] = "; ".join(reasons)
        out[g] = res
    return out


def _gap(vals):
    vals = [v for v in vals if v is not None]
    return (max(vals) - min(vals)) if len(vals) >= 2 else None


def fairness_gaps(gm: dict) -> dict:
    """Gaps over groups for which the metric is supportable.

    `meets_recall_gap_target` is True only if the recall gap is <= 5 pp AND
    every reliable group's recall >= C.MIN_USEFUL_RECALL (our own engineering
    floor, D-14). Otherwise a model that misses nearly everyone in every group
    would 'pass': uniform failure is not fairness.
    """
    tpr = {g: m["recall"] for g, m in gm.items() if m["reliable_tpr"] and m["recall"] is not None}
    fpr = {g: m["fpr"] for g, m in gm.items() if m["reliable_fpr"] and m["fpr"] is not None}
    sel = {g: m["selection_rate"] for g, m in gm.items() if m["reliable_rate"] and m["selection_rate"] is not None}
    recall_gap, fpr_gap, dpd = _gap(tpr.values()), _gap(fpr.values()), _gap(sel.values())
    eo = max(recall_gap, fpr_gap) if recall_gap is not None and fpr_gap is not None else None
    di = None
    if len(sel) >= 2 and max(sel.values()) > 0:
        di = min(sel.values()) / max(sel.values())
    return {
        "groups_used_tpr": sorted(tpr), "groups_used_fpr": sorted(fpr), "groups_used_rate": sorted(sel),
        "groups_excluded_tpr": sorted(set(gm) - set(tpr)),
        "recall_gap": recall_gap,                 # = Equal Opportunity Difference
        "equal_opportunity_diff": recall_gap,
        "fnr_gap": recall_gap,                    # FNR = 1 - TPR: identical spread
        "fpr_gap": fpr_gap,
        "equalized_odds_diff": eo,                # max(TPR gap, FPR gap)
        "demographic_parity_diff": dpd,           # selection-rate gap
        "disparate_impact": di,                   # min/max selection rate (80% rule: >= 0.8)
        "min_group_recall": min(tpr.values()) if tpr else None,
        "meets_recall_gap_target": None if recall_gap is None else bool(
            recall_gap <= C.RECALL_GAP_TARGET and min(tpr.values()) >= C.MIN_USEFUL_RECALL),
    }


def fairness_report(y_true, y_pred, sensitive: pd.DataFrame, y_score=None) -> dict:
    """Report for every column of `sensitive`. Gender 'Other' (n=1) is dropped."""
    rep = {}
    for col in sensitive.columns:
        s = sensitive[col].astype(str).to_numpy()
        keep = np.ones(len(s), bool)
        if col == C.SENSITIVE_GENDER:
            keep = s != "Other"
        gm = group_metrics(np.asarray(y_true)[keep], np.asarray(y_pred)[keep], s[keep],
                           None if y_score is None else np.asarray(y_score)[keep])
        rep[col] = {"groups": gm, "gaps": fairness_gaps(gm)}
    return rep


# ------------------------------------------------------------------ bootstrap
_BOOT_METRICS = ["recall_gap", "fpr_gap", "equalized_odds_diff", "demographic_parity_diff",
                 "disparate_impact", "min_group_recall", "signed_recall_diff",
                 "overall_recall", "overall_fpr", "overall_precision", "overall_accuracy", "tp", "fp"]


def _iter_stats(tp, fn, fp, tn, n_pos, n_neg, order, rel_tpr, rel_fpr, rel_rate):
    """Metrics from per-group counts (dict group -> int)."""
    rec = {g: tp[g] / n_pos[g] for g in order if rel_tpr[g]}
    fpr = {g: fp[g] / n_neg[g] for g in order if rel_fpr[g]}
    sel = {g: (tp[g] + fp[g]) / (n_pos[g] + n_neg[g]) for g in order if rel_rate[g]}
    rg, fg, dg = _gap(rec.values()), _gap(fpr.values()), _gap(sel.values())
    tp_t, fp_t = sum(tp.values()), sum(fp.values())
    p_t, n_t = sum(n_pos.values()), sum(n_neg.values())
    out = {
        "recall_gap": rg, "fpr_gap": fg, "demographic_parity_diff": dg,
        "equalized_odds_diff": max(rg, fg) if rg is not None and fg is not None else None,
        "disparate_impact": (min(sel.values()) / max(sel.values())) if len(sel) >= 2 and max(sel.values()) > 0 else None,
        "min_group_recall": min(rec.values()) if rec else None,
        "signed_recall_diff": (rec[sorted(rec)[0]] - rec[sorted(rec)[1]]) if len(rec) == 2 else None,
        "overall_recall": tp_t / p_t if p_t else None,
        "overall_fpr": fp_t / n_t if n_t else None,
        "overall_precision": tp_t / (tp_t + fp_t) if (tp_t + fp_t) else None,
        "overall_accuracy": (tp_t + (n_t - fp_t)) / (p_t + n_t),
        "tp": float(tp_t), "fp": float(fp_t),
    }
    return out


def _summ(vals):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) < 20:
        return None
    return {"mean": float(v.mean()), "ci_low": float(np.percentile(v, 2.5)),
            "ci_high": float(np.percentile(v, 97.5)), "n_valid": int(len(v))}


def bootstrap_fairness(y_true, preds: dict, groups: dict, n_boot: int = 1000,
                       seed: int = C.RANDOM_STATE, reference: str | None = None,
                       min_positives=C.MIN_POSITIVES_FOR_METRIC, min_size=C.MIN_GROUP_SIZE) -> dict:
    """Stratified, paired bootstrap of validation-set sampling uncertainty.

    * Within every group positives and negatives are resampled separately, so
      each group keeps its exact number of positives/negatives (no group drops
      out and reliability flags are constant).
    * The SAME resampled indices are applied to every model in `preds`
      (paired), so differences between methods and `reference` are meaningful.
    * `signed_recall_diff` = recall(first group) - recall(second group) in
      sorted-name order, defined only for two reliable groups; unlike max-min it
      is not bounded at 0 / upward-biased, and its interval can include 0.
    * max-min gaps are upward-biased in small samples; read them with that in mind.
    Quantifies sampling uncertainty of the validation set only (not training
    randomness, nor the selection of ratio/threshold).

    Returns {attr: {model: {metric: summary}, "_delta_vs_ref": {model: {metric: summary}}}}.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true).astype(int)
    P = {k: np.asarray(v).astype(int) for k, v in preds.items()}
    result = {}
    for attr, g_arr in groups.items():
        g_arr = np.asarray(g_arr).astype(str)
        keep = np.ones(len(g_arr), bool)
        if attr == C.SENSITIVE_GENDER:
            keep = g_arr != "Other"
        order = sorted(set(g_arr[keep]))
        pos_idx = {g: np.where((g_arr == g) & keep & (y == 1))[0] for g in order}
        neg_idx = {g: np.where((g_arr == g) & keep & (y == 0))[0] for g in order}
        n_pos = {g: len(pos_idx[g]) for g in order}
        n_neg = {g: len(neg_idx[g]) for g in order}
        rel_tpr = {g: n_pos[g] >= min_positives for g in order}
        rel_fpr = {g: n_neg[g] >= min_size for g in order}
        rel_rate = {g: n_pos[g] + n_neg[g] >= min_size for g in order}
        store = {m: {k: [] for k in _BOOT_METRICS} for m in P}
        for _ in range(n_boot):
            bp = {g: rng.choice(pos_idx[g], n_pos[g], replace=True) if n_pos[g] else pos_idx[g] for g in order}
            bn = {g: rng.choice(neg_idx[g], n_neg[g], replace=True) if n_neg[g] else neg_idx[g] for g in order}
            for m, yp in P.items():
                tp = {g: int(yp[bp[g]].sum()) for g in order}
                fn = {g: n_pos[g] - tp[g] for g in order}
                fp = {g: int(yp[bn[g]].sum()) for g in order}
                tn = {g: n_neg[g] - fp[g] for g in order}
                st = _iter_stats(tp, fn, fp, tn, n_pos, n_neg, order, rel_tpr, rel_fpr, rel_rate)
                for k in _BOOT_METRICS:
                    store[m][k].append(st[k])
        res = {m: {k: _summ(v) for k, v in store[m].items()} for m in P}
        if reference is not None:
            res["_delta_vs_ref"] = {}
            for m in P:
                if m == reference:
                    continue
                res["_delta_vs_ref"][m] = {
                    k: _summ([None if (a is None or b is None) else a - b
                              for a, b in zip(store[m][k], store[reference][k])])
                    for k in ["recall_gap", "fpr_gap", "equalized_odds_diff", "demographic_parity_diff",
                              "overall_recall", "overall_fpr", "overall_precision", "tp", "fp"]}
        result[attr] = res
    return result
