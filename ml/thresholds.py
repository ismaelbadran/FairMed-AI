"""Post-processing: decision thresholds (global / per gender / per age group).

NO model is retrained here. Everything works on saved validation scores.
Thresholds are chosen on VALIDATION only; the selection rule is pre-registered
(docs/DECISIONS.md D-28/D-29). Group-specific thresholds are an ACADEMIC
experiment, not a validated medical policy.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config as C
from .evaluation import compute_metrics
from .experiments import fbeta, gap_summary
from .fairness import fairness_report

GRID_GLOBAL = np.array(C.THRESHOLD_GRID_GLOBAL, float)
GRID_GROUP = np.array(C.THRESHOLD_GRID_GROUP, float)
_EPS = 1e-12


def age_to_group_alt(age) -> np.ndarray:
    """Map numeric ages to the 3 main groups (<60 / 60-74 / 75+)."""
    return pd.cut(pd.Series(np.asarray(age, float)), bins=C.AGE_BINS_ALT, labels=C.AGE_LABELS_ALT,
                  right=False).astype(str).to_numpy()


def _counts(scores, y, grid):
    s = np.asarray(scores, float)[:, None] >= np.asarray(grid)[None, :]
    pos = (np.asarray(y) == 1)[:, None]
    return (s & pos).sum(0).astype(float), (s & ~pos).sum(0).astype(float)


def _fbeta_counts(tp, fp, P, beta=C.SELECTION_BETA):
    fn = P - tp
    den = (1 + beta ** 2) * tp + beta ** 2 * fn + fp
    return np.where(den > 0, (1 + beta ** 2) * tp / np.where(den > 0, den, 1.0), 0.0)


# ------------------------------------------------------------------ policy object
@dataclass
class ThresholdPolicy:
    """Serializable decision rule: score >= threshold(group) => positive.

    kind: 'global' | 'gender' | 'age'. Groups without an entry (e.g. gender
    'Other', or any group judged unreliable on validation) use `default` (fallback)."""
    kind: str
    default: float
    thresholds: dict = field(default_factory=dict)
    status: str = "n/a"
    meta: dict = field(default_factory=dict)

    @property
    def attribute(self):
        return {"global": None, "gender": C.SENSITIVE_GENDER, "age": C.SENSITIVE_AGE_ALT}[self.kind]

    def threshold_for(self, group) -> float:
        return float(self.thresholds.get(str(group), self.default))

    def groups_of(self, df: pd.DataFrame):
        if self.kind == "gender":
            return df[C.SENSITIVE_GENDER].astype(str).to_numpy()
        if self.kind == "age":
            return age_to_group_alt(df["age"])
        return None

    def decide(self, scores, groups=None) -> np.ndarray:
        s = np.asarray(scores, float)
        if self.kind == "global" or groups is None:
            thr = np.full(len(s), float(self.default))
        else:
            thr = np.array([self.threshold_for(g) for g in groups], float)
        return (s >= thr).astype(int)

    def decide_df(self, scores, df: pd.DataFrame) -> np.ndarray:
        return self.decide(scores, self.groups_of(df))

    def to_dict(self) -> dict:
        return {"kind": self.kind, "attribute": self.attribute, "default": float(self.default),
                "thresholds": {str(k): float(v) for k, v in self.thresholds.items()}, "status": self.status,
                "fallback_rule": "groups without an entry (e.g. gender 'Other', unreliable or unseen groups) use `default`",
                "meta": self.meta}

    @staticmethod
    def from_dict(d: dict) -> "ThresholdPolicy":
        return ThresholdPolicy(d["kind"], float(d["default"]), {k: float(v) for k, v in d.get("thresholds", {}).items()},
                               d.get("status", "n/a"), d.get("meta", {}))


# ------------------------------------------------------------------ global threshold
def select_global_threshold(scores, y, grid=GRID_GLOBAL) -> float:
    """D-28: threshold maximising F2 on the given (validation) scores; ties -> higher threshold."""
    tp, fp = _counts(scores, y, grid)
    f2 = _fbeta_counts(tp, fp, float((np.asarray(y) == 1).sum()))
    best = np.flatnonzero(f2 >= f2.max() - _EPS)
    return float(grid[best[-1]])


def threshold_matching_tp(scores, y, target_tp: int, grid=GRID_GLOBAL) -> float | None:
    """Highest threshold that still detects at least `target_tp` positives (fewest false alarms)."""
    tp, _ = _counts(scores, y, grid)
    ok = np.flatnonzero(tp >= target_tp)
    return float(grid[ok[-1]]) if len(ok) else None


def sweep_global(scores, y, sens: pd.DataFrame, grid=GRID_GLOBAL) -> pd.DataFrame:
    """One row per threshold: performance + fairness + gate / requirement flags."""
    rows = []
    for t in grid:
        ev = evaluate_decisions(y, scores, (np.asarray(scores) >= t).astype(int), sens)
        o, g = ev["overall"], gap_summary(ev)
        fa, fg = ev["fairness"][C.SENSITIVE_AGE_ALT]["groups"], ev["fairness"][C.SENSITIVE_GENDER]["groups"]
        row = {"threshold": float(t), **{k: o[k] for k in ["tp", "fn", "fp", "tn", "recall", "precision", "fpr", "fnr", "f1", "f2",
                                                           "accuracy", "balanced_accuracy", "selection_rate"]}, **g}
        for grp, v in fa.items():
            row[f"recall_age_{grp}"], row[f"fpr_age_{grp}"] = v["recall"], v["fpr"]
        for grp, v in fg.items():
            row[f"recall_gender_{grp}"], row[f"fpr_gender_{grp}"] = v["recall"], v["fpr"]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ group thresholds (exhaustive search)
def pareto_front(x, y) -> np.ndarray:
    """Indices of non-dominated points when BOTH x and y are minimised."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.lexsort((y, x))
    ys = y[order]
    prev_min = np.concatenate([[np.inf], np.minimum.accumulate(ys)[:-1]])
    return order[ys < prev_min]


def search_group_thresholds(scores, y, groups, default_thr: float, grid=GRID_GROUP,
                            min_pos=C.MIN_POSITIVES_FOR_METRIC, min_size=C.MIN_GROUP_SIZE, keep_grid=False) -> dict:
    """D-29 exhaustive search of one threshold per RELIABLE group.

    Unreliable groups (positives < min_pos or n < min_size, or categories such as
    gender 'Other') are NOT searched: they use `default_thr` (fallback) and are
    excluded from gaps. Order of preference:
      1. candidates passing the operational gates (overall recall/FPR/precision, group FPR cap);
      2. among those, candidates meeting the fairness target (recall gap <=5pp AND min group recall >=50%)
         -> fewest false alarms (ties: higher F2);
      3. else the 'compromise': smallest recall gap among gate-passing candidates (ties: fewest FP);
      4. else status 'infeasible' -> everyone uses the default threshold.
    """
    s, y = np.asarray(scores, float), np.asarray(y).astype(int)
    g = np.asarray(groups).astype(str)
    names = sorted(set(g))
    P, N = float((y == 1).sum()), float((y == 0).sum())
    info = {g_: {"n": int((g == g_).sum()), "pos": int(((g == g_) & (y == 1)).sum()), "neg": int(((g == g_) & (y == 0)).sum())} for g_ in names}
    rel = [n for n in names if info[n]["pos"] >= min_pos and info[n]["n"] >= min_size and info[n]["neg"] >= min_size]
    unrel = [n for n in names if n not in rel]
    res = {"thresholds": {}, "default": float(default_thr), "reliable_groups": rel, "unreliable_groups": unrel, "group_counts": info}
    if len(rel) < 2:
        res.update(status="fallback_all", note="fewer than 2 reliable groups: group thresholds not estimable")
        return res
    R, T = len(rel), len(grid)
    tp_fix = fp_fix = 0.0
    for n in unrel:                                   # fallback groups use the default threshold
        m = g == n
        tp_fix += float(((s[m] >= default_thr) & (y[m] == 1)).sum()); fp_fix += float(((s[m] >= default_thr) & (y[m] == 0)).sum())
    tps, fps, recs, fprs = [], [], [], []
    for i, n in enumerate(rel):
        m = g == n
        tp, fp = _counts(s[m], y[m], grid)
        shp = [1] * R; shp[i] = T
        tps.append(tp.reshape(shp)); fps.append(fp.reshape(shp))
        recs.append((tp / info[n]["pos"]).reshape(shp)); fprs.append((fp / info[n]["neg"]).reshape(shp))
    tp_t = functools.reduce(np.add, tps) + tp_fix
    fp_t = functools.reduce(np.add, fps) + fp_fix
    gap = functools.reduce(np.maximum, recs) - functools.reduce(np.minimum, recs)
    min_rec = functools.reduce(np.minimum, recs)
    max_gfpr = functools.reduce(np.maximum, fprs)
    recall, fpr = tp_t / P, fp_t / N
    precision = np.where(tp_t + fp_t > 0, tp_t / np.maximum(tp_t + fp_t, 1), 0.0)
    f2 = _fbeta_counts(tp_t, fp_t, P)
    gates = (recall >= C.GATE_MIN_RECALL - _EPS) & (fpr <= C.GATE_MAX_FPR + _EPS) & (precision >= C.GATE_MIN_PRECISION - _EPS) \
        & (max_gfpr <= C.GATE_MAX_GROUP_FPR + _EPS)
    meets = (gap <= C.RECALL_GAP_TARGET + _EPS) & (min_rec >= C.MIN_USEFUL_RECALL - _EPS)
    res.update(n_candidates=int(gates.size), n_pass_gates=int(gates.sum()), n_meet_target=int((gates & meets).sum()),
               n_meet_target_ignoring_gates=int(meets.sum()))
    pick = None
    if (gates & meets).any():
        idx = np.flatnonzero((gates & meets).ravel())
        pick = idx[np.lexsort((-f2.ravel()[idx], fp_t.ravel()[idx]))[0]]; res["status"] = "meets_target"
    elif gates.any():
        idx = np.flatnonzero(gates.ravel())
        pick = idx[np.lexsort((fp_t.ravel()[idx], gap.ravel()[idx]))[0]]; res["status"] = "compromise"
    else:
        res["status"] = "infeasible"
        res["note"] = "no combination passes the operational gates; default threshold used for everyone"
    if pick is not None:
        ij = np.unravel_index(pick, gates.shape)
        res["thresholds"] = {n: float(grid[ij[i]]) for i, n in enumerate(rel)}
        res["selected"] = {"recall": float(recall.ravel()[pick]), "fpr": float(fpr.ravel()[pick]), "precision": float(precision.ravel()[pick]),
                           "f2": float(f2.ravel()[pick]), "tp": float(tp_t.ravel()[pick]), "fp": float(fp_t.ravel()[pick]),
                           "recall_gap": float(gap.ravel()[pick]), "min_group_recall": float(min_rec.ravel()[pick])}
    if keep_grid:
        res["_grid"] = {"gap": gap.ravel(), "fp": fp_t.ravel(), "fpr": fpr.ravel(), "recall": recall.ravel(), "f2": f2.ravel(),
                        "precision": precision.ravel(), "min_recall": min_rec.ravel(), "gates": gates.ravel(), "meets": meets.ravel(), "shape": gates.shape}
    return res


def fit_policy(kind: str, scores, y, df: pd.DataFrame, keep_grid=False):
    """Fit a ThresholdPolicy on (validation) scores. Returns (policy, search_result)."""
    default = select_global_threshold(scores, y)
    if kind == "global":
        return ThresholdPolicy("global", default, {}, "global_f2", {"rule": "max F2 on validation (D-28)"}), None
    pol = ThresholdPolicy(kind, default)
    groups = pol.groups_of(df)
    r = search_group_thresholds(scores, y, groups, default, keep_grid=keep_grid)
    pol.thresholds, pol.status = dict(r["thresholds"]), r["status"]
    pol.meta = {k: r[k] for k in r if k not in ("thresholds", "_grid", "default")}
    return pol, r


# ------------------------------------------------------------------ evaluation of decisions
def evaluate_decisions(y_true, scores, decisions, sens: pd.DataFrame) -> dict:
    y_true = np.asarray(y_true).astype(int)
    o = compute_metrics(y_true, decisions, scores)
    o["f2"] = fbeta(o["precision"], o["recall"])
    return {"overall": o, "fairness": fairness_report(y_true, decisions, sens.reset_index(drop=True), scores)}


def variant_record(label: str, model: str, policy: ThresholdPolicy, df: pd.DataFrame, scores, y, split: str = "validation") -> dict:
    """Full, website-ready record of one post-processing variant (decisions -> metrics)."""
    dec = policy.decide_df(scores, df)
    ev = evaluate_decisions(y, scores, dec, sens_frame(df))
    return {"label": label, "model": model, "dataset_split": split, "policy": policy.to_dict(), "evaluation": ev,
            "headline": gap_summary(ev), "n_flagged": int(dec.sum()), "flag_rate": float(dec.mean())}


def sens_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[[C.SENSITIVE_GENDER, C.SENSITIVE_AGE, C.SENSITIVE_AGE_ALT]].reset_index(drop=True)


# ------------------------------------------------------------------ cross-fitting (optimism of validation-selected thresholds)
def cross_fit(scores, y, df: pd.DataFrame, kind: str, sens: pd.DataFrame, n_splits=C.CROSSFIT_FOLDS,
              n_repeats=C.CROSSFIT_REPEATS, seed=C.RANDOM_STATE) -> dict:
    """Choose thresholds on (K-1)/K of validation, apply to the held-out part, pool
    out-of-fold decisions per repeat and evaluate. Estimates how much the
    in-sample numbers are optimistic (D-30)."""
    s, y = np.asarray(scores, float), np.asarray(y).astype(int)
    df = df.reset_index(drop=True); sens = sens.reset_index(drop=True)
    strat = pd.Series(y).astype(str) + "_" + df[C.SENSITIVE_AGE_ALT]
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    dec = np.zeros((n_repeats, len(s)), int)
    thr_log, status = {}, {}
    for i, (a, b) in enumerate(rskf.split(s, strat)):
        r = i // n_splits
        pol, _ = fit_policy(kind, s[a], y[a], df.iloc[a].reset_index(drop=True))
        dec[r, b] = pol.decide_df(s[b], df.iloc[b].reset_index(drop=True))
        status[pol.status] = status.get(pol.status, 0) + 1
        for g, t in pol.thresholds.items():
            thr_log.setdefault(g, []).append(t)
        thr_log.setdefault("_default", []).append(pol.default)
    recs = []
    for r in range(n_repeats):
        ev = evaluate_decisions(y, s, dec[r], sens)
        o, g = ev["overall"], gap_summary(ev)
        row = {k: o[k] for k in ["recall", "precision", "fpr", "f2", "tp", "fp"]}
        row.update({k: g[k] for k in ["gender_recall_gap", "age_recall_gap", "min_group_recall_gender", "min_group_recall_age"]})
        row["meets_gender"], row["meets_age"] = g["meets_target_gender"], g["meets_target_age"]
        for grp, v in ev["fairness"][C.SENSITIVE_AGE_ALT]["groups"].items():
            row[f"recall_age_{grp}"] = v["recall"]
        for grp, v in ev["fairness"][C.SENSITIVE_GENDER]["groups"].items():
            row[f"recall_gender_{grp}"] = v["recall"]
        recs.append(row)
    d = pd.DataFrame(recs).astype({"meets_gender": float, "meets_age": float}, errors="ignore")
    out = {"n_splits": n_splits, "n_repeats": n_repeats, "policy_status_counts": status,
           "mean": {c: float(d[c].astype(float).mean()) for c in d.columns},
           "std": {c: float(d[c].astype(float).std(ddof=1)) for c in d.columns},
           "thresholds_mean_sd": {g: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for g, v in thr_log.items()}}
    return out
