"""Nested cross-validation on ALL 5,110 rows (docs/DECISIONS.md D-50). Written/frozen before the first run.

Outer 5x3 stratified CV. In every outer fold: inner-OOF scores on the outer-train part -> thresholds chosen on those scores only ->
model fitted on the outer-train part -> thresholds applied to the unseen outer fold. Pooled out-of-fold decisions are evaluated per repeat.
No row is used both for choosing a threshold and for evaluating it."""
from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

from . import config as C
from . import experiments as E
from . import mitigation as M
from . import thresholds as T
from .lecturer_update import WEIGHTS
from .preprocessing import model_input

OUT = C.RESULTS_DIR / "lecturer_update"
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
GRID_AGE = np.round(np.arange(0.02, 1.0, 0.02), 2)
STRICT = {"accuracy": 0.85, "recall": 0.50, "gender_gap": 0.05, "min_group_recall": 0.50}      # the requirements themselves (D-50)
MARGIN = {"accuracy": 0.86, "recall": 0.55, "gender_gap": 0.04, "min_group_recall": 0.55}      # used only when FITTING thresholds (D-50)
AGE_GROUPS = ["<60", "60-74", "75+"]


def load_all() -> pd.DataFrame:
    parts = [pd.read_csv(C.DATA_PROCESSED / f"{s}.csv") for s in ("train", "val", "test")]
    d = pd.concat(parts, ignore_index=True).sort_values(C.ID_COL).reset_index(drop=True)
    assert len(d) == 5110 and int(d[C.TARGET].sum()) == 249
    return d


def _f2(tp, fp, P):
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = tp / P
    return np.where(tp > 0, 5 * prec * rec / np.maximum(4 * prec + rec, 1e-12), 0.0)


def _counts(s, y, grid):
    pos = s[y == 1][:, None] >= grid[None, :]; neg = s[y == 0][:, None] >= grid[None, :]
    return pos.sum(0).astype(float), neg.sum(0).astype(float), int((y == 1).sum()), int((y == 0).sum())


def fit_global(s, y, m=MARGIN):
    tp, fp, P, Nn = _counts(s, y, GRID); N = P + Nn
    acc, rec = (tp + Nn - fp) / N, tp / P
    f2 = _f2(tp, fp, P); ok = (acc >= m["accuracy"]) & (rec >= m["recall"])
    fb = not ok.any()
    i = int(np.argmax(f2 if fb else np.where(ok, f2, -1)))
    return float(GRID[i]), fb


def fit_gender(s, y, g, m=MARGIN):
    """(thr_Female, thr_Male) maximising F2 under the margin constraints; None if infeasible."""
    tF, fF, pF, nF = _counts(s[g == "Female"], y[g == "Female"], GRID); tM, fM, pM, nM = _counts(s[g == "Male"], y[g == "Male"], GRID)
    TP = tF[:, None] + tM[None, :]; FP = fF[:, None] + fM[None, :]; P = pF + pM; N = P + nF + nM
    acc, rec = (TP + (nF + nM) - FP) / N, TP / P
    rF = (tF / pF)[:, None] + 0 * TP; rM = (tM / pM)[None, :] + 0 * TP
    ok = (acc >= m["accuracy"]) & (rec >= m["recall"]) & (np.abs(rF - rM) <= m["gender_gap"]) & (np.minimum(rF, rM) >= m["min_group_recall"])
    if not ok.any():
        return None
    i, j = np.unravel_index(np.argmax(np.where(ok, _f2(TP, FP, P), -1)), TP.shape)
    return float(GRID[i]), float(GRID[j])


def fit_age(s, y, a, m=MARGIN):
    """Trade-off search (for information): maximise ACCURACY subject to age-group recall gap <= 0.04, min group recall >= 0.55, overall recall >= 0.5."""
    cs = [_counts(s[a == k], y[a == k], GRID_AGE) for k in AGE_GROUPS]
    P = sum(c[2] for c in cs); Nn = sum(c[3] for c in cs); N = P + Nn
    TP = cs[0][0][:, None, None] + cs[1][0][None, :, None] + cs[2][0][None, None, :]
    FP = cs[0][1][:, None, None] + cs[1][1][None, :, None] + cs[2][1][None, None, :]
    r = [cs[0][0][:, None, None] / cs[0][2] + 0 * TP, cs[1][0][None, :, None] / cs[1][2] + 0 * TP, cs[2][0][None, None, :] / cs[2][2] + 0 * TP]
    gap = np.maximum(np.maximum(r[0], r[1]), r[2]) - np.minimum(np.minimum(r[0], r[1]), r[2]); mn = np.minimum(np.minimum(r[0], r[1]), r[2])
    acc = (TP + Nn - FP) / N
    ok = (gap <= m["gender_gap"]) & (mn >= m["min_group_recall"]) & (TP / P >= C.GATE_MIN_RECALL)
    if not ok.any():
        return None
    i, j, k = np.unravel_index(np.argmax(np.where(ok, acc, -1)), TP.shape)
    return float(GRID_AGE[i]), float(GRID_AGE[j]), float(GRID_AGE[k])


def _decide(rule, s_out, thr, g, a):
    if rule == "global":
        return (s_out >= thr).astype(int)
    if rule == "gender":
        t = np.where(g == "Female", thr[0], thr[1]); return (s_out >= t).astype(int)
    t = np.select([a == "<60", a == "60-74"], [thr[0], thr[1]], default=thr[2]); return (s_out >= t).astype(int)


def _fit_rule(rule, s, y, g, a):
    if rule == "global":
        t, fb = fit_global(s, y); return t, fb
    if rule == "gender":
        r = fit_gender(s, y, g)
        if r is None:
            return (fit_global(s, y)[0],) * 2, True
        return r, False
    r = fit_age(s, y, a)
    if r is None:
        return (fit_global(s, y)[0],) * 3, True
    return r, False


def _metrics(ev):
    o, h = ev["overall"], E.gap_summary(ev)
    ga = ev["fairness"][C.SENSITIVE_AGE_ALT]["groups"]; gg = ev["fairness"][C.SENSITIVE_GENDER]["groups"]
    d = {k: o[k] for k in ["tp", "fn", "fp", "tn", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f2", "fpr", "fnr"]}
    d.update({k: h[k] for k in ["gender_recall_gap", "age_recall_gap", "min_group_recall_gender", "min_group_recall_age", "eq_odds_gender", "dp_diff_gender", "disp_impact_gender"]})
    d.update({f"recall_{k}": v["recall"] for k, v in gg.items() if k in ("Female", "Male")}); d.update({f"recall_age_{k}": v["recall"] for k, v in ga.items()})
    return d


def nested_cv(n_splits=5, n_repeats=3, seed=C.RANDOM_STATE) -> dict:
    D = load_all(); X, y = model_input(D), D[C.TARGET].to_numpy(); g = D["gender"].astype(str).to_numpy(); a = D[C.SENSITIVE_AGE_ALT].astype(str).to_numpy()
    sens = T.sens_frame(D); N = len(y)
    strat = pd.Series(y).astype(str) + "_" + D[C.SENSITIVE_AGE_ALT]
    splits = list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X, strat))
    rules = ["global", "gender", "age"]
    oof = {(w, r): np.zeros((n_repeats, N), int) for w, _ in WEIGHTS for r in rules}
    s_out = {w: np.zeros((n_repeats, N)) for w, _ in WEIGHTS}; fallbacks = {(w, r): 0 for w, _ in WEIGHTS for r in rules}
    thr_log = {(w, r): [] for w, _ in WEIGHTS for r in rules}
    for i, (a_idx, b_idx) in enumerate(splits):
        rep = i // n_splits
        for w, cw in WEIGHTS:
            mk = lambda: M.class_weight_pipeline(cw)
            inner = cross_val_predict(mk(), X.iloc[a_idx], y[a_idx], cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
            sc = mk().fit(X.iloc[a_idx], y[a_idx]).predict_proba(X.iloc[b_idx])[:, 1]
            s_out[w][rep, b_idx] = sc
            for r in rules:
                thr, fb = _fit_rule(r, inner, y[a_idx], g[a_idx], a[a_idx])
                fallbacks[(w, r)] += int(fb); thr_log[(w, r)].append(thr)
                oof[(w, r)][rep, b_idx] = _decide(r, sc, thr, g[b_idx], a[b_idx])
    rows = []
    for w, _ in WEIGHTS:
        for r in rules:
            per = [_metrics(T.evaluate_decisions(y, s_out[w][k], oof[(w, r)][k], sens)) for k in range(n_repeats)]
            mean = {c: float(np.mean([p[c] for p in per])) for c in per[0] if all(p[c] is not None for p in per)}
            passes = [bool(p["accuracy"] >= STRICT["accuracy"] and p["recall"] >= STRICT["recall"] and p["gender_recall_gap"] <= STRICT["gender_gap"] + 1e-12
                           and p["min_group_recall_gender"] >= STRICT["min_group_recall"]) for p in per]
            rows.append({"weight": w, "rule": r, "id": f"cw_{w}|{r}", "mean": mean, "per_repeat": per, "passes_requirements_each_repeat": passes,
                         "passes_all_repeats": all(passes), "fallback_folds": fallbacks[(w, r)], "n_folds": len(splits),
                         "thresholds_mean": [float(np.mean([t if np.isscalar(t) else t[j] for t in thr_log[(w, r)]])) for j in range(1 if r == "global" else (2 if r == "gender" else 3))]})
    elig = [r for r in rows if r["rule"] in ("global", "gender") and r["passes_all_repeats"]]
    elig.sort(key=lambda r: (-r["mean"]["f2"], r["mean"]["fpr"]))
    res = {"rule": "D-50", "n": int(N), "positives": int(y.sum()), "n_splits": n_splits, "n_repeats": n_repeats, "strict_requirements": STRICT, "fit_margins": MARGIN,
           "candidates": rows, "eligible_ranked": [r["id"] for r in elig], "winner": elig[0]["id"] if elig else None,
           "note": "all 5,110 rows evaluated out-of-fold; thresholds chosen on inner-OOF scores only; Test split of the first study is part of the data (it is not an independent holdout here)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nested_cv.json").write_text(json.dumps(E.clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def fit_final(winner_id: str) -> dict:
    """Final deployable model: winner fitted on ALL data; thresholds from averaged inner-OOF scores (3 seeds x 5 folds) on all data."""
    w, rule = winner_id[3:].split("|"); assert rule == "gender"
    cw = dict(WEIGHTS)[w]
    D = load_all(); X, y = model_input(D), D[C.TARGET].to_numpy(); g = D["gender"].astype(str).to_numpy()
    s = np.mean([cross_val_predict(M.class_weight_pipeline(cw), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=sd), method="predict_proba")[:, 1] for sd in (42, 43, 44)], axis=0)
    thr = fit_gender(s, y, g)
    fb = thr is None
    if fb:
        thr = (fit_global(s, y)[0],) * 2
    pol = T.ThresholdPolicy("gender", float(np.mean(thr)), {"Female": thr[0], "Male": thr[1]}, "nested_cv_margin" if not fb else "fallback_global", {"fitted_on": "all 5,110 rows, inner-OOF scores"})
    model = M.class_weight_pipeline(cw).fit(X, y)
    mp = C.MODELS_DIR / "final_model.joblib"; joblib.dump(model, mp)
    pp = C.MODELS_DIR / "final_policy.json"
    wd = {str(k): float(v) for k, v in (cw.items() if isinstance(cw, dict) else M.balanced_class_weights(y).items())}
    pp.write_text(json.dumps({"id": winner_id, "display_name": f"Class Weighting {w} + ספי מגדר", "class_weight": wd, "trained_on": "all 5,110 rows (after nested-CV evaluation)",
                              "policy": pol.to_dict(), "fallback_used": fb}, ensure_ascii=False, indent=1), encoding="utf-8")
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    fr = {"decision": "D-50", "winner": winner_id, "model_file": "models/final_model.joblib", "model_sha256": h(mp), "policy_file": "models/final_policy.json", "policy_sha256": h(pp),
          "nested_cv_sha256": h(OUT / "nested_cv.json")}
    (OUT / "frozen_decisions_final.json").write_text(json.dumps(fr, indent=1), encoding="utf-8")
    return fr
