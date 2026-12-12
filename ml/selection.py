"""Pre-registered final-model selection rule (docs/DECISIONS.md D-26).

Evaluated on VALIDATION results only. Never reads the test set.

 Step 1  admissibility gates : recall >= 0.50, FPR <= 0.30, precision >= 0.10
 Step 2  lexicographic rank among admissible candidates:
           (a) number of fairness requirements met (of 2: gender, age)  [more is better]
           (b) worst recall gap (max of gender / age)                   [smaller is better]
           (c) F2                                                       [larger is better]
           (d) FPR                                                      [smaller is better]
 Step 3  stability veto      : candidates whose CV / cross-fit recall is > 15pp below their
                               validation recall are ranked after stable ones
 Step 4  nobody admissible   : highest F2 is chosen and the failure is stated.
The rule never calls a candidate 'fair'; it lists the requirements that were NOT achieved.
"""
from __future__ import annotations

import math

from . import config as C
from .experiments import gap_summary

_EPS = 1e-12


def gates(overall: dict) -> dict:
    g = {
        "recall": bool(overall["recall"] is not None and overall["recall"] >= C.GATE_MIN_RECALL - _EPS),
        "fpr": bool(overall["fpr"] is not None and overall["fpr"] <= C.GATE_MAX_FPR + _EPS),
        "precision": bool((overall["precision"] or 0) >= C.GATE_MIN_PRECISION - _EPS),
    }
    g["all"] = all(g.values())
    return g


def fairness_met(ev: dict) -> dict:
    s = gap_summary(ev)
    return {"gender": bool(s["meets_target_gender"]), "age": bool(s["meets_target_age"]),
            "n": int(bool(s["meets_target_gender"])) + int(bool(s["meets_target_age"]))}


def worst_gap(ev: dict) -> float:
    s = gap_summary(ev)
    vals = [s["gender_recall_gap"], s["age_recall_gap"]]
    return max(v if v is not None else math.inf for v in vals)


def is_stable(validation_recall: float, resampled_recall: float | None) -> bool:
    if resampled_recall is None:
        return True
    return bool(resampled_recall >= validation_recall - C.STABILITY_MAX_DROP - _EPS)


def evaluate_candidate(name: str, ev: dict, resampled_recall: float | None) -> dict:
    o = ev["overall"]
    g, f = gates(o), fairness_met(ev)
    stable = is_stable(o["recall"], resampled_recall)
    unmet = []
    for k, label in [("recall", f"overall recall < {C.GATE_MIN_RECALL:.0%}"), ("fpr", f"overall FPR > {C.GATE_MAX_FPR:.0%}"),
                     ("precision", f"precision < {C.GATE_MIN_PRECISION:.0%}")]:
        if not g[k]:
            unmet.append(label)
    if not f["gender"]:
        unmet.append("gender fairness requirement (gap<=5pp and min group recall>=50%)")
    if not f["age"]:
        unmet.append("age fairness requirement (gap<=5pp and min group recall>=50%)")
    if not stable:
        unmet.append("stability (resampled recall >15pp below validation)")
    return {"name": name, "admissible": g["all"], "gates": g, "fairness_met": f, "stable": stable,
            "worst_recall_gap": worst_gap(ev), "f2": o["f2"], "fpr": o["fpr"], "recall": o["recall"], "precision": o["precision"],
            "resampled_recall": resampled_recall, "unmet_requirements": unmet}


def rank(cands: list[dict]) -> list[dict]:
    """cands = outputs of evaluate_candidate. Returns them ranked (best first)."""
    if any(c["admissible"] for c in cands):
        key = lambda c: (0 if c["admissible"] else 1, 0 if c["stable"] else 1, -c["fairness_met"]["n"], c["worst_recall_gap"], -c["f2"], c["fpr"])
    else:                                              # step 4
        key = lambda c: (-c["f2"],)
    out = sorted(cands, key=key)
    for i, c in enumerate(out):
        c["rank"] = i + 1
    return out


def verdict(ranked: list[dict]) -> dict:
    w = ranked[0]
    full = w["admissible"] and w["stable"] and not w["unmet_requirements"]
    return {"winner": w["name"], "full_success": bool(full), "unmet_requirements": w["unmet_requirements"],
            "statement": ("Winner meets every gate and fairness requirement." if full else
                          "No candidate meets all requirements; the winner is the best compromise under the pre-registered rule. "
                          "Unmet: " + "; ".join(w["unmet_requirements"] or ["none"]) + ". It must NOT be described as a 'fair' model.")}
