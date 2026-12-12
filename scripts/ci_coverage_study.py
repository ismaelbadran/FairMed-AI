"""Monte-Carlo study of the ACTUAL coverage of every interval type used in the project.

Scenarios mimic the validation set (group sizes / positives from the real split);
the true group recall/FPR are KNOWN, so coverage can be measured directly.
Output: results/ci_coverage.json  (D-31: an interval is called 'verified' only if
coverage >= C.CI_COVERAGE_MIN in the scenario).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml import config as C
from ml.fairness import bootstrap_fairness, newcombe_diff_ci, wilson_ci

N_SIMS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
N_BOOT = 300

# name -> (n_pos, n_neg, true_recall, true_fpr)   sizes follow the real validation split
SCEN = {
    "gender_diff": {"F": (32, 553, 0.60, 0.15), "M": (18, 419, 0.72, 0.15)},
    "gender_equal": {"F": (32, 553, 0.60, 0.15), "M": (18, 419, 0.60, 0.15)},
    "gender_lowrecall": {"F": (32, 553, 0.03, 0.001), "M": (18, 419, 0.02, 0.001)},
    "age_extreme": {"<60": (14, 733, 0.10, 0.02), "60-74": (16, 156, 0.70, 0.40), "75+": (20, 83, 0.95, 0.90)},
    "age_moderate": {"<60": (14, 733, 0.50, 0.15), "60-74": (16, 156, 0.55, 0.20), "75+": (20, 83, 0.60, 0.25)},
}


def simulate(spec, rng):
    y, p, g = [], [], []
    for name, (npos, nneg, r, f) in spec.items():
        y += [1] * npos + [0] * nneg
        p += list(rng.binomial(1, r, npos)) + list(rng.binomial(1, f, nneg))
        g += [name] * (npos + nneg)
    return np.array(y), np.array(p), np.array(g)


def cover(lo, hi, truth):
    return lo <= truth <= hi


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    rows = []

    def add(scenario, interval, target, hits, note=""):
        cov = float(np.mean(hits)); se = float(np.sqrt(cov * (1 - cov) / len(hits)))
        rows.append({"scenario": scenario, "interval": interval, "target": target, "coverage": cov, "mc_se": se,
                     "n_sims": len(hits), "verified": bool(cov >= C.CI_COVERAGE_MIN), "note": note})

    for sc, spec in SCEN.items():
        names = sorted(spec)
        h_w_rec = {n: [] for n in names}; h_w_fpr = {n: [] for n in names}
        h_boot_diff, h_new_diff, h_boot_gap, h_boot_fprgap = [], [], [], []
        true_rec = {n: spec[n][2] for n in names}; true_fpr = {n: spec[n][3] for n in names}
        true_gap = max(true_rec.values()) - min(true_rec.values())
        true_fprgap = max(true_fpr.values()) - min(true_fpr.values())
        for s in range(N_SIMS):
            y, p, g = simulate(spec, rng)
            cnt = {}
            for n in names:
                m = g == n
                tp = int(((p == 1) & (y == 1) & m).sum()); fp = int(((p == 1) & (y == 0) & m).sum())
                cnt[n] = (tp, spec[n][0], fp, spec[n][1])
                lo, hi = wilson_ci(tp, spec[n][0]); h_w_rec[n].append(cover(lo, hi, true_rec[n]))
                lo, hi = wilson_ci(fp, spec[n][1]); h_w_fpr[n].append(cover(lo, hi, true_fpr[n]))
            b = bootstrap_fairness(y, {"m": p}, {"grp": g}, n_boot=N_BOOT, seed=s)["grp"]["m"]
            if len(names) == 2:
                a_, b_ = names
                sd = b["signed_recall_diff"]
                h_boot_diff.append(cover(sd["ci_low"], sd["ci_high"], true_rec[a_] - true_rec[b_]))
                _, lo, hi = newcombe_diff_ci(cnt[a_][0], cnt[a_][1], cnt[b_][0], cnt[b_][1])
                h_new_diff.append(cover(lo, hi, true_rec[a_] - true_rec[b_]))
            g_ = b["recall_gap"]; h_boot_gap.append(cover(g_["ci_low"], g_["ci_high"], true_gap))
            f_ = b["fpr_gap"]; h_boot_fprgap.append(cover(f_["ci_low"], f_["ci_high"], true_fprgap))
        for n in names:
            add(sc, "Wilson 95% (group recall)", f"recall[{n}]={true_rec[n]}", h_w_rec[n])
            add(sc, "Wilson 95% (group FPR)", f"fpr[{n}]={true_fpr[n]}", h_w_fpr[n])
        if len(names) == 2:
            d = true_rec[names[0]] - true_rec[names[1]]
            add(sc, "Percentile bootstrap 95% (signed recall difference)", f"diff={d:+.2f}", h_boot_diff)
            add(sc, "Newcombe hybrid-score 95% (recall difference)", f"diff={d:+.2f}", h_new_diff)
        add(sc, "Percentile bootstrap 95% (max-min recall gap)", f"gap={true_gap:.2f}", h_boot_gap,
            "max-min is non-negative and upward-biased in small samples")
        add(sc, "Percentile bootstrap 95% (max-min FPR gap)", f"gap={true_fprgap:.2f}", h_boot_fprgap)
        print(sc, "done", round(time.time() - t0), "s", flush=True)

    # paired difference of two models (nested decisions) in the overall population
    for sc, (r_a, r_b, f_a, f_b) in {"paired_recall_gain": (0.02, 0.64, 0.0, 0.15), "paired_small_gain": (0.55, 0.60, 0.10, 0.12)}.items():
        h_r, h_f = [], []
        for s in range(N_SIMS):
            n_pos, n_neg = 50, 972
            u = rng.random(n_pos); v = rng.random(n_neg)
            y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
            pa = np.r_[(u < r_a).astype(int), (v < f_a).astype(int)]; pb = np.r_[(u < r_b).astype(int), (v < f_b).astype(int)]
            g = np.array(["all"] * len(y))
            bb = bootstrap_fairness(y, {"a": pa, "b": pb}, {"overall": g}, n_boot=N_BOOT, seed=s, reference="a")["overall"]["_delta_vs_ref"]["b"]
            h_r.append(cover(bb["overall_recall"]["ci_low"], bb["overall_recall"]["ci_high"], r_b - r_a))
            h_f.append(cover(bb["overall_fpr"]["ci_low"], bb["overall_fpr"]["ci_high"], f_b - f_a))
        add(sc, "Paired percentile bootstrap 95% (overall recall difference)", f"delta={r_b - r_a:+.2f}", h_r)
        add(sc, "Paired percentile bootstrap 95% (overall FPR difference)", f"delta={f_b - f_a:+.2f}", h_f)

    # summary per interval type: worst-case coverage across scenarios/targets
    summary = {}
    for r in rows:
        s = summary.setdefault(r["interval"], {"min_coverage": 1.0, "max_coverage": 0.0, "n_cases": 0, "verified_all": True})
        s["min_coverage"] = min(s["min_coverage"], r["coverage"]); s["max_coverage"] = max(s["max_coverage"], r["coverage"])
        s["n_cases"] += 1; s["verified_all"] &= r["verified"]
    out = {"nominal": 0.95, "verified_if_coverage_at_least": C.CI_COVERAGE_MIN, "n_sims": N_SIMS, "n_boot": N_BOOT,
           "note": "Simulation of validation-sized groups with known truth. Quantifies SAMPLING uncertainty only. "
                   "Intervals whose worst-case coverage is below the bar are 'approximate' and must be reported with the measured coverage.",
           "summary": summary, "cases": rows}
    (C.RESULTS_DIR / "ci_coverage.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1)); print("total", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
