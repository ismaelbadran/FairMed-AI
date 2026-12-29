"""Final model of the lecturer-update study (docs/DECISIONS.md D-48..D-50). Read-only: serves the saved model, its policy and saved results.

Kept separate from the frozen first-study registry: it never changes a first-study model, threshold or result file, never trains and never
reads the raw test set. The model/policy files are integrity-checked (SHA-256) at start."""
from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from ml import config as C
from ml.preprocessing import model_input
from ml.thresholds import ThresholdPolicy
from . import registry as R

LU = C.RESULTS_DIR / "lecturer_update"
REQ = {"min_accuracy": 0.85, "min_recall": 0.50, "max_gender_recall_gap": 0.05, "min_gender_group_recall": 0.50}
REQ_TEXT = [
    {"id": "accuracy", "label": "Accuracy ≥ 85%", "source": "דרישת המרצה"},
    {"id": "recall", "label": "Recall כללי ≥ 50%", "source": "דרישת הצוות (שער שימושיות, D-26)"},
    {"id": "gender_gap", "label": "פער Recall בין מגדרים ≤ 5 נק׳", "source": "מדד הוגנות (Equal Opportunity), דרישת הצוות (D-14)"},
    {"id": "gender_min", "label": "Recall מינימלי בכל קבוצת מגדר ≥ 50%", "source": "דרישת הצוות (D-14)"},
]
LIMITS = [
    "נספח מחקרי: ההערכה החוצה אינה לפי פרוטוקול Train / Validation / Test של הקורס (שיעור 7), ולכן המחקר הראשון הוא התוצאה הרשמית של הפרויקט.",
    "אין סט בדיקה בלתי תלוי למודל הסופי: ה־Test של המחקר הראשון הוא חלק מהנתונים בהערכה החוצה. האומדן לביצועיו הוא ההערכה החוצה (5×3) על כל 5,110 הרשומות.",
    "המודל הסופי מאומן על כל הנתונים, כולל ה־Test של המחקר הראשון. ההצהרה ש־Test לא שימש לאימון נכונה רק למודלי המחקר הראשון.",
    "הכלל (D-50) והדרישות נקבעו אחרי חשיפת ה־Test של המחקר הראשון, ולכן אינם בדיקה בלתי תלויה לחלוטין.",
    "הדיוק (85.4%) קרוב לגבול הדרישה. מועמדים אחרים, כמו משקל 1:10, יציבים יותר וההבדל ביניהם ב־F2 זניח.",
    "ספי המגדר שנבחרו כמעט זהים, כלומר בפועל מדובר בסף אחיד ולא בהתייחסות שונה לפי מגדר.",
    "הוגנות גיל לא מושגת ב־85% Accuracy: פער Recall בין קבוצות הגיל הוא כ־83 נק׳. כשמכוונים לפער גיל ≤5 נק׳ הדיוק יורד לכ־77%–78%.",
    "גיל הוא גורם סיכון קליני אמיתי, ושיעור השבץ בצעירים נמוך בהרבה. שוויון Recall בין קבוצות גיל מחייב לסמן הרבה צעירים בריאים, ולכן אינו יעד מתאים.",
    "אב־טיפוס אקדמי, לא כלי רפואי. הציונים אינם הסתברויות מכוילות.",
]


def _meets(acc, rec, gap, ming):
    return {"accuracy": bool(acc >= REQ["min_accuracy"] - 1e-12), "recall": bool(rec >= REQ["min_recall"] - 1e-12),
            "gender_gap": bool(gap <= REQ["max_gender_recall_gap"] + 1e-12), "gender_min": bool(ming >= REQ["min_gender_group_recall"] - 1e-12)}


class Final:
    def __init__(self, reg: R.Registry):
        self.reg = reg
        fz = json.loads((LU / "frozen_decisions_final.json").read_text(encoding="utf-8"))
        mp, pp = C.ROOT / fz["model_file"], C.ROOT / fz["policy_file"]
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        if h(mp) != fz["model_sha256"] or h(pp) != fz["policy_sha256"]:
            raise RuntimeError("final model/policy does not match its recorded SHA-256; refusing to serve")
        self.frozen = fz
        meta = json.loads(pp.read_text(encoding="utf-8"))
        self.meta, self.policy = meta, ThresholdPolicy.from_dict(meta["policy"])
        self.model = joblib.load(mp)
        self.nested = json.loads((LU / "nested_cv.json").read_text(encoding="utf-8"))
        self.grid = json.loads((LU / "class_weighting_grid.json").read_text(encoding="utf-8"))
        self.resampling = json.loads((LU / "resampling_grid.json").read_text(encoding="utf-8"))
        self.select = json.loads((LU / "selection.json").read_text(encoding="utf-8"))
        self.models = {"final": self.model}
        self.policies = {"final": self.policy}
        R.DISPLAY["final"] = meta["display_name"]

    # --- shim so the existing explain() works unchanged for this model
    def predict(self, model_id_or_patient, patient: dict | None = None) -> dict:
        p = patient if patient is not None else model_id_or_patient
        df = pd.DataFrame([{**p, "bmi": np.nan if p.get("bmi") is None else p["bmi"]}])
        score = float(self.model.predict_proba(model_input(df))[:, 1][0])
        g = str(p["gender"])
        thr = self.policy.threshold_for(g)
        notes = []
        if g not in self.policy.thresholds:
            notes.append("gender 'Other' had a single training record: the average of the two gender thresholds was used; not evaluated for fairness")
        if p["age"] > 82 or p["age"] < 0.08:
            notes.append("age is outside the range seen in training (0.08-82): extrapolation, treat with extra caution")
        flagged = bool(score >= thr)
        return {"model_id": "final", "display_name": self.meta["display_name"], "is_default": False, "score": round(score, 4), "threshold_used": round(float(thr), 4),
                "age_group": None, "flagged": flagged,
                "result": "Flagged by the research model (academic output, not a diagnosis)" if flagged else "Not flagged by the research model (not a guarantee of low risk)",
                "notes": notes, "disclaimers": R.DISCLAIMERS}

    # --- results
    def _winner(self) -> dict:
        return next(c for c in self.nested["candidates"] if c["id"] == self.nested["winner"])

    def assessment(self) -> list[dict]:
        rows = []
        for k in R.APPROACH_IDS:
            for split in ("validation", "test"):
                b = self.reg.block(k, split); o = b["evaluation"]["overall"]; h = b["headline"]
                rows.append({"model_id": k, "display_name": R.DISPLAY[k], "evaluation": split, "accuracy": o["accuracy"], "recall": o["recall"], "gender_gap": h["gender_recall_gap"],
                             "min_gender_recall": h["min_group_recall_gender"], "age_gap": h["age_recall_gap"],
                             "meets": _meets(o["accuracy"], o["recall"], h["gender_recall_gap"], h["min_group_recall_gender"])})
        m = self._winner()["mean"]
        rows.append({"model_id": "final", "display_name": self.meta["display_name"], "evaluation": "nested_cv", "accuracy": m["accuracy"], "recall": m["recall"], "gender_gap": m["gender_recall_gap"],
                     "min_gender_recall": m["min_group_recall_gender"], "age_gap": m["age_recall_gap"],
                     "meets": _meets(m["accuracy"], m["recall"], m["gender_recall_gap"], m["min_group_recall_gender"])})
        for r in rows:
            r["meets_all"] = all(r["meets"].values())
        return rows

    def summary(self) -> dict:
        w = self._winner(); m = w["mean"]
        cands = [{"id": c["id"], "weight": c["weight"], "rule": c["rule"], "accuracy": c["mean"]["accuracy"], "recall": c["mean"]["recall"], "precision": c["mean"]["precision"], "f2": c["mean"]["f2"],
                  "fpr": c["mean"]["fpr"], "gender_gap": c["mean"]["gender_recall_gap"], "min_gender_recall": c["mean"]["min_group_recall_gender"], "age_gap": c["mean"]["age_recall_gap"],
                  "passes_all_repeats": c["passes_all_repeats"], "winner": c["id"] == self.nested["winner"]} for c in self.nested["candidates"]]
        return {"requirements": REQ, "requirements_text": REQ_TEXT, "assessment": self.assessment(),
                "class_weighting_grid": {"dataset_split": "validation", "threshold": self.grid["threshold"], "positives": self.grid["positives"], "n": self.grid["n"], "rows": self.grid["rows"]},
                "resampling_grid": {"dataset_split": "validation", "threshold": self.resampling["threshold"], "positives": self.resampling["positives"], "n": self.resampling["n"], "methods": self.resampling["methods"]},
                "nested_cv": {"n": self.nested["n"], "positives": self.nested["positives"], "n_splits": self.nested["n_splits"], "n_repeats": self.nested["n_repeats"], "candidates": cands,
                              "winner": self.nested["winner"], "n_eligible": len(self.nested["eligible_ranked"])},
                "final_model": {"display_name": self.meta["display_name"], "class_weight": self.meta["class_weight"], "thresholds": self.policy.thresholds, "trained_on": self.meta["trained_on"],
                                "mean": m, "per_repeat": w["per_repeat"], "passes_requirements_each_repeat": w["passes_requirements_each_repeat"]},
                "selection_protocol": ["הדרישות והכלל נכתבו לפני ההרצה (D-48, D-49, D-50).",
                                       "הערכה חוצה מקוננת 5×3 על כל 5,110 הרשומות; הספים נבחרו על ציוני Inner-OOF בלבד.",
                                       "מועמד נקלט רק אם עמד בכל הדרישות בכל 3 החזרות; בין העוברים נבחר F2 הגבוה ביותר."],
                "limitations": LIMITS, "disclaimers": R.DISCLAIMERS}
