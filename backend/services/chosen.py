"""Results of the chosen model (docs/DECISIONS.md D-54..D-57): Logistic Regression + SMOTENC 0.5 + threshold 0.525.
Read-only: serves saved result files whose SHA-256 values are verified against results/lecturer_update/frozen_decisions_chosen.json.
Never trains, never reads the raw Test set."""
from __future__ import annotations

import hashlib
import json

from ml import config as C
from . import registry as R

LU = C.RESULTS_DIR / "lecturer_update"
REQUIREMENTS = [
    {"id": "accuracy", "label": "Accuracy ≥ 85%", "threshold": 0.85, "source": "דרישת המרצה", "set": "נקבעה לפני הניסויים"},
    {"id": "recall", "label": "Recall כללי ≥ 50%", "threshold": 0.50, "source": "שער שימושיות של הצוות (D-26)", "set": "נקבעה לפני ניסויי ההתערבות"},
    {"id": "gender_gap", "label": "פער Recall בין מגדרים ≤ 5 נק׳ (Equal Opportunity)", "threshold": 0.05, "source": "דרישת הצוות (D-14); תואמת את דוגמת המרצה", "set": "נקבעה לפני הניסויים"},
    {"id": "di_gender", "label": "Disparate Impact לפי מגדר ≥ 0.8", "threshold": 0.8, "source": "כלל ה־80% המקובל; נבחר כמדד הוגנות שני", "set": "נוספה ב־D-55, אחרי ניסוי Validation ראשוני ולפני הערכת ה־Test של D-55/D-56 (לא לפני כל הניסויים)"},
    {"id": "age_gap", "label": "פער Recall בין קבוצות גיל ≤ 5 נק׳", "threshold": 0.05, "source": "דרישת הצוות (D-14)", "set": "נקבעה לפני הניסויים; לא ניתנת לעמידה יחד עם Accuracy ≥ 85% במאגר זה"},
]
TIMELINE = [
    "המחקר הראשון (D-26..D-33): כלל בחירה נקבע מראש; Test נקרא פעם אחת. הנבחר: Threshold Adjustment לפי גיל (Accuracy 74.5%).",
    "עדכון המרצה (D-48..D-53): נוספה דרישת Accuracy ≥ 85%. ה־Test נחשף בפעם השנייה (הערכה חוצה, נספח).",
    "הבהרת המרצה (30.12.2026): ההבחנה בין מודל לשיטה, דרישות מראש, ושני מדדי הוגנות. נבדקו 6 מודלים × 4 שיטות על Validation (D-54).",
    "D-55: נוסף Disparate Impact ≥ 0.8 כמדד הוגנות שני לפי מגדר, אחרי שפער הגיל נמצא בלתי ניתן לעמידה. נבחר Logistic Regression + SMOTENC + ספי מגדר; ה־Test נחשף בפעם השלישית: פער המגדר 13.2 נק׳.",
    "D-56: בעקבות תוצאת ה־Test של D-55 נבדק סף אחד לשני המינים (320 צירופים, Validation בלבד). הכלל: F2 הגבוה ביותר מבין העומדים בדרישות. נבחר SMOTENC 0.5 עם סף 0.525. ה־Test נקרא פעם אחת לאחר הקפאה.",
    "D-57: המודל חובר לאתר כברירת מחדל; המחקר הראשון נשמר במלואו.",
]
LIMITS = [
    "ה־Test נחשף בשלושה שלבים (המחקר הראשון, D-55, D-56). תוצאות Test קודמות השפיעו על כיוון המחקר (המעבר לסף אחד). אין הערכת בדיקה עצמאית חדשה.",
    "הבחירה נעשתה על Validation בלבד, מתוך 320 צירופים עם 50 חיוביים בלבד: ההערכה אופטימית. ב־SMOTENC 0.5 רק הסף 0.525 עמד בכל הכללים (סף 0.50 ו־0.55 אינם עומדים).",
    "פער Recall לפי מגדר ב־Test: 5.2 נק׳, חריגה של 0.2 נק׳ מהיעד. בקבוצת הגברים 18 חיוביים בלבד: חולה אחד משנה את ה־Recall ב־5.6 נק׳.",
    "פער Recall לפי גיל: 80.7 נק׳ ב־Test. היעד אינו מושג, ואינו ניתן לעמידה יחד עם Accuracy ≥ 85% (שיעורי שבץ של ~1.8% מול ~20%).",
    "Precision 21.7%: מתוך כל חמישה מסומנים רק אחד חולה. המודל אינו הוגן לחלוטין ואינו כלי רפואי מאומת. הציון אינו הסתברות מכוילת.",
]


class Chosen:
    def __init__(self, reg: R.Registry):
        self.reg = reg
        fz = reg.chosen_frozen
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        for key, f in (("selection_sha256", "model_final_global_selection.json"), ("test_result_sha256", "model_final_global_test.json"), ("threshold_table_sha256", "chosen_threshold_table.json")):
            if h(LU / f) != fz[key]:
                raise RuntimeError(f"{f} does not match its recorded SHA-256; refusing to serve")
        self.selection = json.loads((LU / "model_final_global_selection.json").read_text(encoding="utf-8"))
        self.test = json.loads((LU / "model_final_global_test.json").read_text(encoding="utf-8"))
        self.table = json.loads((LU / "chosen_threshold_table.json").read_text(encoding="utf-8"))

    def _eval(self, m: dict, split: str) -> dict:
        p = m["precision"]; r = m["recall"]; f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        meets = {"accuracy": m["accuracy"] >= 0.85 - 1e-12, "recall": r >= 0.5 - 1e-12, "gender_gap": m["gender_gap"] <= 0.05 + 1e-12,
                 "di_gender": (m["di_gender"] or 0) >= 0.8 - 1e-12, "age_gap": m["age_gap"] <= 0.05 + 1e-12}
        return {"split": split, "accuracy": m["accuracy"], "recall": r, "precision": p, "f1": f1, "f2": m["f2"], "fpr": m["fpr"], "fnr": 1 - r, "tp": m["tp"], "fn": m["fn"], "fp": m["fp"], "tn": m["tn"],
                "gender_gap": m["gender_gap"], "di_gender": m["di_gender"], "dp_diff_gender": m.get("dp_diff_gender"), "age_gap": m["age_gap"], "meets": {k: bool(v) for k, v in meets.items()}}

    def summary(self) -> dict:
        sel, t = self.selection["selected"], self.test
        return {"display_name": R.DISPLAY[R.CHOSEN], "model": "Logistic Regression", "method": "SMOTENC (Pre-processing, ratio 0.5) + סף החלטה אחד (Post-processing)", "threshold": self.reg.thresholds[R.CHOSEN],
                "model_file": self.reg.chosen_meta["model_file"], "model_sha256": self.reg.chosen_frozen["model_sha256"],
                "requirements": REQUIREMENTS, "validation": self._eval(sel, "validation"), "test": self._eval(t["test"], "test"),
                "test_gender_recall": t["gender_recall_test"],
                "threshold_table": {k: self.table[k] for k in ("dataset_split", "n", "positives", "selection_rule", "rows")},
                "selection": {"n_configs": self.selection["n_configs"], "n_meeting": self.selection["n_meets"], "rule": self.table["selection_rule"], "test_used_for_selection": False},
                "timeline": TIMELINE, "limitations": LIMITS, "disclaimers": R.DISCLAIMERS}
