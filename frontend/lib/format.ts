// null / undefined / NaN are shown as "לא מוגדר" - never as 0.
export const NA = "לא מוגדר";
const ok = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export const pct = (v: number | null | undefined, d = 1) => (ok(v) ? `${(v * 100).toFixed(d)}%` : NA);
export const pp = (v: number | null | undefined, d = 1) => (ok(v) ? `${(v * 100).toFixed(d)} נק׳` : NA);
export const num = (v: number | null | undefined, d = 3) => (ok(v) ? v.toFixed(d) : NA);
export const int = (v: number | null | undefined) => (ok(v) ? v.toLocaleString("he-IL") : NA);
export const isNum = ok;

export const MODEL_LABEL: Record<string, string> = {
  baseline: "Baseline", oversampling: "Random Oversampling", smotenc: "SMOTENC", class_weighting: "Class Weighting", threshold: "Threshold Adjustment (מחקר ראשון)", chosen: "המודל הנבחר: LR + SMOTENC + סף 0.525", final: "המודל הסופי (גרסה סופית)",
};
export const MODEL_SHORT: Record<string, string> = { baseline: "Baseline", oversampling: "Oversampling", smotenc: "SMOTENC", class_weighting: "Class Weighting", threshold: "Threshold (מחקר ראשון)", chosen: "LR + SMOTENC + סף 0.525 (נבחר)", final: "מודל סופי" };
export const MODEL_KIND: Record<string, string> = {
  baseline: "ללא התערבות", oversampling: "Pre-processing", smotenc: "Pre-processing", class_weighting: "In-processing", threshold: "Post-processing", chosen: "Pre-processing + Post-processing", final: "In-processing + Post-processing",
};
export const MODEL_COLOR: Record<string, string> = { baseline: "#94a3b8", oversampling: "#2563eb", smotenc: "#7c3aed", class_weighting: "#f59e0b", threshold: "#14b8a6", chosen: "#16a34a" };
export const SPLIT_LABEL = { validation: "Validation (סט אימות)", test: "Test (סט בדיקה)" } as const;
