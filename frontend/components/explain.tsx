"use client";
import * as React from "react";
import { Calculator, Info, Scale } from "lucide-react";
import { ErrorBox, ExportPngButton, Note, Term } from "@/components/common";
import { Badge, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton, Table, Td, Th, Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/primitives";
import { api, ApiError } from "@/lib/api";
import { MODEL_IDS, type ExplainResult, type ExplainRow, type PatientInput, type PredictModelId } from "@/lib/types";
import { MODEL_KIND, MODEL_SHORT } from "@/lib/format";
import { cn } from "@/lib/utils";

export const FEATURE_LABEL: Record<string, string> = {
  age: "גיל", avg_glucose_level: "רמת גלוקוז ממוצעת", bmi: "BMI", hypertension: "יתר לחץ דם", heart_disease: "מחלת לב", gender: "מגדר",
  ever_married: "נישאו אי פעם", work_type: "סוג תעסוקה", Residence_type: "אזור מגורים", smoking_status: "מצב עישון",
};
const VALUE_LABEL: Record<string, Record<string, string>> = {
  gender: { Female: "נקבה", Male: "זכר", Other: "אחר" }, ever_married: { Yes: "כן", No: "לא" },
  work_type: { Private: "פרטי", "Self-employed": "עצמאי", Govt_job: "ממשלתי", children: "ילד/ה", Never_worked: "מעולם לא עבד/ה" },
  Residence_type: { Urban: "עירוני", Rural: "כפרי" }, smoking_status: { "never smoked": "לא עישן/ה", "formerly smoked": "עישן/ה בעבר", smokes: "מעשן/ת", Unknown: "לא ידוע" },
};
const FEATURE_HELP: Record<string, string> = {
  age: "משתנה מספרי: המודל מנרמל אותו (ממוצע 0, סטיית תקן 1) ומכפיל במקדם אחד.",
  avg_glucose_level: "משתנה מספרי מנורמל; המקדם הוא לכל סטיית תקן אחת של גלוקוז.",
  bmi: "משתנה מספרי מנורמל. ערך חסר מושלם בחציון של סט האימון, ומתווסף אינדיקטור \"BMI חסר\" שתרומתו נכללת כאן.",
  hypertension: "משתנה בינארי (0/1) — התרומה היא המקדם כשהערך הוא 1.",
  heart_disease: "משתנה בינארי (0/1) — התרומה היא המקדם כשהערך הוא 1.",
  gender: "משתנה קטגוריאלי שעבר One-Hot; כאן מסוכמות העמודות שלו. קטגוריה שהיא עמודת ייחוס תורמת 0.",
  ever_married: "משתנה בינארי שעבר One-Hot (\"כן\" הוא העמודה הפעילה; \"לא\" הוא ערך הייחוס ותורם 0).",
  work_type: "משתנה קטגוריאלי שעבר One-Hot; רק הקטגוריה שנבחרה פעילה.",
  Residence_type: "משתנה בינארי שעבר One-Hot (\"עירוני\" הוא העמודה הפעילה; \"כפרי\" הוא ערך הייחוס ותורם 0).",
  smoking_status: "משתנה קטגוריאלי שעבר One-Hot; רק הקטגוריה שנבחרה פעילה.",
};
const f3 = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(3)}`;

function valueText(r: ExplainRow): string {
  if (r.feature === "bmi" && (r.input_value === null || r.input_value === undefined)) return "חסר (הושלם בחציון)";
  if (r.feature === "hypertension" || r.feature === "heart_disease") return r.input_value === 1 ? "כן" : "לא";
  if (r.feature === "age") return `${r.input_value}`;
  if (r.feature === "avg_glucose_level") return `${r.input_value} mg/dL`;
  if (r.feature === "bmi") return `${r.input_value}`;
  return VALUE_LABEL[r.feature]?.[String(r.input_value)] ?? String(r.input_value);
}

function RowHelp({ r }: { r: ExplainRow }) {
  return (
    <div className="space-y-1.5 text-start">
      <div className="font-semibold">{FEATURE_LABEL[r.feature] ?? r.feature}</div>
      <div>{FEATURE_HELP[r.feature]}</div>
      <div className="font-medium">תרומה = מקדם × ערך מעובד (בסולם לוג׳יט):</div>
      <ul className="space-y-0.5" dir="ltr">
        {r.components.filter((c) => c.processed_value !== 0 || r.components.length === 1).map((c) => (
          <li key={c.name} className="num text-[11px]">{c.name}: {c.coefficient.toFixed(3)} × {c.processed_value.toFixed(3)} = {f3(c.contribution)}</li>))}
      </ul>
      {r.is_reference_category && <div>הקטגוריה שנבחרה היא קטגוריית הייחוס — כל עמודות ה־One-Hot שלה הן 0.</div>}
    </div>
  );
}

function ContributionChart({ rows }: { rows: ExplainRow[] }) {
  const max = Math.max(0.001, ...rows.map((r) => Math.abs(r.contribution)));
  return (
    <div className="space-y-1.5" data-testid="explain-chart" role="list" aria-label="תרומת כל מאפיין לציון המודל, ממוינת לפי עוצמה">
      <div className="flex items-center justify-between gap-2 px-1 text-[11px] text-muted-foreground" dir="ltr">
        <span className="font-medium text-primary-fg">◀ מוריד את הציון</span><span className="font-medium text-warning-fg">מעלה את הציון ▶</span>
      </div>
      {rows.map((r) => {
        const w = (Math.abs(r.contribution) / max) * 50;
        const up = r.direction === "up";
        return (
          <div key={r.feature} role="listitem" data-testid={`explain-row-${r.feature}`} className="grid items-center gap-x-3 gap-y-1 md:grid-cols-[11rem_minmax(0,1fr)_4.5rem]">
            <Tooltip>
              <TooltipTrigger asChild>
                <button type="button" className="flex min-w-0 cursor-help flex-col items-start rounded-md bg-transparent p-0 text-start" aria-label={`הסבר על ${FEATURE_LABEL[r.feature]}`}>
                  <span className="text-sm font-medium underline decoration-dotted underline-offset-4">{FEATURE_LABEL[r.feature] ?? r.feature}</span>
                  <span className="truncate text-xs text-muted-foreground" data-testid="explain-input-value">{valueText(r)}</span>
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-xs"><RowHelp r={r} /></TooltipContent>
            </Tooltip>
            <div className="relative h-5 rounded-md bg-muted/70" dir="ltr" aria-hidden>
              <div className="absolute inset-y-0 left-1/2 w-px bg-foreground/40" />
              {r.direction !== "neutral" && (
                <div className={cn("absolute inset-y-0.5 rounded-sm transition-[width]", up ? "bg-warning" : "bg-primary")}
                  style={up ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} />)}
            </div>
            <div className={cn("num text-sm font-semibold md:text-end", up ? "text-warning-fg" : r.direction === "down" ? "text-primary-fg" : "text-muted-foreground")} dir="ltr" data-testid="explain-contribution">{f3(r.contribution)}</div>
          </div>
        );
      })}
    </div>
  );
}

export function ExplainPanel({ patient, initialModel }: { patient: PatientInput; initialModel: PredictModelId }) {
  const [model, setModel] = React.useState<PredictModelId>(initialModel);
  const [res, setRes] = React.useState<{ key: string; data?: ExplainResult; error?: ApiError } | null>(null);
  const key = JSON.stringify([model, patient]);
  const loading = res?.key !== key;
  const data = !loading ? res?.data ?? null : null;
  const error = !loading ? res?.error ?? null : null;

  React.useEffect(() => {
    const ac = new AbortController();
    api.explain(model, patient, ac.signal).then((d) => setRes({ key, data: d }))
      .catch((e) => { if ((e as Error).name === "AbortError") return; setRes({ key, error: e instanceof ApiError ? e : new ApiError("network", String(e)) }); });
    return () => ac.abort();
  }, [key, model, patient]);

  return (
    <Card data-testid="explain-panel">
      <CardHeader>
        <div className="flex flex-wrap items-center gap-2"><Scale className="size-5 text-primary-fg" aria-hidden /><CardTitle className="text-lg">הסבר החלטת המודל</CardTitle><Badge tone="warning">הסבר של חישוב המודל — לא הסבר רפואי</Badge></div>
        <CardDescription>כמה כל מאפיין של הקלט שהוזן הוסיף או הפחית מ<Term k="logit">לוג׳יט</Term> הציון, לפי <Term k="coefficient">המקדמים</Term> האמיתיים של המודל שנבחר. אין אימון מחדש, והקלט אינו נשמר.</CardDescription>
        <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="בחירת מודל להסבר" data-testid="explain-model-picker">
          {MODEL_IDS.map((m) => (
            <button key={m} type="button" data-testid={`explain-model-${m}`} aria-pressed={model === m} onClick={() => setModel(m)}
              className={cn("cursor-pointer rounded-full border px-3 py-1 text-xs transition-colors hover:bg-muted", model === m && "border-primary bg-primary/10 font-semibold text-primary-fg")}>{MODEL_SHORT[m]}</button>))}
        </div>
      </CardHeader>
      <CardContent className="space-y-5">
        {error && <ErrorBox error={error} />}
        {loading && <Skeleton className="h-72 w-full" />}
        {data && !loading && <ExplainBody d={data} />}
      </CardContent>
    </Card>
  );
}

function ExplainBody({ d }: { d: ExplainResult }) {
  const chartRef = React.useRef<HTMLElement>(null);
  const rc = d.reconstruction;
  const exact = rc.abs_error_logit < 1e-9 && rc.abs_error_score < 1e-9;
  const dec = d.decision;
  const extra = d.notes.slice(5);
  return (
    <>
      <div className="text-sm text-muted-foreground">מודל: <b className="text-foreground">{MODEL_SHORT[d.model_id]}</b> · {MODEL_KIND[d.model_id]}{d.model_id === "threshold" && " — הציון מחושב על ידי מודל ה־Baseline; הספים מוסברים בנפרד למטה"}</div>

      <section aria-label="תרומת המאפיינים" ref={chartRef} className="bg-card">
        <div className="mb-2 flex items-start justify-between gap-2"><h4 className="flex items-center gap-2 text-sm font-semibold"><Calculator className="size-4" aria-hidden />תרומת המאפיינים (<Term k="contribution">מקדם × ערך מעובד</Term>, ממוין לפי עוצמה)</h4><ExportPngButton target={chartRef} filename={`explain-contributions-${d.model_id}`} label="הורדת גרף התרומות כתמונה" /></div>
        <p className="mb-3 rounded-lg bg-muted/60 px-3 py-2 text-sm leading-relaxed" data-testid="explain-how-to-read"><b>איך קוראים את הגרף?</b> כל פס מראה כמה מאפיין אחד דחף את ציון המודל כלפי מעלה (כתום, ▶) או כלפי מטה (כחול, ◀) עבור המטופל הזה. פס ארוך יותר = השפעה גדולה יותר בחישוב. זה תיאור של החישוב, לא הסבר רפואי.</p>
        <ContributionChart rows={d.contributions} />
      </section>

      <section aria-label="שחזור הציון" className="rounded-xl border bg-muted/40 p-4" data-testid="explain-sum-check">
        <h4 className="mb-2 text-sm font-semibold">איך התרומות הופכות לציון</h4>
        <div className="grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4" dir="rtl">
          <div className="rounded-lg bg-card p-3"><div className="text-xs text-muted-foreground"><Term k="intercept">חותך</Term></div><div className="num text-lg font-bold" dir="ltr" data-testid="explain-intercept">{f3(rc.intercept)}</div></div>
          <div className="rounded-lg bg-card p-3"><div className="text-xs text-muted-foreground">סכום תרומות המאפיינים</div><div className="num text-lg font-bold" dir="ltr">{f3(rc.sum_of_contributions)}</div></div>
          <div className="rounded-lg bg-card p-3"><div className="text-xs text-muted-foreground">= <Term k="logit">לוג׳יט</Term></div><div className="num text-lg font-bold" dir="ltr" data-testid="explain-logit">{f3(rc.logit_from_sum)}</div></div>
          <div className="rounded-lg bg-card p-3"><div className="text-xs text-muted-foreground">ציון = 1/(1+e<sup>−לוג׳יט</sup>)</div><div className="num text-lg font-bold" data-testid="explain-score">{rc.score_from_logistic.toFixed(4)}</div></div>
        </div>
        <p className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <Badge tone={exact ? "success" : "danger"}>{exact ? "השחזור מדויק" : "אי־התאמה"}</Badge>
          <span>הלוג׳יט שחושב מהתרומות שווה ללוג׳יט של המודל, וציון זה שווה לציון שהמודל החזיר (הפרש מוחלט קטן מ־<span className="num" dir="ltr">10⁻⁹</span>). הציון אינו הסתברות ואינו אחוז סיכון.</span></p>
      </section>

      <section aria-label="השפעת סף ההחלטה" className="rounded-xl border p-4" data-testid="explain-threshold">
        <h4 className="mb-2 text-sm font-semibold">מה קובע אם הציון מסומן? סף ההחלטה — בנפרד מהתרומות</h4>
        <p className="mb-3 text-sm text-muted-foreground">התרומות למעלה מסבירות את <b>הציון</b>. הסף אינו משנה אותו ואינו תרומה של מאפיין; הוא רק קובע אם ציון זה נחשב &quot;מסומן&quot;.</p>
        <div className="grid gap-2 text-sm sm:grid-cols-3">
          <div className="rounded-lg bg-muted p-3"><div className="text-xs text-muted-foreground">ציון</div><div className="num text-lg font-bold">{dec.score.toFixed(4)}</div></div>
          <div className="rounded-lg bg-muted p-3"><div className="text-xs text-muted-foreground"><Term k="threshold">סף ההחלטה</Term> שנעשה בו שימוש{dec.age_group ? ` (גיל ${dec.age_group})` : ""}</div><div className="num text-lg font-bold" data-testid="explain-threshold-used">{dec.threshold_used.toFixed(4)}</div></div>
          <div className="rounded-lg bg-muted p-3"><div className="text-xs text-muted-foreground">החלטה</div><div className="text-lg font-bold" data-testid="explain-decision">{dec.flagged ? "סומן" : "לא סומן"}</div></div>
        </div>
        {dec.kind === "group_thresholds" && dec.group_thresholds ? (
          <div className="mt-3 space-y-2 text-sm">
            <Table><thead><tr><Th>קבוצת גיל</Th><Th>סף</Th></tr></thead><tbody>
              {Object.entries(dec.group_thresholds).map(([g, v]) => <tr key={g} className={g === dec.age_group ? "bg-accent/10" : ""}><Td className="font-medium" dir="ltr">{g}{g === dec.age_group && <Badge tone="accent" className="ms-2">הקבוצה שלכם</Badge>}</Td><Td><span className="num">{v.toFixed(3)}</span></Td></tr>)}
              <tr><Td className="font-medium">ברירת מחדל (קבוצה ללא סף ייעודי)</Td><Td><span className="num">{dec.default_threshold?.toFixed(3)}</span></Td></tr>
            </tbody></Table>
            <p className="text-muted-foreground">אילו הוחל סף אחיד של 0.5 על אותו ציון, הקלט הזה היה {dec.flagged_at_threshold_0_5 ? "מסומן" : "לא מסומן"}. הספים לפי גיל הם ניסוי אקדמי שמשתמש במאפיין רגיש (גיל) בהחלטה, ואינם מדיניות רפואית מאומתת; השיפור בהוגנות הגיל ב־Validation לא נשמר ב־Test.</p>
          </div>
        ) : (
          <p className="mt-3 text-sm text-muted-foreground">בגישה זו סף אחיד של {dec.threshold_used.toFixed(2)} לכל הקלטים — אין ספים לפי קבוצה.</p>
        )}
      </section>

      <Note tone="warn">
        <Info className="me-1 inline size-3" />
        <b>איך לקרוא את ההסבר:</b> התרומות הן בסולם לוג׳יט של מודל אקדמי — אינן שינוי באחוזי הסתברות. מקדם גבוה משקף קשר סטטיסטי במאגר, לא סיבתיות ולא הוכחה לגורם סיכון רפואי. משתנים מספריים מנורמלים והבינאריים לא, ולכן גודל התרומות אינו משווה ישירות בין סוגי משתנים. ההסבר מתאר את החישוב בלבד: הוא אינו מוכיח שהמודל הוגן או מאומת קלינית. המערכת אב־טיפוס אקדמי, אינה לאבחון, והקלט אינו נשמר.
      </Note>
      {extra.map((n) => <Note key={n} tone="warn">{n}</Note>)}
    </>
  );
}
