"use client";
import * as React from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { AlertTriangle, FlaskConical, GitCompare, RotateCcw, Stethoscope } from "lucide-react";
import { ExplainPanel } from "@/components/explain";
import { AcademicBanner, ErrorBox, Note, PageHeader, Term } from "@/components/common";
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Input, Label, Skeleton, Table, Tabs, TabsContent, TabsList, TabsTrigger, Td, Th } from "@/components/ui/primitives";
import { api, ApiError } from "@/lib/api";
import { MODEL_IDS, type CompareResult, type ModelId, type PatientInput, type PredictResult } from "@/lib/types";
import { MODEL_KIND, MODEL_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

const schema = z.object({
  age: z.number({ error: "יש להזין גיל" }).min(0, "גיל מינימלי 0").max(120, "גיל מקסימלי 120"),
  gender: z.enum(["Female", "Male", "Other"], { error: "יש לבחור מגדר" }),
  hypertension: z.union([z.literal(0), z.literal(1)], { error: "יש לבחור" }),
  heart_disease: z.union([z.literal(0), z.literal(1)], { error: "יש לבחור" }),
  ever_married: z.enum(["Yes", "No"], { error: "יש לבחור" }),
  work_type: z.enum(["Private", "Self-employed", "Govt_job", "children", "Never_worked"], { error: "יש לבחור" }),
  Residence_type: z.enum(["Urban", "Rural"], { error: "יש לבחור" }),
  avg_glucose_level: z.number({ error: "יש להזין רמת גלוקוז" }).min(30, "מינימום 30 mg/dL").max(500, "מקסימום 500 mg/dL"),
  bmi: z.number({ error: "BMI חייב להיות מספר" }).min(8, "מינימום 8").max(100, "מקסימום 100").nullable(),
  smoking_status: z.enum(["formerly smoked", "never smoked", "smokes", "Unknown"], { error: "יש לבחור" }),
});
type FormValues = z.infer<typeof schema>;

const DEFAULTS: FormValues = { age: 67, gender: "Female", hypertension: 0, heart_disease: 0, ever_married: "Yes", work_type: "Private", Residence_type: "Urban", avg_glucose_level: 105, bmi: 28, smoking_status: "never smoked" };
const EXAMPLES: { id: string; label: string; v: FormValues }[] = [
  { id: "young", label: "דוגמה סינתטית א׳ — צעיר/ה, ללא גורמי סיכון", v: { age: 32, gender: "Female", hypertension: 0, heart_disease: 0, ever_married: "No", work_type: "Private", Residence_type: "Urban", avg_glucose_level: 86, bmi: 23.5, smoking_status: "never smoked" } },
  { id: "mid", label: "דוגמה סינתטית ב׳ — גיל 58, יתר לחץ דם", v: { age: 58, gender: "Male", hypertension: 1, heart_disease: 0, ever_married: "Yes", work_type: "Self-employed", Residence_type: "Rural", avg_glucose_level: 142, bmi: 31.2, smoking_status: "formerly smoked" } },
  { id: "old", label: "דוגמה סינתטית ג׳ — גיל 79, מחלת לב וגלוקוז גבוה", v: { age: 79, gender: "Female", hypertension: 1, heart_disease: 1, ever_married: "Yes", work_type: "Private", Residence_type: "Urban", avg_glucose_level: 228.7, bmi: 36.6, smoking_status: "formerly smoked" } },
];

const OPTS = {
  gender: [["Female", "נקבה"], ["Male", "זכר"], ["Other", "אחר"]], yn01: [["0", "לא"], ["1", "כן"]], yesno: [["Yes", "כן"], ["No", "לא"]],
  work: [["Private", "פרטי"], ["Self-employed", "עצמאי"], ["Govt_job", "ממשלתי"], ["children", "ילד/ה"], ["Never_worked", "מעולם לא עבד/ה"]],
  res: [["Urban", "עירוני"], ["Rural", "כפרי"]], smoke: [["never smoked", "לא עישן/ה"], ["formerly smoked", "עישן/ה בעבר"], ["smokes", "מעשן/ת"], ["Unknown", "לא ידוע"]],
} as const;

function Field({ label, error, children, hint }: { label: React.ReactNode; error?: string; children: React.ReactElement<{ id?: string }>; hint?: string }) {
  const id = React.useId();
  return (<div className="space-y-1.5"><Label htmlFor={id}>{label}</Label>{React.cloneElement(children, { id })}{hint && !error && <p className="text-xs text-muted-foreground">{hint}</p>}{error && <p role="alert" className="text-xs font-medium text-danger-fg">{error}</p>}</div>);
}
const selectCls = "h-10 w-full cursor-pointer rounded-lg border bg-card px-3 text-sm";

export default function PredictPage() {
  const { register, handleSubmit, reset, formState: { errors } } = useForm<FormValues>({ resolver: zodResolver(schema), defaultValues: DEFAULTS, mode: "onBlur" });
  const [modelId, setModelId] = React.useState<ModelId | "final">("threshold");
  const [busy, setBusy] = React.useState<"predict" | "compare" | null>(null);
  const [error, setError] = React.useState<ApiError | null>(null);
  const [single, setSingle] = React.useState<PredictResult | null>(null);
  const [compare, setCompare] = React.useState<CompareResult | null>(null);
  const [example, setExample] = React.useState<string | null>(null);
  const [rtab, setRtab] = React.useState("result");
  const [explained, setExplained] = React.useState<{ patient: PatientInput; model: ModelId | "final" } | null>(null);

  const run = (kind: "predict" | "compare") => handleSubmit(async (v) => {
    setBusy(kind); setError(null); setRtab("result");
    try {
      const patient = v as PatientInput;
      if (kind === "predict") { setSingle(await api.predict(modelId, patient)); setCompare(null); setExplained({ patient, model: modelId }); }
      else { setCompare(await api.predictCompare(patient)); setSingle(null); setExplained({ patient, model: "threshold" }); }
    } catch (e) { setError(e instanceof ApiError ? e : new ApiError("network", String(e))); setSingle(null); setCompare(null); setExplained(null); }
    finally { setBusy(null); }
  });
  const doReset = () => { reset(DEFAULTS); setSingle(null); setCompare(null); setError(null); setExample(null); setExplained(null); };
  const load = (id: string) => { const ex = EXAMPLES.find((e) => e.id === id)!; reset(ex.v); setExample(id); setSingle(null); setCompare(null); setError(null); setExplained(null); };
  const numReg = (n: "age" | "avg_glucose_level") => register(n, { valueAsNumber: true });

  return (
    <>
      <PageHeader icon={<Stethoscope className="size-5" />} title="ביצוע חיזוי" subtitle="הזינו מאפיינים וקבלו את סיווג המודלים המחקריים. זו הדגמה אקדמית, לא אבחון." />
      <AcademicBanner extra="התוצאה אינה הסתברות לשבץ עתידי, ותוצאה שלילית אינה אומרת שהאדם בריא." />
      <div className="grid gap-6 xl:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <Card>
          <CardHeader><CardTitle>מאפייני המטופל</CardTitle><CardDescription>הנתונים נשלחים רק לשרת המקומי לצורך החיזוי, ואינם נשמרים או נשלחים לשירותים חיצוניים.</CardDescription></CardHeader>
          <CardContent>
            <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="דוגמאות סינתטיות">
              {EXAMPLES.map((e) => (
                <button key={e.id} type="button" onClick={() => load(e.id)} data-testid={`example-${e.id}`}
                  className={cn("cursor-pointer rounded-full border px-3 py-1 text-xs transition-colors hover:bg-muted", example === e.id && "border-primary bg-primary/10 text-primary-fg")}><FlaskConical className="me-1 inline size-3" />{e.label}</button>))}
            </div>
            {example && <div className="mb-4"><Badge tone="warning">נתוני דוגמה סינתטיים — אינם מטופל אמיתי</Badge></div>}
            <form noValidate className="grid gap-4 sm:grid-cols-2" onSubmit={run("predict")} aria-label="טופס חיזוי">
              <fieldset className="rounded-xl border p-4 sm:col-span-2"><legend className="px-2 text-sm font-semibold text-primary-fg">מאפיינים דמוגרפיים</legend><div className="grid gap-4 sm:grid-cols-2">
              <Field label="גיל (שנים)" error={errors.age?.message}><Input type="number" step="any" inputMode="decimal" aria-invalid={!!errors.age} {...numReg("age")} /></Field>
              <Field label="מגדר" error={errors.gender?.message}><select className={selectCls} {...register("gender")}>{OPTS.gender.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              <Field label="נישאו אי פעם" error={errors.ever_married?.message}><select className={selectCls} {...register("ever_married")}>{OPTS.yesno.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              <Field label="סוג תעסוקה" error={errors.work_type?.message}><select className={selectCls} {...register("work_type")}>{OPTS.work.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              <Field label="אזור מגורים" error={errors.Residence_type?.message}><select className={selectCls} {...register("Residence_type")}>{OPTS.res.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              </div></fieldset>
              <fieldset className="rounded-xl border p-4 sm:col-span-2"><legend className="px-2 text-sm font-semibold text-primary-fg">נתונים רפואיים</legend><div className="grid gap-4 sm:grid-cols-2">
              <Field label="יתר לחץ דם" error={errors.hypertension?.message}><select className={selectCls} {...register("hypertension", { setValueAs: Number })}>{OPTS.yn01.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              <Field label="מחלת לב" error={errors.heart_disease?.message}><select className={selectCls} {...register("heart_disease", { setValueAs: Number })}>{OPTS.yn01.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              <Field label="רמת גלוקוז ממוצעת (mg/dL)" error={errors.avg_glucose_level?.message}><Input type="number" step="any" inputMode="decimal" aria-invalid={!!errors.avg_glucose_level} {...numReg("avg_glucose_level")} /></Field>
              <Field label="BMI (אופציונלי)" error={errors.bmi?.message} hint="ערך חסר יושלם בחציון, כמו באימון">
                <Input type="number" step="any" inputMode="decimal" aria-invalid={!!errors.bmi} {...register("bmi", { setValueAs: (v) => (v === "" || v === null || v === undefined ? null : Number(v)) })} />
              </Field>
              </div></fieldset>
              <fieldset className="rounded-xl border p-4 sm:col-span-2"><legend className="px-2 text-sm font-semibold text-primary-fg">הרגלי חיים</legend><div className="grid gap-4 sm:grid-cols-2">
              <Field label="מצב עישון" error={errors.smoking_status?.message}><select className={selectCls} {...register("smoking_status")}>{OPTS.smoke.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
              </div></fieldset>
              <div className="space-y-1.5 sm:col-span-2"><Label htmlFor="model">בחירת מודל</Label>
                <select id="model" data-testid="model-select" className={selectCls} value={modelId} onChange={(e) => setModelId(e.target.value as ModelId | "final")}>
                  {MODEL_IDS.map((m) => <option key={m} value={m}>{MODEL_LABEL[m]} — {MODEL_KIND[m]}{m === "threshold" ? " (ברירת מחדל)" : ""}</option>)}
                </select></div>

              <div className="flex flex-wrap gap-2 sm:col-span-2">
                <Button type="submit" data-testid="btn-predict" disabled={busy !== null}><Stethoscope className="size-4" /> {busy === "predict" ? "מחשב…" : "בצע חיזוי"}</Button>
                <Button type="button" variant="accent" data-testid="btn-compare" disabled={busy !== null} onClick={run("compare")}><GitCompare className="size-4" /> {busy === "compare" ? "משווה…" : "השווה את כל המודלים"}</Button>
                <Button type="button" variant="outline" onClick={doReset}><RotateCcw className="size-4" /> איפוס</Button>
              </div>
            </form>
          </CardContent>
        </Card>

        <div className="space-y-4" aria-live="polite">
          {error && <ErrorBox error={error} />}
          {busy && <Skeleton className="h-64 w-full" />}
          {!busy && !error && !single && !compare && (
            <Card className="border-dashed"><CardContent className="grid place-items-center gap-2 py-16 text-center text-muted-foreground"><Stethoscope className="size-8" /><p>בחרו דוגמה או מלאו את הטופס, ולחצו על &quot;בצע חיזוי&quot;.</p></CardContent></Card>)}
          {(single || compare) && !busy && !error && (
            <Tabs value={rtab} onValueChange={setRtab}>
              <TabsList aria-label="תוצאות החיזוי"><TabsTrigger value="result" data-testid="tab-result">{compare ? "השוואת מודלים" : "תוצאה"}</TabsTrigger><TabsTrigger value="explain" data-testid="tab-explain">הסבר החלטה</TabsTrigger></TabsList>
              <TabsContent value="result">{single ? <SingleResult r={single} /> : compare ? <CompareView c={compare} /> : null}</TabsContent>
              <TabsContent value="explain">{explained && <ExplainPanel key={JSON.stringify(explained)} patient={explained.patient} initialModel={explained.model} />}</TabsContent>
            </Tabs>)}
          <Note>הציון אינו הסתברות רפואית: לאחר איזון או שינוי סף הוא אינו משקף שכיחות ממשית (<Term k="calibrated">ציון לא מכויל</Term>). ההסבר מתאר את חישוב המודל בלבד, ואינו מעיד על סיבתיות או על הוגנות.</Note>
        </div>
      </div>
    </>
  );
}

function SingleResult({ r }: { r: PredictResult }) {
  return (
    <Card data-testid="single-result" className={cn("overflow-hidden", r.flagged ? "border-warning/60" : "border-primary/30")}>
      <div className={cn("h-1.5", r.flagged ? "bg-warning" : "bg-primary/60")} />
      <CardHeader>
        <div className="flex flex-wrap items-center gap-2"><CardTitle className="text-lg">{r.display_name}</CardTitle>{r.is_default && <Badge tone="accent">ברירת מחדל</Badge>}<Badge>{MODEL_KIND[r.model_id]}</Badge></div>
        <CardDescription>תוצאת הסיווג של המודל המחקרי (פלט אקדמי, לא אבחנה)</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className={cn("rounded-xl p-4 text-lg font-semibold", r.flagged ? "bg-warning/15" : "bg-muted")} data-testid="result-label">{r.flagged ? "סומן על ידי המודל המחקרי" : "לא סומן על ידי המודל המחקרי"}</div>
        <p className="text-sm text-muted-foreground">{r.flagged ? "הסימון אינו אבחנה ואינו המלצה לטיפול. מרבית המסומנים אינם חווים שבץ (Precision נמוך במחקר)." : "תוצאה שלילית אינה מעידה על כך שהאדם בריא, ואינה הבטחה לסיכון נמוך."}</p>
        <dl className="grid grid-cols-2 gap-3 text-sm">
          <div className="rounded-lg bg-muted p-3"><dt className="text-xs text-muted-foreground">ציון המודל (לא הסתברות)</dt><dd className="num text-xl font-bold" data-testid="result-score">{r.score.toFixed(4)}</dd></div>
          <div className="rounded-lg bg-muted p-3"><dt className="text-xs text-muted-foreground"><Term k="threshold">סף ההחלטה</Term> שנעשה בו שימוש</dt><dd className="num text-xl font-bold" data-testid="result-threshold">{r.threshold_used.toFixed(4)}</dd></div>
          <div className="rounded-lg bg-muted p-3"><dt className="text-xs text-muted-foreground">קבוצת גיל (לצורך הסף)</dt><dd className="font-semibold">{r.age_group ?? "לא רלוונטי — סף אחיד"}</dd></div>
          <div className="rounded-lg bg-muted p-3"><dt className="text-xs text-muted-foreground">סוג התערבות</dt><dd className="font-semibold">{MODEL_KIND[r.model_id]}</dd></div>
        </dl>
        {r.notes.map((n) => <Note key={n} tone="warn">{n}</Note>)}
        <details className="text-xs text-muted-foreground"><summary className="cursor-pointer font-medium">מגבלות התוצאה</summary><ul className="mt-2 list-disc space-y-1 ps-5">{r.disclaimers.map((d) => <li key={d}>{d}</li>)}</ul></details>
      </CardContent>
    </Card>
  );
}

function CompareView({ c }: { c: CompareResult }) {
  const agree = c.agreement === "all agree";
  return (
    <Card data-testid="compare-result">
      <CardHeader><CardTitle className="text-lg">השוואת חמש הגישות</CardTitle>
        <CardDescription className="flex flex-wrap items-center gap-2">
          <Badge tone={agree ? "success" : "warning"}>{agree ? "כל המודלים מסכימים" : "המודלים אינם מסכימים"}</Badge>
          <span><span className="num">{c.n_flagged}</span> מתוך <span className="num">{c.n_models}</span> סימנו</span></CardDescription></CardHeader>
      <CardContent className="space-y-3">
        <Table><thead><tr><Th>גישה</Th><Th>התערבות</Th><Th>ציון</Th><Th>סף</Th><Th>החלטה</Th></tr></thead><tbody>
          {c.results.map((r) => (
            <tr key={r.model_id} className={r.is_default ? "bg-accent/10" : ""}>
              <Td className="font-medium">{r.display_name}{r.is_default && <Badge tone="accent" className="ms-2">נבחר</Badge>}</Td><Td>{MODEL_KIND[r.model_id]}</Td>
              <Td><span className="num">{r.score.toFixed(4)}</span></Td><Td><span className="num">{r.threshold_used.toFixed(3)}</span></Td>
              <Td><Badge tone={r.flagged ? "warning" : "neutral"}>{r.flagged ? "סומן" : "לא סומן"}</Badge></Td></tr>))}
        </tbody></Table>
        <div className="space-y-1.5" aria-label="ציון מול סף">{c.results.map((r) => (
          <div key={r.model_id} className="flex items-center gap-2 text-xs"><span className="w-44 shrink-0">{MODEL_LABEL[r.model_id]}</span>
            <div className="relative h-3 flex-1 rounded-full bg-muted" dir="ltr"><div className={cn("h-3 rounded-full", r.flagged ? "bg-warning" : "bg-primary/60")} style={{ width: `${Math.min(100, r.score * 100)}%` }} /><div className="absolute top-[-2px] h-4 w-0.5 bg-foreground" style={{ left: `${Math.min(100, r.threshold_used * 100)}%` }} title={`סף ${r.threshold_used}`} /></div></div>))}
          <p className="text-[11px] text-muted-foreground">הקו השחור = סף ההחלטה של כל גישה.</p></div>
        <Note tone="warn"><AlertTriangle className="me-1 inline size-3" />{c.note}</Note>
      </CardContent>
    </Card>
  );
}




