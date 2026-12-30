"use client";
import * as React from "react";
import { CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Scatter, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { FlaskConical, RotateCcw } from "lucide-react";
import { AcademicBanner, Async, Bidi, ChartCard, ConfusionMatrix, ErrorBox, Note, PageHeader, Term } from "@/components/common";
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Label, Skeleton, Slider, Table, Td, Th, Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/primitives";
import { api, ApiError } from "@/lib/api";
import { MODEL_LABEL, num, pct, pp } from "@/lib/format";
import { useApi, useDebounced, type AsyncState } from "@/lib/hooks";
import { MODEL_IDS, type ExperimentRequest, type ExperimentResult, type ModelId, type SweepPoint } from "@/lib/types";
import { cn } from "@/lib/utils";

type Kind = "global" | "gender" | "age";
const GROUPS: Record<Exclude<Kind, "global">, string[]> = { gender: ["Female", "Male"], age: ["<60", "60-74", "75+"] };
const GROUP_HE: Record<string, string> = { Female: "נשים", Male: "גברים", "<60": "מתחת ל־60", "60-74": "60–74", "75+": "75 ומעלה" };

export default function ExperimentsPage() {
  const [model, setModel] = React.useState<ModelId>("threshold");
  const [kind, setKind] = React.useState<Kind>("age");
  const [global, setGlobal] = React.useState(0.095);
  const [dflt, setDflt] = React.useState(0.095);
  const [groupThr, setGroupThr] = React.useState<Record<string, number>>({ "<60": 0.02, "60-74": 0.13, "75+": 0.19, Female: 0.12, Male: 0.17 });
  const presets = useApi(() => api.presets(), "presets");
  const sweep = useApi(() => api.sweep(model), `sweep-${model}`);
  const [res, setRes] = React.useState<ExperimentResult | null>(null);
  const [err, setErr] = React.useState<ApiError | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [rtab, setRtab] = React.useState("performance");

  const base = model === "threshold" ? "baseline" : model;
  const original = React.useCallback(() => {
    const p = presets.data?.presets[base];
    if (!p) return null;
    if (model === "threshold") return { kind: "age" as Kind, global: p.global.default, dflt: p.age.default, groups: { ...p.age.thresholds, ...p.gender.thresholds } };
    return { kind: "global" as Kind, global: 0.5, dflt: 0.5, groups: {} as Record<string, number> };
  }, [presets.data, base, model]);

  const restore = React.useCallback(() => { const o = original(); if (!o) return; setKind(o.kind); setGlobal(o.global); setDflt(o.dflt); setGroupThr((g) => ({ ...g, ...o.groups })); }, [original]);
  // restore the research thresholds whenever the model changes or the presets arrive (state adjusted during render, not in an effect)
  const restoreKey = `${model}|${presets.data ? "ready" : "wait"}`;
  const [appliedKey, setAppliedKey] = React.useState("");
  if (presets.data && appliedKey !== restoreKey) { setAppliedKey(restoreKey); restore(); }

  const params = useDebounced({ model, kind, global, dflt, groupThr }, 250);
  React.useEffect(() => {
    const ctl = new AbortController();
    const body: ExperimentRequest = params.kind === "global"
      ? { model_id: params.model, kind: "global", threshold: params.global }
      : { model_id: params.model, kind: params.kind, default_threshold: params.dflt, group_thresholds: Object.fromEntries(GROUPS[params.kind].map((g) => [g, params.groupThr[g]])) };
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setLoading(true);
    api.experiment(body, ctl.signal).then((r) => { setRes(r); setErr(null); setLoading(false); })
      .catch((e) => { if ((e as Error).name === "AbortError") return; setErr(e instanceof ApiError ? e : new ApiError("network", String(e))); setRes(null); setLoading(false); });
    return () => ctl.abort();
  }, [params]);

  const refBody = React.useMemo<ExperimentRequest | null>(() => {
    const o0 = original(); if (!o0) return null;
    return o0.kind === "global" ? { model_id: model, kind: "global", threshold: o0.global }
      : { model_id: model, kind: o0.kind, default_threshold: o0.dflt, group_thresholds: Object.fromEntries(GROUPS[o0.kind].map((g) => [g, o0.groups[g]])) };
  }, [original, model]);
  const ref = useApi(() => (refBody ? api.experiment(refBody) : Promise.resolve(null)), `ref-${model}-${presets.data ? "ready" : "wait"}`);
  const refO = ref.data?.overall ?? null;

  const o = res?.overall; const h = res?.headline;
  const attrKey = kind === "gender" ? "gender" : "age_group_alt";
  const orig = original(); const isOriginal = orig && orig.kind === kind && Math.abs(orig.global - global) < 1e-9 && Math.abs(orig.dflt - dflt) < 1e-9 && (kind === "global" || GROUPS[kind].every((g) => Math.abs((orig.groups[g] ?? NaN) - groupThr[g]) < 1e-9));

  return (
    <>
      <PageHeader icon={<FlaskConical className="size-5" />} title="מעבדת ניסויים" subtitle="שנו את סף ההחלטה וראו מיד איך משתנים Recall, התרעות השווא וההוגנות. הניסוי מבוסס על ציוני Validation בלבד." />
      <AcademicBanner />
      <Note>המודל הסופי שנבחר (SMOTENC יחס 0.5 + סף 0.525) ניתן לבדיקה כאן: בחרו SMOTENC וסף אחיד 0.525. כל הניסויים על Validation בלבד.</Note>
      <div className="mb-6 rounded-lg border border-primary/25 bg-primary/5 px-3.5 py-2.5 text-[13px] leading-relaxed" role="note">
        <strong>שינוי הספים כאן אינו משנה את המודל שנבחר, את התוצאות השמורות או את ה־Test.</strong> הניסוי רץ על 1,022 רשומות Validation בלבד. ספים לפי קבוצה הם ניסוי אקדמי, לא מדיניות רפואית.
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,4fr)_minmax(0,7fr)]">
        <Card>
          <CardHeader><CardTitle>הגדרות</CardTitle><CardDescription>ל־Threshold (מחקר ראשון) הציונים הם של מודל הבסיס.</CardDescription></CardHeader>
          <CardContent className="space-y-5">
            <div className="space-y-1.5"><Label htmlFor="lab-model">מודל</Label>
              <select id="lab-model" data-testid="lab-model" className="h-10 w-full cursor-pointer rounded-lg border bg-card px-3 text-sm" value={model} onChange={(e) => setModel(e.target.value as ModelId)}>{MODEL_IDS.map((m) => <option key={m} value={m}>{MODEL_LABEL[m]}</option>)}</select></div>
            <div className="space-y-1.5"><Label><Term k="threshold">סוג סף</Term></Label>
              <Tabs value={kind} onValueChange={(v) => setKind(v as Kind)}><TabsList variant="segmented" aria-label="סוג סף"><TabsTrigger value="global" data-testid="kind-global">סף אחיד</TabsTrigger><TabsTrigger value="gender" data-testid="kind-gender">לפי מגדר</TabsTrigger><TabsTrigger value="age" data-testid="kind-age">לפי גיל</TabsTrigger></TabsList></Tabs></div>

            {kind === "global" ? (
              <SliderRow id="thr-global" label="סף החלטה" value={global} onChange={setGlobal} hint="סף נמוך יותר: יותר זיהוי, יותר התרעות שווא." />
            ) : (<>
              {GROUPS[kind].map((g) => <SliderRow key={g} id={`thr-${g}`} label={`סף — ${GROUP_HE[g]}`} value={groupThr[g]} onChange={(v) => setGroupThr((s) => ({ ...s, [g]: v }))} />)}
              <SliderRow id="thr-default" label="סף Fallback (קבוצה ללא סף ייעודי)" value={dflt} onChange={setDflt} term="fallback" />
            </>)}
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="outline" onClick={restore} data-testid="lab-restore"><RotateCcw className="size-4" /> חזרה להגדרות המחקר</Button>
              {isOriginal ? <Badge tone="accent">תואם להגדרות המחקר</Badge> : <Badge tone="warning">הגדרות ניסיוניות</Badge>}
            </div>
            <Async state={presets}>{(p) => <details className="text-xs text-muted-foreground"><summary className="cursor-pointer font-medium text-primary-fg">מידע נוסף על ספי המחקר</summary><p className="mt-2 leading-relaxed"><Bidi>{`ספי המחקר לגיל: ${Object.entries(p.presets.baseline.age.thresholds).map(([g, v]) => `${g}: ${v}`).join(" · ")} (ברירת מחדל ${p.presets.baseline.age.default}). ${p.note}`}</Bidi></p></details>}</Async>
          </CardContent>
        </Card>

        <div className="space-y-4" aria-live="polite" data-testid="lab-results">
          {err && <ErrorBox error={err} />}
          {!res && loading && <Skeleton className="h-96 w-full" />}
          {res && o && h && (
            <div className={cn("space-y-4 transition-opacity", loading && "opacity-60")}>
              <div className="flex flex-wrap items-center gap-2 text-sm" data-testid="lab-active-model"><span className="text-muted-foreground">המודל הפעיל:</span><Badge tone="primary">{MODEL_LABEL[model]}</Badge><span className="text-xs text-muted-foreground">מודל השוואה: הגדרות המחקר (לפני השינוי)</span></div>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                {([["Recall", "recall", o.recall, refO?.recall ?? null, true], ["Precision", "precision", o.precision, refO?.precision ?? null, true], ["FPR", "fpr", o.fpr, refO?.fpr ?? null, false], ["FNR", "fnr", o.fnr, refO?.fnr ?? null, false], ["F2", "f2", o.f2, refO?.f2 ?? null, true]] as [string, string, number | null, number | null, boolean][]).map(([l, t, v, r0, upGood]) => {
                  const d = v !== null && r0 !== null ? v - r0 : null; const flat = d !== null && Math.abs(d) < 0.0005;
                  const good = d !== null && !flat && (d > 0) === upGood;
                  return (
                  <Card key={l}><CardContent className="p-4"><div className="text-xs text-muted-foreground"><Term k={t}>{l}</Term></div><div className="num text-2xl font-bold" data-testid={`lab-${t}`}>{t === "f2" ? num(v) : pct(v)}</div>
                    <div className="mt-1 text-xs text-muted-foreground">לפני: <span className="num">{t === "f2" ? num(r0) : pct(r0)}</span></div>
                    <div data-testid={`lab-delta-${t}`} className={cn("mt-1 text-xs font-semibold", d === null || flat ? "text-muted-foreground" : good ? "text-success-fg" : "text-danger-fg")}>
                      {d === null ? "—" : flat ? "ללא שינוי" : <>{d > 0 ? "▲ עלייה" : "▼ ירידה"} <span className="num">{t === "f2" ? Math.abs(d).toFixed(3) : `${Math.abs(d * 100).toFixed(1)} נק׳`}</span> · {good ? "לטובה" : "לרעה"}</>}</div></CardContent></Card>); })}
              </div>
              <Tabs value={rtab} onValueChange={setRtab}>
                <TabsList aria-label="תוצאות הניסוי"><TabsTrigger value="performance" data-testid="lab-tab-performance">מטריצת בלבול</TabsTrigger><TabsTrigger value="fairness" data-testid="lab-tab-fairness">הוגנות</TabsTrigger><TabsTrigger value="sweep" data-testid="lab-tab-sweep">השפעת הסף</TabsTrigger></TabsList>
                <TabsContent value="performance">
                  <Card><CardContent className="pt-5"><ConfusionMatrix tp={o.tp} fn={o.fn} fp={o.fp} tn={o.tn} title={`מטריצת בלבול (Validation, ${res.n} רשומות)`} filename={`lab-confusion-${model}-validation`} /><p className="mt-2 text-xs text-muted-foreground">סומנו <span className="num">{res.n_flagged}</span> מתוך <span className="num">{res.n}</span>.</p></CardContent></Card>
                </TabsContent>
                <TabsContent value="fairness" className="space-y-4">
                  <Card><CardHeader><CardTitle className="text-base">פערי הוגנות</CardTitle></CardHeader><CardContent className="space-y-1 text-sm">
                  {[["פער Recall — מגדר", pp(h.gender_recall_gap)], ["פער Recall — גיל", pp(h.age_recall_gap)], ["Equalized Odds — מגדר", pp(h.eq_odds_gender)], ["Equalized Odds — גיל", pp(h.eq_odds_age)], ["Recall מינימלי — גיל", pct(h.min_group_recall_age)]].map(([k, v]) => (
                    <div key={k} className="flex justify-between border-b py-1"><span className="text-muted-foreground">{k}</span><span className="num font-semibold">{v}</span></div>))}
                  <div className="flex flex-wrap gap-2 pt-2"><Badge tone={h.meets_target_gender ? "success" : "danger"}>מגדר: {h.meets_target_gender ? "עומד ביעד" : "לא עומד"}</Badge><Badge tone={h.meets_target_age ? "success" : "danger"}>גיל: {h.meets_target_age ? "עומד ביעד" : "לא עומד"}</Badge></div>
                  <p className="pt-1 text-[11px] text-muted-foreground">עמידה ביעד ב־Validation אינה מבטיחה עמידה בנתונים חדשים.</p></CardContent></Card>
                  {kind !== "global" && (
                <Table data-testid="lab-groups"><thead><tr><Th>קבוצה</Th><Th>דוגמאות</Th><Th>חיוביים</Th><Th>Recall</Th><Th>FPR</Th><Th>TP</Th><Th>FN</Th><Th>FP</Th></tr></thead><tbody>
                  {Object.entries(res.fairness[attrKey].groups).map(([g, m]) => (<tr key={g}><Td dir="ltr" className="font-medium">{g}</Td><Td><span className="num">{m.n}</span></Td><Td><span className="num">{m.positives}</span></Td><Td><span className="num">{m.reliable_tpr ? pct(m.recall) : "לא מוגדר"}</span></Td><Td><span className="num">{m.reliable_fpr ? pct(m.fpr) : "לא מוגדר"}</span></Td><Td><span className="num">{m.tp}</span></Td><Td><span className="num">{m.fn}</span></Td><Td><span className="num">{m.fp}</span></Td></tr>))}</tbody></Table>)}
                </TabsContent>
                <TabsContent value="sweep" className="space-y-4">
                  <Sweep sweep={sweep} o={o} />
                </TabsContent>
              </Tabs>
            </div>)}
        </div>
      </div>

    </>
  );
}

function SliderRow({ id, label, value, onChange, term, hint }: { id: string; label: string; value: number; onChange: (v: number) => void; term?: string; hint?: string }) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between"><Label htmlFor={id}>{term ? <Term k={term}>{label}</Term> : <Term k="threshold">{label}</Term>}</Label><span className="num rounded-md bg-muted px-2 py-0.5 text-sm font-semibold" data-testid={`${id}-value`}>{value.toFixed(3)}</span></div>
      <Slider aria-label={label} value={[value]} min={0} max={1} step={0.005} onValueChange={([v]) => onChange(v)} id={id} data-testid={id} />
      {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
    </div>
  );
}

function Sweep({ sweep, o }: { sweep: AsyncState<{ points: SweepPoint[] }>; o: ExperimentResult["overall"] | undefined }) {
  return (
    <>
        <Async state={sweep} skeleton={<Skeleton className="h-80" />}>{(s) => {
        const line = s.points.map((p) => ({ fpr: p.fpr !== null ? p.fpr * 100 : null, recall: p.recall !== null ? p.recall * 100 : null }));
        const p05 = s.points.find((p) => Math.abs(p.threshold - 0.5) < 1e-9);
        return (<ChartCard title="Trade-off בין Recall ל־FPR (Validation)" filename="lab-tradeoff" csv={s.points.map((p) => ({ ...p }))} legendNote="Recall גבוה יותר דורש התרעות שווא רבות יותר. אין נקודה 'מושלמת'.">
          <div className="h-80" data-testid="chart-tradeoff"><ResponsiveContainer width="100%" height="100%"><ComposedChart margin={{ left: 14, top: 8, right: 12, bottom: 48 }}><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" dataKey="fpr" domain={[0, 100]} unit="%" height={50} label={{ value: "FPR", position: "insideBottom", offset: 0 }} /><YAxis type="number" dataKey="recall" domain={[0, 100]} unit="%" label={{ value: "Recall", angle: -90, position: "insideLeft" }} />
            <RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)}%` : "לא מוגדר")} /><Legend />
            <Line data={line} dataKey="recall" name="סף אחיד (כל הספים)" stroke="#94a3b8" dot={false} strokeWidth={2} isAnimationActive={false} />
            {p05 && p05.fpr !== null && p05.recall !== null && <Scatter data={[{ fpr: p05.fpr * 100, recall: p05.recall * 100 }]} dataKey="recall" name="סף 0.5" fill="#64748b" isAnimationActive={false} />}
            {o && o.fpr !== null && o.recall !== null && <Scatter data={[{ fpr: o.fpr * 100, recall: o.recall * 100 }]} dataKey="recall" name="הגדרה נוכחית" fill="#14b8a6" shape="diamond" isAnimationActive={false} />}
          </ComposedChart></ResponsiveContainer></div></ChartCard>); }}</Async>
      <Async state={sweep}>{(s) => {
        const rows = s.points.map((p) => ({ threshold: p.threshold, "פער מגדר": p.gender_recall_gap !== null ? p.gender_recall_gap * 100 : null, "פער גיל": p.age_recall_gap !== null ? p.age_recall_gap * 100 : null, F2: p.f2 !== null ? p.f2 * 100 : null }));
        return (<div className="mt-4"><ChartCard title="פערי הוגנות ו־F2 לפי סף אחיד" filename="lab-fairness-vs-threshold" csv={rows} description="סף אחיד אחד אינו סוגר את פער הגיל; לכן נבדקו ספים לפי קבוצה." legendNote="נק׳ אחוז / אחוז.">
          <div className="h-72"><ResponsiveContainer width="100%" height="100%"><ComposedChart data={rows} margin={{ left: 8, right: 12, top: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="threshold" type="number" domain={[0, 1]} /><YAxis unit="" /><RTooltip formatter={(v) => (typeof v === "number" ? v.toFixed(1) : "לא מוגדר")} /><Legend />
            <Line dataKey="פער מגדר" stroke="#7c3aed" dot={false} strokeWidth={2} isAnimationActive={false} connectNulls={false} /><Line dataKey="פער גיל" stroke="#f59e0b" dot={false} strokeWidth={2} isAnimationActive={false} /><Line dataKey="F2" stroke="#2563eb" dot={false} strokeWidth={2} isAnimationActive={false} /></ComposedChart></ResponsiveContainer></div></ChartCard></div>); }}</Async>
      <Note><Bidi>ספים חשופים לאופטימיות: הם נבחרו על Validation קטן (12–20 חיוביים בקבוצה). ב־Test פער הגיל של המודל שנבחר היה גדול בהרבה מ־Validation.</Bidi></Note>
    </>
  );
}
