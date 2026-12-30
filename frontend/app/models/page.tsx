"use client";
import * as React from "react";
import { Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Scatter, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { Award, BarChart3, FileSpreadsheet, Gauge, Scale, ShieldAlert, Target } from "lucide-react";
import { AcademicBanner, Async, Bidi, ChartCard, ConfusionMatrix, Note, PageHeader, Section, StatCard, Term, TermsLegend, TransparencyCard } from "@/components/common";
import { FinalModelTab } from "@/components/final-model";
import { SplitTabs, SPLIT_NOTE } from "@/components/split-tabs";
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton, Table, Tabs, TabsContent, TabsList, TabsTrigger, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { downloadCsv } from "@/lib/export";
import { int, MODEL_COLOR, MODEL_KIND, MODEL_LABEL, MODEL_SHORT, num, pct } from "@/lib/format";
import { useApi } from "@/lib/hooks";
import { MODEL_IDS, type ModelId, type ModelMetrics, type SplitName } from "@/lib/types";
import { cn } from "@/lib/utils";

const ABOUT: Record<ModelId, { what: string; pros: string[]; cons: string[]; term: string }> = {
  baseline: { term: "recall", what: "Logistic Regression רגיל, ללא התערבות, סף 0.5. נקודת ייחוס.", pros: ["פשוט ושקוף", "Accuracy גבוה"], cons: ["כמעט אינו מזהה מקרי שבץ בסף 0.5 (Recall נמוך מאוד)", "'הוגנות' לכאורה נובעת מכישלון אחיד"] },
  oversampling: { term: "oversampling", what: "שכפול אקראי של חיוביים באימון (יחס 0.5), סף 0.5.", pros: ["מגדיל Recall משמעותית", "פשוט"], cons: ["שכפול מדויק עלול לגרום ל־Overfitting", "התרעות שווא רבות, פער גיל גדול"] },
  smotenc: { term: "smotenc", what: "יצירת חיוביים סינתטיים (SMOTENC) באימון בלבד, יחס 0.5, סף 0.5.", pros: ["מגדיל Recall", "פער מגדר קטן ב־Validation"], cons: ["2.9% מהסינתטיים לא עקביים ב־BMI (תוקן בניסוי רגישות ללא השפעה)", "פער גיל גדול"] },
  class_weighting: { term: "class_weighting", what: "משקלי מחלקות בפונקציית ההפסד (N/(K·nⱼ)), ללא שינוי נתונים, סף 0.5.", pros: ["Recall הגבוה ביותר", "ללא נתונים סינתטיים"], cons: ["שיעור התרעות שווא הגבוה ביותר", "פער גיל גדול"] },
  chosen: { term: "smotenc", what: "Logistic Regression עם SMOTENC (יחס 0.5) באימון, וסף החלטה אחד 0.525 לכולם (Pre-processing + Post-processing).", pros: ["Accuracy מעל 85% (דרישת המרצה)", "Recall גבוה יחסית ו־Disparate Impact 0.95", "ללא ספי גיל או מגדר"], cons: ["פער Recall לפי מגדר חורג ב־0.2 נק׳ מהיעד ב־Test", "פער גיל גדול מאוד, ויעדו אינו בר־השגה יחד עם Accuracy ≥85%", "הבחירה צרה: רק הסף 0.525 עומד בכל הכללים ב־Validation"] },
  threshold: { term: "threshold_adjustment", what: "אותו מודל Baseline, אך סף שונה לכל קבוצת גיל (Post-processing, ללא אימון מחדש).", pros: ["צמצם את פער הגיל ב־Validation", "אין אימון מחדש"], cons: ["השיפור בהוגנות לא נשמר ב־Test", "שימוש במאפיין רגיש בכלל ההחלטה", "התרעות שווא רבות ופער מגדר"] },
};

const STAGE: Record<ModelId, string> = {
  baseline: "נקודת ייחוס: מודל בסיס (ללא התערבות)",
  oversampling: "שלב 1 · Pre-processing: שינוי הנתונים לפני האימון",
  smotenc: "שלב 1 · Pre-processing: שינוי הנתונים לפני האימון",
  class_weighting: "שלב 2 · In-processing: שינוי תהליך האימון",
  chosen: "המודל הסופי · Pre-processing + Post-processing",
  threshold: "שלב 3 · Post-processing: שינוי ההחלטה אחרי האימון (מחקר ראשון)",
};

type Overall = ModelMetrics["overall"];
/** Fixed colour per metric: the same metric has the same colour in every chart on this screen. */
const METRICS: { key: keyof Overall; label: string; term: string; color: string }[] = [
  { key: "accuracy", label: "Accuracy", term: "accuracy", color: "#64748b" }, { key: "balanced_accuracy", label: "Balanced Acc.", term: "balanced_accuracy", color: "#0ea5e9" },
  { key: "precision", label: "Precision", term: "precision", color: "#14b8a6" }, { key: "recall", label: "Recall", term: "recall", color: "#2563eb" },
  { key: "f1", label: "F1", term: "f1", color: "#a855f7" }, { key: "f2", label: "F2", term: "f2", color: "#7c3aed" },
  { key: "fpr", label: "FPR", term: "fpr", color: "#f59e0b" }, { key: "fnr", label: "FNR", term: "fnr", color: "#dc2626" },
  { key: "roc_auc", label: "ROC-AUC", term: "roc_auc", color: "#475569" }, { key: "pr_auc", label: "PR-AUC", term: "pr_auc", color: "#0f766e" },
];
const FAIR: { key: keyof ModelMetrics["headline"]; label: string; term: string; ratio?: boolean }[] = [
  { key: "gender_recall_gap", label: "פער Recall — מגדר", term: "recall_gap" }, { key: "age_recall_gap", label: "פער Recall — גיל", term: "recall_gap" },
  { key: "eq_odds_gender", label: "Equalized Odds — מגדר", term: "equalized_odds" }, { key: "eq_odds_age", label: "Equalized Odds — גיל", term: "equalized_odds" },
  { key: "dp_diff_gender", label: "Demographic Parity — מגדר", term: "demographic_parity" }, { key: "dp_diff_age", label: "Demographic Parity — גיל", term: "demographic_parity" },
  { key: "disp_impact_gender", label: "Disparate Impact — מגדר", term: "disparate_impact", ratio: true }, { key: "disp_impact_age", label: "Disparate Impact — גיל", term: "disparate_impact", ratio: true },
];
const GAP_COLOR = { gender: "#7c3aed", age: "#db2777" };
const VERY_LOW_RECALL = 0.1; // below this a small fairness gap reflects uniform failure, not fairness
const ov = (m: ModelMetrics, k: keyof Overall) => m.overall[k] as number | null;
const fmtMetric = (k: keyof Overall, v: number | null) => (k === "roc_auc" || k === "pr_auc" || k === "f2" ? num(v) : pct(v));
/** Gaps between groups are percentage POINTS ("נק׳"), never a percentage. */
const gp = (v: number | null | undefined) => (v === null || v === undefined ? "לא מוגדר" : `${(v * 100).toFixed(1)} נק׳`);
const fv = (m: ModelMetrics, f: (typeof FAIR)[number]) => { const v = m.headline[f.key] as number | null; return f.ratio ? num(v, 2) : gp(v); };
const splitName = (s: SplitName) => (s === "validation" ? "Validation" : "Test");

export default function ModelsPage() {
  const [split, setSplit] = React.useState<SplitName>("validation");
  const [shown, setShown] = React.useState<ModelId[]>([...MODEL_IDS]);
  const [tab, setTab] = React.useState("overview");
  const [confModel, setConfModel] = React.useState<ModelId>("chosen");
  const toggleModel = (id: ModelId) => setShown((s) => (s.includes(id) ? (s.length > 1 ? s.filter((x) => x !== id) : s) : MODEL_IDS.filter((m) => m === id || s.includes(m))));
  const [chartMetrics, setChartMetrics] = React.useState<string[]>(["recall", "precision", "fpr", "f2"]);
  const all = useApi(() => Promise.all(MODEL_IDS.map((id) => api.metrics(id, split))), `all-${split}`);
  const conf = useApi(() => Promise.all(MODEL_IDS.map((id) => api.confusion(id, split))), `conf-${split}`);
  const curves = useApi(() => Promise.all(MODEL_IDS.map((id) => api.curves(id, split))), `curves-${split}`);
  const dist = useApi(() => Promise.all(MODEL_IDS.map((id) => api.trainDist(id))), "dist");
  const research = useApi(() => api.research(), "research");

  const csvRows = (ms: ModelMetrics[]) => ms.map((m) => ({ model: MODEL_LABEL[m.model_id], intervention: MODEL_KIND[m.model_id], split: m.dataset_split, tp: m.overall.tp, fn: m.overall.fn, fp: m.overall.fp, tn: m.overall.tn,
    ...Object.fromEntries(METRICS.map((x) => [x.key, m.overall[x.key]])), ...Object.fromEntries(FAIR.map((x) => [x.key, m.headline[x.key] as number | null])) }));
  const allShown = shown.length === MODEL_IDS.length;

  return (
    <>
      <PageHeader icon={<BarChart3 className="size-5" />} title="השוואת מודלים" subtitle="המודל שנבחר (Logistic Regression + SMOTENC + סף 0.525) מושווה לחמש הגישות של המחקר הראשון, על אותם נתונים ואותה חלוקה. אין גישה שהיא הטובה ביותר בכל המדדים." />
      <AcademicBanner />
      <div className="mb-5 flex flex-wrap items-center gap-3"><SplitTabs value={split} onChange={setSplit} /><span className="text-sm text-muted-foreground"><Bidi>{SPLIT_NOTE[split]}</Bidi></span></div>

      <Async state={all} skeleton={<div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-28" />)}</div>}>{(ms) => {
        const base = ms.find((m) => m.model_id === "baseline")!, sel = ms.find((m) => m.model_id === "chosen")!;
        const cand = ms.filter((m) => m.model_id !== "baseline" && ov(m, "recall") !== null);
        const top = cand.reduce((a, b) => ((ov(b, "recall") ?? 0) > (ov(a, "recall") ?? 0) ? b : a));
        return (
          <section aria-label="מדדי מפתח" className="mb-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4" data-testid="kpi-cards">
            <StatCard label="Recall — מודל בסיס" value={pct(ov(base, "recall"))} hint={`Accuracy ${pct(ov(base, "accuracy"))}, אך כמעט אין זיהוי`} icon={<Target className="size-5" />} tone="danger" term="recall" />
            <StatCard label="Recall הגבוה ביותר" value={pct(ov(top, "recall"))} hint={`${MODEL_LABEL[top.model_id]} · במחיר FPR ${pct(ov(top, "fpr"))}`} icon={<Gauge className="size-5" />} tone="primary" delay={0.05} />
            <StatCard label="המודל הנבחר: Recall / FPR" value={<span className="num">{pct(ov(sel, "recall"))} / {pct(ov(sel, "fpr"))}</span>} hint={`${splitName(split)} · שיעור זיהוי / התרעות שווא`} icon={<Award className="size-5" />} tone="accent" delay={0.1} />
            <StatCard label="פער גיל במודל הנבחר" value={gp(sel.headline.age_recall_gap)} hint="יעד: עד 5 נק׳. לא עומד: שיעורי השבץ שונים מאוד בין קבוצות הגיל" icon={<Scale className="size-5" />} tone="danger" delay={0.15} />
          </section>
        );
      }}</Async>
      <p className="mb-5 text-xs text-muted-foreground"><Bidi>המודל הנבחר עומד ב־Accuracy ≥85% וב־Disparate Impact, חורג ב־0.2 נק׳ מיעד פער המגדר ואינו עומד ביעד הגיל: הוא אינו מודל הוגן לחלוטין. ב־Test פירוט מלא יש למדדים הכלליים ולמגדר בלבד (ללא טבלאות לפי קבוצות גיל). בשורת Threshold (מחקר ראשון) השיפור בפער הגיל ב־Validation לא נשמר ב־Test. פער קטן אינו הצלחה כאשר Recall נמוך מאוד.</Bidi></p>

      <div className="mb-4 flex flex-wrap items-center gap-2" role="group" aria-label="בחירת גישות להשוואה" data-testid="model-picker">
        <span className="text-sm font-medium">גישות להשוואה:</span>
        {MODEL_IDS.map((id) => { const on = shown.includes(id); return (
          <button key={id} type="button" aria-pressed={on} data-testid={`pick-${id}`} onClick={() => toggleModel(id)} className={cn("inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs transition-colors", on ? "border-primary bg-primary/10 text-primary-fg" : "text-muted-foreground hover:bg-muted")}>
            <span className="size-2.5 rounded-full" style={{ background: MODEL_COLOR[id] }} aria-hidden />{MODEL_SHORT[id]}
          </button>); })}
      </div>

      <Tabs value={tab} onValueChange={setTab}>
        <TabsList aria-label="לשוניות השוואת המודלים" className="mb-4">
          <TabsTrigger value="overview" data-testid="tab-overview">סקירה כללית</TabsTrigger>
          <TabsTrigger value="performance" data-testid="tab-performance">מדדי ביצועים</TabsTrigger>
          <TabsTrigger value="fairness" data-testid="tab-fairness">מדדי הוגנות</TabsTrigger>
          <TabsTrigger value="confusion" data-testid="tab-confusion">מטריצות בלבול</TabsTrigger>
          <TabsTrigger value="curves" data-testid="tab-curves">עקומות ROC + PR</TabsTrigger>
          <TabsTrigger value="final" data-testid="tab-final">דרישות וטבלאות ערכים</TabsTrigger>
        </TabsList>

        {/* ───────── סקירה כללית ───────── */}
        <TabsContent value="overview" className="space-y-8">
          <Section title="המודלים בקצרה" description="המודל שנבחר ראשון, ואחריו הגישות של המחקר הראשון לפי שלבי ההתערבות. פרטים מלאים בלשוניות מדדי הביצועים, ההוגנות ומטריצות הבלבול.">
            <Async state={all} skeleton={<div className="grid gap-4 lg:grid-cols-3">{Array.from({ length: 5 }).map((_, i) => <Skeleton key={i} className="h-56" />)}</div>}>{(ms) => (
              <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3" data-testid="model-cards">
                {ms.filter((m) => shown.includes(m.model_id)).map((m) => { const a = ABOUT[m.model_id], sel = m.model_id === "chosen", lowRecall = (ov(m, "recall") ?? 1) < VERY_LOW_RECALL;
                  return (
                    <Card key={m.model_id} data-testid={`model-card-${m.model_id}`} className={cn("border-t-4", sel && "ring-1 ring-accent/40")} style={{ borderTopColor: MODEL_COLOR[m.model_id] }}>
                      <CardHeader>
                        <div className="text-[11px] font-medium text-muted-foreground"><Bidi>{STAGE[m.model_id]}</Bidi></div>
                        <div className="flex flex-wrap items-center gap-2"><CardTitle className="text-base"><Term k={a.term}>{MODEL_LABEL[m.model_id]}</Term></CardTitle><Badge tone="primary">{MODEL_KIND[m.model_id]}</Badge>{sel && <Badge tone="accent"><Award className="size-3" /> המודל הסופי שנבחר</Badge>}</div>
                        <CardDescription><Bidi>{a.what}</Bidi></CardDescription>
                      </CardHeader>
                      <CardContent className="space-y-3">
                        <div className="grid grid-cols-4 gap-1.5 text-center text-[11px]">
                          <div className="rounded-lg bg-success/10 p-1.5"><div className="num text-base font-bold text-success-fg">{m.overall.tp}</div>TP</div>
                          <div className="rounded-lg bg-danger/10 p-1.5"><div className="num text-base font-bold text-danger-fg">{m.overall.fn}</div>FN</div>
                          <div className="rounded-lg bg-warning/15 p-1.5"><div className="num text-base font-bold text-warning-fg">{m.overall.fp}</div>FP</div>
                          <div className="rounded-lg bg-muted p-1.5"><div className="num text-base font-bold">{m.overall.tn}</div>TN</div>
                        </div>
                        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
                          {([["recall", "Recall"], ["fpr", "FPR"], ["precision", "Precision"], ["f2", "F2"]] as [keyof Overall, string][]).map(([k, l]) => (
                            <div key={k} className="flex justify-between gap-2 border-b py-1"><dt className="text-muted-foreground"><Term k={k}>{l}</Term></dt><dd className="num font-semibold">{fmtMetric(k, ov(m, k))}</dd></div>))}
                          <div className="flex justify-between gap-2 border-b py-1"><dt className="text-muted-foreground">פער גיל</dt><dd className="num font-semibold">{gp(m.headline.age_recall_gap)}</dd></div>
                          <div className="flex justify-between gap-2 border-b py-1"><dt className="text-muted-foreground">פער מגדר</dt><dd className="num font-semibold">{gp(m.headline.gender_recall_gap)}</dd></div>
                        </dl>
                        {lowRecall && <p className="flex items-start gap-1 rounded-md bg-warning/10 px-2 py-1 text-xs"><ShieldAlert className="mt-0.5 size-3.5 shrink-0 text-warning-fg" aria-hidden />פער קטן אינו הצלחה: Recall נמוך מאוד, כך שהמודל כמעט אינו מזהה אף קבוצה.</p>}
                        {sel && <p className="text-xs text-muted-foreground">נבחר לפי כללי הבחירה (D-56) על Validation בלבד; פירוט בלשונית הדרישות. לא כמודל הטוב ביותר בכל המדדים ולא כמודל הוגן לחלוטין.</p>}
                        <details className="text-xs"><summary className="cursor-pointer font-medium text-primary-fg">יתרונות וחסרונות</summary>
                          <div className="mt-2 grid gap-2 sm:grid-cols-2"><div><div className="mb-1 font-semibold text-success-fg">יתרונות</div><ul className="list-disc space-y-0.5 ps-4">{a.pros.map((p) => <li key={p}><Bidi>{p}</Bidi></li>)}</ul></div>
                            <div><div className="mb-1 font-semibold text-danger-fg">חסרונות</div><ul className="list-disc space-y-0.5 ps-4">{a.cons.map((p) => <li key={p}><Bidi>{p}</Bidi></li>)}</ul></div></div></details>
                      </CardContent>
                    </Card>); })}
              </div>)}</Async>
          </Section>

          <Section title="גרף השוואה מרכזי" description="Recall, Precision והתרעות שווא (FPR) לכל גישה. עמודה חסרה = ערך לא מוגדר.">
            <Async state={all} skeleton={<Skeleton className="h-80" />}>{(ms) => <MetricsChart ms={ms.filter((m) => shown.includes(m.model_id))} keys={["recall", "precision", "fpr"]} split={split} filename={`overview-recall-precision-fpr-${split}`} testId="chart-overview" />}</Async>
          </Section>

          <Section title="שיפור ב־Recall לעומת מחיר בהתרעות שווא" description="שינוי מול מודל הבסיס, באותו סט נתונים. ▲ עלייה, ▼ ירידה, בנקודות אחוז. עלייה ב־Recall איננה שיפור נקי: היא באה עם עלייה בהתרעות שווא.">
            <Async state={all} skeleton={<Skeleton className="h-40" />}>{(ms) => { const b = ms.find((m) => m.model_id === "baseline")!;
              const arrow = (d: number | null) => (d === null ? "לא מוגדר" : `${d >= 0 ? "▲" : "▼"} ${Math.abs(d * 100).toFixed(1)} נק׳`);
              return (<Table data-testid="delta-table"><thead><tr><Th>גישה</Th><Th>שלב</Th><Th><Term k="recall">Recall</Term></Th><Th>שינוי ב־Recall</Th><Th><Term k="fpr">FPR</Term></Th><Th>שינוי ב־FPR</Th></tr></thead><tbody>
                {ms.filter((m) => shown.includes(m.model_id)).map((m) => { const dr = ov(m, "recall") !== null && ov(b, "recall") !== null ? ov(m, "recall")! - ov(b, "recall")! : null; const df = ov(m, "fpr") !== null && ov(b, "fpr") !== null ? ov(m, "fpr")! - ov(b, "fpr")! : null;
                  return (<tr key={m.model_id} className={m.model_id === "chosen" ? "bg-accent/10" : ""}><Td className="font-medium">{MODEL_LABEL[m.model_id]}</Td><Td>{MODEL_KIND[m.model_id]}</Td><Td><span className="num font-semibold">{pct(ov(m, "recall"))}</span></Td>
                    <Td><span className={cn("num font-semibold", m.model_id !== "baseline" && "text-success-fg")}>{m.model_id === "baseline" ? "נקודת ייחוס" : arrow(dr)}</span></Td><Td><span className="num font-semibold">{pct(ov(m, "fpr"))}</span></Td>
                    <Td><span className={cn("num font-semibold", m.model_id !== "baseline" && "text-danger-fg")}>{m.model_id === "baseline" ? "נקודת ייחוס" : arrow(df)}</span></Td></tr>); })}</tbody></Table>); }}</Async>
          </Section>

          <Section title="התפלגות הנתונים לפני ואחרי איזון (סט האימון)" description="האיזון מתבצע על סט האימון בלבד; Validation ו־Test לא משתנים.">
            <Async state={dist} skeleton={<Skeleton className="h-64" />}>{(ds) => (
              <div className="grid gap-4 md:grid-cols-2">{ds.slice(0, 4).map((d) => (
                <Card key={d.model_id}><CardHeader><CardTitle className="text-base">{MODEL_LABEL[d.model_id]}</CardTitle><CardDescription><Bidi>{d.mechanism}</Bidi></CardDescription></CardHeader><CardContent>
                  <Table><thead><tr><Th>מצב</Th><Th>חיוביים</Th><Th>שליליים</Th><Th>% חיוביים</Th></tr></thead><tbody>{d.rows.filter((r, i) => i === 0 || (d.selected_ratio !== undefined && Math.abs((r.ratio ?? -1) - d.selected_ratio) < 1e-9)).map((r) => (
                    <tr key={r.setting}><Td className="text-xs"><Bidi>{r.setting}</Bidi></Td><Td><span className="num">{int(r.positives)}</span></Td><Td><span className="num">{int(r.negatives)}</span></Td><Td><span className="num">{(() => { const v = r["positive_share_%"] ?? r.positive_share_pct; return v === undefined || v === null ? "לא מוגדר" : `${v.toFixed(1)}%`; })()}</span></Td></tr>))}</tbody></Table>
                  {d.class_weights && <p className="mt-2 text-xs">משקלים: מחלקה 0 = <span className="num">{d.class_weights["0"].toFixed(3)}</span>, מחלקה 1 = <span className="num">{d.class_weights["1"].toFixed(3)}</span></p>}</CardContent></Card>))}</div>)}</Async>
            <Async state={research}>{(r) => <p className="mt-3 text-xs text-muted-foreground"><Bidi>{`Threshold Adjustment אינו משנה את הנתונים: הוא פועל על ציוני ה־Baseline. מגבלות: ${(r.limitations ?? []).slice(0, 2).join(" ")}`}</Bidi></p>}</Async>
          </Section>
        </TabsContent>

        {/* ───────── מדדי ביצועים ───────── */}
        <TabsContent value="performance" className="space-y-8">
          <Section title="טבלת מדדי ביצועים" description="כל מדדי הביצועים לכל גישה. ערך שאינו מוגדר מוצג 'לא מוגדר' (לא 0). ROC-AUC ו־PR-AUC מבוססים על הציון ואינם תלויי סף; ל־Threshold Adjustment הם זהים ל־Baseline.">
            <Async state={all} skeleton={<Skeleton className="h-64" />}>{(ms) => (<>
              <div className="mb-2 flex flex-wrap items-center justify-end gap-2"><span className="text-xs text-muted-foreground" data-testid="csv-scope">{allShown ? "הקובץ כולל את כל ששת המודלים" : `הקובץ כולל רק את הגישות שנבחרו (${shown.length} מתוך ${MODEL_IDS.length})`}</span>
                <Button size="sm" variant="outline" data-testid="export-csv" onClick={() => downloadCsv(`fairmed-model-comparison-${split}${allShown ? "" : "-selected"}.csv`, csvRows(ms.filter((m) => shown.includes(m.model_id))))}><FileSpreadsheet className="size-4" /> ייצוא ל־CSV</Button></div>
              <Table data-testid="comparison-table"><thead><tr><Th>גישה</Th><Th>התערבות</Th><Th>TP</Th><Th>FN</Th><Th>FP</Th>{METRICS.map((x) => <Th key={x.key}><Term k={x.term}>{x.label}</Term></Th>)}</tr></thead>
                <tbody>{ms.filter((m) => shown.includes(m.model_id)).map((m) => (<tr key={m.model_id} className={m.model_id === "chosen" ? "bg-accent/10" : ""}><Td className="whitespace-nowrap font-medium"><span className="me-2 inline-block size-2.5 rounded-full align-middle" style={{ background: MODEL_COLOR[m.model_id] }} aria-hidden />{MODEL_LABEL[m.model_id]}</Td><Td>{MODEL_KIND[m.model_id]}</Td>
                  <Td><span className="num">{m.overall.tp}</span></Td><Td><span className="num">{m.overall.fn}</span></Td><Td><span className="num">{m.overall.fp}</span></Td>
                  {METRICS.map((x) => <Td key={x.key}><span className="num">{fmtMetric(x.key, ov(m, x.key))}</span></Td>)}</tr>))}</tbody></Table></>)}</Async>
          </Section>

          <Section title="גרף השוואת ביצועים" description="בחרו אילו מדדים להציג. לכל מדד צבע קבוע בכל הגרפים.">
            <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="בחירת מדדים לגרף">
              {METRICS.filter((m) => m.key !== "roc_auc" && m.key !== "pr_auc").map((m) => { const on = chartMetrics.includes(m.key); return (
                <button key={m.key} type="button" aria-pressed={on} onClick={() => setChartMetrics((c) => (on ? c.filter((x) => x !== m.key) : [...c, m.key]))}
                  className={cn("inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs transition-colors", on ? "border-primary bg-primary/10 text-primary-fg" : "hover:bg-muted")}><span className="size-2.5 rounded-full" style={{ background: m.color }} aria-hidden />{m.label}</button>); })}
            </div>
            <Async state={all} skeleton={<Skeleton className="h-80" />}>{(ms) => <MetricsChart ms={ms.filter((m) => shown.includes(m.model_id))} keys={chartMetrics} split={split} filename={`model-performance-${split}`} testId="chart-performance" />}</Async>
          </Section>

          <Section title="זוהו, הוחמצו והתרעות שווא" description="ספירה בפועל לכל גישה. שיפור ב־Recall נקנה בהתרעות שווא.">
            <Async state={all} skeleton={<Skeleton className="h-72" />}>{(ms) => { const sh = ms.filter((m) => shown.includes(m.model_id)); const rows = sh.map((m) => ({ name: MODEL_SHORT[m.model_id], "זוהו (TP)": m.overall.tp, "הוחמצו (FN)": m.overall.fn, "התרעות שווא (FP)": m.overall.fp }));
              return (<ChartCard title={`זוהו, הוחמצו והתרעות שווא (TP / FN / FP) — ${splitName(split)}`} filename={`tp-fn-fp-${split}`} csv={rows} legendNote="מספר רשומות. ירוק = זוהו נכון, אדום = הוחמץ, כתום = התרעת שווא.">
                <div className="w-full" style={{ height: 70 + sh.length * 74 }}><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 12 }} /><RTooltip /><Legend />
                  <Bar dataKey="זוהו (TP)" fill="#16a34a" radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="הוחמצו (FN)" fill="#dc2626" radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="התרעות שווא (FP)" fill="#f59e0b" radius={[0, 3, 3, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
          </Section>
        </TabsContent>

        {/* ───────── מדדי הוגנות ───────── */}
        <TabsContent value="fairness" className="space-y-8">
          <Section title="טבלת מדדי הוגנות" description="פערים בנקודות אחוז (נק׳) בין קבוצות. שוויון במדד אחד אינו הוגנות מלאה. הפירוט לפי קבוצה נמצא במסך אתיקה והוגנות.">
            <Async state={all} skeleton={<Skeleton className="h-64" />}>{(ms) => { const sh = ms.filter((m) => shown.includes(m.model_id)); const low = sh.filter((m) => (ov(m, "recall") ?? 1) < VERY_LOW_RECALL);
              return (<>
                {low.length > 0 && <div className="mb-3"><Note tone="warn">{`${low.map((m) => MODEL_SHORT[m.model_id]).join(", ")}: פערי ההוגנות קטנים, אבל Recall נמוך מאוד (מתחת ל־${(VERY_LOW_RECALL * 100).toFixed(0)}%). הפער הקטן משקף כשלון אחיד בזיהוי, ואינו הצלחה בהוגנות.`}</Note></div>}
                <Table data-testid="fairness-table"><thead><tr><Th>גישה</Th><Th><Term k="recall">Recall</Term></Th>{FAIR.map((f) => <Th key={f.key}><Term k={f.term}>{f.label}</Term></Th>)}</tr></thead>
                  <tbody>{sh.map((m) => { const lowR = (ov(m, "recall") ?? 1) < VERY_LOW_RECALL; return (<tr key={m.model_id} className={m.model_id === "chosen" ? "bg-accent/10" : ""}><Td className="whitespace-nowrap font-medium"><span className="me-2 inline-block size-2.5 rounded-full align-middle" style={{ background: MODEL_COLOR[m.model_id] }} aria-hidden />{MODEL_LABEL[m.model_id]}</Td>
                    <Td><span className={cn("num font-semibold", lowR && "text-danger-fg")}>{pct(ov(m, "recall"))}{lowR ? " ⚠" : ""}</span></Td>{FAIR.map((f) => <Td key={f.key}><span className={cn("num", lowR && "text-muted-foreground")}>{fv(m, f)}</span></Td>)}</tr>); })}</tbody></Table>
                <p className="mt-2 text-xs text-muted-foreground">⚠ = Recall נמוך מאוד. Disparate Impact הוא יחס (1 = שוויון). ערך שאינו מוגדר מוצג &quot;לא מוגדר&quot;.</p></>); }}</Async>
          </Section>
          <Section title="פערי Recall בין קבוצות" description="הקו המקווקו = יעד של 5 נק׳. פער קטן נחשב רק יחד עם Recall סביר בכל קבוצה.">
            <Async state={all} skeleton={<Skeleton className="h-72" />}>{(ms) => { const sh = ms.filter((m) => shown.includes(m.model_id));
              const rows = sh.map((m) => ({ name: MODEL_SHORT[m.model_id], "פער מגדר": m.headline.gender_recall_gap === null ? null : m.headline.gender_recall_gap * 100, "פער גיל": m.headline.age_recall_gap === null ? null : m.headline.age_recall_gap * 100 }));
              return (<ChartCard title={`פערי Recall בין קבוצות — ${splitName(split)}`} filename={`recall-gaps-${split}`} csv={rows} legendNote="נקודות אחוז (נק׳), לא אחוזים. Baseline נראה 'הוגן' רק כי Recall שלו כמעט אפס.">
                <div className="w-full" style={{ height: 70 + sh.length * 64 }} data-testid="chart-gaps-models"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" unit=" נק׳" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 12 }} />
                  <RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)} נק׳` : "לא מוגדר")} /><Legend /><ReferenceLine x={5} stroke="#16a34a" strokeDasharray="5 4" />
                  <Bar dataKey="פער מגדר" fill={GAP_COLOR.gender} radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="פער גיל" fill={GAP_COLOR.age} radius={[0, 3, 3, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
          </Section>
        </TabsContent>

        {/* ───────── מטריצות בלבול ───────── */}
        <TabsContent value="confusion" className="space-y-6">
          <Section title="מטריצת בלבול לפי גישה" description="בחרו גישה כדי לראות את המטריצה שלה.">
            <div className="mb-4 flex flex-wrap items-center gap-2" role="group" aria-label="בחירת גישה למטריצת הבלבול" data-testid="confusion-picker">
              {MODEL_IDS.map((id) => (<button key={id} type="button" aria-pressed={confModel === id} data-testid={`conf-${id}`} onClick={() => setConfModel(id)}
                className={cn("inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs transition-colors", confModel === id ? "border-primary bg-primary/10 text-primary-fg" : "text-muted-foreground hover:bg-muted")}><span className="size-2.5 rounded-full" style={{ background: MODEL_COLOR[id] }} aria-hidden />{MODEL_SHORT[id]}</button>))}
            </div>
            <Async state={conf} skeleton={<Skeleton className="h-72" />}>{(cs) => (
              <Async state={all} skeleton={<Skeleton className="h-72" />}>{(ms) => { const c = cs[MODEL_IDS.indexOf(confModel)], m = ms[MODEL_IDS.indexOf(confModel)], a = ABOUT[confModel];
                return (
                  <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]" data-testid="confusion-view">
                    <Card><CardContent className="pt-5"><ConfusionMatrix tp={c.tp} fn={c.fn} fp={c.fp} tn={c.tn} title={`מטריצת בלבול (Confusion Matrix) — ${MODEL_LABEL[confModel]} — ${splitName(split)}`} filename={`confusion-${confModel}-${split}`} /></CardContent></Card>
                    <Card><CardHeader><CardTitle className="text-base">{MODEL_LABEL[confModel]}</CardTitle><CardDescription><Bidi>{a.what}</Bidi></CardDescription></CardHeader><CardContent className="space-y-3 text-sm">
                      <dl className="grid grid-cols-2 gap-x-4 gap-y-1">{([["recall", "Recall"], ["fnr", "FNR"], ["fpr", "FPR"], ["precision", "Precision"]] as [keyof Overall, string][]).map(([k, l]) => (<div key={k} className="flex justify-between gap-2 border-b py-1"><dt className="text-muted-foreground"><Term k={k}>{l}</Term></dt><dd className="num font-semibold">{fmtMetric(k, ov(m, k))}</dd></div>))}</dl>
                      <div className="grid gap-2 text-xs"><div><div className="mb-1 font-semibold text-success-fg">יתרונות</div><ul className="list-disc space-y-0.5 ps-4">{a.pros.map((p) => <li key={p}><Bidi>{p}</Bidi></li>)}</ul></div>
                        <div><div className="mb-1 font-semibold text-danger-fg">חסרונות</div><ul className="list-disc space-y-0.5 ps-4">{a.cons.map((p) => <li key={p}><Bidi>{p}</Bidi></li>)}</ul></div></div>
                    </CardContent></Card>
                  </div>); }}</Async>)}</Async>
          </Section>
        </TabsContent>

        {/* ───────── ROC ו־PR ───────── */}
        <TabsContent value="curves" className="space-y-6">
          <Section title="עקומות ROC ועקומות Precision-Recall" description="עקומות בלתי תלויות סף, על ציוני הסט הנבחר השמורים. הנקודה בצבע העקומה = נקודת ההפעלה של הגישה (הסף שנבחר).">
            <Async state={curves} skeleton={<Skeleton className="h-80" />}>{(cs) => !cs[0].available ? (<Note tone="warn">{cs[0].reason}</Note>) : (
              <div className="grid gap-4 lg:grid-cols-2">
                <ChartCard title="ROC Curve" filename={`roc-curves-${split}`} description="ציר X: FPR, ציר Y: Recall. האלכסון = ניחוש אקראי." legendNote="Threshold Adjustment חולק את העקומה של Baseline; רק נקודת ההפעלה שלו (בירוק־כחול) שונה.">
                  <div className="h-96" data-testid="chart-roc"><ResponsiveContainer width="100%" height="100%"><ComposedChart margin={{ left: 14, top: 8, right: 12, bottom: 48 }}><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" dataKey="fpr" domain={[0, 1]} tickCount={6} label={{ value: "FPR", position: "insideBottom", offset: 2 }} /><YAxis type="number" dataKey="tpr" domain={[0, 1]} label={{ value: "Recall", angle: -90, position: "insideLeft" }} />
                    <RTooltip formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))} /><Legend />
                    <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="4 4" />
                    {cs.slice(0, 4).filter((c) => shown.includes(c.model_id)).map((c) => <Line key={c.model_id} data={c.roc} dataKey="tpr" name={`${MODEL_SHORT[c.model_id]} (AUC ${num(c.roc_auc)})`} stroke={MODEL_COLOR[c.model_id]} dot={false} strokeWidth={2} isAnimationActive={false} legendType="line" />)}
                    {cs.filter((c) => shown.includes(c.model_id)).map((c) => c.operating_point && c.operating_point.fpr !== null && c.operating_point.recall !== null ? <Scatter key={`p-${c.model_id}`} data={[{ fpr: c.operating_point.fpr, tpr: c.operating_point.recall }]} dataKey="tpr" name={`נק׳ הפעלה: ${MODEL_SHORT[c.model_id]}`} fill={MODEL_COLOR[c.model_id]} legendType="none" isAnimationActive={false} /> : null)}
                  </ComposedChart></ResponsiveContainer></div></ChartCard>
                <ChartCard title="Precision-Recall Curve" filename={`pr-curves-${split}`} description={`קו הבסיס האקראי = שיעור החיוביים (~${pct(cs[0].positive_rate ?? null)}).`} legendNote="Precision נמוך בכל הגישות: אפיין של מחלקה נדירה.">
                  <div className="h-96" data-testid="chart-pr"><ResponsiveContainer width="100%" height="100%"><ComposedChart margin={{ left: 14, top: 8, right: 12, bottom: 48 }}><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" dataKey="recall" domain={[0, 1]} tickCount={6} label={{ value: "Recall", position: "insideBottom", offset: 2 }} /><YAxis type="number" dataKey="precision" domain={[0, 1]} label={{ value: "Precision", angle: -90, position: "insideLeft" }} />
                    <RTooltip formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))} /><Legend />
                    {cs[0].positive_rate !== undefined && <ReferenceLine y={cs[0].positive_rate} stroke="#94a3b8" strokeDasharray="4 4" />}
                    {cs.slice(0, 4).filter((c) => shown.includes(c.model_id)).map((c) => <Line key={c.model_id} data={c.pr} dataKey="precision" name={`${MODEL_SHORT[c.model_id]} (PR-AUC ${num(c.pr_auc)})`} stroke={MODEL_COLOR[c.model_id]} dot={false} strokeWidth={2} isAnimationActive={false} legendType="line" />)}
                    {cs.filter((c) => shown.includes(c.model_id)).map((c) => c.operating_point && c.operating_point.precision !== null && c.operating_point.recall !== null ? <Scatter key={`p-${c.model_id}`} data={[{ recall: c.operating_point.recall, precision: c.operating_point.precision }]} dataKey="precision" name={`נק׳ הפעלה: ${MODEL_SHORT[c.model_id]}`} fill={MODEL_COLOR[c.model_id]} legendType="none" isAnimationActive={false} /> : null)}
                  </ComposedChart></ResponsiveContainer></div></ChartCard>
              </div>)}</Async>
          </Section>
        </TabsContent>

        {/* ───────── דרישות ומודל סופי (עדכון לפי הערות המרצה) ───────── */}
        <TabsContent value="final"><FinalModelTab /></TabsContent>
      </Tabs>

      <div className="mt-8"><TransparencyCard compact /></div>
      <TermsLegend />
    </>
  );
}

/** Horizontal grouped bars: model names sit on the Y axis so long names never overlap. Metric colours are fixed across the screen. */
function MetricsChart({ ms, keys, split, filename, testId }: { ms: ModelMetrics[]; keys: string[]; split: SplitName; filename: string; testId: string }) {
  const sel = METRICS.filter((m) => keys.includes(m.key));
  if (!sel.length) return <Note>בחרו לפחות מדד אחד להצגה.</Note>;
  const rows = ms.map((m) => ({ name: MODEL_SHORT[m.model_id], ...Object.fromEntries(sel.map((x) => [x.label, ov(m, x.key) === null ? null : (ov(m, x.key) as number) * 100])) }));
  return (
    <ChartCard title={`ביצועי הגישות — ${splitName(split)}`} filename={filename} csv={rows} legendNote="אחוזים (%). לכל מדד צבע קבוע.">
      <div className="w-full" style={{ height: 80 + ms.length * (28 + sel.length * 16) }} data-testid={testId}><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} layout="vertical" margin={{ top: 8, right: 28, left: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 12 }} />
        <RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)}%` : "לא מוגדר")} /><Legend />
        {sel.map((x) => <Bar key={x.key} dataKey={x.label} fill={x.color} radius={[0, 3, 3, 0]} isAnimationActive={false} />)}</BarChart></ResponsiveContainer></div>
    </ChartCard>
  );
}
