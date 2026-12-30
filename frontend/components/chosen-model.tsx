"use client";
import * as React from "react";
import { Award, CheckCircle2, Percent, Scale, Stethoscope, Users, XCircle } from "lucide-react";
import { Async, ConfusionMatrix, Note, Section, StatCard } from "@/components/common";
import { Badge, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton, Table, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { num, pct, pp } from "@/lib/format";
import type { ChosenEval } from "@/lib/types";
import { cn } from "@/lib/utils";

const Tick = ({ ok }: { ok: boolean }) => (
  <span className={cn("relative inline-flex items-center font-semibold", ok ? "text-success-fg" : "text-danger-fg")}>
    {ok ? <CheckCircle2 className="size-4" aria-hidden /> : <XCircle className="size-4" aria-hidden />}<span className="sr-only">{ok ? "עומד" : "לא עומד"}</span>
  </span>
);
const Cell = ({ v, ok, kind = "pct" }: { v: number; ok: boolean; kind?: "pct" | "pp" | "num" }) => (
  <Td><span className="num me-1.5">{kind === "pct" ? pct(v) : kind === "pp" ? pp(v) : num(v, 2)}</span><Tick ok={ok} /></Td>);

const row = (label: string, e: ChosenEval, testid: string) => (
  <tr key={label} data-testid={testid}><Td className="font-medium">{label}</Td>
    <Cell v={e.accuracy} ok={e.meets.accuracy} /><Cell v={e.recall} ok={e.meets.recall} /><Cell v={e.gender_gap} ok={e.meets.gender_gap} kind="pp" />
    <Cell v={e.di_gender} ok={e.meets.di_gender} kind="num" /><Cell v={e.age_gap} ok={e.meets.age_gap} kind="pp" /></tr>);

/** Compact key numbers for the overview page. */
export function ChosenHeadline() {
  const s = useApi(() => api.chosenSummary(), "chosen-summary");
  return (
    <Async state={s} skeleton={<Skeleton className="h-32" />}>{(d) => (
      <div className="hero-card space-y-3 rounded-2xl border p-4 shadow-[0_8px_30px_-12px_color-mix(in_srgb,var(--primary)_35%,transparent)]" data-testid="chosen-headline">
        <div className="flex flex-wrap items-center gap-2"><Badge tone="accent"><Award className="size-3.5" aria-hidden /> המודל הסופי שנבחר</Badge><span className="text-xs text-muted-foreground" dir="ltr">Logistic Regression · SMOTENC 0.5 · threshold 0.525</span></div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          <StatCard icon={<Percent className="size-4" />} tone="success" label="Accuracy (Test)" value={<span className="num">{pct(d.test.accuracy)}</span>} hint="דרישת המרצה: לפחות 85% — עומד" />
          <StatCard icon={<Stethoscope className="size-4" />} tone="primary" label="Recall (Test)" value={<span className="num">{pct(d.test.recall)}</span>} hint={`FPR ${pct(d.test.fpr)} · Precision ${pct(d.test.precision)}`} />
          <StatCard icon={<Users className="size-4" />} tone="warning" label="פער Recall לפי מגדר" value={<span className="num">{pp(d.test.gender_gap)}</span>} hint="יעד: עד 5 נק׳ — חריגה של 0.2 נק׳" />
          <StatCard icon={<Scale className="size-4" />} tone="success" label="Disparate Impact (מגדר)" value={<span className="num">{num(d.test.di_gender, 2)}</span>} hint="יעד: לפחות 0.8 — עומד" />
          <StatCard icon={<Scale className="size-4" />} tone="danger" label="פער Recall לפי גיל" value={<span className="num">{pp(d.test.age_gap)}</span>} hint="יעד: עד 5 נק׳ — לא עומד" />
        </div>
        <Note tone="warn">{`המודל הסופי (${d.model} + ${d.method}, סף ${d.threshold}) עומד בדרישת ה־Accuracy וביעד ה־Disparate Impact לפי מגדר, חורג ב־0.2 נק׳ מיעד פער ה־Recall לפי מגדר ואינו עומד ביעד ההוגנות לפי גיל. הוא אינו מודל הוגן לחלוטין ואינו כלי רפואי מאומת.`}</Note>
      </div>)}</Async>
  );
}

/** Full results of the chosen model (Models page, tab "דרישות וטבלאות ערכים"). */
export function ChosenModelSection() {
  const s = useApi(() => api.chosenSummary(), "chosen-summary");
  return (
    <Async state={s} skeleton={<Skeleton className="h-72" />}>{(d) => {
      const t = d.test, v = d.validation, rows = d.threshold_table.rows;
      return (
        <div className="space-y-8" data-testid="chosen-section">
          <Section title="המודל הסופי שנבחר" description={`${d.model} + ${d.method}: סף ${d.threshold}. הוא ברירת המחדל של מסך החיזוי.`}>
            <Note>{`ההבחנה: המודל הוא Logistic Regression; SMOTENC ו־Threshold Adjustment הן שיטות שמופעלות עליו כדי לשפר את ההוגנות. קובץ המודל: ${d.model_file} (SHA-256 ${d.model_sha256.slice(0, 12)}…, מאומת בעת הפעלת השרת).`}</Note>
          </Section>

          <Section title="דרישות המודל והמדדים" description="הדרישות, מקורן, ומתי נקבעו. אין להציג יעד שנוסף בדיעבד כאילו נקבע מראש.">
            <Table data-testid="chosen-requirements">
              <thead><tr><Th>דרישה</Th><Th>מקור</Th><Th>מתי נקבעה</Th></tr></thead>
              <tbody>{d.requirements.map((q) => (<tr key={q.id}><Td className="font-medium">{q.label}</Td><Td>{q.source}</Td><Td>{q.set}</Td></tr>))}</tbody>
            </Table>
          </Section>

          <Section title="עמידה בדרישות: Validation מול Test" description={`הבחירה נעשתה על Validation (${d.threshold_table.n.toLocaleString("he-IL")} רשומות, ${d.threshold_table.positives} חיוביים). ה־Test נקרא פעם אחת לאחר הקפאה, ואינו בלתי תלוי לחלוטין (נחשף בשלושה שלבים).`}>
            <Table data-testid="chosen-assess">
              <thead><tr><Th>הערכה</Th><Th>Accuracy ≥85%</Th><Th>Recall ≥50%</Th><Th>פער מגדר ≤5 נק׳</Th><Th>Disparate Impact ≥0.8</Th><Th>פער גיל ≤5 נק׳</Th></tr></thead>
              <tbody>{row("Validation (נבחר עליו)", v, "chosen-assess-validation")}{row("Test (הערכה אחת)", t, "chosen-assess-test")}</tbody>
            </Table>
            <div className="mt-3"><Note tone="warn">המודל עומד בדרישת ה־Accuracy וביעד ה־Disparate Impact לפי מגדר, חורג ב־0.2 נק׳ מיעד פער ה־Recall לפי מגדר, ואינו עומד ביעד ההוגנות לפי גיל. הוא אינו מודל הוגן לחלוטין.</Note></div>
          </Section>

          <Section title="תוצאות Test של המודל הנבחר" description={`מטריצת בלבול ומדדים, ${t.tp + t.fn + t.fp + t.tn} רשומות, ${t.tp + t.fn} חיוביים.`}>
            <div className="grid gap-4 lg:grid-cols-2">
              <Card><CardHeader><CardTitle className="text-base">מטריצת בלבול (Test)</CardTitle><CardDescription>סף {d.threshold}</CardDescription></CardHeader>
                <CardContent><ConfusionMatrix tp={t.tp} fn={t.fn} fp={t.fp} tn={t.tn} filename="chosen-model-confusion" />
                  <dl className="mt-4 grid grid-cols-2 gap-2 text-sm sm:grid-cols-3">{[["Accuracy", pct(t.accuracy)], ["Recall", pct(t.recall)], ["Precision", pct(t.precision)], ["F1", pct(t.f1)], ["F2", pct(t.f2)], ["FPR", pct(t.fpr)]].map(([k, x]) => (
                    <div key={k} className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">{k}</dt><dd className="num text-lg font-bold">{x}</dd></div>))}</dl></CardContent></Card>
              <Card><CardHeader><CardTitle className="text-base">מדדי הוגנות (Test)</CardTitle><CardDescription>מגדר ו־גיל</CardDescription></CardHeader>
                <CardContent className="space-y-3">
                  <Table><thead><tr><Th>קבוצה</Th><Th>חיוביים</Th><Th>Recall</Th></tr></thead><tbody>
                    {Object.entries(d.test_gender_recall).map(([g, x]) => (<tr key={g}><Td>{g === "Female" ? "נשים" : "גברים"}</Td><Td><span className="num">{x.pos}</span></Td><Td><span className="num">{pct(x.recall)}</span></Td></tr>))}
                  </tbody></Table>
                  <dl className="grid grid-cols-2 gap-2 text-sm">
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">פער Recall מגדר</dt><dd className="num font-bold">{pp(t.gender_gap)}</dd></div>
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">פער Recall גיל</dt><dd className="num font-bold">{pp(t.age_gap)}</dd></div>
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">Disparate Impact (מגדר)</dt><dd className="num font-bold">{num(t.di_gender, 2)}</dd></div>
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">Demographic Parity (מגדר)</dt><dd className="num font-bold">{t.dp_diff_gender == null ? "—" : pp(t.dp_diff_gender)}</dd></div>
                  </dl></CardContent></Card>
            </div>
          </Section>

          <Section title="סף ההחלטה: ביצועים לערכי סף שונים (Validation)" description={`SMOTENC ביחס 0.5, סף אחיד לשני המינים. הכלל: מבין ${d.selection.n_configs} הצירופים שנבדקו (שתי שיטות × 8 יחסים × 20 ספים) נבחר ה־F2 הגבוה ביותר מבין ${d.selection.n_meeting} שעמדו בדרישות. בשורת הסף הנבחר מסומנת ההתאמה לכלל.`}>
            <Table data-testid="chosen-threshold-table">
              <thead><tr><Th>סף</Th><Th>Accuracy</Th><Th>Precision</Th><Th>Recall</Th><Th>F1</Th><Th>F2</Th><Th>FPR</Th><Th>FNR</Th><Th>פער מגדר</Th><Th>DI מגדר</Th><Th>פער גיל</Th><Th>עומד בכלל</Th></tr></thead>
              <tbody>{rows.map((r) => (
                <tr key={r.threshold} className={r.selected ? "bg-accent/10" : ""} data-testid={r.selected ? "chosen-threshold-selected" : undefined}>
                  <Td className="font-medium" dir="ltr">{r.threshold}{r.selected && <Badge tone="accent" className="ms-2">נבחר</Badge>}</Td>
                  {[r.accuracy, r.precision, r.recall, r.f1, r.f2, r.fpr, r.fnr].map((x, i) => <Td key={i}><span className="num">{pct(x)}</span></Td>)}
                  <Td><span className="num">{pp(r.gender_gap)}</span></Td><Td><span className="num">{num(r.di_gender, 2)}</span></Td><Td><span className="num">{pp(r.age_gap)}</span></Td>
                  <Td><Tick ok={r.meets_selection_rule} /></Td></tr>))}</tbody>
            </Table>
            <div className="mt-3"><Note tone="warn">רק הסף 0.525 עומד בכל הכללים ביחס 0.5: סף 0.50 נותן Accuracy מתחת ל־85%, וסף 0.55 מוריד את ה־Recall מתחת ל־50%. הבחירה צרה ורגישה לדגימה (50 חיוביים).</Note></div>
          </Section>

          <Section title="סדר האירועים ומגבלות מחקריות">
            <div className="space-y-2" data-testid="chosen-timeline">
              {d.timeline.map((l) => <Note key={l}>{l}</Note>)}
              {d.limitations.map((l) => <Note key={l} tone="warn">{l}</Note>)}
            </div>
          </Section>
        </div>
      );
    }}</Async>
  );
}
