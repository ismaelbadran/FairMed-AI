"use client";
import * as React from "react";
import { CheckCircle2, XCircle } from "lucide-react";
import { Async, ConfusionMatrix, Note, Section } from "@/components/common";
import { Badge, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton, Table, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { MODEL_LABEL, num, pct, pp } from "@/lib/format";
import type { FinalAssess } from "@/lib/types";
import { cn } from "@/lib/utils";

const Tick = ({ ok }: { ok: boolean }) => (
  <span className={cn("relative inline-flex items-center font-semibold", ok ? "text-success-fg" : "text-danger-fg")}>
    {ok ? <CheckCircle2 className="size-4" aria-hidden /> : <XCircle className="size-4" aria-hidden />}<span className="sr-only">{ok ? "עומד" : "לא עומד"}</span>
  </span>
);
const Cell = ({ v, ok, kind = "pct" }: { v: number; ok: boolean; kind?: "pct" | "pp" }) => (<Td><span className="num me-1.5">{kind === "pct" ? pct(v) : pp(v)}</span><Tick ok={ok} /></Td>);
const RULE: Record<string, string> = { global: "סף אחיד", gender: "ספי מגדר", age: "ספי גיל (לידיעה)" };
const wlabel = (w: string) => (w === "1:1" ? "1:1 (= Baseline)" : w === "balanced" ? "Balanced" : w);
const rowName = (r: FinalAssess) => (r.model_id === "final" ? "מודל משלים (Class Weighting 1:2 + ספי מגדר)" : MODEL_LABEL[r.model_id] ?? r.model_id);

export function FinalModelTab() {
  const s = useApi(() => api.finalSummary(), "final-summary");
  return (
    <Async state={s} skeleton={<Skeleton className="h-72" />}>{(d) => {
      const m = d.final_model.mean;
      return (
        <div className="space-y-8" data-testid="final-tab">
          <Section title="דרישות המודל" description="הדרישות הוגדרו לפני בחירת המודל המשלים (D-48 עד D-50). Accuracy ≥85% היא דרישת המרצה; יתר הדרישות הן דרישות הצוות, ואינן דרישות של המרצה.">
            <Card><CardContent className="pt-5"><ul className="grid gap-2 sm:grid-cols-2" data-testid="final-requirements">
              {d.requirements_text.map((q) => (<li key={q.id} className="rounded-lg bg-muted p-3 text-sm"><div className="font-semibold">{q.label}</div><div className="text-xs text-muted-foreground">{q.source}</div></li>))}
            </ul></CardContent></Card>
          </Section>

          <Section title="עמידה בדרישות" description="המחקר הראשון נבדק ב־Test; המודל המשלים נבדק בהערכה חוצה על כל הנתונים (ממוצע שלוש חזרות). ✓ עומד, ✗ לא עומד. פער הגיל מוצג לידיעה בלבד.">
            <Table data-testid="final-assess">
              <thead><tr><Th>מודל</Th><Th>הערכה</Th><Th>Accuracy ≥85%</Th><Th>Recall ≥50%</Th><Th>פער מגדר ≤5 נק׳</Th><Th>Recall מינימלי במגדר ≥50%</Th><Th>פער גיל</Th><Th>עומד בכל הדרישות</Th></tr></thead>
              <tbody>
                {d.assessment.filter((r) => r.evaluation !== "validation").map((r) => (
                  <tr key={`${r.model_id}-${r.evaluation}`} className={r.model_id === "final" ? "bg-accent/10" : ""} data-testid={`final-assess-${r.model_id}`}>
                    <Td className="font-medium">{rowName(r)}</Td><Td>{r.evaluation === "test" ? "Test" : "הערכה חוצה"}</Td>
                    <Cell v={r.accuracy} ok={r.meets.accuracy} /><Cell v={r.recall} ok={r.meets.recall} /><Cell v={r.gender_gap} ok={r.meets.gender_gap} kind="pp" /><Cell v={r.min_gender_recall} ok={r.meets.gender_min} />
                    <Td><span className="num">{pp(r.age_gap)}</span></Td><Td><Badge tone={r.meets_all ? "success" : "warning"}>{r.meets_all ? "כן" : "לא"}</Badge></Td>
                  </tr>))}
              </tbody>
            </Table>
            <div className="mt-3"><Note tone="warn">המודל המשלים עומד בדרישות הדיוק, ה־Recall וההוגנות לפי מגדר, אך לא בהוגנות לפי גיל. אין לו סט בדיקה בלתי תלוי, וההערכה שלו היא ההערכה החוצה.</Note></div>
          </Section>

          <Section title="Class Weighting: ביצועים למשקלים שונים" description={`אימון על Train, בדיקה על Validation (${d.class_weighting_grid.n} רשומות, ${d.class_weighting_grid.positives} מקרים חיוביים), סף ${d.class_weighting_grid.threshold}. כל השורות נבדקו; המשקל הוא היחס בין משקל מקרה שבץ למשקל מקרה בריא.`}>
            <Table data-testid="final-cw-grid">
              <thead><tr><Th>משקל</Th><Th>Accuracy</Th><Th>Balanced Acc.</Th><Th>Precision</Th><Th>Recall</Th><Th>F1</Th><Th>F2</Th><Th>FPR</Th><Th>FNR</Th><Th>ROC-AUC</Th><Th>PR-AUC</Th><Th>פער מגדר</Th><Th>פער גיל</Th><Th>Accuracy ≥85%</Th></tr></thead>
              <tbody>
                {d.class_weighting_grid.rows.map((r) => (
                  <tr key={r.label}><Td className="font-medium" dir="ltr">{wlabel(r.label)}</Td>
                    {[r.accuracy, r.balanced_accuracy, r.precision, r.recall, r.f1, r.f2, r.fpr, r.fnr].map((v, i) => <Td key={i}><span className="num">{pct(v)}</span></Td>)}
                    <Td><span className="num">{num(r.roc_auc)}</span></Td><Td><span className="num">{num(r.pr_auc)}</span></Td><Td><span className="num">{pp(r.gender_recall_gap)}</span></Td><Td><span className="num">{pp(r.age_recall_gap)}</span></Td>
                    <Td><Tick ok={r.accuracy_ge_85} /></Td></tr>))}
              </tbody>
            </Table>
            <div className="mt-3"><Note>בסף 0.5 רק משקלים נמוכים מגיעים ל־85% Accuracy, וברמה זו ה־Recall נמוך מ־50%. לכן נבדקו גם ספי החלטה לפי מגדר (בהערכה החוצה למטה).</Note></div>
          </Section>

          {(["oversampling", "smotenc"] as const).map((k) => (
            <Section key={k} title={`${k === "oversampling" ? "Random Oversampling" : "SMOTENC"}: ביצועים ליחסי איזון שונים`} description={`אימון על Train, בדיקה על Validation (${d.resampling_grid.n.toLocaleString("he-IL")} רשומות, ${d.resampling_grid.positives} מקרים חיוביים), סף ${d.resampling_grid.threshold}. היחס הוא מקרים חיוביים לשליליים בסט האימון אחרי האיזון.`}>
              <Table data-testid={`final-ratio-${k}`}>
                <thead><tr><Th>יחס</Th><Th>Accuracy</Th><Th>Balanced Acc.</Th><Th>Precision</Th><Th>Recall</Th><Th>F1</Th><Th>F2</Th><Th>FPR</Th><Th>FNR</Th><Th>ROC-AUC</Th><Th>PR-AUC</Th><Th>פער מגדר</Th><Th>פער גיל</Th><Th>Accuracy ≥85%</Th></tr></thead>
                <tbody>
                  {d.resampling_grid.methods[k].map((r) => (
                    <tr key={r.ratio} className={r.ratio === 0.5 ? "bg-accent/10" : ""}><Td className="font-medium" dir="ltr">{r.ratio}{r.ratio === 0.5 && <Badge tone="accent" className="ms-2">נבחר במחקר</Badge>}</Td>
                      {[r.accuracy, r.balanced_accuracy, r.precision, r.recall, r.f1, r.f2, r.fpr, r.fnr].map((v, i) => <Td key={i}><span className="num">{pct(v)}</span></Td>)}
                      <Td><span className="num">{num(r.roc_auc)}</span></Td><Td><span className="num">{num(r.pr_auc)}</span></Td><Td><span className="num">{pp(r.gender_recall_gap)}</span></Td><Td><span className="num">{pp(r.age_recall_gap)}</span></Td>
                      <Td><Tick ok={r.accuracy_ge_85} /></Td></tr>))}
                </tbody>
              </Table>
            </Section>))}

          <div data-testid="final-appendix-note"><Note tone="warn">נספח מחקרי. המחקר הראשון (Train / Validation / Test, ספים שנבחרו על Validation והערכה אחת על Test) הוא הפרוטוקול הרשמי של הפרויקט. ההערכה החוצה שבנספח משתמשת בכל הנתונים, כולל ה־Test, ואינה מבחן סופי בלתי תלוי; היא למידע בלבד ואינה משנה את המודל שנבחר במחקר.</Note></div>

          <Section title="השוואת המועמדים בהערכה חוצה" description={`הערכה חוצה מקוננת ${d.nested_cv.n_splits}×${d.nested_cv.n_repeats} על כל ${d.nested_cv.n.toLocaleString("he-IL")} הרשומות (${d.nested_cv.positives} מקרים חיוביים). הספים נבחרו על ציוני Inner-OOF בלבד. מועמד נקלט אם עמד בכל הדרישות בכל החזרות; בין הנקלטים נבחר F2 הגבוה ביותר.`}>
            <Table data-testid="final-candidates">
              <thead><tr><Th>משקל</Th><Th>כלל החלטה</Th><Th>Accuracy</Th><Th>Recall</Th><Th>Precision</Th><Th>F2</Th><Th>FPR</Th><Th>פער מגדר</Th><Th>Recall מינימלי במגדר</Th><Th>פער גיל</Th><Th>עמד בכל החזרות</Th></tr></thead>
              <tbody>
                {d.nested_cv.candidates.map((c) => (
                  <tr key={c.id} className={c.winner ? "bg-accent/10" : ""}><Td className="font-medium" dir="ltr">{wlabel(c.weight)}{c.winner && <Badge tone="accent" className="ms-2">נבחר</Badge>}</Td><Td>{RULE[c.rule]}</Td>
                    <Td><span className="num">{pct(c.accuracy)}</span></Td><Td><span className="num">{pct(c.recall)}</span></Td><Td><span className="num">{pct(c.precision)}</span></Td><Td><span className="num">{pct(c.f2)}</span></Td>
                    <Td><span className="num">{pct(c.fpr)}</span></Td><Td><span className="num">{pp(c.gender_gap)}</span></Td><Td><span className="num">{pct(c.min_gender_recall)}</span></Td><Td><span className="num">{pp(c.age_gap)}</span></Td>
                    <Td>{c.rule === "age" ? <span className="text-muted-foreground">לידיעה</span> : <Badge tone={c.passes_all_repeats ? "success" : "neutral"}>{c.passes_all_repeats ? "כן" : "לא"}</Badge>}</Td></tr>))}
              </tbody>
            </Table>
            <div className="mt-3 space-y-2">
              <Note>{`${d.nested_cv.n_eligible} מועמדים עמדו בכל הדרישות בכל החזרות. ההפרש ב־F2 ביניהם זניח, והכלל שנקבע מראש בחר במשקל 1:2. שורות "ספי גיל" מראות את הפשרה: פער גיל ≤5 נק׳ מושג רק ב־Accuracy של כ־77%–78%.`}</Note>
            </div>
          </Section>

          <Section title="המודל המשלים: תוצאות ההערכה החוצה" description={`Class Weighting 1:2 + ספי מגדר (נשים ${d.final_model.thresholds.Female}, גברים ${d.final_model.thresholds.Male}). ממוצע שלוש חזרות; מטריצת הבלבול ממוצעת על כל ${d.nested_cv.n.toLocaleString("he-IL")} הרשומות.`}>
            <div className="grid gap-4 lg:grid-cols-2">
              <Card><CardHeader><CardTitle className="text-base">מטריצת בלבול (ממוצע, הערכה חוצה)</CardTitle><CardDescription>{d.nested_cv.positives} מקרים חיוביים</CardDescription></CardHeader>
                <CardContent><ConfusionMatrix tp={Math.round(m.tp)} fn={Math.round(m.fn)} fp={Math.round(m.fp)} tn={Math.round(m.tn)} filename="final-model-confusion" />
                  <dl className="mt-4 grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">{[["Accuracy", pct(m.accuracy)], ["Recall", pct(m.recall)], ["Precision", pct(m.precision)], ["FPR", pct(m.fpr)]].map(([k, v]) => (
                    <div key={k} className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">{k}</dt><dd className="num text-lg font-bold">{v}</dd></div>))}</dl></CardContent></Card>
              <Card><CardHeader><CardTitle className="text-base">מדדי הוגנות</CardTitle><CardDescription>מגדר (הדרישה) וגיל (לידיעה)</CardDescription></CardHeader>
                <CardContent className="space-y-3">
                  <Table><thead><tr><Th>קבוצה</Th><Th>Recall</Th></tr></thead><tbody>
                    <tr><Td>נשים</Td><Td><span className="num">{pct(m.recall_Female)}</span></Td></tr><tr><Td>גברים</Td><Td><span className="num">{pct(m.recall_Male)}</span></Td></tr>
                    {(["<60", "60-74", "75+"] as const).map((g) => <tr key={g}><Td>גיל {g}</Td><Td><span className="num">{pct(m[`recall_age_${g}`])}</span></Td></tr>)}
                  </tbody></Table>
                  <dl className="grid grid-cols-2 gap-2 text-sm">
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">פער Recall מגדר</dt><dd className="num font-bold">{pp(m.gender_recall_gap)}</dd></div>
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">פער Recall גיל</dt><dd className="num font-bold">{pp(m.age_recall_gap)}</dd></div>
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">Equalized Odds (מגדר)</dt><dd className="num font-bold">{pp(m.eq_odds_gender)}</dd></div>
                    <div className="rounded-lg bg-muted p-2.5"><dt className="text-xs text-muted-foreground">Demographic Parity / Disparate Impact</dt><dd className="num font-bold">{pp(m.dp_diff_gender)} · {num(m.disp_impact_gender, 2)}</dd></div>
                  </dl></CardContent></Card>
            </div>
            <Table className="mt-4" data-testid="final-repeats"><thead><tr><Th>חזרה</Th><Th>Accuracy</Th><Th>Recall</Th><Th>פער מגדר</Th><Th>Recall מינימלי במגדר</Th><Th>עומד בדרישות</Th></tr></thead><tbody>
              {d.final_model.per_repeat.map((p, i) => (<tr key={i}><Td>{i + 1}</Td><Td><span className="num">{pct(p.accuracy)}</span></Td><Td><span className="num">{pct(p.recall)}</span></Td><Td><span className="num">{pp(p.gender_recall_gap)}</span></Td><Td><span className="num">{pct(p.min_group_recall_gender)}</span></Td><Td><Tick ok={d.final_model.passes_requirements_each_repeat[i]} /></Td></tr>))}
            </tbody></Table>
          </Section>

          <Section title="פרוטוקול ומגבלות">
            <div className="space-y-2">
              {d.selection_protocol.map((l) => <Note key={l}>{l}</Note>)}
              {d.limitations.map((l) => <Note key={l} tone="warn">{l}</Note>)}
            </div>
          </Section>
        </div>
      );
    }}</Async>
  );
}
