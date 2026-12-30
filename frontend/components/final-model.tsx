"use client";
import * as React from "react";
import { CheckCircle2, XCircle } from "lucide-react";
import { Async, Note, Section } from "@/components/common";
import { ChosenModelSection } from "@/components/chosen-model";
import { Badge, Skeleton, Table, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { num, pct, pp } from "@/lib/format";
import { cn } from "@/lib/utils";

const Tick = ({ ok }: { ok: boolean }) => (
  <span className={cn("relative inline-flex items-center font-semibold", ok ? "text-success-fg" : "text-danger-fg")}>
    {ok ? <CheckCircle2 className="size-4" aria-hidden /> : <XCircle className="size-4" aria-hidden />}<span className="sr-only">{ok ? "עומד" : "לא עומד"}</span>
  </span>
);
const wlabel = (w: string) => (w === "1:1" ? "1:1 (= Baseline)" : w === "balanced" ? "Balanced" : w);

export function FinalModelTab() {
  const s = useApi(() => api.finalSummary(), "final-summary");
  return (
    <Async state={s} skeleton={<Skeleton className="h-72" />}>{(d) => {
      return (
        <div className="space-y-8" data-testid="final-tab">
          <ChosenModelSection />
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
                    <tr key={r.ratio} className={k === "smotenc" && r.ratio === 0.5 ? "bg-accent/10" : ""}><Td className="font-medium" dir="ltr">{r.ratio}{k === "smotenc" && r.ratio === 0.5 && <Badge tone="accent" className="ms-2">נבחר</Badge>}</Td>
                      {[r.accuracy, r.balanced_accuracy, r.precision, r.recall, r.f1, r.f2, r.fpr, r.fnr].map((v, i) => <Td key={i}><span className="num">{pct(v)}</span></Td>)}
                      <Td><span className="num">{num(r.roc_auc)}</span></Td><Td><span className="num">{num(r.pr_auc)}</span></Td><Td><span className="num">{pp(r.gender_recall_gap)}</span></Td><Td><span className="num">{pp(r.age_recall_gap)}</span></Td>
                      <Td><Tick ok={r.accuracy_ge_85} /></Td></tr>))}
                </tbody>
              </Table>
            </Section>))}
        </div>
      );
    }}</Async>
  );
}
