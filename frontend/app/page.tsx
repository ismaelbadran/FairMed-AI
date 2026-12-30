"use client";
import * as React from "react";
import Link from "next/link";
import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { ArrowLeft, Database, GitCompare, Layers, Scale, Stethoscope, Users, Percent, Sparkles, FlaskConical, EyeOff, BellRing } from "lucide-react";
import { AcademicBanner, Async, Bidi, ChartCard, Note, PageHeader, Section, StatCard } from "@/components/common";
import { ChosenHeadline } from "@/components/chosen-model";
import { SplitTabs, SPLIT_NOTE } from "@/components/split-tabs";
import { Skeleton } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { int, MODEL_SHORT, pct } from "@/lib/format";
import { useApi } from "@/lib/hooks";
import type { SplitName } from "@/lib/types";

const NEXT_LINKS = [
  { href: "/dataset", label: "ניתוח הנתונים", hint: "המאגר וחוסר האיזון", icon: Database },
  { href: "/models", label: "השוואת מודלים", hint: "המודל שנבחר ושאר הגישות", icon: GitCompare },
  { href: "/fairness", label: "אתיקה והוגנות", hint: "פערים בין קבוצות", icon: Scale },
  { href: "/experiments", label: "מעבדת ניסויים", hint: "שינוי סף בזמן אמת", icon: FlaskConical },
  { href: "/predict", label: "ביצוע חיזוי", hint: "דוגמה והסבר", icon: Stethoscope },
];

export default function OverviewPage() {
  const [split, setSplit] = React.useState<SplitName>("validation");
  const ds = useApi(() => api.datasetSummary(), "ds");
  const cmp = useApi(() => api.comparison(split), `cmp-${split}`);
  const research = useApi(() => api.research(), "research");
  const sn = split === "validation" ? "Validation" : "Test";

  return (
    <>
      <PageHeader icon={<Sparkles className="size-5" />} title="FairMed AI — סקירת המחקר"
        subtitle="האם מודל לסיווג סיכון לשבץ עם Accuracy גבוה מחמיץ מקרים באופן לא שווה בין קבוצות, ואילו שיטות התערבות מצמצמות את הפער?" />
      <AcademicBanner />

      <section aria-label="מספרי מפתח" className="mb-10 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Async state={ds} skeleton={<>{Array.from({ length: 2 }).map((_, i) => <Skeleton key={i} className="h-28" />)}</>}>
          {(d) => (<>
            <StatCard label="רשומות במאגר" value={int(d.n_rows)} hint={`${d.n_columns} עמודות · Kaggle`} icon={<Database className="size-5" />} />
            <StatCard label="מקרי שבץ" value={int(d.positives)} hint={`${pct(d.positive_rate, 2)} מהמאגר · חוסר איזון 1:${d.imbalance_ratio.toFixed(1)}`} icon={<Users className="size-5" />} tone="danger" term="imbalance" delay={0.05} />
          </>)}
        </Async>
        <Async state={research} skeleton={<>{Array.from({ length: 2 }).map((_, i) => <Skeleton key={i} className="h-28" />)}</>}>
          {(r) => (<>
            <StatCard label="גישות שנבדקו" value={r.n_approaches + 1} hint="Baseline, שלוש שיטות איזון, Threshold והמודל שנבחר" icon={<Layers className="size-5" />} tone="success" delay={0.1} />
            <StatCard label="משתנים רגישים" value={r.sensitive_attributes.length} hint="מגדר וקבוצת גיל" icon={<Percent className="size-5" />} tone="accent" delay={0.15} />
          </>)}
        </Async>
      </section>

      <Section title="הבעיה הרפואית: שני סוגי טעות" description="במודל לאיתור סיכון לשבץ יש שתי טעויות אפשריות, ומחירן שונה.">
        <div className="grid gap-4 md:grid-cols-2" data-testid="medical-problem">
          <div className="surface-card relative overflow-hidden rounded-xl border border-danger/30 bg-gradient-to-l from-transparent to-danger/10 p-4 text-sm"><div className="flex items-center gap-3"><span className="grid size-10 place-items-center rounded-xl bg-danger/15 text-danger-fg" aria-hidden><EyeOff className="size-5" /></span><div className="font-semibold">החמצה (False Negative, FN)</div><span className="num ms-auto rounded-full bg-danger/15 px-2.5 py-0.5 text-xs font-bold text-danger-fg">FN</span></div><p className="mt-2 text-muted-foreground">חולה שלא סומן. זו הטעות החמורה: אדם בסיכון אינו מקבל בדיקה נוספת. לכן Recall ו־F2 חשובים כאן יותר מ־Accuracy.</p></div>
          <div className="surface-card relative overflow-hidden rounded-xl border border-warning/40 bg-gradient-to-l from-transparent to-warning/15 p-4 text-sm"><div className="flex items-center gap-3"><span className="grid size-10 place-items-center rounded-xl bg-warning/20 text-warning-fg" aria-hidden><BellRing className="size-5" /></span><div className="font-semibold">התרעת שווא (False Positive, FP)</div><span className="num ms-auto rounded-full bg-warning/20 px-2.5 py-0.5 text-xs font-bold text-warning-fg">FP</span></div><p className="mt-2 text-muted-foreground">אדם בריא שסומן. עלותה: חרדה ובדיקות מיותרות. לכן מדווחים גם FPR ו־Precision.</p></div>
        </div>
        <p className="mt-3 text-xs text-muted-foreground"><Bidi>דרישת המרצה: Accuracy ≥85%. דרישות הצוות: Recall ≥50% ופער Recall של עד 5 נק׳ בין מגדרים ובין קבוצות גיל. Disparate Impact לפי מגדר ≥0.8 נוסף בהמשך (D-55), אחרי ניסויי Validation. המודל שנבחר עומד ב־Accuracy, ב־Recall וב־Disparate Impact, חורג ב־0.2 נק׳ ביעד פער המגדר ואינו עומד ביעד פער הגיל. הטבלה המלאה במסך השוואת מודלים, לשונית ״דרישות וטבלאות ערכים״.</Bidi></p>
      </Section>

      <Section title="המודל הסופי שנבחר" description="Logistic Regression + SMOTENC (יחס 0.5) + סף החלטה 0.525. נבחר על Validation בלבד; ה־Test נקרא פעם אחת לאחר ההקפאה, ונחשף בשלושה שלבים במחקר, ולכן אינו בלתי תלוי לחלוטין.">
        <ChosenHeadline />
      </Section>

      <Section title="השוואת הגישות" description="Accuracy אינו המדד המרכזי: מודל שמסמן את כולם כ״בריאים״ מגיע ל־95%. לכן מוצגים יחד Recall ופערי הוגנות.">
        <div className="mb-4 flex flex-wrap items-center gap-3"><SplitTabs value={split} onChange={setSplit} /><span className="text-xs text-muted-foreground"><Bidi>{SPLIT_NOTE[split]}</Bidi></span></div>
        <Async state={cmp} skeleton={<Skeleton className="h-80" />}>
          {(c) => {
            const acc = c.rows.map((r) => ({ name: MODEL_SHORT[r.model_id], Accuracy: r.accuracy !== null ? r.accuracy * 100 : null, Recall: r.recall !== null ? r.recall * 100 : null }));
            const gaps = c.rows.map((r) => ({ name: MODEL_SHORT[r.model_id], "פער מגדר": r.gender_recall_gap !== null ? r.gender_recall_gap * 100 : null, "פער גיל": r.age_recall_gap !== null ? r.age_recall_gap * 100 : null }));
            return (
              <div className="grid gap-5 lg:grid-cols-2">
                <ChartCard title={`Accuracy ו־Recall — ${sn}`} filename={`accuracy-recall-${split}`} csv={acc} description="אחוזים. Recall = כמה ממקרי השבץ זוהו." legendNote="עמודה חסרה = ערך לא מוגדר.">
                  <div className="h-80" data-testid="chart-accuracy-recall"><ResponsiveContainer width="100%" height="100%"><BarChart data={acc} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={120} tick={{ fontSize: 12 }} />
                    <RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)}%` : "לא מוגדר")} /><Legend />
                    <Bar dataKey="Accuracy" fill="#64748b" radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="Recall" fill="#2563eb" radius={[0, 3, 3, 0]} isAnimationActive={false} />
                  </BarChart></ResponsiveContainer></div>
                </ChartCard>
                <ChartCard title={`פערי Recall בין קבוצות — ${sn}`} filename={`fairness-gaps-${split}`} csv={gaps} description="נקודות אחוז (נק׳). הקו המקווקו = יעד של 5 נק׳." legendNote="Baseline נראה ״הוגן״ רק כי Recall שלו כמעט אפס: פער קטן אינו הצלחה.">
                  <div className="h-80" data-testid="chart-gaps"><ResponsiveContainer width="100%" height="100%"><BarChart data={gaps} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" unit=" נק׳" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={120} tick={{ fontSize: 12 }} />
                    <RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)} נק׳` : "לא מוגדר")} /><Legend />
                    <ReferenceLine x={5} stroke="#16a34a" strokeDasharray="5 4" />
                    <Bar dataKey="פער מגדר" fill="#7c3aed" radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="פער גיל" fill="#db2777" radius={[0, 3, 3, 0]} isAnimationActive={false} />
                  </BarChart></ResponsiveContainer></div>
                </ChartCard>
              </div>
            );
          }}
        </Async>
      </Section>

      <Section title="המסקנה המרכזית">
        <Note tone="warn"><Bidi>שיטות ההתערבות מעלות משמעותית את שיעור הזיהוי, אבל במחיר של התרעות שווא רבות. המודל שנבחר עומד ב־Accuracy ≥85% וב־Disparate Impact, חורג ב־0.2 נק׳ מיעד פער המגדר ואינו עומד ביעד הגיל. הוא אינו מודל הוגן לחלוטין: הוא מודל מחקרי בלבד.</Bidi></Note>
      </Section>

      <Section title="להמשך">
        <nav aria-label="המשך בסקירה" className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          {NEXT_LINKS.map(({ href, label, hint, icon: Icon }) => (
            <Link key={href} href={href} className="group flex items-center gap-3 rounded-xl border bg-card p-4 transition-colors hover:bg-muted">
              <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary/10 text-primary-fg"><Icon className="size-4" aria-hidden /></span>
              <span className="min-w-0 flex-1"><span className="block text-sm font-semibold">{label}</span><span className="block truncate text-xs text-muted-foreground">{hint}</span></span>
              <ArrowLeft className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:-translate-x-0.5" aria-hidden />
            </Link>))}
        </nav>
      </Section>
    </>
  );
}
