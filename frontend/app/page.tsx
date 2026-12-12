"use client";
import * as React from "react";
import Link from "next/link";
import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { ArrowLeft, Database, GitCompare, Layers, Scale, Stethoscope, Users, Percent, Sparkles, FlaskConical } from "lucide-react";
import { AcademicBanner, Async, Bidi, ChartCard, Note, PageHeader, Section, StatCard, TransparencyCard } from "@/components/common";
import { SplitTabs, SPLIT_NOTE } from "@/components/split-tabs";
import { Skeleton } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { int, MODEL_SHORT, pct } from "@/lib/format";
import { useApi } from "@/lib/hooks";
import type { SplitName } from "@/lib/types";

const NEXT_LINKS = [
  { href: "/dataset", label: "ניתוח הנתונים", hint: "המאגר וחוסר האיזון", icon: Database },
  { href: "/models", label: "השוואת מודלים", hint: "חמש הגישות והמדדים", icon: GitCompare },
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
            <StatCard label="גישות שנבדקו" value={r.n_approaches} hint="בסיס, שלוש שיטות איזון והתאמת סף" icon={<Layers className="size-5" />} tone="success" delay={0.1} />
            <StatCard label="משתנים רגישים" value={r.sensitive_attributes.length} hint="מגדר וקבוצת גיל" icon={<Percent className="size-5" />} tone="accent" delay={0.15} />
          </>)}
        </Async>
      </section>

      <Section title="השוואת חמש הגישות" description="Accuracy אינו המדד המרכזי: מודל שמסמן את כולם כ״בריאים״ מגיע ל־95%. לכן מוצגים יחד Recall ופערי הוגנות.">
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

      <Section title="המודל שנבחר במחקר" description="נבחר לפי כלל שנקבע מראש לפני הרצת הניסויים, ולא שונה אחרי שנראו תוצאות ה־Test.">
        <TransparencyCard compact />
      </Section>

      <Section title="המסקנה המרכזית">
        <Note tone="warn"><Bidi>שיטות ההתערבות מעלות משמעותית את שיעור הזיהוי, אבל במחיר של התרעות שווא רבות. הוגנות הגיל השתפרה ב־Validation ולא נשמרה ב־Test, ולכן המודל שנבחר אינו מודל הוגן לחלוטין: הוא מודל מחקרי בלבד.</Bidi></Note>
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
