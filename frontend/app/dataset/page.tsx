"use client";
import * as React from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { Database, ExternalLink } from "lucide-react";
import { AcademicBanner, Async, Bidi, ExportPngButton, ChartCard, Note, PageHeader, Section, StatCard, Term } from "@/components/common";
import { Badge, Card, CardContent, CardHeader, CardTitle, Skeleton, Table, Tabs, TabsContent, TabsList, TabsTrigger, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { int, pct } from "@/lib/format";
import { useApi } from "@/lib/hooks";
import type { Correlation, GroupRow } from "@/lib/types";
import { cn } from "@/lib/utils";

const ROLE_HE: Record<string, string> = { identifier: "מזהה", sensitive: "רגיש", "feature+sensitive": "מאפיין + רגיש", feature: "מאפיין", target: "משתנה מטרה" };

function HeatmapCard({ c }: { c: Correlation }) {
  const ref = React.useRef<HTMLDivElement>(null);
  return (
    <Card ref={ref}><CardHeader className="flex-row items-start justify-between gap-2 space-y-0"><CardTitle>מתאם בין מאפיינים (Correlation Heatmap)</CardTitle><ExportPngButton target={ref} filename="correlation-heatmap" label="הורדת מפת המתאמים כתמונה" /></CardHeader>
      <CardContent><Heatmap c={c} /><p className="mt-3 text-center text-xs text-muted-foreground">כחול = מתאם חיובי, אדום = שלילי. {c.method}</p></CardContent></Card>
  );
}

function Heatmap({ c }: { c: Correlation }) {
  const color = (v: number | null) => (v === null ? "transparent" : v >= 0 ? `rgba(30,64,175,${Math.min(1, Math.abs(v)) * 0.95})` : `rgba(153,27,27,${Math.min(1, Math.abs(v)) * 0.95})`);
  return (
    <div className="overflow-x-auto" dir="ltr" role="img" aria-label="מפת חום של מתאמים בין המאפיינים">
      <table className="mx-auto border-separate border-spacing-1 text-xs"><thead><tr><th />{c.labels.map((l) => <th key={l} className="px-1 font-medium text-muted-foreground">{l}</th>)}</tr></thead>
        <tbody>{c.matrix.map((row, i) => (<tr key={c.labels[i]}><th className="pe-2 text-end font-medium text-muted-foreground">{c.labels[i]}</th>
          {row.map((v, j) => <td key={j} title={`${c.labels[i]} × ${c.labels[j]}: ${v === null ? "לא מוגדר" : v.toFixed(3)}`} className="size-14 rounded-md text-center font-semibold" style={{ background: color(v), color: v !== null && Math.abs(v) > 0.5 ? "#fff" : undefined }}>{v === null ? "—" : v.toFixed(2)}</td>)}</tr>))}</tbody></table>
    </div>
  );
}

function GroupTable({ rows, title }: { rows: GroupRow[]; title: string }) {
  return (
    <div><h4 className="mb-2 text-sm font-semibold">{title}</h4>
      <Table><thead><tr><Th>קבוצה</Th><Th>רשומות</Th><Th>חיוביים</Th><Th>שליליים</Th><Th>שיעור חיוביים</Th><Th>חיוביים צפויים ב־Test</Th><Th>מספיק נתונים?</Th></tr></thead><tbody>
        {rows.map((r) => (<tr key={r.group} className={r.status === "INSUFFICIENT" ? "bg-warning/10" : ""}><Td className="font-medium" dir="ltr">{r.group}</Td><Td><span className="num">{int(r.n)}</span></Td><Td><span className="num">{int(r.positives)}</span></Td><Td><span className="num">{int(r.negatives)}</span></Td>
          <Td><span className="num">{r.rate_pct.toFixed(2)}%</span></Td><Td><span className="num">{r.expected_test_positives}</span></Td>
          <Td>{r.status === "OK" ? <Badge tone="success">כן</Badge> : <Badge tone="warning">לא מספיק — אין להסיק מסקנות</Badge>}</Td></tr>))}
      </tbody></Table></div>
  );
}

function SubsetFilter() {
  const dist = useApi(() => api.distributions(), "dist");
  const [gender, setGender] = React.useState("all");
  const [age, setAge] = React.useState("all");
  const sel = "h-10 cursor-pointer rounded-lg border bg-card px-3 text-sm";
  return (
    <Section title="סינון לפי מגדר וקבוצת גיל" description="בחרו תת־אוכלוסייה וראו את גודלה ושיעור המקרים החיוביים בה. הנתונים מצטברים בלבד (ללא רשומות בודדות).">
      <Async state={dist} skeleton={<Skeleton className="h-28" />}>{(d) => {
        const rows = d.intersectional.filter((r) => (gender === "all" || r.gender === gender) && (age === "all" || r.age_group === age));
        const n = rows.reduce((a, r) => a + r.n, 0), pos = rows.reduce((a, r) => a + r.positives, 0);
        const total = d.intersectional.reduce((a, r) => a + r.n, 0);
        const rate = n > 0 ? (pos / n) * 100 : null;
        const weak = pos < 10;
        return (<>
          <div className="mb-4 flex flex-wrap gap-3">
            <label className="flex items-center gap-2 text-sm">מגדר <select className={sel} value={gender} onChange={(e) => setGender(e.target.value)} data-testid="filter-gender"><option value="all">הכול</option><option value="Female">Female</option><option value="Male">Male</option></select></label>
            <label className="flex items-center gap-2 text-sm">קבוצת גיל <select className={sel} value={age} onChange={(e) => setAge(e.target.value)} data-testid="filter-age"><option value="all">הכול</option>{["<40", "40-59", "60-74", "75+"].map((a) => <option key={a} value={a}>{a}</option>)}</select></label>
          </div>
          <div className="grid gap-4 sm:grid-cols-3" data-testid="filter-result">
            <StatCard label="רשומות בתת־האוכלוסייה" value={int(n)} hint={`${((n / total) * 100).toFixed(1)}% מהמאגר`} icon={<Database className="size-5" />} />
            <StatCard label="חיוביים (שבץ)" value={int(pos)} hint={weak ? "פחות מ־10 — אין להסיק מסקנות" : "מספיק להערכה גסה"} icon={<Database className="size-5" />} tone={weak ? "warning" : "danger"} />
            <StatCard label="שיעור חיוביים" value={rate === null ? "לא מוגדר" : `${rate.toFixed(2)}%`} hint="שכיחות בתת־האוכלוסייה — לא הסתברות אישית" icon={<Database className="size-5" />} tone="accent" />
          </div>
          {weak && <div className="mt-3"><Note tone="warn">בתת־אוכלוסייה זו יש פחות מ־10 מקרים חיוביים, ולכן אין בסיס סטטיסטי למסקנות עליה.</Note></div>}
          <div className="mt-3"><Note>שיעור גבוה בקבוצת גיל מבטא בעיקר סיכון קליני אמיתי הגדל עם הגיל, ואינו הוכחה להטיה.</Note></div>
        </>);
      }}</Async>
    </Section>
  );
}
export default function DatasetPage() {
  const sum = useApi(() => api.datasetSummary(), "ds"), dist = useApi(() => api.distributions(), "dist"), grp = useApi(() => api.groups(), "grp");
  const miss = useApi(() => api.missing(), "miss"), cor = useApi(() => api.correlation(), "cor"), sch = useApi(() => api.schema(), "sch");
  const [tab, setTab] = React.useState("overview");
  const sk = <Skeleton className="h-72" />;
  return (
    <>
      <PageHeader icon={<Database className="size-5" />} title="ניתוח הנתונים" subtitle="מאגר Stroke Prediction מ־Kaggle. כל המספרים מחושבים בשרת מהמאגר המקורי, כנתונים מצטברים בלבד." />
      <AcademicBanner />
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList aria-label="לשוניות ניתוח הנתונים" className="mb-5">
          <TabsTrigger value="overview" data-testid="tab-ds-overview">סקירת המאגר</TabsTrigger>
          <TabsTrigger value="imbalance" data-testid="tab-ds-imbalance">חוסר איזון</TabsTrigger>
          <TabsTrigger value="groups" data-testid="tab-ds-groups">קבוצות אוכלוסייה</TabsTrigger>
          <TabsTrigger value="quality" data-testid="tab-ds-quality">איכות הנתונים</TabsTrigger>
        </TabsList>

        {/* ───── סקירת המאגר ───── */}
        <TabsContent value="overview" className="space-y-8">
          <div className="grid gap-4 sm:grid-cols-3">
            <Async state={sum} skeleton={<><Skeleton className="h-24" /><Skeleton className="h-24" /><Skeleton className="h-24" /></>}>{(d) => (<>
              <StatCard label="סך הרשומות" value={int(d.n_rows)} hint={`${d.n_columns} עמודות`} icon={<Database className="size-5" />} />
              <StatCard label="מקרים חיוביים (שבץ)" value={int(d.positives)} hint={`${pct(d.positive_rate, 2)} מהמאגר`} icon={<Database className="size-5" />} tone="warning" term="imbalance" />
              <StatCard label="מקרים שליליים" value={int(d.negatives)} icon={<Database className="size-5" />} tone="accent" />
            </>)}</Async>
          </div>
          <Async state={dist} skeleton={sk}>{(d) => { const rows = [{ name: "ללא שבץ", value: d.target.no_stroke }, { name: "שבץ", value: d.target.stroke }];
            return (<div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
              <ChartCard title="משתנה המטרה" filename="target-distribution" csv={rows} description="כמעט כל הרשומות הן ללא שבץ.">
                <div className="h-72"><ResponsiveContainer width="100%" height="100%"><PieChart margin={{ top: 12, right: 12, bottom: 12, left: 12 }}><Pie data={rows} dataKey="value" nameKey="name" innerRadius={60} outerRadius={98} paddingAngle={2} isAnimationActive={false} label={(e) => int(e.value as number)}><Cell fill="#94a3b8" /><Cell fill="#dc2626" /></Pie><RTooltip /><Legend formatter={(v, e) => `${v}: ${int((e.payload as { value?: number } | undefined)?.value ?? 0)}`} /></PieChart></ResponsiveContainer></div></ChartCard>
              <Card className="shadow-none"><CardHeader><CardTitle className="text-base">מאפיינים רגישים</CardTitle></CardHeader><CardContent className="space-y-4 text-sm">
                <div><b>גיל</b><div className="text-xs text-muted-foreground">חלוקה לשלוש קבוצות לניתוח הוגנות</div><div className="mt-2 flex gap-2">{["<60", "60–74", "75+"].map((g) => <Badge key={g} tone="neutral"><span dir="ltr">{g}</span></Badge>)}</div></div>
                <div><b>מגדר</b><div className="text-xs text-muted-foreground">השוואת מדדים בין קבוצות מגדר</div></div>
                <a className="inline-flex items-center gap-1 text-sm text-primary underline-offset-2 hover:underline" href="https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset" target="_blank" rel="noreferrer noopener"><ExternalLink className="size-4" /> מקור הנתונים: Kaggle Stroke Prediction Dataset</a>
              </CardContent></Card>
            </div>); }}</Async>
        </TabsContent>

        {/* ───── חוסר איזון ───── */}
        <TabsContent value="imbalance" className="space-y-8">
          <Section title="חוסר איזון אינו הטיה" description="חוסר איזון מתאר את הנתונים (מעט מקרי שבץ) ואינו פער הוגנות. הוא גורם לכך שמודל רגיל כמעט אינו מזהה מקרים חיוביים.">
            <Async state={sum}>{(d) => (
              <div className="grid gap-4 sm:grid-cols-3">
                <StatCard label="חיוביים : שליליים" value={`1:${d.imbalance_ratio.toFixed(1)}`} hint={`${int(d.positives)} מול ${int(d.negatives)}`} icon={<Database className="size-5" />} tone="warning" term="imbalance" />
                <StatCard label="Accuracy של ״אף אחד לא חולה״" value={pct(d.negatives / d.n_rows)} hint="מודל חסר ערך שנראה מצוין" icon={<Database className="size-5" />} tone="danger" />
                <StatCard label="שיעור חיוביים" value={pct(d.positive_rate, 2)} hint="שכיחות המחלקה הנדירה" icon={<Database className="size-5" />} />
              </div>)}</Async>
          </Section>
          <Section title="חלוקת הנתונים לאימון, אימות ובדיקה" description="אותה חלוקה בכל הניסויים. ה־Test לא שימש לכוונון.">
            <Async state={sum}>{(d) => { const rows = d.split as unknown as Record<string, string | number>[]; return Array.isArray(rows) ? (
              <Table><thead><tr><Th>סט</Th><Th>רשומות</Th><Th>חיוביים</Th><Th>שיעור</Th><Th>חיוביים &lt;40</Th><Th>40–59</Th><Th>60–74</Th><Th>75+</Th></tr></thead><tbody>
                {rows.map((r) => <tr key={String(r.split)}><Td className="font-medium">{String(r.split)}</Td><Td><span className="num">{int(r.n as number)}</span></Td><Td><span className="num">{r.positives}</span></Td><Td><span className="num">{r["pos_rate_%"]}%</span></Td><Td><span className="num">{r["pos <40"]}</span></Td><Td><span className="num">{r["pos 40-59"]}</span></Td><Td><span className="num">{r["pos 60-74"]}</span></Td><Td><span className="num">{r["pos 75+"]}</span></Td></tr>)}</tbody></Table>) : null; }}</Async>
            <p className="mt-2 text-xs text-muted-foreground">60/20/20, מדורג לפי שבץ וקבוצת גיל, זרע 42.</p>
          </Section>
          <Async state={sum}>{(s) => (<Note><Bidi>{s.notes.join(" ")}</Bidi></Note>)}</Async>
          <ul className="space-y-2 text-sm" data-testid="dataset-conclusions">
            {["חוסר איזון חמור: Accuracy גבוה אינו מעיד על זיהוי טוב.",
              "שיעור השבץ עולה בחדות עם הגיל, וזה גם גורם סיכון קליני אמיתי ולא רק הטיה.",
              "קבוצות קטנות מכילות מעט מדי מקרים חיוביים להערכה אמינה.",
              "ערכי BMI חסרים אינם אקראיים. מתאם בין משתנים אינו סיבתיות."].map((t) => <li key={t} className="rounded-lg border bg-card px-3.5 py-2.5 leading-relaxed"><Bidi>{t}</Bidi></li>)}
          </ul>
        </TabsContent>

        {/* ───── קבוצות אוכלוסייה ───── */}
        <TabsContent value="groups" className="space-y-8">
          <Section title="התפלגות גיל ומגדר" description="כמה רשומות יש בכל קטגוריה.">
            <div className="grid gap-5 lg:grid-cols-2">
              <Async state={dist} skeleton={sk}>{(d) => { const rows = Object.entries(d.gender).map(([k, v]) => ({ name: k, value: v }));
                return (<ChartCard title="התפלגות מגדר" filename="gender-distribution" csv={rows} description="הקטגוריה Other מכילה רשומה אחת בלבד.">
                  <div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis /><RTooltip /><Bar dataKey="value" name="רשומות" fill="#2563eb" radius={[4, 4, 0, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
              <Async state={dist} skeleton={sk}>{(d) => { const rows = Object.entries(d.age_group).map(([k, v]) => ({ name: k, value: v }));
                return (<ChartCard title="התפלגות קבוצות גיל" filename="age-distribution" csv={rows} description="קבוצת הצעירים מכילה מעט חיוביים.">
                  <div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis /><RTooltip /><Bar dataKey="value" name="רשומות" fill="#14b8a6" radius={[4, 4, 0, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
            </div>
          </Section>
          <Section title="שיעור מקרי השבץ בכל קבוצה" description="שיעור גבוה בגילאים מבוגרים משקף גם סיכון קליני אמיתי, לא רק הטיה.">
            <div className="grid gap-5 lg:grid-cols-2">
              <Async state={grp} skeleton={sk}>{(g) => { const rows = g.age_group_4.map((r) => ({ name: r.group, "שיעור חיוביים (%)": r.rate_pct }));
                return (<ChartCard title="לפי קבוצת גיל" filename="stroke-rate-age" csv={rows}><div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis unit="%" /><RTooltip /><Bar dataKey="שיעור חיוביים (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
              <Async state={grp} skeleton={sk}>{(g) => { const rows = g.gender.map((r) => ({ name: r.group, "שיעור חיוביים (%)": r.rate_pct }));
                return (<ChartCard title="לפי מגדר" filename="stroke-rate-gender" csv={rows} legendNote="Other: רשומה אחת, אין להסיק ממנה דבר."><div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis unit="%" /><RTooltip /><Bar dataKey="שיעור חיוביים (%)" fill="#7c3aed" radius={[4, 4, 0, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
            </div>
          </Section>
          <Section title="ייצוג חסר של קבוצות" description="קבוצה ניתנת להערכה אם צפויים בה לפחות 10 חיוביים ב־Test ו־30 רשומות. אחרת לא מסיקים מסקנות, והמדדים מוצגים ״לא מוגדר״ ולא 0.">
            <Async state={grp} skeleton={sk}>{(g) => (<div className="space-y-5"><GroupTable title="קבוצות גיל — 4 הקבוצות המקוריות" rows={g.age_group_4} /><GroupTable title="קבוצות גיל — חלוקה ל־3 קבוצות (הראשית בניסויים)" rows={g.age_group_3} /><GroupTable title="מגדר" rows={g.gender} /><Note><Bidi>{`${g.rule} החלוקה ל־3 קבוצות (<60 / 60–74 / 75+) נבחרה כדי שקבוצת הצעירים תכלול מספיק חיוביים.`}</Bidi></Note></div>)}</Async>
          </Section>
          <SubsetFilter />
        </TabsContent>

        {/* ───── איכות הנתונים ───── */}
        <TabsContent value="quality" className="space-y-8">
          <Section title="ערכים חסרים">
            <div className="grid gap-5 lg:grid-cols-2">
              <Async state={miss} skeleton={sk}>{(m) => (<>
                <Card><CardHeader><CardTitle>BMI חסר</CardTitle></CardHeader><CardContent className="space-y-2 text-sm">
                  <p><span className="num font-bold">{m.bmi.missing}</span> רשומות ({m.bmi.missing_pct}%). שיעור שבץ כשחסר: <span className="num font-semibold">{m.bmi.stroke_rate_when_missing_pct}%</span> לעומת <span className="num font-semibold">{m.bmi.stroke_rate_when_present_pct}%</span> כשקיים (p≈<span className="num">{m.bmi.p_value.toExponential(1)}</span>).</p>
                  <p>חוסר ה־BMI אינו אקראי, ולכן נוסף מאפיין &quot;BMI חסר&quot;. {m.bmi.treatment}.</p></CardContent></Card>
                <Card><CardHeader><CardTitle><Term k="imbalance">smoking_status = Unknown</Term></CardTitle></CardHeader><CardContent className="space-y-2 text-sm">
                  <p><span className="num font-bold">{int(m.smoking_unknown.n)}</span> רשומות ({m.smoking_unknown.pct}%), שיעור שבץ {m.smoking_unknown.stroke_rate_pct}%.</p>
                  <p>אחוז Unknown לפי גיל: {Object.entries(m.smoking_unknown.pct_by_age_group).map(([k, v]) => <Badge key={k} className="me-1" tone="neutral"><span dir="ltr">{k}</span>: <span className="num">{v}%</span></Badge>)}</p>
                  <p className="text-muted-foreground">{m.smoking_unknown.note}</p></CardContent></Card></>)}</Async>
            </div>
          </Section>
          <Section title="קשרים בין משתנים" description="מתאם פירסון. מתאם אינו סיבתיות; גיל הוא המאפיין המתואם ביותר עם שבץ.">
            <Async state={cor} skeleton={sk}>{(c) => (<HeatmapCard c={c} />)}</Async>
          </Section>
          <Section title="מאפייני המאגר והעמודות" description="תפקיד כל עמודה במחקר וסוגה. מאפיינים רגישים מסומנים.">
            <Async state={sch} skeleton={sk}>{(s) => (<Table><thead><tr><Th>עמודה</Th><Th>תיאור</Th><Th>תפקיד</Th><Th>סוג</Th><Th>חסרים</Th><Th>ייחודיים</Th><Th>הערה</Th></tr></thead><tbody>
              {s.columns.map((c) => (<tr key={c.name}><Td className="font-mono text-xs" dir="ltr">{c.name}</Td><Td>{c.label_he}</Td><Td><Badge tone={c.role.includes("sensitive") ? "warning" : c.role === "target" ? "danger" : "neutral"}>{ROLE_HE[c.role] ?? c.role}</Badge></Td><Td dir="ltr" className="text-xs">{c.dtype}</Td>
                <Td className={cn(c.missing > 0 && "font-semibold text-warning-fg")}><span className="num">{c.missing}</span></Td><Td><span className="num">{c.unique}</span></Td><Td className="text-muted-foreground">{c.note}</Td></tr>))}</tbody></Table>)}</Async>
          </Section>
        </TabsContent>
      </Tabs>
    </>
  );
}
