"use client";
import * as React from "react";
import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from "recharts";
import { CheckCircle2, Gauge, Scale, ShieldAlert, Target, XCircle } from "lucide-react";
import { ChosenHeadline } from "@/components/chosen-model";
import { Bidi, AcademicBanner, Async, ChartCard, Note, PageHeader, Section, StatCard, Term, TermsLegend, TransparencyCard } from "@/components/common";
import { SplitTabs, SPLIT_NOTE } from "@/components/split-tabs";
import { Badge, Card, CardContent, CardHeader, CardTitle, Skeleton, Table, Tabs, TabsContent, TabsList, TabsTrigger, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { MODEL_COLOR, MODEL_LABEL, MODEL_SHORT, num, pct, pp } from "@/lib/format";
import { useApi } from "@/lib/hooks";
import { MODEL_IDS, type FairnessAttr, type GroupMetrics, type ModelFairness, type ModelId, type SplitName } from "@/lib/types";
import { cn } from "@/lib/utils";

const ATTRS: { key: FairnessAttr; label: string }[] = [{ key: "gender", label: "מגדר" }, { key: "age_group_alt", label: "גיל — 3 קבוצות (ראשי)" }, { key: "age_group", label: "גיל — 4 קבוצות" }];
const gv = (g: GroupMetrics, k: "recall" | "fnr" | "precision" | "fpr") => {
  if ((k === "recall" || k === "fnr") && !g.reliable_tpr) return null;
  if (k === "fpr" && !g.reliable_fpr) return null;
  if (k === "precision" && !g.reliable_rate) return null;
  return g[k];
};
const sel = "h-10 cursor-pointer rounded-lg border bg-card px-3 text-sm";

function Status({ ok }: { ok: boolean }) {
  return ok ? <Badge tone="success"><CheckCircle2 className="size-3" /> עומד</Badge> : <Badge tone="danger"><XCircle className="size-3" /> לא עומד</Badge>;
}

export default function FairnessPage() {
  const [split, setSplit] = React.useState<SplitName>("validation");
  const [model, setModel] = React.useState<ModelId>("chosen");
  const [attr, setAttr] = React.useState<FairnessAttr>("age_group_alt");
  const [tab, setTab] = React.useState("overview");
  const f = useApi(() => api.fairness(model, split), `f-${model}-${split}`);
  const fci = useApi(() => api.fairnessCi(model, split), `fci-${model}-${split}`);
  const both = useApi(() => Promise.all([api.fairness(model, "validation"), api.fairness(model, "test")]), `both-${model}`);
  const allF = useApi(() => Promise.all(MODEL_IDS.map((m) => api.fairness(m, split))), `allf-${split}`);
  const research = useApi(() => api.research(), "research");
  const sn = split === "validation" ? "Validation" : "Test";
  const attrLabel = ATTRS.find((a) => a.key === attr)!.label;

  return (
    <>
      <PageHeader icon={<Scale className="size-5" />} title="אתיקה והוגנות" subtitle="האם המודלים מזהים מקרי שבץ בשיעור דומה בין קבוצות? פער ביצועים אינו הוכחה לאפליה: גיל הוא גם גורם סיכון קליני אמיתי." />
      <AcademicBanner />
      <Section title="המודל הסופי שנבחר: הוגנות (Test)" description="Logistic Regression + SMOTENC + סף 0.525. עומד ב־Accuracy וב־Disparate Impact; חורג ב־0.2 נק׳ מיעד פער המגדר; לא עומד ביעד הגיל. הניתוח המלא בקבוצות מוצג למטה עבור חמש הגישות של המחקר הראשון.">
        <ChosenHeadline />
      </Section>

      <div className="mb-5 flex flex-wrap items-center gap-3" role="group" aria-label="בחירת ניתוח">
        <label className="flex items-center gap-2 text-sm">מודל <select className={sel} value={model} onChange={(e) => setModel(e.target.value as ModelId)} data-testid="fair-model">{MODEL_IDS.map((m) => <option key={m} value={m}>{MODEL_LABEL[m]}</option>)}</select></label>
        <label className="flex items-center gap-2 text-sm">מאפיין <select className={sel} value={attr} onChange={(e) => setAttr(e.target.value as FairnessAttr)} data-testid="fair-attr">{ATTRS.map((a) => <option key={a.key} value={a.key}>{a.label}</option>)}</select></label>
        <SplitTabs value={split} onChange={setSplit} />
        <span className="text-xs text-muted-foreground"><Bidi>{SPLIT_NOTE[split]}</Bidi></span>
      </div>

      <Async state={f} skeleton={<div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-28" />)}</div>}>{(d) => {
        const g = d.fairness[attr].gaps, isGender = attr === "gender", meets = isGender ? d.headline.meets_target_gender : d.headline.meets_target_age;
        const veryLow = g.min_group_recall !== null && g.min_group_recall < 0.1;
        return (<>
          <section aria-label="מדדי הוגנות מרכזיים" className="mb-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4" data-testid="fair-kpis">
            <StatCard label={`פער Recall — ${attrLabel}`} value={pp(g.recall_gap)} hint={`${d.display_name} · ${sn}`} icon={<Scale className="size-5" />} tone={meets ? "warning" : "danger"} term="recall_gap" />
            <StatCard label="Recall מינימלי בקבוצה" value={pct(g.min_group_recall)} hint="הדרישה ההנדסית: ≥50%" icon={<Target className="size-5" />} tone={g.min_group_recall !== null && g.min_group_recall >= 0.5 ? "success" : "danger"} delay={0.05} />
            <StatCard label="Equalized Odds" value={pp(g.equalized_odds_diff)} hint="מקסימום בין פער Recall לפער FPR" icon={<Gauge className="size-5" />} tone="accent" term="equalized_odds" delay={0.1} />
            <StatCard label="דרישת ההוגנות" value={meets ? "עומד" : "לא עומד"} hint={`${sn}: פער ≤5 נק׳ וגם Recall ≥50% בכל קבוצה`} icon={meets ? <CheckCircle2 className="size-5" /> : <XCircle className="size-5" />} tone={meets ? "success" : "danger"} delay={0.15} />
          </section>
          {veryLow && <div className="mb-4"><Note tone="warn"><ShieldAlert className="me-1 inline size-4" aria-hidden /><Bidi>Recall נמוך מאוד בחלק מהקבוצות: פער קטן אינו הצלחה, כי המודל כמעט אינו מזהה אף קבוצה.</Bidi></Note></div>}
        </>);
      }}</Async>

      <Async state={f} skeleton={<Skeleton className="mb-6 h-80" />}>{(d) => {
        const groups = Object.entries(d.fairness[attr].groups).sort(([a], [b]) => a.localeCompare(b));
        const rows = groups.map(([name, m]) => ({ name, Recall: gv(m, "recall") === null ? null : gv(m, "recall")! * 100 }));
        return (
          <div className="mb-8">
            <ChartCard title={`Recall לפי קבוצה — ${d.display_name} — ${sn}`} filename={`recall-by-group-${attr}-${d.model_id}-${d.dataset_split}`} csv={rows} description="כמה ממקרי השבץ בכל קבוצה זוהו. הקו הירוק = יעד ההנדסי של 50%." legendNote="עמודה חסרה = קבוצה עם מעט מדי מקרים חיוביים: ״לא מוגדר״ ולא 0.">
              <div className="h-72" data-testid="chart-recall-groups"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} margin={{ left: 8, right: 12, top: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" tick={{ fontSize: 12 }} /><YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} /><RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)}%` : "לא מוגדר")} /><ReferenceLine y={50} stroke="#16a34a" strokeDasharray="5 4" />
                <Bar dataKey="Recall" fill={MODEL_COLOR[d.model_id]} radius={[4, 4, 0, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>
          </div>); }}</Async>

      <Tabs value={tab} onValueChange={setTab}>
        <TabsList aria-label="לשוניות אתיקה והוגנות" className="mb-5">
          <TabsTrigger value="overview" data-testid="tab-fair-overview">סקירת הוגנות</TabsTrigger>
          <TabsTrigger value="groups" data-testid="tab-fair-groups">ביצועים לפי קבוצות</TabsTrigger>
          <TabsTrigger value="methods" data-testid="tab-fair-methods">השוואת שיטות</TabsTrigger>
          <TabsTrigger value="limits" data-testid="tab-fair-limits">דרישות ומגבלות</TabsTrigger>
        </TabsList>

        {/* ───── סקירת הוגנות ───── */}
        <TabsContent value="overview" className="space-y-8">
          {model === "threshold" && <TransparencyCard compact />}
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-success/40 bg-success/10 p-4 text-sm" data-testid="fair-positives"><div className="mb-1 font-semibold text-success-fg">מה הושג בפועל</div>
              <ul className="list-disc space-y-1 ps-5"><li>עלייה גדולה בשיעור זיהוי המקרים (Recall) לעומת מודל הבסיס.</li><li>המודל שנבחר עומד ב־Accuracy ≥85% וב־Disparate Impact לפי מגדר, ופער המגדר בו קרוב ליעד.</li></ul></div>
            <div className="rounded-xl border border-danger/40 bg-danger/10 p-4 text-sm" data-testid="fair-limits"><div className="mb-1 font-semibold text-danger-fg">מה נותר בעייתי</div>
              <ul className="list-disc space-y-1 ps-5"><li>פער הגיל גדול מאוד ויעדו אינו בר־השגה יחד עם Accuracy ≥85%.</li><li>העלייה ב־Recall באה עם עלייה בהתרעות שווא.</li><li>קבוצות קטנות מייצרות הערכות רועשות; דרישת ההוגנות המלאה לא התקיימה.</li></ul></div>
          </div>
          <Section title="האם השיפור בהוגנות נשמר? Validation מול Test" description="אותו מודל על שני הסטים, כפי שחושב בשרת.">
            <Async state={both} skeleton={<Skeleton className="h-48" />}>{([v, t]) => (<>
              <div className="grid gap-4 md:grid-cols-2">{([["Validation", v], ["Test", t]] as [string, ModelFairness][]).map(([n, d]) => (
                <Card key={n}><CardHeader><CardTitle className="text-base">{n}</CardTitle></CardHeader><CardContent className="space-y-1 text-sm">
                  <div className="flex justify-between"><span>פער Recall — מגדר</span><span className="num font-semibold">{pp(d.headline.gender_recall_gap)}</span></div>
                  <div className="flex justify-between"><span>פער Recall — גיל</span><span className={cn("num font-semibold", d.headline.meets_target_age ? "text-success-fg" : "text-danger-fg")}>{pp(d.headline.age_recall_gap)}</span></div>
                  <div className="flex justify-between"><span>Recall מינימלי בגיל</span><span className="num font-semibold">{pct(d.headline.min_group_recall_age)}</span></div>
                  <div className="flex justify-between"><span>דרישת גיל</span><Status ok={d.headline.meets_target_age} /></div></CardContent></Card>))}</div>
              {model === "threshold" && <div className="mt-3"><Note tone="warn"><Bidi>השיפור בהוגנות הגיל לא נשמר בנתונים חדשים. ייתכן שהסיבה היא התאמת יתר של ספי ההחלטה ומספר קטן של דוגמאות (12–20 חיוביים בכל קבוצה). זה הסבר אפשרי ולא ממצא שהוכח; הפער אינו הוכחה לאפליה.</Bidi></Note></div>}</>)}</Async>
          </Section>
        </TabsContent>

        {/* ───── ביצועים לפי קבוצות ───── */}
        <TabsContent value="groups" className="space-y-8">
          <Async state={f} skeleton={<Skeleton className="h-96" />}>{(d) => <GroupsView d={d} attr={attr} />}</Async>
          <Section title="מדדי ההוגנות והסתייגויות לגבי הרווחים">
            <Async state={f} skeleton={<Skeleton className="h-64" />}>{(d) => { const gaps = d.fairness[attr].gaps; const rows: [React.ReactNode, string, string][] = [
              [<Term key="a" k="recall_gap">Recall Gap</Term>, pp(gaps.recall_gap), "הפער בין ה־Recall הגבוה לנמוך. ממוקד בהחמצות בלבד; לא מראה שוויון בהתרעות שווא."],
              [<Term key="b" k="equal_opportunity">Equal Opportunity Difference</Term>, pp(gaps.equal_opportunity_diff), "זהה כאן ל־Recall Gap. אינו מתחשב ב־FPR."],
              [<Term key="c" k="equalized_odds">Equalized Odds Difference</Term>, pp(gaps.equalized_odds_diff), "המקסימום בין פער Recall לפער FPR. שוויון בציר אחד אינו מבטיח שוויון בשני."],
              [<Term key="d" k="demographic_parity">Demographic Parity Difference</Term>, pp(gaps.demographic_parity_diff), "פער בשיעור הסימון; מושפע משכיחות אמיתית שונה בין קבוצות (למשל גיל)."],
              [<Term key="e" k="disparate_impact">Disparate Impact</Term>, num(gaps.disparate_impact, 2), "יחס שיעורי הסימון. 1 = שוויון; ערך נמוך מ־0.8 נחשב בעייתי."],
              [<Term key="f" k="recall_gap">Recall מינימלי בקבוצה</Term>, pct(gaps.min_group_recall), "הדרישה ההנדסית שלנו: ≥50% בכל קבוצה אמינה (לא דרישת המרצה)."],
            ];
              return (<div className="grid gap-4 lg:grid-cols-[3fr_2fr]"><Table data-testid="fair-metrics"><thead><tr><Th>מדד</Th><Th>ערך</Th><Th>מגבלה / פרשנות</Th></tr></thead><tbody>{rows.map(([n, v, t], i) => <tr key={i}><Td className="font-medium">{n}</Td><Td><span className="num font-semibold">{v}</span></Td><Td className="text-muted-foreground"><Bidi>{t}</Bidi></Td></tr>)}</tbody></Table>
                <Card><CardHeader><CardTitle className="text-base">רווחי סמך</CardTitle></CardHeader><CardContent className="space-y-2 text-sm">
                  <Async state={fci}>{(c) => c.gender_recall_diff_female_minus_male ? <p>הפרש Recall נשים−גברים: <span className="num font-semibold">{(c.gender_recall_diff_female_minus_male.diff * 100).toFixed(1)} נק׳</span> <span className="num" dir="ltr">[{(c.gender_recall_diff_female_minus_male.ci_low * 100).toFixed(1)}, {(c.gender_recall_diff_female_minus_male.ci_high * 100).toFixed(1)}]</span> <Badge tone="success">Newcombe — מאומת</Badge></p> : <p className="text-muted-foreground">הפרש מגדרי לא מוגדר.</p>}</Async>
                  <Note>רווחי Wilson לכל קבוצה (בטבלה) <b>מקורבים</b>; רווחי Bootstrap לפער max−min <b>לא מאומתים</b> ולכן אינם מוצגים כרמת ביטחון של 95%. הם מבטאים אי־ודאות דגימה בלבד.</Note>
                  <Async state={research}>{(r) => <ul className="space-y-1 text-xs">{Object.entries(r.ci_coverage).map(([k, v]) => <li key={k} className="flex items-start justify-between gap-2"><span>{k}</span><span className="num shrink-0">{(v.min_coverage * 100).toFixed(0)}–{(v.max_coverage * 100).toFixed(0)}% {v.verified_all ? "✔" : "✖"}</span></li>)}</ul>}</Async>
                  <p className="text-[11px] text-muted-foreground">כיסוי נמדד בסימולציה מול יעד 95%; ✔ = ≥93% בכל התרחישים.</p></CardContent></Card></div>); }}</Async>
          </Section>
        </TabsContent>

        {/* ───── השוואת שיטות ───── */}
        <TabsContent value="methods" className="space-y-8">
          <Section title="השוואת הפערים בין המודלים">
            <Async state={allF} skeleton={<Skeleton className="h-80" />}>{(fs) => { const rows = fs.map((x) => ({ name: MODEL_SHORT[x.model_id], "Recall Gap": x.fairness[attr].gaps.recall_gap === null ? null : x.fairness[attr].gaps.recall_gap! * 100, "FPR Gap": x.fairness[attr].gaps.fpr_gap === null ? null : x.fairness[attr].gaps.fpr_gap! * 100, "Equalized Odds": x.fairness[attr].gaps.equalized_odds_diff === null ? null : x.fairness[attr].gaps.equalized_odds_diff! * 100 }));
              return (<ChartCard title={`פערים בין קבוצות — ${attrLabel} — ${sn}`} filename={`gaps-${attr}-${split}`} csv={rows} legendNote="נקודות אחוז (נק׳). קו ירוק = יעד 5 נק׳. שיפור ב־Recall Gap עשוי להחמיר את FPR Gap.">
                <div className="w-full" style={{ height: 340 }} data-testid="chart-gap-compare"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} layout="vertical" margin={{ left: 8, right: 24, top: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" unit=" נק׳" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={120} tick={{ fontSize: 12 }} /><RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)} נק׳` : "לא מוגדר")} /><Legend /><ReferenceLine x={5} stroke="#16a34a" strokeDasharray="5 4" />
                  <Bar dataKey="Recall Gap" fill="#2563eb" radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="FPR Gap" fill="#f59e0b" radius={[0, 3, 3, 0]} isAnimationActive={false} /><Bar dataKey="Equalized Odds" fill="#7c3aed" radius={[0, 3, 3, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>); }}</Async>
          </Section>
          <Section title="עמידה בדרישות ההוגנות" description="פער Recall ≤5 נק׳ וגם Recall ≥50% בכל קבוצה אמינה.">
            <Async state={allF} skeleton={<Skeleton className="h-48" />}>{(fs) => (
              <Table data-testid="requirements-table"><thead><tr><Th>גישה</Th><Th>פער מגדר</Th><Th>דרישת מגדר</Th><Th>פער גיל</Th><Th>דרישת גיל</Th></tr></thead><tbody>
                {fs.map((x) => (<tr key={x.model_id} className={x.model_id === "chosen" ? "bg-accent/10" : ""}><Td className="font-medium">{MODEL_LABEL[x.model_id]}</Td><Td><span className="num">{pp(x.headline.gender_recall_gap)}</span></Td><Td><Status ok={x.headline.meets_target_gender} /></Td><Td><span className="num">{pp(x.headline.age_recall_gap)}</span></Td><Td><Status ok={x.headline.meets_target_age} /></Td></tr>))}</tbody></Table>)}</Async>
          </Section>
        </TabsContent>

        {/* ───── דרישות ומגבלות ───── */}
        <TabsContent value="limits" className="space-y-8">
          <Section title="דרישות ההוגנות שהגדרנו" description="דרישות הצוות (D-14), פרט ל־Disparate Impact ≥0.8 שנוסף אחר כך (D-55). דרישת Accuracy ≥85% היא דרישת המרצה; הטבלה המלאה במסך השוואת המודלים.">
            <Async state={research} skeleton={<Skeleton className="h-24" />}>{(r) => <p className="text-sm"><Bidi>{`שערי תפעול לבחירת מודל: Recall ≥ ${pct(r.requirements.gates.min_recall, 0)}, FPR ≤ ${pct(r.requirements.gates.max_fpr, 0)}, Precision ≥ ${pct(r.requirements.gates.min_precision, 0)}. קבוצה אמינה: ≥${r.requirements.min_positives_per_group} חיוביים ו־≥${r.requirements.min_group_size} רשומות.`}</Bidi></p>}</Async>
          </Section>
          <Section title="הסיפור המחקרי בקצרה">
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4" data-testid="fairness-story">
              {[
                ["מהי הוגנות אלגוריתמית?", "בדיקה אם המודל מזהה מקרים חיוביים ומתריע שווא בשיעורים דומים בין קבוצות. ההגדרה המרכזית כאן: שוויון ב־Recall."],
                ["אילו משתנים רגישים נבדקו?", "מגדר וקבוצת גיל. קבוצות עם מעט מקרים חיוביים מסומנות כלא אמינות."],
                ["כיצד מדדנו?", "פער ב־Recall וב־FPR בין קבוצות, רווחי סמך, ודרישה הנדסית: פער עד 5 נק׳ וגם Recall של לפחות 50% בכל קבוצה."],
                ["חוסר איזון אינו פער הוגנות", "חוסר איזון: מעט מקרי שבץ במאגר (~5%). פער הוגנות: שיעור זיהוי שונה בין קבוצות. הראשון מתאר את הנתונים, השני את התנהגות המודל."],
              ].map(([t, d]) => <div key={t} className="rounded-xl border bg-card p-4"><div className="mb-1 text-sm font-semibold"><Bidi>{t}</Bidi></div><p className="text-sm leading-relaxed text-muted-foreground"><Bidi>{d}</Bidi></p></div>)}
            </div>
          </Section>
          <Section title="מגבלות המדדים">
            <ul className="grid gap-2 text-sm md:grid-cols-2">{[
              "שוויון במדד אחד אינו הוגנות מלאה: אפשר להשיג שוויון ב־Recall תוך הרעה ב־FPR או ב־Precision.",
              "Demographic Parity מתעלם מהתוצאה האמיתית, ולכן שכיחות שבץ שונה בין גילאים יוצרת ״פער״ גם במודל מושלם.",
              "קבוצות קטנות (12–20 חיוביים) נותנות הערכות רועשות; מדדים שאינם אמינים מוצגים ״לא מוגדר״ ולא 0.",
              "הקבוצה Other (רשומה אחת) וקבוצת <40 (8 חיוביים במאגר) אינן ניתנות להערכה.",
              "פער ביצועים אינו הוכחה אוטומטית לאפליה; גיל הוא גם גורם סיכון קליני.",
              "ספים לפי קבוצה משתמשים במאפיין רגיש בהחלטה: ניסוי אקדמי ולא מדיניות מומלצת.",
            ].map((t) => <li key={t} className="rounded-lg border bg-card p-3"><Bidi>{t}</Bidi></li>)}</ul>
          </Section>
          <TermsLegend />
        </TabsContent>
      </Tabs>
    </>
  );
}

function GroupsView({ d, attr }: { d: ModelFairness; attr: FairnessAttr }) {
  const block = d.fairness[attr]; const groups = Object.entries(block.groups).sort(([a], [b]) => a.localeCompare(b));
  const rows = groups.map(([g, m]) => ({ name: g, Recall: gv(m, "recall") === null ? null : gv(m, "recall")! * 100, Precision: gv(m, "precision") === null ? null : gv(m, "precision")! * 100, FPR: gv(m, "fpr") === null ? null : gv(m, "fpr")! * 100, FNR: gv(m, "fnr") === null ? null : gv(m, "fnr")! * 100 }));
  return (
    <Section title={`ביצועים לפי קבוצה — ${d.display_name} — ${d.dataset_split === "validation" ? "Validation" : "Test"}`}>
      <div className="grid gap-4 xl:grid-cols-2">
        <Table data-testid="group-table"><thead><tr><Th>קבוצה</Th><Th>דוגמאות</Th><Th>חיוביים</Th><Th><Term k="recall">Recall</Term></Th><Th><Term k="wilson">רווח Wilson</Term></Th><Th><Term k="precision">Precision</Term></Th><Th><Term k="fpr">FPR</Term></Th><Th><Term k="fnr">FNR</Term></Th></tr></thead><tbody>
          {groups.map(([g, m]) => (<tr key={g}><Td className="font-medium" dir="ltr">{g}</Td><Td><span className="num">{m.n}</span></Td><Td><span className="num">{m.positives}</span></Td>
            <Td><span className="num font-semibold">{pct(gv(m, "recall"))}</span></Td><Td><span className="num text-xs">{m.reliable_tpr && m.recall_ci ? `[${(m.recall_ci[0] * 100).toFixed(0)}%, ${(m.recall_ci[1] * 100).toFixed(0)}%]` : "לא מוגדר"}</span></Td>
            <Td><span className="num">{pct(gv(m, "precision"))}</span></Td><Td><span className="num">{pct(gv(m, "fpr"))}</span></Td><Td><span className="num">{pct(gv(m, "fnr"))}</span></Td></tr>))}</tbody></Table>
        <ChartCard title="Recall / Precision / FPR / FNR לפי קבוצה" filename={`group-metrics-${attr}-${d.model_id}-${d.dataset_split}`} csv={rows} legendNote="אחוזים. עמודה חסרה = מדד לא אמין/לא מוגדר.">
          <div className="h-72" data-testid="chart-groups"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} margin={{ left: 8, right: 12, top: 8, bottom: 8 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis domain={[0, 100]} unit="%" /><RTooltip formatter={(v) => (typeof v === "number" ? `${v.toFixed(1)}%` : "לא מוגדר")} /><Legend />
            <Bar dataKey="Recall" fill="#2563eb" radius={[3, 3, 0, 0]} isAnimationActive={false} /><Bar dataKey="Precision" fill="#14b8a6" radius={[3, 3, 0, 0]} isAnimationActive={false} /><Bar dataKey="FPR" fill="#f59e0b" radius={[3, 3, 0, 0]} isAnimationActive={false} /><Bar dataKey="FNR" fill="#dc2626" radius={[3, 3, 0, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div></ChartCard>
      </div>
      {block.gaps.groups_excluded_tpr.length > 0 && <div className="mt-3"><Note>קבוצות שהוחרגו מחישוב הפערים (נתונים לא מספיקים): {block.gaps.groups_excluded_tpr.join(", ")}.</Note></div>}
      <div className="mt-3"><Note>הציון אינו הסתברות. קבוצת מגדר Other (רשומה אחת) אינה מוצגת. {d.notes.join(" ")}</Note></div>
    </Section>
  );
}

