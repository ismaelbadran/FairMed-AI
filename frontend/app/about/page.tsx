"use client";
import * as React from "react";
import { Info } from "lucide-react";
import { AcademicBanner, Async, Note, PageHeader, Section } from "@/components/common";
import { Badge, Card, CardContent, CardHeader, CardTitle, Skeleton, Table, Tabs, TabsContent, TabsList, TabsTrigger, Td, Th } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import { MODEL_KIND, MODEL_LABEL, pct } from "@/lib/format";
import { useApi } from "@/lib/hooks";

const ETHICS: [string, string, string, string][] = [
  ["Responsibility & Accountability — אחריות", "החלטה אוטומטית שגויה ללא מי שאחראי עליה.", "תיעוד כל החלטה הנדסית (D-01…D-40), כללי בחירה שנקבעו מראש, קבצי הקפאה עם גיבוב.", "בדיקות פרוטוקול Test, אימות גיבוב בעליית ה־Backend."],
  ["Explainability & Transparency — שקיפות", "משתמש יקרא ציון כהסתברות או ימשוך מסקנה מהיר מדי.", "הצגת ספים, סוג ההתערבות, מגבלות ו־Validation מול Test; לא מומצאים הסברים לתרומת מאפיינים.", "בדיקות Backend על הצהרת השקיפות ועל התאמה בין תצוגה ל־JSON."],
  ["Fairness & Equity — הוגנות", "פער Recall בין קבוצות מגדר וגיל; הטעיה מ'שוויון' שנובע מכישלון אחיד.", "מדדי Recall Gap / Equalized Odds / DP / DI; יעד ≤5pp וגם Recall ≥50%; קבוצות קטנות 'לא מוגדר'.", "בדיקות מדדים מול Fairlearn, סימולציית כיסוי של רווחי סמך."],
  ["Privacy — פרטיות", "שמירה או דליפה של נתוני מטופל.", "אין שמירה ואין לוגים של קלט; אין Analytics חיצוני; ה־API מחזיר נתונים מצטברים בלבד על המאגר.", "בדיקות: שגיאות אינן מדהדות ערכים; אין שדות מזהים."],
  ["Safety — בטיחות", "תוצאה שלילית נקראת כהבטחה; תוצאה חיובית כאבחנה.", "ניסוח זהיר ('סומן / לא סומן'), אין המלצת טיפול, אזהרות בכל מסך.", "בדיקת Playwright לנוכחות ההצהרה והאזהרות."],
  ["Security — אבטחת מידע", "קלט זדוני או שגוי; מודל ששונה בדיעבד.", "Pydantic קפדני (שדות זרים נדחים), CORS מוגבל, אימות גיבוב המודלים, אין Test חשוף.", "בדיקות קלט שגוי, CORS ופרוטוקול הקפאה."],
  ["Well-being & Benefit — רווחה ותועלת", "מחיר של התרעות שווא (חרדה, בדיקות מיותרות) מול החמצות.", "דיווח FP לצד Recall; F2 נבחר כי החמצה חמורה מהתרעה, אך Precision נשאר נמוך ומוצג.", "טבלת TP/FN/FP בכל מסך השוואה."],
];

const DECISIONS = [
  ["D-14", "דרישת הוגנות כוללת Recall ≥50% בכל קבוצה — דרישה הנדסית שלנו, לא של המרצה, שנקבעה לפני הניסויים."],
  ["D-15", "בחירת יחס איזון: F2 מקסימלי ב־Validation (סף 0.5), שוויון → יחס קטן."],
  ["D-17/D-31", "רווחי סמך: מדד כיסוי בסימולציה; 'מאומת' רק אם כיסוי ≥93%."],
  ["D-26", "כלל בחירת המודל הסופי נקבע לפני ניסויי Phase 9–10: שערים → הוגנות → פער → F2 → FPR → יציבות."],
  ["D-29", "ספים לקבוצות: חיפוש ממצה בתוך שערי תפעול; קבוצה לא אמינה → Fallback."],
  ["D-33", "Test נבדק פעם אחת בלבד, לאחר הקפאה עם גיבוב; המנצח אינו משתנה בדיעבד."],
  ["D-38", "מודל המחקר הראשון (Threshold Adjustment) מוצג עם 4.3 נק׳ (Validation) מול 50.7 נק׳ (Test) ונשמר להשוואה."],
  ["D-55", "Disparate Impact ≥0.8 נוסף כמדד הוגנות שני לפי מגדר, לאחר ניסויי Validation (לא היה חלק מהדרישות הראשוניות)."],
  ["D-56", "בחירת סף אחיד 0.525 על Validation (F2 מקסימלי מבין התצורות שעומדות בדרישות); Test נקרא פעם אחת."],
  ["D-57", "המודל שנבחר חובר לאתר כברירת מחדל; ה־Test נחשף בשלושה שלבים ואין הערכת Test עצמאית חדשה."],
];

function Architecture() {
  const box = (x: number, y: number, w: number, t: string, sub: string, fill: string) => (
    <g><rect x={x} y={y} width={w} height={62} rx={12} fill={fill} opacity={0.95} /><text x={x + w / 2} y={y + 27} textAnchor="middle" fill="#fff" fontSize="14" fontWeight="700">{t}</text><text x={x + w / 2} y={y + 47} textAnchor="middle" fill="#fff" fontSize="11" opacity=".85">{sub}</text></g>
  );
  const arrow = (x1: number, y1: number, x2: number, y2: number) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="currentColor" strokeWidth="2" markerEnd="url(#ah)" opacity=".6" />;
  return (
    <svg viewBox="0 0 900 360" role="img" aria-label="ארכיטקטורת המערכת: Frontend אל FastAPI אל מודלי למידת מכונה, ושכבת המחקר" className="w-full text-foreground" style={{ direction: "ltr" }}>
      <defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor" /></marker></defs>
      <text x="450" y="22" textAnchor="middle" fontSize="13" fill="currentColor" opacity=".7">שכבת השירות (Runtime)</text>
      {box(20, 40, 230, "Frontend", "Next.js · React · TypeScript", "#2563EB")}{box(335, 40, 230, "FastAPI", "Pydantic · REST · CORS", "#0F766E")}{box(650, 40, 230, "Machine Learning Models", "5 גישות · joblib (קריאה בלבד)", "#7c3aed")}
      {arrow(250, 71, 335, 71)}{arrow(565, 71, 650, 71)}
      <text x="292" y="62" textAnchor="middle" fontSize="10" fill="currentColor">HTTP/JSON</text><text x="607" y="62" textAnchor="middle" fontSize="10" fill="currentColor">predict_proba</text>
      <text x="450" y="160" textAnchor="middle" fontSize="13" fill="currentColor" opacity=".7">שכבת המחקר (Offline)</text>
      {box(20, 180, 190, "Dataset", "Kaggle · 5,110 רשומות", "#475569")}{box(250, 180, 190, "Training Pipeline", "Split · Pipeline · Mitigation", "#B45309")}{box(480, 180, 190, "Saved Models", "models/*.joblib + hash", "#6D28D9")}{box(710, 180, 170, "Research Results", "results/*.json", "#0E7490")}
      {arrow(210, 211, 250, 211)}{arrow(440, 211, 480, 211)}{arrow(670, 211, 710, 211)}
      <line x1="620" y1="180" x2="740" y2="104" stroke="currentColor" strokeWidth="2" strokeDasharray="5 4" markerEnd="url(#ah)" opacity=".5" /><text x="705" y="150" fontSize="10" fill="currentColor">נטען פעם אחת</text>
      <line x1="795" y1="242" x2="795" y2="290" stroke="currentColor" strokeWidth="2" opacity=".5" /><line x1="795" y1="290" x2="450" y2="290" stroke="currentColor" strokeWidth="2" opacity=".5" /><line x1="450" y1="290" x2="450" y2="102" stroke="currentColor" strokeWidth="2" markerEnd="url(#ah)" opacity=".5" />
      <text x="620" y="283" textAnchor="middle" fontSize="10" fill="currentColor">תוצאות שמורות מוגשות כ־JSON (ללא חישוב מחדש)</text>
      <text x="450" y="340" textAnchor="middle" fontSize="11" fill="currentColor" opacity=".7">אין אימון בבקשות · Test נטען רק פעם אחת בהערכה הסופית · קלט המשתמש אינו נשמר</text>
    </svg>
  );
}

export default function AboutPage() {
  const [tab, setTab] = React.useState("goal");
  const research = useApi(() => api.research(), "research");
  const models = useApi(() => api.models(), "models");
  const cmp = useApi(() => api.comparison("test"), "cmpT");
  return (
    <>
      <PageHeader icon={<Info className="size-5" />} title="אודות ומתודולוגיה" subtitle="מה נבדק, איך, ומה למדנו, כולל המגבלות." />
      <AcademicBanner />
      <Card className="mb-5 shadow-none" data-testid="about-hero"><CardContent className="flex flex-wrap items-center justify-between gap-6 pt-6">
        <div className="max-w-xl">
          <div className="text-[10px] font-bold tracking-[0.14em] text-primary" dir="ltr" style={{ textAlign: "right" }}>COURSE PROJECT</div>
          <h2 className="mt-1 text-2xl font-bold" dir="ltr" style={{ textAlign: "right" }}>FairMed AI</h2>
          <p className="mt-2 text-sm leading-relaxed text-muted-foreground">בדיקת הוגנות בסיווג סיכון לשבץ מוחי על מאגר ציבורי. מחקר אקדמי בקורס &quot;אתיקה יישומית בפיתוח מערכות AI&quot;, ללא שימוש קליני.</p>
        </div>
        <div className="flex flex-wrap gap-10 text-sm">
          <div><div className="mb-1 text-xs text-muted-foreground">מוסד</div><b>המכללה האקדמית להנדסה</b><div>סמי שמעון</div></div>
          <div><div className="mb-1 text-xs text-muted-foreground">סטודנטים</div><b className="block">אסמאעיל בדראן</b><b className="block">אחמד אחרס</b></div>
          <div><div className="mb-1 text-xs text-muted-foreground">מרצה</div><b>ד״ר משה גל דוידיאן</b></div>
        </div>
      </CardContent></Card>
      <Tabs value={tab} onValueChange={setTab}>
        <TabsList aria-label="לשוניות אודות הפרויקט" className="mb-5">
          <TabsTrigger value="goal" data-testid="tab-about-goal">רקע ומטרות</TabsTrigger>
          <TabsTrigger value="method" data-testid="tab-about-method">מתודולוגיה</TabsTrigger>
          <TabsTrigger value="arch" data-testid="tab-about-arch">ארכיטקטורה</TabsTrigger>
          <TabsTrigger value="ethics" data-testid="tab-about-ethics">ערכים אתיים</TabsTrigger>
          <TabsTrigger value="results" data-testid="tab-about-results">תוצאות ומסקנות</TabsTrigger>
          <TabsTrigger value="sources" data-testid="tab-about-sources">מקורות</TabsTrigger>
        </TabsList>
        <TabsContent value="goal" className="space-y-8">
      <Section title="רקע ומטרות">
        <div className="grid gap-4 md:grid-cols-2">
          <Card><CardHeader><CardTitle>הפרויקט</CardTitle></CardHeader><CardContent className="space-y-2 text-sm leading-relaxed">
            <p>FairMed AI הוא פרויקט בקורס &quot;אתיקה יישומית בפיתוח מערכות AI&quot;. הוא בוחן מודל סיווג סיכון לשבץ על מאגר Kaggle Stroke Prediction, בדגש על הוגנות ושקיפות — לא על פיתוח כלי קליני.</p>
            <p><b>מטרות:</b> (1) למדוד אם מודל עם Accuracy גבוה מפספס מקרים; (2) לבדוק פערי ביצועים בין מגדר וקבוצות גיל; (3) להשוות ארבע שיטות התערבות (Pre / In / Post-processing); (4) לבחור מודל לפי כלל שנקבע מראש ולהעריך אותו פעם אחת על Test.</p></CardContent></Card>
          <Card><CardHeader><CardTitle>הבעיה האתית</CardTitle></CardHeader><CardContent className="space-y-2 text-sm leading-relaxed">
            <p>המחלקה החיובית נדירה (~4.9%), ולכן מודל יכול להגיע ל־95% Accuracy תוך החמצה כמעט מלאה של מקרי שבץ. ההחמצות עלולות להתחלק בצורה לא שווה בין קבוצות.</p>
            <p>עם זאת: <b>חוסר איזון אינו הטיה, ופער ביצועים אינו הוכחה לאפליה.</b> גיל הוא גם גורם סיכון קליני אמיתי. לא הונחה מראש הטיה — היא נבדקה ונמדדה.</p></CardContent></Card>
        </div>
      </Section>
        </TabsContent>
        <TabsContent value="method" className="space-y-8">
      <Section title="הנתונים והמשתנים">
        <div className="grid gap-4 md:grid-cols-3">
          <Card><CardHeader><CardTitle className="text-base">מאגר</CardTitle></CardHeader><CardContent className="text-sm">5,110 רשומות, 12 עמודות. מקור: <a className="text-primary underline" href="https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset" target="_blank" rel="noreferrer noopener">Kaggle (fedesoriano)</a>. אין תיעוד על אופן קביעת התווית, מדינה או תקופה.</CardContent></Card>
          <Card><CardHeader><CardTitle className="text-base">משתנה המטרה</CardTitle></CardHeader><CardContent className="text-sm"><code dir="ltr">stroke</code> — 1 = שבץ (249), 0 = ללא (4,861).</CardContent></Card>
          <Card><CardHeader><CardTitle className="text-base">משתנים רגישים</CardTitle></CardHeader><CardContent className="space-y-1 text-sm"><p><b>מגדר</b> (Other: רשומה אחת — לא ניתן להערכה).</p><p><b>גיל</b> — 4 קבוצות מקוריות (&lt;40 עם 8 חיוביים בלבד) ו־3 קבוצות ראשיות: &lt;60 / 60–74 / 75+.</p></CardContent></Card>
        </div>
      </Section>
      <Section title="המודלים והשיטות באתר" description="המודל הוא Logistic Regression; השיטות (Oversampling, SMOTENC, Class Weighting, Threshold Adjustment) מופעלות עליו כדי לשפר הוגנות.">
        <Async state={models} skeleton={<Skeleton className="h-48" />}>{(m) => (
          <Table><thead><tr><Th>מודל / שיטה</Th><Th>התערבות</Th><Th>הסבר</Th></tr></thead><tbody>{m.models.map((x) => <tr key={x.id} className={x.is_default ? "bg-accent/10" : ""}><Td className="font-medium">{MODEL_LABEL[x.id]}{x.is_default && <Badge tone="accent" className="ms-2">נבחר</Badge>}</Td><Td>{MODEL_KIND[x.id]}</Td><Td>{x.description}</Td></tr>)}</tbody></Table>)}</Async>
      </Section>
      <Section title="תהליך העבודה">
        <Async state={research} skeleton={<Skeleton className="h-24" />}>{(r) => <ol className="grid gap-2 md:grid-cols-3">{r.pipeline.map((s, i) => <li key={s} className="rounded-xl border bg-card p-3 text-sm"><Badge tone="primary" className="me-2">{i + 1}</Badge>{s}</li>)}</ol>}</Async>
        <p className="mt-3 text-sm text-muted-foreground">כל הטרנספורמציות הנלמדות (חציון, סקאלה, קידוד, דגימה) בתוך Pipeline שמותאם על Train בלבד — ללא Data Leakage; Test לא נגע בשום בחירה עד ההקפאה.</p>
      </Section>
      <Section title="הסברתיות (Explainability)" description="איך נוצר הסעיף 'הסבר החלטת המודל' במסך החיזוי.">
        <Card><CardContent className="space-y-2 pt-5 text-sm leading-relaxed">
          <p>כל המודלים באתר הם Logistic Regression, ולכן הציון הוא פונקציה לינארית מדויקת: <span dir="ltr" className="num">logit = intercept + Σ coefficient × value</span>, ו־<span dir="ltr" className="num">score = 1 / (1 + e^−logit)</span>, כאשר <i>value</i> הוא ערך המאפיין לאחר העיבוד של אותו מודל (השלמת ערך חסר בחציון, נרמול, One-Hot).</p>
          <p><b>תרומה לחיזוי ספציפי</b> של מאפיין = המקדם שלו × ערכו המעובד. עמודות One-Hot מסוכמות חזרה למאפיין המקורי. התרומות והחותך משחזרים את הלוג׳יט של המודל במדויק (נבדק בכל בקשה ובבדיקות אוטומטיות), בלי אימון מחדש ובלי קירוב. <b>מקדם כללי</b> הוא משקל אחד שנלמד לכל המטופלים; התרומה תלויה בערכי המטופל.</p>
          <p>ההסבר נפרד מ<b>סף ההחלטה</b>: ספי הגיל של המודל הנבחר משנים רק אם הציון נחשב &quot;מסומן&quot;, לא את הציון ולא את התרומות.</p>
          <Note tone="warn">התרומות הן בסולם לוג׳יט ולא באחוזי הסתברות; הן משקפות קשר סטטיסטי במאגר ולא סיבתיות; מקדם גבוה אינו הוכחה לגורם סיכון רפואי; משתנים מספריים מנורמלים ובינאריים אינם בסולם זהה; ההסבר אינו מוכיח שהמודל הוגן או מאומת. הקלט מעובד בזיכרון בלבד ואינו נשמר.</Note>
        </CardContent></Card>
      </Section>
      <Section title="בחירת המודל" description="המודל נבחר על Validation בלבד; כלל הבחירה נכתב לקובץ לפני קריאת ה־Test.">
        <div className="space-y-3">
          <Note>דרישות הבחירה: Accuracy ≥85%, Recall ≥50%, פער Recall לפי מגדר ≤5 נק׳ ו־Disparate Impact לפי מגדר ≥0.8. מבין 320 צירופים (SMOTENC או Oversampling × 8 יחסי איזון × ספים 0.30–0.775) עמדו בדרישות 12, ונבחר זה עם ה־F2 הגבוה ביותר: SMOTENC יחס 0.5 וסף 0.525 (D-56).</Note>
          <Note tone="warn">פער הגיל לא נכלל בכלל הבחירה, כי נמצא שאינו בר־השגה יחד עם Accuracy ≥85%. Disparate Impact נוסף כדרישה לאחר ניסויי Validation (D-55). ה־Test נחשף בשלושה שלבים ולכן אינו בלתי תלוי לחלוטין. פירוט מלא בלשונית ״דרישות וטבלאות ערכים״ במסך השוואת המודלים.</Note>
        </div>
      </Section>
        </TabsContent>
        <TabsContent value="arch" className="space-y-8">
      <Section title="דרישות המרצה לעדכון הפרויקט" description="הערות המרצה אחרי המצגת; נוספו לדרישות הצוות ולא החליפו אותן.">
        <Note>דרישת המודל: Accuracy ≥85% ולפחות מדד הוגנות אחד. הדרישות והטבלאות לפי ערכי הפרמטרים (Class Weighting, Oversampling ו־SMOTENC) מופיעות במסך השוואת המודלים, בלשונית ״דרישות וטבלאות ערכים״. המודל שנבחר עומד בדרישת ה־Accuracy (86.2% ב־Test).</Note>
      </Section>

      <Section title="ארכיטקטורת המערכת"><Card><CardContent className="pt-5"><Architecture /></CardContent></Card></Section>
        </TabsContent>
        <TabsContent value="ethics" className="space-y-8">
      <Section title="שבעת הערכים האתיים">
        <Table><thead><tr><Th>ערך</Th><Th>סיכון</Th><Th>דרישה הנדסית / יישום</Th><Th>אופן בדיקה</Th></tr></thead><tbody>{ETHICS.map(([a, b, c, d]) => <tr key={a}><Td className="font-medium">{a}</Td><Td>{b}</Td><Td>{c}</Td><Td>{d}</Td></tr>)}</tbody></Table>
      </Section>
      <Section title="החלטות הנדסיות מרכזיות">
        <ul className="grid gap-2 md:grid-cols-2">{DECISIONS.map(([k, t]) => <li key={k} className="rounded-xl border bg-card p-3 text-sm"><Badge tone="primary" className="me-2">{k}</Badge>{t}</li>)}</ul>
        <p className="mt-2 text-xs text-muted-foreground">הרשימה המלאה: docs/DECISIONS.md.</p>
      </Section>
        </TabsContent>
        <TabsContent value="results" className="space-y-8">
      <Section title="הישגי המחקר: תוצאות ב־Test" description="הערכת Test אחת לכל גישה, לאחר הקפאה. ה־Test נחשף בשלושה שלבים במחקר (ראו ״בחירת המודל״), ולכן אינו בלתי תלוי לחלוטין.">
        <Async state={cmp} skeleton={<Skeleton className="h-48" />}>{(c) => (
          <Table><thead><tr><Th>גישה</Th><Th>Recall</Th><Th>FPR</Th><Th>F2</Th><Th>פער גיל</Th><Th>פער מגדר</Th></tr></thead><tbody>{c.rows.map((r) => <tr key={r.model_id} className={r.model_id === "chosen" ? "bg-accent/10" : ""}><Td className="font-medium">{MODEL_LABEL[r.model_id]}</Td><Td><span className="num">{pct(r.recall)}</span></Td><Td><span className="num">{pct(r.fpr)}</span></Td><Td><span className="num">{r.f2 === null ? "לא מוגדר" : r.f2.toFixed(3)}</span></Td><Td><span className="num">{pct(r.age_recall_gap)}</span></Td><Td><span className="num">{pct(r.gender_recall_gap)}</span></Td></tr>)}</tbody></Table>)}</Async>
      </Section>
      <Section title="מסקנות המחקר">
        <ul className="list-disc space-y-1 ps-5 text-sm">
          <li>Accuracy גבוה אינו מעיד על טיב המודל: ה־Baseline מזהה כמעט אפס מקרים.</li>
          <li>כל שיטת איזון מעלה Recall בעלות של התרעות שווא, ואף אחת אינה סוגרת את פער הגיל.</li>
          <li>ספים לפי גיל צמצמו את הפער ב־Validation אך לא שימרו אותו ב־Test — דוגמה לאופטימיות של כוונון על מדגם קטן.</li>
          <li>המודל שנבחר (SMOTENC + סף 0.525) עומד ב־Accuracy ≥85% וב־Disparate Impact, חורג ב־0.2 נק׳ ביעד פער המגדר ואינו עומד ביעד הגיל.</li>
          <li>הוגנות אינה מדד יחיד; שיפור בציר אחד עלול להחמיר אחר. אין להציג את המערכת כפתרון רפואי.</li>
        </ul>
      </Section>
      <Section title="מגבלות המחקר">
        <Async state={cmp} skeleton={<Skeleton className="h-24" />}>{(c) => <ul className="list-disc space-y-1 ps-5 text-sm">{(c.limitations ?? []).map((l) => <li key={l}>{l}</li>)}<li>חלק מרווחי הסמך מקורבים בלבד (כיסוי נמדד בסימולציה).</li><li>אין Explainability מאומת ברמת מאפיין.</li></ul>}</Async>
      </Section>
        </TabsContent>
        <TabsContent value="sources" className="space-y-8">
      <Section title="מקורות">
        <ul className="list-disc space-y-1 ps-5 text-sm">
          <li>fedesoriano, Stroke Prediction Dataset, Kaggle.</li>
          <li>חומרי הקורס &quot;אתיקה יישומית בפיתוח מערכות AI&quot; (הרצאות 1–6, הנחיות הפרויקט).</li>
          <li>Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions. Statistics in Medicine.</li>
          <li>Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. JASA.</li>
          <li>Chawla et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR.</li>
          <li>Hardt, Price, Srebro (2016). Equality of Opportunity in Supervised Learning.</li>
          <li>scikit-learn, imbalanced-learn, Fairlearn — תיעוד רשמי.</li>
        </ul>
      </Section>
        </TabsContent>
      </Tabs>
    </>
  );
}
