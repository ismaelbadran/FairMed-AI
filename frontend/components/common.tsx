"use client";
import * as React from "react";
import { motion } from "motion/react";
import { AlertTriangle, Download, FileSpreadsheet, Info, RefreshCw, ServerCrash, ShieldAlert } from "lucide-react";
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton, Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/primitives";
import { GLOSSARY, LEGEND_TERMS } from "@/lib/glossary";
import { api, ApiError } from "@/lib/api";
import { downloadCsv, exportElementPng, pngName } from "@/lib/export";
import { useApi, type AsyncState } from "@/lib/hooks";
import { cn } from "@/lib/utils";

/* Isolates Latin runs (English terms, acronyms) as LTR inside Hebrew text so word order never flips. */
const LATIN_RUN = /([A-Za-z][A-Za-z0-9]*(?:[ \-–/.+][A-Za-z0-9]+)*)/g;
export function Bidi({ children }: { children?: React.ReactNode }): React.ReactNode {
  if (typeof children !== "string") return children;
  return children.split(LATIN_RUN).map((part, i) => (i % 2 === 1 ? <bdi key={i} dir="ltr">{part}</bdi> : part));
}

/* Technical term with an explanatory tooltip (keyboard focusable). */
export function Term({ k, children }: { k: keyof typeof GLOSSARY | string; children?: React.ReactNode }) {
  const g = GLOSSARY[k];
  if (!g) return <>{children}</>;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button type="button" className="inline cursor-help border-b border-dotted border-current bg-transparent p-0 text-inherit" aria-label={`הסבר: ${g.label}`}>
          {children ?? g.label}
        </button>
      </TooltipTrigger>
      <TooltipContent><div className="font-semibold"><Bidi>{g.label}</Bidi></div><div><Bidi>{g.text}</Bidi></div></TooltipContent>
    </Tooltip>
  );
}

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: React.ReactNode; icon?: React.ReactNode }) {
  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <div className="inline-flex rounded-full border border-primary/25 bg-primary/10 px-2.5 py-0.5 text-[10px] font-bold tracking-[0.14em] text-primary-fg" dir="ltr">FAIRMED AI · RESEARCH</div>
        <h1 className="mt-1 text-2xl font-bold tracking-tight md:text-[29px]"><Bidi>{title}</Bidi></h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-muted-foreground"><Bidi>{subtitle}</Bidi></p>}
      </div>
      {actions}
    </motion.div>
  );
}

export function AcademicBanner({ extra }: { extra?: string }) {
  return (
    <div role="note" className="mb-5 flex items-start gap-2 text-xs leading-relaxed text-muted-foreground">
      <ShieldAlert className="mt-0.5 size-3.5 shrink-0 text-warning-fg" aria-hidden />
      <p>
        <strong className="text-foreground">פרויקט אקדמי — לא כלי רפואי מאומת.</strong> הציונים אינם הסתברויות רפואיות, אין בהם המלצת טיפול, והנתונים שמוזנים אינם נשמרים.
        {extra ? ` ${extra}` : ""}
      </p>
    </div>
  );
}

/* The central transparency statement (values come from the API, never typed here). */
export function TransparencyCard({ compact = false }: { compact?: boolean }) {
  const s = useApi(() => api.research(), "research");
  if (s.loading) return <Skeleton className="mb-6 h-28 w-full" />;
  if (s.error || !s.data) return <ErrorBox error={s.error} onRetry={s.reload} />;
  const t = s.data.transparency;
  return (
    <Card className="mb-6 overflow-hidden border-danger/30">
      <div className="h-1 bg-gradient-to-l from-danger via-warning to-success" />
      <CardContent className="pt-4">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="accent">{t.model}</Badge>
          <Badge tone="danger"><AlertTriangle className="size-3" /> השיפור בהוגנות הגיל לא נשמר ב־Test</Badge>
        </div>
        <div className="mt-4 grid items-center gap-4 sm:grid-cols-[1fr_auto_1fr]">
          <div className="rounded-xl bg-success/10 p-4 text-center">
            <div className="text-xs text-muted-foreground">פער <Term k="recall_gap">Recall</Term> לפי גיל — Validation</div>
            <div className="num text-4xl font-bold text-success-fg">{t.age_recall_gap_validation_pp.toFixed(1)}<span className="text-lg"> נק׳</span></div>
          </div>
          <div className="text-center text-2xl text-muted-foreground" aria-hidden>←</div>
          <div className="rounded-xl bg-danger/10 p-4 text-center">
            <div className="text-xs text-muted-foreground">פער <Term k="recall_gap">Recall</Term> לפי גיל — Test</div>
            <div className="num text-4xl font-bold text-danger-fg">{t.age_recall_gap_test_pp.toFixed(1)}<span className="text-lg"> נק׳</span></div>
          </div>
        </div>
        {!compact && (
          <p className="mt-4 text-sm leading-relaxed text-muted-foreground">
            {t.statement} ייתכן שהסיבה היא <Term k="overfit">התאמת יתר</Term> של ספי ההחלטה על מספר קטן של מקרים חיוביים בכל קבוצה (12–20); זו השערה ולא ממצא שהוכח. {t.selection}
          </p>
        )}
      </CardContent>
    </Card>
  );
}

export function StatCard({ label, value, hint, icon, tone = "primary", term, delay = 0 }: {
  label: string; value: React.ReactNode; hint?: string; icon: React.ReactNode; tone?: "primary" | "accent" | "warning" | "danger" | "success"; term?: string; delay?: number;
}) {
  const tint = { primary: "bg-primary/12 text-primary-fg", accent: "bg-accent/15 text-accent-fg", warning: "bg-warning/15 text-warning-fg", danger: "bg-danger/12 text-danger-fg", success: "bg-success/12 text-success-fg" };
  const bar = { primary: "from-primary", accent: "from-accent", warning: "from-warning", danger: "from-danger", success: "from-success" };
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25, delay }}>
      <Card className="relative h-full overflow-hidden">
        <div aria-hidden className={cn("absolute inset-x-0 top-0 h-1 bg-gradient-to-l to-transparent", bar[tone])} />
        <CardContent className="flex items-start gap-3 pt-5">
          <span className={cn("grid size-10 shrink-0 place-items-center rounded-xl [&_svg]:size-5", tint[tone])} aria-hidden>{icon}</span>
          <div className="min-w-0">
            <div className="num text-[26px] font-bold leading-tight tracking-tight">{value}</div>
            <div className="mt-1.5 text-xs text-muted-foreground">{term ? <Term k={term}>{label}</Term> : label}</div>
            {hint && <div className="mt-0.5 text-[11px] text-muted-foreground">{hint}</div>}
          </div>
        </CardContent>
      </Card>
    </motion.div>
  );
}

export function ErrorBox({ error, onRetry }: { error: ApiError | null; onRetry?: () => void }) {
  const net = error?.kind === "network";
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-sm">
      <ServerCrash className="mt-0.5 size-5 shrink-0 text-danger-fg" aria-hidden />
      <div className="flex-1">
        <div className="font-semibold text-danger-fg">{net ? "השרת אינו זמין" : "אירעה שגיאה"}</div>
        <div className="mt-0.5">{error?.message ?? "שגיאה לא ידועה"}</div>
        {error?.details?.map((d) => <div key={d.field} className="mt-1 text-xs">• {d.field}: {d.problem}</div>)}
        {net && <div className="mt-1 text-xs text-muted-foreground">לא מוצגים ערכים חלופיים — הנתונים בדף מגיעים מה־Backend בלבד. להפעלה: <code dir="ltr">scripts\start-all.ps1</code></div>}
      </div>
      {onRetry && <Button size="sm" variant="outline" onClick={onRetry}><RefreshCw className="size-3.5" /> נסה שוב</Button>}
    </div>
  );
}

/* Renders skeleton / error / content for an AsyncState. */
export function Async<T>({ state, skeleton, children }: { state: AsyncState<T>; skeleton?: React.ReactNode; children: (d: T) => React.ReactNode }) {
  if (state.loading) return <>{skeleton ?? <Skeleton className="h-48 w-full" />}</>;
  if (state.error || !state.data) return <ErrorBox error={state.error} onRetry={state.reload} />;
  return <>{children(state.data)}</>;
}

export function ExportPngButton({ target, filename, label = "הורדת הגרף כתמונה" }: { target: React.RefObject<HTMLElement | null>; filename: string; label?: string }) {
  const [busy, setBusy] = React.useState(false);
  return (
    <Tooltip><TooltipTrigger asChild>
      <Button size="icon" variant="ghost" className="size-8" aria-label={label} disabled={busy} data-testid="export-png" data-export-ignore
        onClick={async () => { setBusy(true); try { await exportElementPng(target.current, pngName(filename)); } finally { setBusy(false); } }}><Download className="size-4" /></Button>
    </TooltipTrigger><TooltipContent>{label} (PNG, איכות גבוהה)</TooltipContent></Tooltip>
  );
}

export function ChartCard({ title, description, children, csv, filename, className, legendNote }: {
  title: string; description?: string; children: React.ReactNode; csv?: Record<string, string | number | boolean | null | undefined>[]; filename: string; className?: string; legendNote?: string;
}) {
  const ref = React.useRef<HTMLDivElement>(null);
  return (
    <Card className={className} ref={ref} data-testid="chart-card">
      <CardHeader className="flex-row items-start justify-between gap-2 space-y-0">
        <div dir="rtl" className="min-w-0 flex-1 text-start"><CardTitle><Bidi>{title}</Bidi></CardTitle>{description && <CardDescription className="mt-1"><Bidi>{description}</Bidi></CardDescription>}</div>
        <div className="flex shrink-0 gap-1" data-export-ignore>
          <ExportPngButton target={ref} filename={filename} />
          {csv && <Tooltip><TooltipTrigger asChild><Button size="icon" variant="ghost" className="size-8" aria-label="ייצוא הנתונים ל־CSV" onClick={() => downloadCsv(`${filename}.csv`, csv)}><FileSpreadsheet className="size-4" /></Button></TooltipTrigger><TooltipContent>ייצוא הנתונים ל־CSV</TooltipContent></Tooltip>}
        </div>
      </CardHeader>
      <CardContent><div>{children}</div>{legendNote && <p dir="rtl" className="mt-2 flex items-start gap-1 text-xs text-muted-foreground"><Info className="mt-0.5 size-3 shrink-0" /><span className="text-start"><Bidi>{legendNote}</Bidi></span></p>}</CardContent>
    </Card>
  );
}

/* 2x2 confusion matrix with counts (TP/FN/FP/TN). */
export function ConfusionMatrix({ tp, fn, fp, tn, title, filename }: { tp: number; fn: number; fp: number; tn: number; title?: string; filename?: string }) {
  const ref = React.useRef<HTMLElement>(null);
  const cell = (label: string, v: number, tone: string, sub: string) => (
    <div className={cn("rounded-xl p-3 text-center", tone)}>
      <div className="num text-3xl font-bold">{v.toLocaleString("he-IL")}</div>
      <div className="mt-0.5 text-sm font-semibold">{sub}</div><div className="text-xs font-medium"><bdi dir="ltr">{label}</bdi></div>
    </div>
  );
  return (
    <figure aria-label={title ?? "מטריצת בלבול"} ref={ref} className="bg-card">
      <div className="mb-2 flex items-center justify-between gap-2">
        {title ? <figcaption className="text-sm font-semibold"><Bidi>{title}</Bidi></figcaption> : <span />}
        {filename && <ExportPngButton target={ref} filename={filename} label="הורדת מטריצת הבלבול כתמונה" />}
      </div>
      <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-center text-xs text-muted-foreground">
        <div /><div>סומן (חיובי)</div><div>לא סומן</div>
        <div className="self-center [writing-mode:vertical-rl]">שבץ בפועל</div>
        {cell("TP", tp, "bg-success/15 text-success-fg", "זוהה נכון")}{cell("FN", fn, "bg-danger/15 text-danger-fg", "מקרה שלא זוהה")}
        <div className="self-center [writing-mode:vertical-rl]">ללא שבץ</div>
        {cell("FP", fp, "bg-warning/20 text-warning-fg", "התרעת שווא")}{cell("TN", tn, "bg-muted text-foreground", "שלילי נכון")}
      </div>
    </figure>
  );
}

export const Note = ({ children, tone = "info" }: { children: React.ReactNode; tone?: "info" | "warn" }) => (
  <div className={cn("flex items-start gap-2 rounded-lg px-3 py-2 text-xs leading-relaxed", tone === "warn" ? "bg-warning/10" : "bg-muted text-muted-foreground")}>
    <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden /><div>{typeof children === "string" ? <Bidi>{children}</Bidi> : children}</div>
  </div>
);

export const Section = ({ title, description, children, className }: { title: string; description?: string; children: React.ReactNode; className?: string }) => (
  <section className={cn("mb-8", className)}>
    <h2 className="flex items-center gap-2.5 text-xl font-semibold tracking-tight"><span aria-hidden className="h-5 w-1 shrink-0 rounded-full bg-gradient-to-b from-primary to-accent" /><Bidi>{title}</Bidi></h2>
    {description && <p className="mb-4 mt-1 max-w-4xl text-sm leading-relaxed text-muted-foreground"><Bidi>{description}</Bidi></p>}
    <div className={description ? "" : "mt-3"}>{children}</div>
  </section>
);




/* Compact English → Hebrew legend for the core terms (collapsed by default, RTL-safe). */
export function TermsLegend() {
  return (
    <details className="mb-6 rounded-xl border bg-card px-4 py-3 text-sm" data-testid="terms-legend">
      <summary className="cursor-pointer font-medium">מילון מונחים: מה פירוש המונחים באנגלית</summary>
      <dl className="mt-3 grid gap-x-8 gap-y-1.5 sm:grid-cols-2 xl:grid-cols-3">
        {LEGEND_TERMS.map(([en, he]) => (
          <div key={en} className="flex items-baseline gap-2 border-b border-dashed py-1"><dt className="font-semibold"><bdi dir="ltr">{en}</bdi></dt><dd className="text-muted-foreground">— {he}</dd></div>
        ))}
      </dl>
    </details>
  );
}

/* Before → after change with an arrow and a text label (never colour only). */
export function Delta({ label, from, to, tone, caption }: { label: React.ReactNode; from: string; to: string; tone: "good" | "bad" | "neutral"; caption?: string }) {
  const color = tone === "good" ? "text-success-fg" : tone === "bad" ? "text-danger-fg" : "text-foreground";
  return (
    <div className="rounded-xl border bg-card p-4">
      <div className="text-sm text-muted-foreground">{label}</div>
      <div className="mt-2 flex items-baseline gap-2 text-2xl font-bold" dir="rtl">
        <span className="num text-muted-foreground">{from}</span><span aria-hidden className="text-muted-foreground">←</span><span className={cn("num", color)}>{to}</span>
      </div>
      {caption && <div className="mt-2 text-xs leading-relaxed text-muted-foreground"><Bidi>{caption}</Bidi></div>}
    </div>
  );
}
