"use client";
import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ThemeProvider, useTheme } from "next-themes";
import { AnimatePresence, motion } from "motion/react";
import { Activity, BarChart3, Database, FlaskConical, Info, LayoutDashboard, Menu, Moon, PanelRightClose, PanelRightOpen, Scale, Sun, X } from "lucide-react";
import { Button, TooltipProvider, Tooltip, TooltipTrigger, TooltipContent } from "@/components/ui/primitives";
import { API_BASE, api } from "@/lib/api";
import { cn } from "@/lib/utils";

export const NAV = [
  { href: "/", label: "סקירה כללית", icon: LayoutDashboard },
  { href: "/dataset", label: "ניתוח הנתונים", icon: Database },
  { href: "/models", label: "השוואת מודלים", icon: BarChart3 },
  { href: "/fairness", label: "אתיקה והוגנות", icon: Scale },
  { href: "/experiments", label: "מעבדת ניסויים", icon: FlaskConical },
  { href: "/predict", label: "ביצוע חיזוי", icon: Activity },
  { href: "/about", label: "אודות ומתודולוגיה", icon: Info },
];

export function Logo({ className, compact }: { className?: string; compact?: boolean }) {
  return (
    <div className={cn("flex items-center gap-2.5", className)}>
      <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden>
        <defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#2563EB" /><stop offset="1" stopColor="#14B8A6" /></linearGradient></defs>
        <rect width="34" height="34" rx="10" fill="url(#lg)" />
        <path d="M6 18h5l3-7 5 13 3-8 2 2h4" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" fill="none" />
      </svg>
      {!compact && <div className="leading-tight"><div className="text-base font-bold tracking-tight" dir="ltr">FairMed AI</div><div className="text-[11px] opacity-70">מחקר הוגנות בסיווג סיכון</div></div>}
    </div>
  );
}

function BackendStatus() {
  const [state, setState] = React.useState<"checking" | "up" | "down">("checking");
  React.useEffect(() => {
    let alive = true;
    const check = () => api.health().then(() => alive && setState("up")).catch(() => alive && setState("down"));
    check(); const t = setInterval(check, 15000);
    return () => { alive = false; clearInterval(t); };
  }, []);
  const map = { checking: ["bg-warning", "בודק חיבור…"], up: ["bg-success", "Backend מחובר"], down: ["bg-danger", "Backend אינו זמין"] } as const;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <div role="status" aria-live="polite" data-testid="backend-status" data-state={state} className="flex items-center gap-2 rounded-full border bg-card px-3 py-1.5 text-xs">
          <span className={cn("size-2 rounded-full", map[state][0], state === "up" && "animate-pulse")} /> {map[state][1]}
        </div>
      </TooltipTrigger>
      <TooltipContent><span dir="ltr">{API_BASE}</span></TooltipContent>
    </Tooltip>
  );
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <Button variant="outline" size="icon" aria-label="החלפת מצב כהה / בהיר" data-testid="theme-toggle" onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}>
      <Sun className="hidden size-4 dark:block" aria-hidden /><Moon className="size-4 dark:hidden" aria-hidden />
    </Button>
  );
}

function NavList({ onNavigate, collapsed }: { onNavigate?: () => void; collapsed?: boolean }) {
  const path = usePathname();
  return (
    <nav aria-label="ניווט ראשי" className="flex flex-col gap-1">
      {NAV.map(({ href, label, icon: Icon }) => {
        const active = href === "/" ? path === "/" : path.startsWith(href);
        return (
          <Link key={href} href={href} onClick={onNavigate} aria-current={active ? "page" : undefined} title={collapsed ? label : undefined} aria-label={collapsed ? label : undefined}
            className={cn("group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium text-muted-foreground transition-colors hover:bg-primary/10 hover:text-primary-fg", collapsed && "justify-center px-0", active && "bg-gradient-to-l from-primary/15 to-accent/10 font-semibold text-primary-fg shadow-[inset_0_0_0_1px_color-mix(in_srgb,var(--primary)_20%,transparent)]")}>
            <Icon className={cn("size-[18px] shrink-0", active && "text-primary")} aria-hidden /> {!collapsed && label}
            {active && !collapsed && <span className="ms-auto h-5 w-1 rounded-full bg-gradient-to-b from-primary to-accent" />}
          </Link>
        );
      })}
    </nav>
  );
}

function SidebarBody({ onNavigate, collapsed }: { onNavigate?: () => void; collapsed?: boolean }) {
  return (
    <div className={cn("flex h-full flex-col gap-6 p-4 text-foreground", collapsed && "items-center px-2")}>
      <Logo className="px-1 pt-1" compact={collapsed} />
      <NavList onNavigate={onNavigate} collapsed={collapsed} />
      {!collapsed && <div className="mt-auto rounded-xl border border-accent/30 bg-accent/10 p-3 text-[11px] leading-relaxed text-muted-foreground">
        פרויקט אקדמי בקורס &quot;אתיקה יישומית בפיתוח מערכות AI&quot;. אינו כלי רפואי ואינו שומר נתוני מטופלים.
      </div>}
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = React.useState(false);
  const [collapsed, setCollapsed] = React.useState(false);
  // eslint-disable-next-line react-hooks/set-state-in-effect -- read the saved preference once after hydration
  React.useEffect(() => { try { setCollapsed(localStorage.getItem("fm-sidebar") === "1"); } catch { /* storage unavailable */ } }, []);
  const toggleSidebar = () => setCollapsed((c) => { try { localStorage.setItem("fm-sidebar", c ? "0" : "1"); } catch { /* ignore */ } return !c; });
  const path = usePathname();
  const current = NAV.find((n) => (n.href === "/" ? path === "/" : path.startsWith(n.href)));
  return (
    <ThemeProvider attribute="class" defaultTheme="light" enableSystem={false}>
      <TooltipProvider delayDuration={150}>
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:start-3 focus:top-3 focus:z-[60] focus:rounded-lg focus:bg-primary focus:px-4 focus:py-2 focus:text-primary-foreground">דלג לתוכן</a>
        <div className={cn("min-h-dvh transition-[padding] duration-200", collapsed ? "lg:ps-[72px]" : "lg:ps-64")}>
          <aside className={cn("sidebar-surface fixed inset-y-0 start-0 z-30 hidden border-e transition-[width] duration-200 lg:block", collapsed ? "w-[72px]" : "w-64")} aria-label="סרגל צד"><SidebarBody collapsed={collapsed} /></aside>
          <AnimatePresence>
            {open && (
              <>
                <motion.div key="bd" className="fixed inset-0 z-40 bg-black/50 lg:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setOpen(false)} />
                <motion.aside key="dr" className="fixed inset-y-0 start-0 z-50 w-72 border-e bg-card lg:hidden" initial={{ x: 300 }} animate={{ x: 0 }} exit={{ x: 300 }} transition={{ type: "tween", duration: 0.2 }} aria-label="תפריט ניווט">
                  <button aria-label="סגירת תפריט" className="absolute end-3 top-3 text-foreground" onClick={() => setOpen(false)}><X className="size-5" /></button>
                  <SidebarBody onNavigate={() => setOpen(false)} />
                </motion.aside>
              </>
            )}
          </AnimatePresence>
          <header className="sticky top-0 z-20 flex items-center gap-3 border-b bg-background/85 px-4 py-3 backdrop-blur md:px-8">
            <Button variant="outline" size="icon" className="lg:hidden" aria-label="פתיחת תפריט" onClick={() => setOpen(true)}><Menu className="size-4" /></Button>
            <Button variant="ghost" size="icon" className="hidden lg:inline-flex" aria-label={collapsed ? "הרחבת סרגל הצד" : "צמצום סרגל הצד"} aria-pressed={collapsed} data-testid="sidebar-toggle" onClick={toggleSidebar}>{collapsed ? <PanelRightOpen className="size-4" /> : <PanelRightClose className="size-4" />}</Button>
            <div className="min-w-0 flex-1"><div className="truncate text-sm text-muted-foreground">FairMed AI <span aria-hidden>/</span> <span className="font-medium text-foreground">{current?.label ?? ""}</span></div></div>
            <BackendStatus /><ThemeToggle />
          </header>
          <main id="main" tabIndex={-1} className="mx-auto w-full max-w-[1400px] px-4 py-6 outline-none md:px-8">
            <AnimatePresence mode="wait"><motion.div key={path} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}>{children}</motion.div></AnimatePresence>
            <footer className="mt-12 border-t pt-4 text-xs text-muted-foreground">FairMed AI — אב־טיפוס אקדמי. הציונים אינם הסתברויות רפואיות מכוילות ואין בהם המלצת טיפול. הנתונים: Kaggle Stroke Prediction Dataset.</footer>
          </main>
        </div>
      </TooltipProvider>
    </ThemeProvider>
  );
}

