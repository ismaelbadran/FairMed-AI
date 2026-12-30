"use client";
// shadcn/ui-style primitives (Radix + Tailwind + CVA), kept in one file for brevity.
import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { Tooltip as TooltipPrimitive, Tabs as TabsPrimitive, Select as SelectPrimitive, Slider as SliderPrimitive, Switch as SwitchPrimitive, Label as LabelPrimitive } from "radix-ui";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

/* ---------- Button ---------- */
export const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-sm font-medium transition-colors disabled:pointer-events-none disabled:opacity-50 cursor-pointer",
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground hover:bg-primary/90 shadow-sm",
        accent: "bg-accent text-[#04201c] hover:bg-accent/90 shadow-sm",
        outline: "border bg-card hover:bg-muted",
        ghost: "hover:bg-muted",
        danger: "bg-danger text-white hover:bg-danger/90",
      },
      size: { default: "h-10 px-4", sm: "h-8 px-3 text-xs", icon: "h-10 w-10" },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);
export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {}
export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(({ className, variant, size, ...p }, ref) => (
  <button ref={ref} className={cn(buttonVariants({ variant, size }), className)} {...p} />
));
Button.displayName = "Button";

/* ---------- Card ---------- */
export const Card = ({ className, ...p }: React.ComponentProps<"div">) => (
  <div className={cn("surface-card rounded-xl border bg-card text-foreground shadow-[0_1px_3px_rgba(15,23,42,0.06)]", className)} {...p} />
);
export const CardHeader = ({ className, ...p }: React.HTMLAttributes<HTMLDivElement>) => <div className={cn("flex flex-col gap-1 p-5 pb-2", className)} {...p} />;
export const CardTitle = ({ className, ...p }: React.HTMLAttributes<HTMLHeadingElement>) => <h3 className={cn("text-base font-semibold leading-tight", className)} {...p} />;
export const CardDescription = ({ className, ...p }: React.HTMLAttributes<HTMLParagraphElement>) => <p className={cn("text-sm text-muted-foreground", className)} {...p} />;
export const CardContent = ({ className, ...p }: React.HTMLAttributes<HTMLDivElement>) => <div className={cn("p-5 pt-3", className)} {...p} />;

/* ---------- Badge ---------- */
const badgeVariants = cva("inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-medium", {
  variants: {
    tone: {
      neutral: "bg-muted text-muted-foreground",
      primary: "border-primary/30 bg-primary/10 text-primary-fg",
      accent: "border-accent/40 bg-accent/15 text-accent-fg",
      success: "border-success/30 bg-success/10 text-success-fg",
      warning: "border-warning/40 bg-warning/15 text-warning-fg",
      danger: "border-danger/30 bg-danger/10 text-danger-fg",
    },
  },
  defaultVariants: { tone: "neutral" },
});
export const Badge = ({ className, tone, ...p }: React.HTMLAttributes<HTMLSpanElement> & VariantProps<typeof badgeVariants>) => (
  <span className={cn(badgeVariants({ tone }), className)} {...p} />
);

/* ---------- Skeleton ---------- */
export const Skeleton = ({ className }: { className?: string }) => (
  <div aria-hidden className={cn("relative overflow-hidden rounded-lg bg-muted", className)}>
    <div className="absolute inset-0 -translate-x-full bg-gradient-to-r from-transparent via-white/40 to-transparent dark:via-white/10" style={{ animation: "shimmer 1.4s infinite" }} />
  </div>
);

/* ---------- Tooltip ---------- */
export const TooltipProvider = TooltipPrimitive.Provider;
export const Tooltip = TooltipPrimitive.Root;
export const TooltipTrigger = TooltipPrimitive.Trigger;
export const TooltipContent = ({ className, sideOffset = 6, ...p }: React.ComponentProps<typeof TooltipPrimitive.Content>) => (
  <TooltipPrimitive.Portal>
    <TooltipPrimitive.Content
      sideOffset={sideOffset}
      className={cn("z-50 max-w-xs rounded-lg bg-[#0f172a] px-3 py-2 text-xs leading-relaxed text-white shadow-lg dark:bg-[#e6edf7] dark:text-[#0b1220]", className)}
      {...p}
    />
  </TooltipPrimitive.Portal>
);

/* ---------- Tabs ---------- */
/** Radix defaults to dir="ltr"; the whole app is RTL, so tab lists and their content must be too. */
export const Tabs = ({ dir = "rtl", ...p }: React.ComponentProps<typeof TabsPrimitive.Root>) => <TabsPrimitive.Root dir={dir} {...p} />;
export const TabsList = ({ className, variant = "line", ...p }: React.ComponentProps<typeof TabsPrimitive.List> & { variant?: "line" | "segmented" }) => (
  <TabsPrimitive.List className={cn(variant === "segmented" ? "inline-flex flex-wrap items-center gap-1 rounded-lg border bg-background p-[3px]" : "flex w-full flex-wrap items-center gap-x-6 gap-y-0 overflow-x-auto border-b", className)} data-variant={variant} {...p} />
);
export const TabsTrigger = ({ className, ...p }: React.ComponentProps<typeof TabsPrimitive.Trigger>) => (
  <TabsPrimitive.Trigger
    className={cn("cursor-pointer whitespace-nowrap text-sm font-medium text-muted-foreground transition-colors hover:text-foreground",
      "border-b-2 border-transparent px-0.5 py-3 data-[state=active]:border-primary data-[state=active]:font-semibold data-[state=active]:text-primary-fg",
      "[[data-variant=segmented]_&]:rounded-md [[data-variant=segmented]_&]:border-0 [[data-variant=segmented]_&]:px-3 [[data-variant=segmented]_&]:py-1.5 [[data-variant=segmented]_&]:data-[state=active]:bg-card [[data-variant=segmented]_&]:data-[state=active]:text-foreground [[data-variant=segmented]_&]:data-[state=active]:shadow-sm", className)}
    {...p}
    aria-controls={undefined}
  />
);
export const TabsContent = ({ className, ...p }: React.ComponentProps<typeof TabsPrimitive.Content>) => <TabsPrimitive.Content className={cn("mt-4 outline-none", className)} {...p} />;

/* ---------- Select ---------- */
export const Select = SelectPrimitive.Root;
export const SelectTrigger = ({ className, ...p }: React.ComponentProps<typeof SelectPrimitive.Trigger>) => (
  <SelectPrimitive.Trigger className={cn("flex h-10 w-full cursor-pointer items-center justify-between gap-2 rounded-lg border bg-card px-3 text-sm", className)} {...p}>
    <SelectPrimitive.Value />
    <SelectPrimitive.Icon><ChevronDown className="size-4 opacity-60" /></SelectPrimitive.Icon>
  </SelectPrimitive.Trigger>
);
export const SelectContent = ({ className, children, ...p }: React.ComponentProps<typeof SelectPrimitive.Content>) => (
  <SelectPrimitive.Portal>
    <SelectPrimitive.Content dir="rtl" position="popper" sideOffset={4} className={cn("z-50 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-lg border bg-card p-1 shadow-lg", className)} {...p}>
      <SelectPrimitive.Viewport>{children}</SelectPrimitive.Viewport>
    </SelectPrimitive.Content>
  </SelectPrimitive.Portal>
);
export const SelectItem = ({ className, children, ...p }: React.ComponentProps<typeof SelectPrimitive.Item>) => (
  <SelectPrimitive.Item className={cn("relative flex cursor-pointer select-none items-center rounded-md py-2 pe-8 ps-3 text-sm outline-none data-[highlighted]:bg-muted", className)} {...p}>
    <SelectPrimitive.ItemText>{children}</SelectPrimitive.ItemText>
    <SelectPrimitive.ItemIndicator className="absolute end-2"><Check className="size-4" /></SelectPrimitive.ItemIndicator>
  </SelectPrimitive.Item>
);

/* ---------- Slider ---------- */
export const Slider = ({ className, ...p }: React.ComponentProps<typeof SliderPrimitive.Root>) => (
  <SliderPrimitive.Root className={cn("relative flex h-6 w-full touch-none select-none items-center", className)} dir="ltr" {...p}>
    <SliderPrimitive.Track className="relative h-2 w-full grow overflow-hidden rounded-full bg-muted">
      <SliderPrimitive.Range className="absolute h-full bg-primary" />
    </SliderPrimitive.Track>
    {(p.value ?? p.defaultValue ?? [0]).map((_, i) => (
      <SliderPrimitive.Thumb key={i} className="block size-5 cursor-grab rounded-full border-2 border-primary bg-card shadow focus-visible:outline-2" aria-label={p["aria-label"] ?? "ערך"} />
    ))}
  </SliderPrimitive.Root>
);

/* ---------- Switch ---------- */
export const Switch = ({ className, ...p }: React.ComponentProps<typeof SwitchPrimitive.Root>) => (
  <SwitchPrimitive.Root dir="ltr" className={cn("relative h-6 w-11 cursor-pointer rounded-full bg-muted-foreground/40 transition-colors data-[state=checked]:bg-primary", className)} {...p}>
    <SwitchPrimitive.Thumb className="block size-5 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[22px]" />
  </SwitchPrimitive.Root>
);

/* ---------- Form bits ---------- */
export const Label = ({ className, ...p }: React.ComponentProps<typeof LabelPrimitive.Root>) => <LabelPrimitive.Root className={cn("text-sm font-medium", className)} {...p} />;
export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(({ className, ...p }, ref) => (
  <input ref={ref} className={cn("flex h-10 w-full rounded-lg border bg-card px-3 text-sm placeholder:text-muted-foreground/70 disabled:opacity-50", className)} {...p} />
));
Input.displayName = "Input";

/* ---------- Table ---------- */
export const Table = ({ className, ...p }: React.HTMLAttributes<HTMLTableElement>) => (
  <div className="w-full overflow-x-auto rounded-xl border bg-card shadow-[0_1px_3px_rgba(15,23,42,0.05)]" tabIndex={0} role="region" aria-label="טבלה — ניתנת לגלילה אופקית"><table className={cn("w-full border-collapse text-sm", className)} {...p} /></div>
);
export const Th = ({ className, ...p }: React.ThHTMLAttributes<HTMLTableCellElement>) => <th className={cn("whitespace-nowrap bg-muted px-3 py-2 text-start text-xs font-semibold text-muted-foreground", className)} {...p} />;
export const Td = ({ className, ...p }: React.TdHTMLAttributes<HTMLTableCellElement>) => <td className={cn("border-t px-3 py-2 align-middle", className)} {...p} />;



