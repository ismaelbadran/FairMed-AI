"use client";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/primitives";
import type { SplitName } from "@/lib/types";

export function SplitTabs({ value, onChange }: { value: SplitName; onChange: (s: SplitName) => void }) {
  return (
    <Tabs value={value} onValueChange={(v) => onChange(v as SplitName)}>
      <TabsList variant="segmented" aria-label="בחירת סט נתונים">
        <TabsTrigger value="validation" data-testid="split-validation">Validation</TabsTrigger>
        <TabsTrigger value="test" data-testid="split-test">Test</TabsTrigger>
      </TabsList>
    </Tabs>
  );
}

export const SPLIT_NOTE: Record<SplitName, string> = {
  validation: "Validation: 1,022 רשומות, 50 חיוביים. על סט זה נבחרו יחסי האיזון, הספים והמנצח — לכן המספרים עליו אופטימיים.",
  test: "Test: 1,022 רשומות, 50 חיוביים. נבדק פעם אחת בלבד לאחר הקפאת כל ההחלטות; ללא כוונון.",
};
