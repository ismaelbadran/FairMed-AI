import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const PAGES = ["/", "/predict", "/dataset", "/models", "/fairness", "/experiments", "/about"];

for (const scheme of ["light", "dark"] as const) {
  for (const p of PAGES) {
    test(`a11y (axe) ${scheme} ${p}`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.addInitScript((s) => localStorage.setItem("theme", s), scheme);
      await page.goto(p);
      await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
      await page.waitForTimeout(3500);
      const r = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa"]).analyze();
      const bad = r.violations.map((v) => `${v.id} (${v.impact}) x${v.nodes.length}: ${v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(" | ")}`);
      expect(bad).toEqual([]);
    });
  }
}

for (const w of [390, 820, 1440]) {
  for (const p of PAGES) {
    test(`no horizontal page overflow at ${w}px ${p}`, async ({ page }) => {
      await page.setViewportSize({ width: w, height: 900 });
      await page.goto(p);
      await page.waitForTimeout(2500);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(over).toBeLessThanOrEqual(1);
    });
  }
}
