import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import path from "path";

// /models restructure: every tab renders, passes axe (light + dark), has no horizontal overflow, and screenshots are saved.
const OUT = path.resolve(__dirname, "../../docs/screenshots");
const TABS = ["overview", "performance", "fairness", "confusion", "curves"] as const;

test.setTimeout(120_000);
for (const scheme of ["light", "dark"] as const) {
  test(`models tabs: axe + overflow + screenshots (${scheme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.addInitScript((s) => localStorage.setItem("theme", s), scheme);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/models");
    await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
    await expect(page.getByTestId("kpi-cards")).toBeVisible();
    for (const t of TABS) {
      await page.getByTestId(`tab-${t}`).click();
      await page.waitForTimeout(1800);
      const r = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa"]).analyze();
      expect(r.violations.map((v) => `${v.id} x${v.nodes.length}: ${v.nodes.slice(0, 2).map((n) => n.target.join(" ")).join(" | ")}`), `${scheme} ${t}`).toEqual([]);
      await page.screenshot({ path: `${OUT}/04-models-tab-${t}-${scheme === "light" ? "desktop" : "dark"}.png`, fullPage: true });
    }
  });
}

test("models tabs: mobile has no horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/models");
  await expect(page.getByTestId("kpi-cards")).toBeVisible();
  for (const t of TABS) {
    await page.getByTestId(`tab-${t}`).click();
    await page.waitForTimeout(1500);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), t).toBeLessThanOrEqual(1);
    if (t === "overview" || t === "curves") await page.screenshot({ path: `${OUT}/04-models-tab-${t}-mobile.png`, fullPage: true });
  }
});

test("models: split switch updates KPI and gap is in points", async ({ page }) => {
  await page.goto("/models");
  const kpi = page.getByTestId("kpi-cards");
  await expect(kpi).toContainText("נק׳");
  await expect(kpi).toContainText("90.0");
  await page.getByTestId("split-test").click();
  await expect(kpi).toContainText("80.7");
});
