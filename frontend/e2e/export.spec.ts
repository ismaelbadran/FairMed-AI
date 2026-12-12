import { test, expect, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

const OUT = path.join("test-results", "exports");
fs.mkdirSync(OUT, { recursive: true });

async function download(page: Page, nth: number, tag: string, scoped = false) {
  const btn = scoped ? page.getByTestId("chart-card").filter({ has: page.getByTestId("chart-tradeoff") }).getByTestId("export-png") : page.getByTestId("export-png").nth(nth);
  await btn.scrollIntoViewIfNeeded();
  const [dl] = await Promise.all([page.waitForEvent("download", { timeout: 20_000 }), btn.click()]);
  const file = path.join(OUT, `${tag}__${dl.suggestedFilename()}`);
  await dl.saveAs(file);
  const b = fs.readFileSync(file);
  expect(b.subarray(1, 4).toString()).toBe("PNG");
  const w = b.readUInt32BE(16), h = b.readUInt32BE(20);
  return { file, w, h, name: dl.suggestedFilename() };
}

const CASES: { url: string; nth: number; tag: string; dark?: boolean; click?: string; tab?: string }[] = [
  { url: "/", nth: 0, tag: "overview-gaps" },
  { url: "/models", nth: 0, tag: "models-overview-chart", tab: "tab-overview" },
  { url: "/models", nth: 0, tag: "models-performance-chart", tab: "tab-performance" },
  { url: "/models", nth: 1, tag: "models-tpfnfp-chart", tab: "tab-performance" },
  { url: "/models", nth: 0, tag: "models-gaps-chart", tab: "tab-fairness" },
  { url: "/models", nth: 0, tag: "models-confusion", tab: "tab-confusion" },
  { url: "/models", nth: 0, tag: "models-roc", tab: "tab-curves" },
  { url: "/models", nth: 1, tag: "models-pr", tab: "tab-curves" },
  { url: "/models", nth: 0, tag: "models-roc-DARK", tab: "tab-curves", dark: true },
  { url: "/fairness", nth: 1, tag: "fairness-groups", tab: "tab-fair-groups" },
  { url: "/dataset", nth: 0, tag: "dataset-target" },
  { url: "/experiments", nth: 1, tag: "lab-tradeoff" },
];

test.setTimeout(60_000);
for (const c of CASES) {
  test(`export PNG: ${c.tag}`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(c.url);
    if (c.dark) await page.getByTestId("theme-toggle").click();
    if (c.tab) await page.getByTestId(c.tab).click();
    if (c.url === "/experiments") await expect(page.getByTestId("lab-recall")).toBeVisible({ timeout: 20_000 });
    if (c.url === "/experiments") await page.getByTestId("lab-tab-sweep").click();
    if (c.url === "/experiments") await expect(page.getByTestId("chart-tradeoff")).toBeVisible({ timeout: 20_000 });
    if (c.url !== "/experiments") await expect(page.getByTestId("export-png").nth(c.nth)).toBeVisible({ timeout: 20_000 });
    await page.waitForTimeout(800);
    const r = await download(page, c.nth, c.tag, c.url === "/experiments");
    expect(r.name).toMatch(/^fairmed-.+\.png$/);
    const card = (c.url === "/experiments" ? page.getByTestId("chart-card").filter({ has: page.getByTestId("chart-tradeoff") }).getByTestId("export-png") : page.getByTestId("export-png").nth(c.nth)).locator("xpath=ancestor::*[self::figure or @data-testid='chart-card' or self::section or contains(@class,'rounded-2xl')][1]");
    const box = await card.boundingBox();
    if (box) { expect(r.w).toBeGreaterThanOrEqual(Math.floor(box.width * 2)); expect(Math.abs(r.w / r.h - (box.width + 48) / (box.height + 48))).toBeLessThan(0.25); }
  });
}

test("export PNG: explainability contributions + dataset heatmap", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/predict");
  await page.getByTestId("example-old").click();
  await page.getByTestId("btn-predict").click();
  await page.getByTestId("tab-explain").click();
  await expect(page.getByTestId("explain-chart")).toBeVisible({ timeout: 20_000 });
  const n = await page.getByTestId("export-png").count();
  const r = await download(page, n - 1, "explain");
  expect(r.name).toContain("explain-contributions");
  await page.goto("/dataset");
  await page.getByTestId("tab-ds-quality").click();
  const m = await page.getByTestId("export-png").count();
  const h = await download(page, m - 1, "heatmap");
  expect(h.name).toContain("correlation-heatmap");
});
