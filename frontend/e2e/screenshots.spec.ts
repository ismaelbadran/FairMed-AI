import { test } from "@playwright/test";
import path from "path";

// Captures real screenshots of the running system (run: npx playwright test e2e/screenshots.spec.ts)
const OUT = path.resolve(__dirname, "../../docs/screenshots");
const PAGES: [string, string][] = [["/", "01-overview"], ["/predict", "02-predict"], ["/dataset", "03-dataset"], ["/models", "04-models"], ["/fairness", "05-fairness"], ["/experiments", "06-experiments"], ["/about", "07-about"]];

async function settle(page: import("@playwright/test").Page, name: string) {
  await page.waitForTimeout(2500);
  if (name.endsWith("experiments")) { await page.getByTestId("lab-recall").waitFor(); await page.waitForTimeout(800); }
}

for (const [url, name] of PAGES) {
  test(`shot ${name}`, async ({ page }) => {
    test.setTimeout(120000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(url); await settle(page, name);
    await page.screenshot({ path: `${OUT}/${name}-desktop.png`, fullPage: true });
    await page.getByTestId("theme-toggle").click(); await page.waitForTimeout(600);
    await page.screenshot({ path: `${OUT}/${name}-dark.png`, fullPage: true });
    await page.getByTestId("theme-toggle").click();
    await page.setViewportSize({ width: 390, height: 844 }); await page.goto(url); await settle(page, name);
    await page.screenshot({ path: `${OUT}/${name}-mobile.png`, fullPage: true });
  });
}
test("shot predict result + compare", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 }); await page.goto("/predict");
  await page.getByTestId("example-old").click(); await page.getByTestId("btn-compare").click();
  await page.getByTestId("compare-result").waitFor(); await page.waitForTimeout(800);
  await page.screenshot({ path: `${OUT}/02-predict-compare-desktop.png`, fullPage: true });
});

test("shot explainability panel", async ({ page }) => {
  test.setTimeout(120000);
  const open = async () => {
    await page.goto("/predict"); await page.getByTestId("example-old").click(); await page.getByTestId("btn-predict").click(); await page.getByTestId("tab-explain").click();
    await page.getByTestId("explain-panel").waitFor(); await page.getByTestId("explain-chart").waitFor(); await page.waitForTimeout(800);
  };
  const panel = page.getByTestId("explain-panel");
  await page.setViewportSize({ width: 1440, height: 900 }); await open();
  await panel.screenshot({ path: `${OUT}/08-explain-desktop.png` });
  await page.getByTestId("explain-model-baseline").click(); await page.waitForTimeout(800);
  await panel.screenshot({ path: `${OUT}/08-explain-baseline-desktop.png` });
  await page.getByTestId("theme-toggle").click(); await page.waitForTimeout(600);
  await page.getByTestId("explain-model-threshold").click(); await page.waitForTimeout(800);
  await panel.screenshot({ path: `${OUT}/08-explain-dark.png` });
  await page.getByTestId("theme-toggle").click();
  await page.setViewportSize({ width: 390, height: 844 }); await open();
  await panel.screenshot({ path: `${OUT}/08-explain-mobile.png` });
});
