import { expect, test } from "@playwright/test";

const PAGES = ["/", "/predict", "/dataset", "/models", "/fairness", "/experiments", "/about"];
const MODELS = ["chosen", "threshold", "baseline", "oversampling", "smotenc", "class_weighting"];

test("overview shows real API values, selected model and the 4.3 vs 50.7 transparency", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
  await expect(page.getByText("5,110").first()).toBeVisible();
  await expect(page.getByText("249").first()).toBeVisible();
  await expect(page.getByText("1:19.5")).toBeVisible();
  await expect(page.getByTestId("medical-problem")).toContainText("False Negative");
  await expect(page.getByTestId("chosen-headline")).toContainText("86.2%");
  await expect(page.getByText("פרויקט אקדמי — לא כלי רפואי מאומת")).toBeVisible();
  await expect(page.getByText("המודל הסופי שנבחר").first()).toBeVisible();
  await expect(page.getByTestId("chart-accuracy-recall")).toBeVisible();
});

test("RTL layout: html dir, sidebar on the right", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("dir", "rtl");
  await expect(page.locator("html")).toHaveAttribute("lang", "he");
  const box = await page.locator('aside[aria-label="סרגל צד"]').boundingBox();
  expect(box!.x).toBeGreaterThan(720);
});

for (const m of MODELS) {
  test(`predict works for approach: ${m}`, async ({ page }) => {
    await page.goto("/predict");
    await page.getByTestId("example-old").click();
    await page.getByTestId("model-select").selectOption(m);
    await page.getByTestId("btn-predict").click();
    await expect(page.getByTestId("single-result")).toBeVisible();
    await expect(page.getByTestId("result-score")).toHaveText(/^\d\.\d{4}$/);
    await expect(page.getByTestId("result-label")).toContainText("המודל המחקרי");
    await expect(page.getByText("תוצאה שלילית אינה מעידה").or(page.getByText("אינו אבחנה"))).toBeVisible();
    if (m === "chosen") await expect(page.getByTestId("result-threshold")).toHaveText("0.5250");        // one global threshold (D-56)
    if (m === "threshold") await expect(page.getByTestId("result-threshold")).toHaveText("0.1900"); // age 79 -> 75+ threshold from the research
  });
}

test("predict: default model is the chosen model; compare all six; reset; invalid input", async ({ page }) => {
  await page.goto("/predict");
  await expect(page.getByTestId("model-select")).toHaveValue("chosen");
  await page.getByTestId("example-mid").click();
  await expect(page.getByText("נתוני דוגמה סינתטיים")).toBeVisible();
  await page.getByTestId("btn-compare").click();
  await expect(page.getByTestId("compare-result")).toBeVisible();
  await expect(page.getByTestId("compare-result").locator("tbody tr")).toHaveCount(6);
  await expect(page.getByText(/כל המודלים מסכימים|המודלים אינם מסכימים/)).toBeVisible();
  await page.getByRole("button", { name: "איפוס" }).click();
  await expect(page.getByTestId("compare-result")).toHaveCount(0);
  await page.getByLabel("גיל (שנים)").fill("-5");
  await page.getByTestId("btn-predict").click();
  await expect(page.getByText("גיל מינימלי 0")).toBeVisible();
  await expect(page.getByTestId("single-result")).toHaveCount(0);
});

test("models: validation <-> test switch changes the numbers; CSV export", async ({ page }) => {
  await page.goto("/models");
  const card = page.getByTestId("model-card-threshold");
  await expect(card).toContainText("268");
  await page.getByTestId("split-test").click();
  await expect(card).toContainText("239");
  await expect(card).not.toContainText("268");
  await page.getByTestId("tab-curves").click();
  await expect(page.getByText("Test-set scores were not stored").or(page.getByText("סט הבדיקה נבדק פעם אחת"))).toBeVisible();
  await page.getByTestId("tab-overview").click();
  await page.getByTestId("split-validation").click();
  await expect(page.getByTestId("kpi-cards")).toBeVisible();
  await page.getByTestId("tab-curves").click();
  await expect(page.getByTestId("chart-roc")).toBeVisible();
  await page.getByTestId("tab-performance").click();
  await expect(page.getByTestId("csv-scope")).toContainText("כל ששת המודלים");
  const [dl] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-csv").click()]);
  expect(dl.suggestedFilename()).toMatch(/fairmed-model-comparison-validation\.csv/);
  await expect(page.getByTestId("comparison-table").locator("tbody tr")).toHaveCount(6);
  await page.getByTestId("pick-smotenc").click();
  await expect(page.getByTestId("csv-scope")).toContainText("רק את הגישות שנבחרו");
  await expect(page.getByTestId("comparison-table").locator("tbody tr")).toHaveCount(5);
  const [dl2] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-csv").click()]);
  expect(dl2.suggestedFilename()).toMatch(/fairmed-model-comparison-validation-selected\.csv/);
  await page.getByTestId("tab-confusion").click();
  await page.getByTestId("conf-baseline").click();
  await expect(page.getByTestId("confusion-view")).toContainText("Baseline");
});

test("fairness: requirements, group table, Validation vs Test gap", async ({ page }) => {
  await page.goto("/fairness");
  await expect(page.getByTestId("fair-kpis")).toBeVisible();
  await page.getByTestId("tab-fair-methods").click();
  await expect(page.getByTestId("requirements-table")).toBeVisible();
  await page.getByTestId("tab-fair-groups").click();
  await expect(page.getByTestId("group-table").locator("tbody tr")).toHaveCount(3);
  await page.getByTestId("fair-attr").selectOption("gender");
  await expect(page.getByTestId("group-table").locator("tbody tr")).toHaveCount(2);
  await page.getByTestId("split-test").click();
  await expect(page.getByTestId("fair-metrics")).toBeVisible();
  await page.getByTestId("tab-fair-overview").click();
  await page.getByTestId("fair-model").selectOption("threshold");          // first-study model: age gap 4.3 on Validation, 50.7 on Test
  await expect(page.getByText("50.7 נק׳").first()).toBeVisible();
  await expect(page.getByText("השיפור בהוגנות הגיל לא נשמר").first()).toBeVisible();
});

test("experiments lab: slider updates metrics from the API; restore", async ({ page }) => {
  await page.goto("/experiments");
  await expect(page.getByTestId("lab-recall")).toHaveText("62.0%");           // research age thresholds on validation
  await expect(page.getByText("תואם להגדרות המחקר")).toBeVisible();
  await page.getByTestId("kind-global").click();
  const thumb = page.getByRole("slider").first();
  await thumb.focus(); await thumb.press("End");
  await expect(page.getByTestId("lab-recall")).toHaveText("0.0%");
  await expect(page.getByText("הגדרות ניסיוניות")).toBeVisible();
  await page.getByTestId("lab-restore").click();
  await expect(page.getByTestId("lab-recall")).toHaveText("62.0%");
  await expect(page.getByText("אינו משנה את המודל שנבחר")).toBeVisible();
});

test("dataset and about pages load real content", async ({ page }) => {
  await page.goto("/dataset");
  await expect(page.getByText("kaggle", { exact: false }).first()).toBeVisible();
  await page.getByTestId("tab-ds-groups").click();
  await expect(page.getByText("לא מספיק — אין להסיק מסקנות").first()).toBeVisible();
  await page.getByTestId("tab-ds-quality").click();
  await expect(page.getByLabel("מפת חום של מתאמים בין המאפיינים")).toBeVisible();
  await page.goto("/about");
  await page.getByTestId("tab-about-ethics").click();
  await expect(page.getByText("Responsibility & Accountability")).toBeVisible();
  await page.getByTestId("tab-about-arch").click();
  await expect(page.getByLabel(/ארכיטקטורת המערכת/)).toBeVisible();
});

test("backend unavailable: clear error, no fabricated numbers", async ({ page }) => {
  await page.route("**/api/**", (r) => r.abort());
  await page.goto("/models");
  await expect(page.getByText("השרת אינו זמין").first()).toBeVisible();
  await expect(page.getByTestId("model-cards")).toHaveCount(0);
  await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "down");
});

test("API validation error surfaces a readable message", async ({ page }) => {
  await page.goto("/predict");
  await page.route("**/api/predict", (r) => r.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ error: { code: "invalid_input", message: "The request failed validation.", details: [{ field: "patient.age", problem: "too big" }] } }) }));
  await page.getByTestId("btn-predict").click();
  await expect(page.getByRole("alert").filter({ hasText: "patient.age" })).toBeVisible();
});

test("mobile: menu opens and navigates", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.locator('aside[aria-label="סרגל צד"]')).toBeHidden();
  await page.getByRole("button", { name: "פתיחת תפריט" }).click();
  await page.getByRole("link", { name: "מעבדת ניסויים", exact: true }).click();
  await expect(page).toHaveURL(/\/experiments/);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
});

test("dark mode toggle and keyboard focus", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "דלג לתוכן" })).toBeFocused();
  await page.getByTestId("theme-toggle").click();
  await expect(page.locator("html")).toHaveClass(/dark/);
});

test("no console errors on any screen", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  for (const p of PAGES) { await page.goto(p); await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up"); await page.waitForTimeout(2500); }
  expect(errors).toEqual([]);
});

