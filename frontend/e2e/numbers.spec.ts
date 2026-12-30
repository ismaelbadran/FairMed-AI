import { expect, test } from "@playwright/test";

const API = process.env.PW_API ?? "http://127.0.0.1:8765";
const MODELS = ["chosen", "baseline", "oversampling", "smotenc", "class_weighting", "threshold"];
const pct = (v: number | null) => (v === null ? "לא מוגדר" : `${(v * 100).toFixed(1)}%`);

// What the UI displays must equal what the API (which serves the saved research files) returns — for both splits.
for (const split of ["validation", "test"] as const) {
  test(`models page numbers equal the API (${split})`, async ({ page, request }) => {
    await page.goto("/models");
    await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
    if (split === "test") await page.getByTestId("split-test").click();
    await page.waitForTimeout(2500);
    for (const m of MODELS) {
      const a = await (await request.get(`${API}/api/models/${m}/metrics?split=${split}`)).json();
      const card = page.getByTestId(`model-card-${m}`);
      const txt = await card.innerText();
      for (const [k, v] of [["tp", a.overall.tp], ["fn", a.overall.fn], ["fp", a.overall.fp], ["tn", a.overall.tn]] as const) expect(txt, `${m} ${k}`).toContain(String(v));
      expect(txt, `${m} recall`).toContain(pct(a.overall.recall));
      expect(txt, `${m} fpr`).toContain(pct(a.overall.fpr));
      expect(txt, `${m} age gap`).toContain(a.headline.age_recall_gap === null ? "לא מוגדר" : `${(a.headline.age_recall_gap * 100).toFixed(1)} נק׳`);
    }
    await page.getByTestId("tab-performance").click();
    const rows = await page.getByTestId("comparison-table").locator("tbody tr").count();
    expect(rows).toBe(6);
  });
}

test("overview + fairness show 4.3 on Validation and 50.7 on Test, never mixed", async ({ page }) => {
  await page.goto("/fairness");
  await page.getByTestId("fair-model").selectOption("threshold");               // first-study model (age gap 4.3 -> 50.7)
  await page.waitForTimeout(2500);
  const v = await page.locator("body").innerText();
  expect(v).toContain("4.3");
  await page.getByTestId("split-test").click();
  await page.waitForTimeout(2000);
  const t = await page.locator("body").innerText();
  expect(t).toContain("50.7");
  await page.getByTestId("tab-fair-groups").click();
  // the per-group table on the Test view must carry the Test group values (age 3 groups: <60 85.7%, 60-74 56.0%, 75+ 35.0%)
  const tbl = await page.getByTestId("group-table").innerText();
  expect(tbl).toContain("85.7%");
  expect(tbl).toContain("35.0%");
});

test("dataset numbers equal the raw data counts", async ({ page }) => {
  await page.goto("/dataset");
  await page.waitForTimeout(2500);
  await page.getByTestId("tab-ds-imbalance").click();
  await page.waitForTimeout(500);
  const t = (await page.locator("body").innerText()) + await (async () => { await page.getByTestId("tab-ds-overview").click(); await page.waitForTimeout(500); return page.locator("body").innerText(); })();
  for (const s of ["5,110", "249", "4,861", "1:19.5", "4.87%"]) expect(t).toContain(s);
  await page.getByTestId("tab-ds-groups").click();
  await page.getByTestId("filter-age").selectOption("75+");
  await page.getByTestId("filter-gender").selectOption("Male");
  const f = await page.getByTestId("filter-result").innerText();
  expect(f).toMatch(/\d/);
});

test("experiments lab at the research thresholds reproduces the saved Validation result", async ({ page, request }) => {
  const r = await (await request.get(`${API}/api/models/threshold/metrics?split=validation`)).json();
  await page.goto("/experiments");
  await expect(page.getByTestId("lab-recall")).toHaveText(pct(r.overall.recall));
  await expect(page.getByTestId("lab-fpr")).toHaveText(pct(r.overall.fpr));
});
