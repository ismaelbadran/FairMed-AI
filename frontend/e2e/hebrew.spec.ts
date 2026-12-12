import { expect, test, type Page } from "@playwright/test";

// Fails if an English SENTENCE (4+ consecutive Latin words) reaches the screen. Professional names (Accuracy, Recall, SMOTENC, ...) are fine.
const ENGLISH_SENTENCE = /(?:\b[A-Za-z][A-Za-z'’-]*\b[ ]+){3,}\b[A-Za-z][A-Za-z'’-]*\b/g;
const ALLOWED = [/Equalized OddsFPR GapRecall Gap/g, /Interval estimation for the difference between independent proportions/g, /the law of succession/g, /Synthetic Minority Over-sampling Technique/g, /Equality of Opportunity in Supervised Learning/g, /Selected Research Model/g, /Logistic Regression/g, /Random Oversampling/g, /Threshold Adjustment/g, /Class Weighting/g, /Stroke Prediction Dataset/g, /Kaggle Stroke Prediction/g,
  /Equal Opportunity Difference/g, /Demographic Parity Difference/g, /Equalized Odds Difference/g, /Balanced Accuracy/g, /Applied Ethics/g, /Responsibility & Accountability/g, /Explainability & Transparency/g,
  /Fairness & Equity/g, /Well-being & Benefit/g, /Machine Learning Models/g, /Training Pipeline/g, /Saved Models/g, /Research Results/g, /Next\.js · React · TypeScript/g, /Pydantic · REST · CORS/g];


/** Text of the whole page including every tab (each tab is clicked in turn, so hidden tab content is checked too). */
async function allTabsText(page: Page): Promise<string> {
  const parts: string[] = [await page.locator("body").innerText()];
  const tabs = page.getByRole("tab");
  const n = await tabs.count();
  for (let i = 0; i < n; i++) {
    const t = tabs.nth(i);
    const id = await t.getAttribute("data-testid");
    if (id && id.startsWith("split-")) continue;
    await t.click(); await page.waitForTimeout(700);
    parts.push(await page.locator("body").innerText());
  }
  return parts.join("\n");
}

async function englishLeaks(page: Page) {
  const text = await allTabsText(page);
  let t = text;
  for (const a of ALLOWED) t = t.replace(a, " ");
  return (t.match(ENGLISH_SENTENCE) ?? []).map((s) => s.trim());
}

const PAGES = ["/", "/predict", "/dataset", "/models", "/fairness", "/experiments", "/about"];

for (const p of PAGES) {
  test(`no English sentences on ${p}`, async ({ page }) => {
    await page.goto(p);
    await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
    await page.waitForTimeout(3000);
    if (p === "/models" || p === "/fairness" || p === "/") { await page.getByTestId("split-test").first().click(); await page.waitForTimeout(1500); }
    expect(await englishLeaks(page)).toEqual([]);
  });
}

test("no English on predict results and server errors", async ({ page }) => {
  await page.goto("/predict");
  await page.getByTestId("example-old").click();
  await page.getByTestId("btn-predict").click();
  await page.getByTestId("single-result").waitFor();
  await page.getByTestId("btn-compare").click();
  await page.getByTestId("compare-result").waitFor();
  expect(await englishLeaks(page)).toEqual([]);
  await page.route("**/api/predict", (r) => r.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ error: { code: "invalid_input", message: "The request failed validation.", details: [{ field: "patient.age", problem: "Field required" }] } }) }));
  await page.getByTestId("btn-predict").click();
  await expect(page.getByRole("alert").filter({ hasText: "שדה חובה" })).toBeVisible();
  expect(await englishLeaks(page)).toEqual([]);
});


