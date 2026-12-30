import { expect, test, type Page } from "@playwright/test";

const API = process.env.PW_API ?? "http://127.0.0.1:8765";
const OLD = { age: 79, gender: "Female", hypertension: 1, heart_disease: 1, ever_married: "Yes", work_type: "Private", Residence_type: "Urban", avg_glucose_level: 228.7, bmi: 36.6, smoking_status: "formerly smoked" };
const MODELS = ["baseline", "oversampling", "smotenc", "class_weighting", "threshold"] as const;
const num = (s: string | null) => Number((s ?? "").replace("−", "-").replace("+", "").trim());

async function openExplain(page: Page, example = "old") {
  await page.goto("/predict");
  await page.getByTestId("example-" + example).click();
  await page.getByTestId("btn-predict").click();
  await page.getByTestId("tab-explain").click();
  await page.getByTestId("explain-panel").waitFor();
  await expect(page.getByTestId("explain-chart")).toBeVisible();
}

test("explain: region appears, rows sorted by strength, values equal the API (selected model)", async ({ page, request }) => {
  await openExplain(page);
  await expect(page.getByRole("heading", { name: "הסבר החלטת המודל" })).toBeVisible();
  const api = await (await request.post(`${API}/api/predict/explain`, { data: { model_id: "chosen", patient: OLD } })).json();
  const shown = await page.getByTestId("explain-contribution").allTextContents();
  expect(shown.length).toBe(10);
  const abs = shown.map((s) => Math.abs(num(s)));
  for (let i = 1; i < abs.length; i++) expect(abs[i - 1]).toBeGreaterThanOrEqual(abs[i] - 1e-9);          // sorted by strength
  api.contributions.forEach((c: { contribution: number }, i: number) => expect(num(shown[i])).toBeCloseTo(c.contribution, 3));
  await expect(page.getByTestId("explain-row-age")).toContainText("79");
  await expect(page.getByTestId("explain-row-heart_disease")).toContainText("כן");
  await expect(page.getByTestId("explain-score")).toHaveText(api.reconstruction.score_from_logistic.toFixed(4));
  await page.getByTestId("tab-result").click();
  await expect(page.getByTestId("result-score")).toHaveText(api.score.toFixed(4));                            // same score as the prediction card
});

test("explain: intercept + displayed contributions reproduce the logit and the score, for all five approaches", async ({ page }) => {
  await openExplain(page);
  for (const m of MODELS) {
    await page.getByTestId(`explain-model-${m}`).click();
    await expect(page.getByTestId(`explain-model-${m}`)).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("explain-sum-check")).toContainText("השחזור מדויק");
    const contribs = (await page.getByTestId("explain-contribution").allTextContents()).map(num);
    const sum = contribs.reduce((a, b) => a + b, 0) + num(await page.getByTestId("explain-intercept").textContent());
    const logit = num(await page.getByTestId("explain-logit").textContent());
    expect(Math.abs(sum - logit)).toBeLessThan(0.006);                                                         // 10 values rounded to 3 decimals
    const score = Number(await page.getByTestId("explain-score").textContent());
    expect(Math.abs(1 / (1 + Math.exp(-logit)) - score)).toBeLessThan(0.002);
  }
});

test("explain: the decision threshold is explained separately; the chosen model has one threshold, only the first-study model has age thresholds", async ({ page }) => {
  await openExplain(page);
  const t = page.getByTestId("explain-threshold");
  await expect(page.getByTestId("explain-model-chosen")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("explain-threshold-used")).toHaveText("0.5250");
  await expect(t).toContainText("בנפרד מהתרומות");
  await expect(t).not.toContainText("הקבוצה שלכם");
  await page.getByTestId("explain-model-threshold").click();
  await expect(page.getByTestId("explain-model-threshold")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("explain-threshold-used")).toHaveText("0.1900");                              // age 79 -> 75+
  await expect(t).toContainText("הקבוצה שלכם");
  await expect(t).toContainText("ניסוי אקדמי");
  const contribThreshold = await page.getByTestId("explain-contribution").allTextContents();
  await page.getByTestId("explain-model-baseline").click();
  await expect(page.getByTestId("explain-threshold-used")).toHaveText("0.5000");
  await expect(t).not.toContainText("הקבוצה שלכם");
  await expect(t).toContainText("אין ספים לפי קבוצה");
  expect(await page.getByTestId("explain-contribution").allTextContents()).toEqual(contribThreshold);        // same scorer: threshold does not change contributions
});

test("explain: missing BMI and categorical features are explained", async ({ page }) => {
  await page.goto("/predict");
  await page.getByTestId("example-old").click();
  await page.getByLabel("BMI (אופציונלי)").fill("");
  await page.getByTestId("btn-predict").click();
  await page.getByTestId("tab-explain").click();
  await page.getByTestId("explain-panel").waitFor();
  await expect(page.getByTestId("explain-row-bmi")).toContainText("חסר");
  await expect(page.getByTestId("explain-row-work_type")).toContainText("פרטי");
  await expect(page.getByTestId("explain-row-smoking_status")).toContainText("עישן/ה בעבר");
  await page.getByTestId("explain-row-work_type").getByRole("button").hover();
  await expect(page.getByRole("tooltip").first()).toContainText("מקדם × ערך מעובד");
});

test("explain: after compare the panel shows the chosen model, and reset hides it", async ({ page }) => {
  await page.goto("/predict");
  await page.getByTestId("example-mid").click();
  await page.getByTestId("btn-compare").click();
  await page.getByTestId("compare-result").waitFor();
  await page.getByTestId("tab-explain").click();
  await page.getByTestId("explain-panel").waitFor();
  await expect(page.getByTestId("explain-model-chosen")).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "איפוס" }).click();
  await expect(page.getByTestId("explain-panel")).toHaveCount(0);
});

test("explain: cautions, no causal / probability / fairness claims, and no input stored in the browser", async ({ page }) => {
  await openExplain(page);
  const txt = await page.getByTestId("explain-panel").innerText();
  for (const s of ["לא הסבר רפואי", "אינן שינוי באחוזי הסתברות", "לא סיבתיות", "אינו מוכיח שהמודל הוגן", "אינה לאבחון", "אינו נשמר"]) expect(txt).toContain(s);
  expect(txt).not.toMatch(/גורם ל|סיכון של \d|\d+% סיכון|מוכח/);
  const stored = await page.evaluate(() => JSON.stringify([Object.entries(localStorage), Object.entries(sessionStorage), document.cookie]));
  expect(stored).not.toContain("228.7");
});

test("explain: error from the server is shown clearly, with no fabricated numbers", async ({ page }) => {
  await page.goto("/predict");
  await page.getByTestId("example-old").click();
  await page.route("**/api/predict/explain", (r) => r.abort());
  await page.getByTestId("btn-predict").click();
  await page.getByTestId("single-result").waitFor();
  await page.getByTestId("tab-explain").click();
  await expect(page.getByTestId("explain-panel").getByRole("alert")).toBeVisible();
  await expect(page.getByTestId("explain-chart")).toHaveCount(0);
});

for (const [name, vp, dark] of [["mobile", { width: 390, height: 844 }, false], ["dark", { width: 1280, height: 900 }, true]] as const) {
  test(`explain: ${name} layout has no horizontal overflow and stays readable`, async ({ page }) => {
    await page.setViewportSize(vp);
    await page.goto("/predict");
    if (dark) await page.getByTestId("theme-toggle").click();
    await page.getByTestId("example-old").click();
    await page.getByTestId("btn-predict").click();
    await page.getByTestId("tab-explain").click();
    await page.getByTestId("explain-panel").waitFor();
    await expect(page.getByTestId("explain-chart")).toBeVisible();
    const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(over).toBeLessThanOrEqual(1);
    if (dark) expect(await page.evaluate(() => document.documentElement.classList.contains("dark"))).toBe(true);
  });
}
