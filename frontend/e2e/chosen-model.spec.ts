import { expect, test } from "@playwright/test";

const API = process.env.PW_API ?? "http://127.0.0.1:8765";

test("overview shows the chosen model's verified Test numbers and the transparency note", async ({ page }) => {
  await page.goto("/");
  const h = page.getByTestId("chosen-headline");
  await expect(h).toBeVisible();
  await expect(h).toContainText("86.2%");
  await expect(h).toContainText("70.0%");
  await expect(h).toContainText("5.2 נק׳");
  await expect(h).toContainText("0.95");
  await expect(h).toContainText("80.7 נק׳");
  await expect(h).toContainText("אינו מודל הוגן לחלוטין");
});

test("models tab: requirements incl. Disparate Impact >= 0.8, Validation vs Test, confusion matrix, threshold table and honesty notes", async ({ page, request }) => {
  await page.goto("/models");
  await page.getByTestId("tab-final").click();
  const sec = page.getByTestId("chosen-section");
  await expect(sec).toBeVisible();
  await expect(page.getByTestId("chosen-requirements")).toContainText("Disparate Impact לפי מגדר ≥ 0.8");
  await expect(page.getByTestId("chosen-requirements")).toContainText("לפני כל הניסויים");
  await expect(page.getByTestId("chosen-assess-test")).toContainText("86.2%");
  await expect(page.getByTestId("chosen-assess-test")).toContainText("5.2 נק׳");
  await expect(page.getByTestId("chosen-assess-validation")).toContainText("85.9%");
  await expect(page.getByTestId("chosen-threshold-table").locator("tbody tr")).toHaveCount(20);
  await expect(page.getByTestId("chosen-threshold-selected")).toContainText("0.525");
  await expect(sec).toContainText("35");        // TP
  await expect(page.getByTestId("chosen-timeline")).toContainText("שלושה שלבים");
  await expect(page.getByTestId("chosen-timeline")).toContainText("אין הערכת בדיקה עצמאית");
  const j = await (await request.get(`${API}/api/chosen/summary`)).json();
  expect(j.test.tp).toBe(35); expect(j.test.fp).toBe(126); expect(j.threshold).toBe(0.525);
});

test("predict: the default model uses the single threshold 0.525 and the explanation matches it", async ({ page }) => {
  await page.goto("/predict");
  await expect(page.getByTestId("model-select")).toHaveValue("chosen");
  await page.getByTestId("example-old").click();
  await page.getByTestId("btn-predict").click();
  await expect(page.getByTestId("result-threshold")).toHaveText("0.5250");
  await page.getByTestId("tab-explain").click();
  await expect(page.getByTestId("explain-panel")).toBeVisible();
  await expect(page.getByTestId("explain-model-chosen")).toHaveAttribute("aria-pressed", "true");
});
