import { expect, test } from "@playwright/test";

// Lecturer-update (docs/DECISIONS.md D-48..D-50): requirements, weight table and the final model are visible; prediction works with the final model.
test("models: requirements tab states Accuracy >=85% and shows every Class Weighting ratio", async ({ page }) => {
  await page.goto("/models");
  await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
  await page.getByTestId("tab-final").click();
  await expect(page.getByTestId("final-tab")).toBeVisible();
  await expect(page.getByTestId("final-requirements")).toContainText("Accuracy ≥ 85%");
  await expect(page.getByTestId("final-requirements")).toContainText("דרישת המרצה");
  const grid = page.getByTestId("final-cw-grid");
  for (const w of ["1:1", "1:2", "1:5", "1:10", "1:15", "1:20", "Balanced"]) await expect(grid).toContainText(w);
  for (const k of ["oversampling", "smotenc"]) {
    const t = page.getByTestId(`final-ratio-${k}`);
    for (const r of ["0.1", "0.25", "0.5", "0.75", "1"]) await expect(t).toContainText(r);
  }
  await expect(page.getByTestId("final-assess-final")).toContainText("85.4%");
  await expect(page.getByTestId("final-assess-final")).toContainText("2.9 נק׳");
  await expect(page.getByTestId("final-appendix-note")).toContainText("נספח מחקרי");
  await expect(page.getByTestId("final-tab")).toContainText("אין לו סט בדיקה בלתי תלוי");
  await expect(page.getByTestId("final-tab")).toContainText("הוגנות גיל לא מושגת");
});

test("predict: the supplementary model is NOT offered in the model picker (first study stays official)", async ({ page }) => {
  await page.goto("/predict");
  await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
  await expect(page.getByTestId("model-select").locator("option")).toHaveCount(5);
  await expect(page.getByTestId("model-select")).toHaveValue("threshold");
});
