import { expect, test, type Page } from "@playwright/test";

// Ethics audit: the required disclosures must be visible on the relevant screens.
const EVERY = [
  [/פרויקט אקדמי/, "academic prototype"],
  [/לא כלי רפואי מאומת/, "not a medical tool"],
  [/אינם הסתברויות רפואיות/, "scores are not medical probabilities"],
  [/אינם נשמרים/, "no personal data stored"],
] as const;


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

const PER_PAGE: Record<string, (readonly [RegExp, string])[]> = {
  "/": [[/לא שימר|לא נשמר/, "improvement not preserved on Test"], [/אינו מודל הוגן לחלוטין|אין לתאר אותו כמודל "הוגן"|לא כמודל הוגן/, "selected model not fully fair"]],
  "/predict": [[/אינו אבחנה|אינה אבחנה|לא אבחנה/, "not a diagnosis"], [/תוצאה שלילית אינה|אין בכך הבטחה|אינה מעידה/, "negative result is not proof of health"], [/אין המלצת טיפול|אין בהם המלצת טיפול/, "no treatment recommendation"]],
  "/dataset": [[/אינה הוכחה לאפליה|אינו הוכחה להטיה|אינו הוכחה לאפליה|אינו הוכחה/, "imbalance/gap is not discrimination proof"], [/לא מספיק|אין להסיק מסקנות/, "insufficient groups flagged"]],
  "/models": [[/לא שימר|לא נשמר/, "improvement not preserved"], [/לא כמודל הוגן לחלוטין|אינו מודל הוגן לחלוטין/, "not fully fair"]],
  "/fairness": [[/אינה הוכחה לאפליה|אינו הוכחה לאפליה|אינם ראיה לאפליה/, "gap is not proof of discrimination"], [/לא נשמר|לא שימר/, "improvement not preserved on Test"], [/קבוצות קטנות|אין להסיק מסקנות|לא אמינ/, "small groups caveat"], [/לא עומד/, "requirements not met shown"]],
  "/experiments": [[/Validation בלבד/, "Validation only"], [/אינו משנה את המודל שנבחר/, "lab does not change the selected model"], [/סט הבדיקה אינו נגיש|ה־Test/, "Test not used"]],
  "/about": [[/Privacy/, "privacy value"], [/אינו מודל הוגן לחלוטין|לא עמד|אינו עומד|לא הושגה/, "unmet fairness stated"], [/אינה הוכחה לאפליה|אינו הוכחה לאפליה|אינם ראיה/, "gap is not discrimination"]],
};

for (const [path, extra] of Object.entries(PER_PAGE)) {
  test(`ethics statements on ${path}`, async ({ page }) => {
    await page.goto(path);
    await expect(page.getByTestId("backend-status")).toHaveAttribute("data-state", "up");
    await page.waitForTimeout(3000);
    if (path === "/predict") { await page.getByTestId("example-old").click(); await page.getByTestId("btn-predict").click(); await page.getByTestId("single-result").waitFor(); }
    const text = await allTabsText(page);
    for (const [re, what] of [...EVERY, ...extra]) expect(text, `${path}: missing "${what}"`).toMatch(re);
  });
}

test("fairness: Test view still states the Test gap and keeps Validation/Test separated", async ({ page }) => {
  await page.goto("/fairness");
  await page.getByTestId("split-test").click();
  await page.waitForTimeout(1500);
  const t = await page.locator("body").innerText();
  expect(t).toContain("50.7");
  expect(t).toMatch(/Test/);
});
