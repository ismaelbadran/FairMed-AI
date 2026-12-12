import AxeBuilder from "@axe-core/playwright";
import { test } from "@playwright/test";
const PAGES = ["/", "/dataset", "/models", "/fairness", "/experiments", "/about"];
test("contrast dump", async ({ page }) => {
  test.setTimeout(240000);
  const seen = new Set<string>();
  for (const scheme of ["light", "dark"]) {
    for (const p of PAGES) {
      await page.addInitScript((s) => localStorage.setItem("theme", s), scheme);
      await page.emulateMedia({ colorScheme: scheme as "light" | "dark" });
      await page.goto(p); await page.waitForTimeout(3500);
      const r = await new AxeBuilder({ page }).withTags(["wcag2aa"]).analyze();
      for (const v of r.violations) for (const n of v.nodes) {
        const d = (n.any[0]?.data ?? {}) as Record<string, unknown>;
        const k = `${scheme} ${p} ${v.id} fg=${d.fgColor} bg=${d.bgColor} ratio=${d.contrastRatio} size=${d.fontSize} :: ${n.html.slice(0, 110)}`;
        if (!seen.has(k)) { seen.add(k); }
      }
    }
  }
  console.log("DUMP\n" + [...seen].slice(0, 60).join("\n"));
});
