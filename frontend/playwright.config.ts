import { defineConfig } from "@playwright/test";

// Runs against the REAL backend (port 8765) and the production-built frontend (port 3000).
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000, // per test
  globalTimeout: 600_000, // whole run: 10 minutes
  expect: { timeout: 15_000 },
  workers: 1,
  reporter: [["list"]],
  // Firefox: Playwright's Firefox build does not start on the development machine (side-by-side/VC runtime error), so only Chromium is verified.
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
  use: { baseURL: "http://localhost:3000", locale: "he-IL", trace: "retain-on-failure" },
  webServer: [
    { command: ".venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8765", cwd: "..", url: "http://127.0.0.1:8765/api/health", reuseExistingServer: true, timeout: 120_000,
      env: { FRONTEND_ORIGINS: "http://localhost:3000,http://127.0.0.1:3000" } },
    { command: "npm run start -- -p 3000", url: "http://localhost:3000", reuseExistingServer: true, timeout: 120_000, env: { NEXT_PUBLIC_API_BASE_URL: "http://127.0.0.1:8765" } },
  ],
});
