import { defineConfig, devices } from "@playwright/test";

// The end-to-end test (e2e/site.spec.ts): the built site, served by `vite preview`, on a
// phone-sized Chromium in London's time zone. CI builds the site against a local database
// first (.github/workflows/ci.yml, "web").
export default defineConfig({
  testDir: "e2e",
  timeout: 180_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: true,
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    ...devices["Pixel 7"],
    baseURL: "http://127.0.0.1:4173/",
    locale: "en-GB",
    timezoneId: "Europe/London",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: {
    command: "npm run preview",
    url: "http://127.0.0.1:4173/",
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
