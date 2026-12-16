/** The whole site on a phone, against a local copy of the database holding the made-up data
 * in seed.sql: signing in with both factors, every page, and a lot from start to end. CI runs
 * it (.github/workflows/ci.yml, "web") and keeps the screenshots. */

import { expect, test, type Locator, type Page } from "@playwright/test";

import { freshCode, wrongCode } from "./totp";

// the member CI makes in its throwaway local database
const EMAIL = "member@example.com";
const PASSWORD = "made-up-password-for-a-local-test";

/** Console errors and uncaught exceptions: the test fails if there are any. */
function watch(page: Page): string[] {
  const problems: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(`console: ${message.text()}`);
  });
  page.on("pageerror", (error) => problems.push(`uncaught: ${error.message}`));
  return problems;
}

async function shot(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: `e2e-shots/${name}.png`, fullPage: true });
}

/** Nothing on the page is wider than the phone's screen. */
async function fits(page: Page): Promise<void> {
  const [content, screen] = await page.evaluate(() => [
    document.documentElement.scrollWidth,
    window.innerWidth,
  ]);
  expect(content, "the page scrolls sideways").toBeLessThanOrEqual(screen ?? 0);
}

async function open(page: Page, name: string): Promise<void> {
  await page
    .getByRole("navigation", { name: "Pages" })
    .getByRole("link", { name, exact: true })
    .click();
}

async function signIn(page: Page): Promise<void> {
  await expect(page.getByRole("heading", { name: "nvda-track" })).toBeVisible();
  await page.getByLabel("Email").fill(EMAIL);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
}

function field(form: Locator, label: string): Locator {
  return form.getByLabel(label, { exact: true });
}

test("a member signs in with both factors and uses every page", async ({ page }) => {
  const problems = watch(page);

  // --- the first sign-in: the password, then adding the authenticator ----------------------
  await page.goto("/");
  await shot(page, "1-sign-in");
  await signIn(page);
  await expect(page.getByRole("heading", { name: "Add a second step" })).toBeVisible();
  const qr = page.getByRole("img", { name: "QR code for your authenticator app" });
  await expect(qr).toBeVisible();
  const drawn = await qr.evaluate((img: HTMLImageElement) =>
    img.decode().then(
      () => img.naturalWidth > 0,
      () => false,
    ),
  );
  expect(drawn, "the QR code is an image that loads").toBe(true);
  await expect(page.getByRole("link", { name: "Open in your authenticator app" })).toHaveAttribute(
    "href",
    /^otpauth:\/\/totp\//,
  );
  const secret = (await page.getByTestId("totp-secret").innerText()).replace(/\s/g, "");
  expect(secret).toMatch(/^[A-Z2-7]{16,}$/);
  await shot(page, "2-second-step");
  const enrolled = await freshCode(secret);
  await page.getByLabel("Code").fill(enrolled.code);
  await page.getByRole("button", { name: "Turn it on" }).click();

  // --- the overview, before any lots ---------------------------------------------------------
  await expect(page.getByTestId("freshness")).toContainText(
    "Up to date with the close on Fri 11 Dec 2026.",
  );
  await expect(page.getByTestId("price")).toHaveText("$150.00");
  await expect(page.getByTestId("change")).toHaveText("-6.3% on the day");
  await expect(page.getByTestId("no-edge")).toContainText("No validated edge");
  await expect(page.getByTestId("price-chart").locator("canvas").first()).toBeVisible();
  await expect(page.getByText("No open lots.")).toBeVisible();
  await fits(page);
  await shot(page, "3-overview-no-lots");

  // --- adding a lot: mistakes are caught before anything is sent ----------------------------
  await open(page, "Lots");
  await expect(page.getByRole("heading", { name: "Your lots" })).toBeVisible();
  await expect(page.getByText("No lots yet.")).toBeVisible();
  await page.getByRole("button", { name: "Add a lot" }).click();
  const editor = page.getByTestId("editor");
  await expect(editor.getByRole("heading", { name: "Add a lot" })).toBeVisible();
  await field(editor, "Shares").fill("ten");
  await editor.getByRole("button", { name: "Save" }).click();
  await expect(editor).toContainText("Enter the date.");
  await expect(editor).toContainText("Enter the number of shares, more than 0.");
  await expect(editor).toContainText("Enter the price per share in dollars.");

  await field(editor, "Account").selectOption("isa");
  await field(editor, "Bought on").fill("2026-02-02");
  await field(editor, "Shares").fill("10");
  await field(editor, "Price per share (USD)").fill("$400");
  await field(editor, "Fees (GBP)").fill("5");
  await field(editor, "Stop loss (%)").fill("10");
  await field(editor, "Trailing stop (%)").fill("15");
  await field(editor, "Take profit (%)").fill("40");
  await field(editor, "Note").fill("Made up for the test");
  await shot(page, "4-add-a-lot");
  await editor.getByRole("button", { name: "Save" }).click();

  // 10 shares at $400 before the 4-for-1 split are 40 now; the latest close is $150, and the
  // pound was $1.25 throughout
  const lot = page.locator('section[data-testid^="lot-"]');
  await expect(lot).toHaveCount(1);
  const id = ((await lot.getAttribute("data-testid")) ?? "").slice("lot-".length);
  expect(id).toMatch(/^\d+$/);
  await expect(lot.getByRole("heading")).toHaveText(`Lot ${id} · ISA`);
  await expect(lot).toContainText("10 shares at $400.00 on 2 Feb 2026");
  await expect(lot).toContainText("40 shares at $100.00");
  await expect(lot).toContainText(
    "$4,000.00 · £3,205.00 ($1.2500 per £ (FRED, 2 Feb 2026), with £5.00 fees)",
  );
  await expect(lot).toContainText("$6,000.00 · £4,800.00 at the close on 11 Dec 2026");
  await expect(lot).toContainText(
    "+£1,595.00 (+49.8%) after fees and exchange rates · +$2,000.00 (+50.0%) on the price",
  );
  await expect(lot).toContainText("Made up for the test");

  // the rules, in today's shares: the stop loss at 90% of $100, the trailing stop at 85% of the
  // highest close since buying ($160 on 10 Dec), the take-profit at 140% of $100
  const stopLoss = lot.locator('tr[data-rule="stop_loss"]');
  await expect(stopLoss).toContainText("10% below your price");
  await expect(stopLoss).toContainText("$90.00");
  await expect(stopLoss).toContainText("40.0% below the close");
  const trailing = lot.locator('tr[data-rule="trailing_stop"]');
  await expect(trailing).toContainText("15% below $160.00, the highest close since you bought");
  await expect(trailing).toContainText("$136.00");
  await expect(trailing).toContainText("9.3% below the close");
  const takeProfit = lot.locator('tr[data-rule="take_profit"]');
  await expect(takeProfit).toContainText("40% above your price");
  await expect(takeProfit).toContainText("$140.00");
  await expect(takeProfit).toContainText("crossed");
  await expect(takeProfit).toHaveClass(/crossed/);
  await fits(page);
  await shot(page, "5-lots");

  // --- the overview with the lot ---------------------------------------------------------------
  await open(page, "Overview");
  await expect(page.getByTestId("position-value")).toHaveText("$6,000.00 · £4,800.00");
  await expect(page.getByTestId("position-gain")).toHaveText(
    "+£1,595.00 (+49.8%) after fees and exchange rates · +$2,000.00 (+50.0%) on the price",
  );
  await expect(page.getByText("1 open lot. Pounds at $1.2500 per £ (FRED, 4 Dec 2026).")).toBeVisible();
  const rules = page.getByTestId("nearest-rules").locator("li");
  await expect(rules).toHaveText([
    `Lot ${id} · Take profit 40% · $140.00 · crossed`,
    `Lot ${id} · Trailing stop 15% · $136.00 · 9.3% below the close`,
    `Lot ${id} · Stop loss 10% · $90.00 · 40.0% below the close`,
  ]);
  await expect(page.getByTestId("price-chart").locator("canvas").first()).toBeVisible();
  await fits(page);
  await shot(page, "6-overview");

  // --- risk --------------------------------------------------------------------------------------
  await open(page, "Risk");
  await expect(page.getByTestId("p-dd")).toHaveText("23%");
  await expect(page.getByTestId("p-dd-means")).toHaveText(
    "Made after the close on Fri 11 Dec 2026: the chance that, in the 13 weeks from the next " +
      "session's close, NVDA closes more than 20% below its highest close since then.",
  );
  await expect(page.getByTestId("y-dd")).toHaveText(
    "Since 1999, 31% of NVDA's weeks were followed by such a fall.",
  );
  await expect(page.getByTestId("y-up")).toHaveText(
    "Since 1999, NVDA beat T-bills over the next 13 weeks after 58% of weeks (1,442 weeks to 11 Sep 2026).",
  );
  await expect(page.getByText("Model y_dd-r97-abcdef123456, due for its yearly refit on 8 Jan 2027.")).toBeVisible();
  await expect(page.getByText("48% a year, from the last three months of daily moves")).toBeVisible();
  await expect(
    page.getByText("6.3% below $160.00, the highest close of the past year (10 Dec 2026)"),
  ).toBeVisible();
  await expect(page.getByTestId("forecast-chart").locator("canvas").first()).toBeVisible();
  await expect(
    page.getByText(
      "From the ledger, as recorded each week. The dotted line is how often such a fall followed " +
        "NVDA's weeks since 1999.",
      { exact: true },
    ),
  ).toBeVisible();
  await fits(page);
  await shot(page, "7-risk");

  // --- the record --------------------------------------------------------------------------------
  await open(page, "Record");
  await expect(page.getByTestId("integrity")).toHaveText("5 entries, each chained to the one before.");
  await expect(page.getByTestId("integrity")).toHaveClass("ok");
  // newest first: the week, its forecast, what followed it, and when it was recorded
  const weeks = page.getByTestId("ledger").locator("tbody tr");
  await expect(weeks).toHaveCount(5);
  const cells = (row: number) => weeks.nth(row).locator("td");
  const recorded = /^\d{1,2} [A-Z][a-z]{2} \d{4}, \d\d:\d\d$/;
  await expect(cells(0)).toHaveText(["Fri 11 Dec 2026", "23%", "not known yet", recorded]);
  await expect(cells(1)).toHaveText(["Fri 4 Dec 2026", "21%", "not known yet", recorded]);
  await expect(cells(2)).toHaveText(["Fri 27 Nov 2026", "19%", "not known yet", recorded]);
  await expect(cells(3)).toHaveText(["Fri 4 Sep 2026", "20%", "no such fall", recorded]);
  await expect(cells(4)).toHaveText(["Fri 7 Aug 2026", "22%", "a fall of over 20%", recorded]);
  await expect(page.getByTestId("outcomes")).toHaveText(
    "Of 2 forecasts whose 13 weeks are over, 1 was followed by a fall of more than 20%. On " +
      "average they had put the chance of such a fall at 21%. It takes years of these to judge " +
      "the model.",
  );
  const alerts = page.getByTestId("alerts").locator("li");
  await expect(alerts).toHaveCount(2);
  await expect(alerts.first()).toContainText("not delivered to your phone");
  await expect(alerts.first()).toContainText("NVDA, the week to Fri 11 Dec 2026.");
  await expect(alerts.last()).not.toContainText("not delivered");
  await fits(page);
  await shot(page, "8-record");

  // --- selling the lot, taking the sale back, then deleting it --------------------------------
  await open(page, "Lots");
  await lot.getByRole("button", { name: "Sold…" }).click();
  await expect(editor.getByRole("heading", { name: `Lot ${id} sold` })).toBeVisible();
  await field(editor, "Sold on").fill("2026-12-10");
  await field(editor, "Price per share (USD)").fill("160");
  await editor.getByRole("button", { name: "Save" }).click();
  // 40 shares at $160 (the day's price, after the split), at FRED's latest rate by then
  await expect(page.getByRole("heading", { name: "Sold", exact: true })).toBeVisible();
  await expect(lot).toContainText(
    "at $160.00 a share on 10 Dec 2026: $6,400.00 · £5,120.00 ($1.2500 per £ (FRED, 4 Dec 2026), less £0.00 fees)",
  );
  await expect(lot).toContainText(
    "+£1,915.00 (+59.8%) after fees and exchange rates · +$2,400.00 (+60.0%) on the price",
  );
  await expect(lot.locator("table.rules")).toHaveCount(0);
  await shot(page, "9-sold");

  page.once("dialog", (dialog) => void dialog.accept());
  await lot.getByRole("button", { name: "Not sold" }).click();
  await expect(page.getByRole("heading", { name: "Sold", exact: true })).toHaveCount(0);
  await expect(lot.locator('tr[data-rule="take_profit"]')).toContainText("crossed");

  page.once("dialog", (dialog) => void dialog.accept());
  await lot.getByRole("button", { name: "Delete" }).click();
  await expect(lot).toHaveCount(0);
  await expect(page.getByText("No lots yet.")).toBeVisible();

  // --- signing out, and in again with a code -------------------------------------------------
  await open(page, "About");
  await expect(page.getByRole("heading", { name: "About" })).toBeVisible();
  await fits(page);
  await shot(page, "10-about");
  await page.getByRole("button", { name: "Sign out" }).click();
  await signIn(page);
  await expect(page.getByRole("heading", { name: "Your code" })).toBeVisible();

  // a wrong code is refused: the browser logs the refusal, which isn't a problem with the site
  const before = problems.length;
  await page.getByLabel("Code").fill(await wrongCode(secret));
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByRole("alert")).toHaveText(
    "That code didn't work. Check the time on your phone and try the next one.",
  );
  const refused = problems.splice(before);
  expect(refused.every((p) => /status of 422/.test(p)), refused.join("\n")).toBe(true);
  await shot(page, "11-wrong-code");

  // the code from the next window: Supabase may refuse one it has taken before
  const again = await freshCode(secret, enrolled.window);
  await page.getByLabel("Code").fill(again.code);
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByTestId("freshness")).toBeVisible();
  await expect(page.getByText("No open lots.")).toBeVisible();

  expect(problems, problems.join("\n")).toEqual([]);
});

test("someone without an account gets no further than the sign-in", async ({ page }) => {
  const problems = watch(page);
  await page.goto("/");
  await page.getByLabel("Email").fill("someone@example.com");
  await page.getByLabel("Password").fill("not-their-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toHaveText("That email and password don't match.");
  await expect(page.getByRole("navigation", { name: "Pages" })).toHaveCount(0);
  const refused = problems.splice(0);
  expect(refused.every((p) => /status of 400/.test(p)), refused.join("\n")).toBe(true);
});
