/** How the site works, how it was tested, where the data come from, and your account. */

import { DOCS_URL } from "../config";
import { db } from "../db";
import { external, h, type Child } from "../dom";
import { card, muted, type Context, type View } from "./common";

function doc(path: string, label: string): Child {
  return DOCS_URL === null ? label : external(`${DOCS_URL}${path}`, label);
}

export function about(ctx: Context): View {
  const problem = h("p", { class: "problem", role: "alert" });
  const signOut: HTMLButtonElement = h(
    "button",
    {
      type: "button",
      class: "secondary",
      onclick: async () => {
        signOut.disabled = true;
        problem.textContent = "";
        const { error } = await db().auth.signOut();
        if (error) {
          // still signed in: the server couldn't be told, and the session stands
          problem.textContent = `Couldn't sign out: ${error.message}`;
          signOut.disabled = false;
          return;
        }
        window.location.hash = "#/";
        window.location.reload();
      },
    },
    "Sign out",
  );
  const element = h(
    "div",
    { class: "stack" },
    h("h1", {}, "About"),
    card(
      "What this site does",
      h(
        "p",
        {},
        "It tracks NVIDIA's shares (NVDA) for one person. Each evening a job on GitHub's servers ",
        "checks the day's close against two sources, checks the rules you set on each lot, and ",
        "sends you an alert when one is crossed. Once a week it records a forecast of the chance of ",
        "a big fall in a ledger that can't be quietly rewritten.",
      ),
      h("p", {}, h("strong", {}, "Not financial advice. "), "Its forecasts can be wrong, and past results don't predict future returns."),
    ),
    card(
      "How it was tested",
      h(
        "p",
        {},
        "Before any model was fitted, the models, the tests and what would count as a pass were ",
        "written down and timestamped (",
        doc("docs/PREREGISTRATION.md", "pre-registration"),
        "). The models were then fitted on data up to 2021 and tested once on data they had never ",
        "seen: 49 US industries after 2021, and Europe, Japan and Asia Pacific (",
        doc("docs/holdout.md", "holdout results"),
        ").",
      ),
      h(
        "p",
        {},
        "No rule for when to buy or sell beat simply holding, so the site makes no buy or sell ",
        "calls. One forecast passed: the chance of a fall of more than 20% from the peak within 13 ",
        "weeks, which the Risk page shows. NVDA alone has too short a history to test a model on, so ",
        "every test used the other markets.",
      ),
    ),
    card(
      "Data",
      h(
        "p",
        {},
        "Prices from Tiingo, Yahoo Finance and Alpaca, published only when two of them agree within ",
        "0.5%. Exchange rates from FRED, T-bill returns from Kenneth French's data library. The ",
        "price data are licensed for personal use, which is why only you can sign in.",
      ),
      muted(
        "This product uses the FRED® API but is not endorsed or certified by the Federal Reserve ",
        "Bank of St. Louis.",
      ),
      muted(
        "Charts by TradingView Lightweight Charts™, Copyright © 2025 TradingView, Inc. ",
        external("https://www.tradingview.com/", "tradingview.com"),
      ),
      DOCS_URL === null ? null : h("p", {}, "The code: ", doc("README.md", "README"), "."),
    ),
    card(
      "Your account",
      h("p", {}, "You sign in with your password and a code from your authenticator app."),
      muted(`Data loaded ${ctx.now.toLocaleString("en-GB")}.`),
      signOut,
      problem,
    ),
  );
  return { element };
}
