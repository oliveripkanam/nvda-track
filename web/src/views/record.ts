/** The record: every weekly forecast in the ledger, whether the ledger is intact, and every
 * alert. */

import { ANCHOR_URL } from "../config";
import { h } from "../dom";
import { formatDay, formatMoment, formatPct } from "../format";
import { integrity, parseAnchor, type Anchor } from "../integrity";
import { card, muted, type Context, type View } from "./common";
import { alertItem } from "./overview";

async function fetchAnchor(): Promise<Anchor | "unreachable"> {
  if (ANCHOR_URL === null) return "unreachable";
  try {
    const response = await fetch(ANCHOR_URL, {
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
    if (!response.ok) return "unreachable";
    return parseAnchor(await response.json()) ?? "unreachable";
  } catch {
    return "unreachable";
  }
}

export function record(ctx: Context): View {
  const { snapshot: s } = ctx;
  const hashes = new Map(s.ledger.map((e) => [e.id, e.hash]));
  const verdict = h("p", { "data-testid": "integrity" });
  const show = (anchor: Anchor | "unreachable" | null, pending = false) => {
    const result = integrity(s.check, anchor, (id) => hashes.get(id));
    verdict.className = result.ok ? "ok" : "problem";
    verdict.textContent = pending ? `${result.text} Comparing it with the public anchor…` : result.text;
  };
  show(null, ANCHOR_URL !== null);
  if (ANCHOR_URL !== null) void fetchAnchor().then((anchor) => show(anchor));

  const weeks = s.ledger.filter((e) => e.config === "no-edge").reverse();
  const element = h(
    "div",
    { class: "stack" },
    h("h1", {}, "Record"),
    card(
      "The ledger",
      verdict,
      muted(
        "Each week's forecast goes into an append-only table, chained to the one before by its ",
        "hash, the moment it is made. Every run of the daily job checks the chain, and each time it ",
        "grows the job publishes its length and last hash on the repository's ledger branch, so no ",
        "forecast can be changed or removed later without it showing.",
      ),
    ),
    card(
      "Weekly forecasts",
      weeks.length === 0
        ? muted("None yet: the first is made after the first full week.")
        : h(
            "table",
            { class: "ledger", "data-testid": "ledger" },
            h(
              "thead",
              {},
              h("tr", {}, h("th", {}, "Week to"), h("th", {}, "Chance of a big fall"), h("th", {}, "Recorded")),
            ),
            h(
              "tbody",
              {},
              weeks.map((e) =>
                h(
                  "tr",
                  {},
                  h("td", {}, formatDay(e.decidedOn, true)),
                  h("td", {}, e.pDd === null ? "—" : formatPct(e.pDd, 0)),
                  h("td", {}, formatMoment(e.recordedAt)),
                ),
              ),
            ),
          ),
      muted(
        "Each forecast is scored once its 13 weeks have passed, and the scores will appear here as ",
        "they come in.",
      ),
    ),
    card(
      "Alerts",
      s.alerts.length === 0
        ? muted("None yet.")
        : h("ul", { class: "alerts", "data-testid": "alerts" }, s.alerts.map(alertItem)),
      muted("The latest 100, newest first."),
    ),
  );
  return { element };
}
