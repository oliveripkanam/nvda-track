/** The risk: the validated drawdown forecast, how often things happened, and risk now. */

import { forecastChart } from "../chart";
import { DOCS_URL } from "../config";
import { external, h } from "../dom";
import { formatDay, formatPct, formatUsd } from "../format";
import { card, muted, pairs, NOT_A_SIGNAL, type Context, type View } from "./common";

export function risk(ctx: Context): View {
  const { snapshot: s } = ctx;
  const status = s.status;
  const forecast = status?.forecast ?? null;
  const frequencies = status?.frequencies ?? null;
  const now = status?.risk ?? null;
  const since = frequencies === null ? null : frequencies.first.slice(0, 4);
  const element = h("div", { class: "stack" }, h("h1", {}, "Risk"));

  element.append(
    card(
      "Chance of a big fall",
      forecast === null
        ? muted("No forecast yet: the daily job makes one after each week's last close.")
        : [
            h("p", { class: "big", "data-testid": "p-dd" }, formatPct(forecast.pDd, 0)),
            h(
              "p",
              { "data-testid": "p-dd-means" },
              `Made after the close on ${formatDay(forecast.decidedOn, true)}: the chance that, `,
              "in the 13 weeks from the next session's close, NVDA closes more than 20% below its ",
              "highest close since then.",
            ),
            frequencies === null
              ? null
              : h(
                  "p",
                  { "data-testid": "y-dd" },
                  `Since ${since}, ${formatPct(frequencies.yDd, 0)} of NVDA's weeks were followed `,
                  "by such a fall.",
                ),
            muted(
              "In development its probabilities matched how often such falls happened, and on data ",
              "it had never seen (49 US industries after 2021, and Europe, Japan and Asia Pacific) it ",
              "beat the base rate. It was never tested on NVDA alone, whose own history is too short ",
              `to test it. Model ${forecast.modelVersion}`,
              forecast.validUntil === null
                ? "."
                : `, due for its yearly refit on ${formatDay(forecast.validUntil)}.`,
            ),
          ],
    ),
  );

  element.append(
    card(
      "Beating T-bills over 13 weeks",
      h("p", {}, h("strong", {}, "No validated skill. "), "No model could forecast this better than history."),
      frequencies === null
        ? null
        : h(
            "p",
            { "data-testid": "y-up" },
            `Since ${since}, NVDA beat T-bills over the next 13 weeks after `,
            `${formatPct(frequencies.yUp, 0)} of weeks (${frequencies.weeks.toLocaleString("en-GB")} weeks `,
            `to ${formatDay(frequencies.last)}).`,
          ),
    ),
  );

  element.append(
    card(
      "Risk now",
      now === null
        ? muted("Needs three months of closes.")
        : pairs([
            [
              "Volatility",
              now.volatility === null
                ? "not known"
                : `${formatPct(now.volatility, 0)} a year, from the last three months of daily moves`,
            ],
            [
              "From the year's high",
              now.fromHigh === null || now.highUsd === null || now.highOn === null
                ? "not known"
                : `${formatPct(Math.abs(now.fromHigh))} below ${formatUsd(now.highUsd)}, the highest close ` +
                  `of the past year (${formatDay(now.highOn)})`,
            ],
            ["As of", `the close on ${formatDay(now.session, true)}`],
          ]),
    ),
  );

  let dispose: (() => void) | undefined;
  const weekly = s.ledger
    .filter((e) => e.config === "no-edge" && e.pDd !== null)
    .map((e) => ({ session: e.decidedOn, value: e.pDd ?? 0 }));
  if (weekly.length > 1) {
    const base = frequencies === null ? null : { rate: frequencies.yDd, title: `since ${since}` };
    const chart = forecastChart(weekly, base);
    dispose = chart.dispose;
    element.append(
      card(
        "Each week's forecast",
        chart.element,
        muted(
          "From the ledger, as recorded each week.",
          base === null
            ? null
            : ` The dotted line is how often such a fall followed NVDA's weeks since ${since}.`,
        ),
      ),
    );
  }

  element.append(
    card(
      null,
      h("p", {}, NOT_A_SIGNAL),
      DOCS_URL === null
        ? null
        : h(
            "p",
            {},
            "The tests: ",
            external(`${DOCS_URL}docs/holdout.md`, "holdout results"),
            ", ",
            external(`${DOCS_URL}docs/PREREGISTRATION.md`, "pre-registration"),
            ".",
          ),
    ),
  );
  return dispose === undefined ? { element } : { element, dispose };
}
