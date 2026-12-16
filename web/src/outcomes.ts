/** What followed the weekly forecasts, for the record. The daily job works out each one once
 * its 13 weeks are over (research/nvtrack/live/risk.py, ``outcomes``). */

import type { LedgerEntry, Outcome } from "./db";
import { formatPct } from "./format";
import type { Day } from "./market";

/** What followed a forecast, for its row of the table. */
export function followed(outcome: Outcome | undefined): string {
  if (outcome === undefined) return "not known yet";
  return outcome.fell ? "a fall of over 20%" : "no such fall";
}

/** How the forecasts whose 13 weeks are over compare with what followed them, or null while
 * there are none. */
export function scored(weeks: readonly LedgerEntry[], outcomes: ReadonlyMap<Day, Outcome>): string | null {
  const known = weeks.flatMap((e) => {
    const outcome = outcomes.get(e.decidedOn);
    return outcome === undefined || e.pDd === null ? [] : [{ p: e.pDd, fell: outcome.fell }];
  });
  const n = known.length;
  if (n === 0) return null;
  const fell = known.filter((k) => k.fell).length;
  const mean = formatPct(known.reduce((sum, k) => sum + k.p, 0) / n, 0);
  const verdict =
    n === 1
      ? `One forecast's 13 weeks are over, and it ${fell === 1 ? "was" : "wasn't"} followed by a fall ` +
        `of more than 20%. It had put the chance of such a fall at ${mean}.`
      : `Of ${n} forecasts whose 13 weeks are over, ${fell} ${fell === 1 ? "was" : "were"} followed by a ` +
        `fall of more than 20%. On average they had put the chance of such a fall at ${mean}.`;
  return `${verdict} It takes years of these to judge the model.`;
}
