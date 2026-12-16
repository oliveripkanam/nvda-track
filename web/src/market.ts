/**
 * The arithmetic behind every number on the site.
 *
 * Closes are kept as traded that day, and a split's ratio is the shares after it per share
 * before. Your lots keep their shares and prices as you bought them. The rules mirror the
 * daily job's (research/nvtrack/live/rules.py), and tests/fixtures/rules.json holds cases that
 * both sides check, so the site and your alerts can't disagree.
 */

export type Day = string; // YYYY-MM-DD

export interface Price {
  readonly session: Day;
  readonly close: number; // USD, as traded that day
  readonly usdPerGbp: number | null; // FRED's DEXUSUK: dollars per pound, noon in New York
}

export interface Split {
  readonly exDate: Day;
  readonly ratio: number; // shares after the split per share before
}

export const ACCOUNTS = { taxable: "Taxable", isa: "ISA", pension: "Pension" } as const;
export type Account = keyof typeof ACCOUNTS;

export interface Lot {
  readonly id: number;
  readonly account: Account;
  readonly boughtOn: Day;
  readonly shares: number; // as bought
  readonly priceUsd: number; // per share as bought
  readonly feesGbp: number;
  readonly usdPerGbp: number | null; // the rate you got; without it, FRED's for that day
  readonly stopLossPct: number | null;
  readonly trailingStopPct: number | null;
  readonly takeProfitPct: number | null;
  readonly soldOn: Day | null;
  readonly soldPriceUsd: number | null; // per share, as traded the day you sold
  readonly soldFeesGbp: number;
  readonly soldUsdPerGbp: number | null;
  readonly note: string;
}

export interface Point {
  readonly session: Day;
  readonly value: number;
}

// --- splits --------------------------------------------------------------------------------

/** The product of the ratios of the splits after ``day``. ``splits`` are in ex-date order,
 * and the product runs from the last split back, as the daily job's does. */
export function splitsAfter(splits: readonly Split[], day: Day): number {
  let product = 1;
  for (let i = splits.length - 1; i >= 0; i--) {
    const split = splits[i]!;
    if (split.exDate <= day) break;
    product *= split.ratio;
  }
  return product;
}

/** Each close in today's shares: divided by the ratios of the splits after its session. */
export function adjustedCloses(prices: readonly Price[], splits: readonly Split[]): Point[] {
  return prices.map((p) => ({ session: p.session, value: p.close / splitsAfter(splits, p.session) }));
}

/** How many shares each share bought on ``boughtOn`` had become by ``day``. */
export function splitFactor(splits: readonly Split[], boughtOn: Day, day: Day): number {
  return splitsAfter(splits, boughtOn) / splitsAfter(splits, day);
}

/** The pound's rate on ``day``: FRED's latest on or before it. */
export function rateOn(prices: readonly Price[], day: Day): { rate: number; session: Day } | null {
  for (let i = prices.length - 1; i >= 0; i--) {
    const p = prices[i]!;
    if (p.session <= day && p.usdPerGbp !== null) return { rate: p.usdPerGbp, session: p.session };
  }
  return null;
}

// --- your rules ----------------------------------------------------------------------------

export const RULES = {
  stop_loss: "Stop loss",
  trailing_stop: "Trailing stop",
  take_profit: "Take profit",
} as const;
export type RuleName = keyof typeof RULES;

export interface RuleState {
  readonly rule: RuleName;
  readonly pct: number;
  readonly reference: number; // per share as bought: your price, or the trailing stop's peak
  readonly level: number; // per share as bought
  readonly holds: boolean; // the latest close is at the level or past it
}

export interface LotState {
  readonly session: Day; // the latest close
  readonly close: number; // as traded
  readonly factor: number; // the shares each share you bought has become
  readonly value: number; // per share as bought: the close times the factor
  readonly peak: number; // the highest value since you bought, or your price if higher
  readonly rules: readonly RuleState[];
}

/** Your rules on a lot at the latest close, as the daily job checks them: on closing prices,
 * from the day you bought (that day's close included). Null before the first close. */
export function lotState(lot: Lot, prices: readonly Price[], splits: readonly Split[]): LotState | null {
  const bought = splitsAfter(splits, lot.boughtOn);
  let highest = -Infinity;
  let last: { session: Day; close: number; factor: number; value: number } | null = null;
  for (const p of prices) {
    if (p.session < lot.boughtOn) continue;
    const factor = bought / splitsAfter(splits, p.session);
    const value = p.close * factor;
    highest = Math.max(highest, value);
    last = { session: p.session, close: p.close, factor, value };
  }
  if (last === null) return null;
  const peak = Math.max(highest, lot.priceUsd);
  const rules: RuleState[] = [];
  if (lot.stopLossPct !== null) {
    const level = lot.priceUsd * (1 - lot.stopLossPct / 100);
    rules.push({
      rule: "stop_loss",
      pct: lot.stopLossPct,
      reference: lot.priceUsd,
      level,
      holds: last.value <= level,
    });
  }
  if (lot.trailingStopPct !== null) {
    const level = peak * (1 - lot.trailingStopPct / 100);
    rules.push({
      rule: "trailing_stop",
      pct: lot.trailingStopPct,
      reference: peak,
      level,
      holds: last.value <= level,
    });
  }
  if (lot.takeProfitPct !== null) {
    const level = lot.priceUsd * (1 + lot.takeProfitPct / 100);
    rules.push({
      rule: "take_profit",
      pct: lot.takeProfitPct,
      reference: lot.priceUsd,
      level,
      holds: last.value >= level,
    });
  }
  return { ...last, peak, rules };
}

// --- money ---------------------------------------------------------------------------------

export interface Rate {
  readonly rate: number; // dollars per pound
  readonly source: "yours" | "fred";
  readonly session: Day | null; // FRED's day; null for your own rate
}

export interface LotMoney {
  readonly session: Day; // the close it is valued at, or the day you sold
  readonly sharesNow: number; // in today's shares (at the sale, for a sold lot)
  readonly costUsd: number;
  readonly buyRate: Rate | null;
  readonly costGbp: number | null; // at the buy rate, plus the fees
  readonly valueUsd: number; // what it is worth at the close, or what the sale brought in
  readonly valueRate: Rate | null;
  readonly valueGbp: number | null; // at the latest rate, or the sale's, less the sale's fees
  readonly gainUsd: number; // on the price alone
  readonly gainGbp: number | null; // after fees and the pound's moves
}

function rate(own: number | null, prices: readonly Price[], day: Day): Rate | null {
  if (own !== null) return { rate: own, source: "yours", session: null };
  const fred = rateOn(prices, day);
  return fred === null ? null : { rate: fred.rate, source: "fred", session: fred.session };
}

/** What a lot cost and is worth, in dollars and pounds. Null for an open lot before its
 * first close. */
export function lotMoney(lot: Lot, prices: readonly Price[], splits: readonly Split[]): LotMoney | null {
  const costUsd = lot.shares * lot.priceUsd;
  const buyRate = rate(lot.usdPerGbp, prices, lot.boughtOn);
  const costGbp = buyRate === null ? null : costUsd / buyRate.rate + lot.feesGbp;
  let session: Day;
  let factor: number;
  let valueUsd: number;
  let valueRate: Rate | null;
  let valueGbp: number | null;
  if (lot.soldOn !== null && lot.soldPriceUsd !== null) {
    session = lot.soldOn;
    factor = splitFactor(splits, lot.boughtOn, lot.soldOn);
    valueUsd = lot.shares * factor * lot.soldPriceUsd;
    valueRate = rate(lot.soldUsdPerGbp, prices, lot.soldOn);
    valueGbp = valueRate === null ? null : valueUsd / valueRate.rate - lot.soldFeesGbp;
  } else {
    const latest = prices.at(-1);
    if (latest === undefined || latest.session < lot.boughtOn) return null;
    session = latest.session;
    factor = splitFactor(splits, lot.boughtOn, latest.session);
    valueUsd = lot.shares * factor * latest.close;
    valueRate = rate(null, prices, latest.session);
    valueGbp = valueRate === null ? null : valueUsd / valueRate.rate;
  }
  return {
    session,
    sharesNow: lot.shares * factor,
    costUsd,
    buyRate,
    costGbp,
    valueUsd,
    valueRate,
    valueGbp,
    gainUsd: valueUsd - costUsd,
    gainGbp: valueGbp === null || costGbp === null ? null : valueGbp - costGbp,
  };
}

export interface Totals {
  readonly lots: number;
  readonly costUsd: number;
  readonly valueUsd: number;
  readonly gainUsd: number;
  readonly costGbp: number | null; // null unless every lot has a pound rate
  readonly valueGbp: number | null;
  readonly gainGbp: number | null;
}

export function totals(money: readonly LotMoney[]): Totals {
  let costUsd = 0;
  let valueUsd = 0;
  let costGbp: number | null = 0;
  let valueGbp: number | null = 0;
  for (const m of money) {
    costUsd += m.costUsd;
    valueUsd += m.valueUsd;
    costGbp = costGbp === null || m.costGbp === null ? null : costGbp + m.costGbp;
    valueGbp = valueGbp === null || m.valueGbp === null ? null : valueGbp + m.valueGbp;
  }
  return {
    lots: money.length,
    costUsd,
    valueUsd,
    gainUsd: valueUsd - costUsd,
    costGbp,
    valueGbp,
    gainGbp: costGbp === null || valueGbp === null ? null : valueGbp - costGbp,
  };
}

// --- dates ---------------------------------------------------------------------------------

const DAY = /^(\d{4})-(\d{2})-(\d{2})$/;

/** Whether ``text`` is a real calendar day written YYYY-MM-DD. */
export function isDay(text: string): boolean {
  const match = DAY.exec(text);
  if (match === null) return false;
  const [y, m, d] = [Number(match[1]), Number(match[2]), Number(match[3])];
  const date = new Date(Date.UTC(y, m - 1, d));
  return date.getUTCFullYear() === y && date.getUTCMonth() === m - 1 && date.getUTCDate() === d;
}

/** ``day`` moved back by whole months, kept within the month (31 Mar less a month is 28 or
 * 29 Feb). */
export function monthsBefore(day: Day, months: number): Day {
  const [y, m, d] = day.split("-").map(Number) as [number, number, number];
  const index = y * 12 + (m - 1) - months;
  const year = Math.floor(index / 12);
  const month = index - year * 12; // 0-11
  const last = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${String(year).padStart(4, "0")}-${pad(month + 1)}-${pad(Math.min(d, last))}`;
}

/** The first session on or after ``day``, or null. ``sessions`` are in order. */
export function sessionOnOrAfter(sessions: readonly Day[], day: Day): Day | null {
  let lo = 0;
  let hi = sessions.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sessions[mid]! < day) lo = mid + 1;
    else hi = mid;
  }
  return sessions[lo] ?? null;
}
