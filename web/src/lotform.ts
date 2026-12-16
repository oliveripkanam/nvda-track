/** The lot and sale forms: what you type, checked the way the database checks it
 * (supabase/migrations), so a mistake is explained before anything is saved. */

import type { LotFields, SaleFields } from "./db";
import { ACCOUNTS, isDay, type Account, type Day, type Lot } from "./market";

export const FIRST_SESSION: Day = "1999-01-22"; // NVDA's first trading day
export const NOTE_LIMIT = 500;

export type Form = Readonly<Record<string, string>>;
export type Errors = Record<string, string>;
export type Parsed<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly errors: Errors };

/** A number as typed: "1,234.50" and "$1234.5" are 1234.5, blank is null, and anything else
 * that isn't a plain decimal number is NaN. */
export function parseNumber(text: string): number | null {
  const clean = text.trim().replace(/^[$£]/, "").replace(/[,\s]/g, "");
  if (clean === "") return null;
  if (!/^\+?(\d+\.?\d*|\.\d+)$/.test(clean)) return Number.NaN;
  return Number(clean);
}

/** Today in the reader's time zone. */
export function today(now: Date = new Date()): Day {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

interface Rule {
  readonly required: boolean;
  readonly ok: (x: number) => boolean;
  readonly message: string;
}

function number(form: Form, name: string, rule: Rule, errors: Errors): number | null {
  const value = parseNumber(form[name] ?? "");
  if (value === null) {
    if (rule.required) errors[name] = rule.message;
    return null;
  }
  if (Number.isNaN(value) || !Number.isFinite(value) || !rule.ok(value)) {
    errors[name] = rule.message;
    return null;
  }
  return value;
}

const RATE: Rule = {
  required: false,
  ok: (x) => x > 0,
  message: "Enter the dollars you got per pound, such as 1.27, or leave it blank.",
};
const FEES: Rule = { required: false, ok: (x) => x >= 0, message: "Fees can't be negative." };

function dayField(form: Form, name: string, errors: Errors, after: Day, today: Day): Day | null {
  const value = (form[name] ?? "").trim();
  if (!isDay(value)) {
    errors[name] = "Enter the date.";
    return null;
  }
  if (value < after) {
    errors[name] =
      after === FIRST_SESSION
        ? "NVDA's first trading day was 22 Jan 1999."
        : "You can't sell before the day you bought.";
    return null;
  }
  if (value > today) {
    errors[name] = "That day hasn't come yet.";
    return null;
  }
  return value;
}

export function parseLot(form: Form, todayIs: Day): Parsed<LotFields> {
  const errors: Errors = {};
  const account = form.account ?? "";
  if (!Object.hasOwn(ACCOUNTS, account)) errors.account = "Choose an account.";
  const boughtOn = dayField(form, "bought_on", errors, FIRST_SESSION, todayIs);
  const shares = number(
    form,
    "shares",
    { required: true, ok: (x) => x > 0, message: "Enter the number of shares, more than 0." },
    errors,
  );
  const price = number(
    form,
    "price_usd",
    { required: true, ok: (x) => x > 0, message: "Enter the price per share in dollars." },
    errors,
  );
  const fees = number(form, "fees_gbp", FEES, errors);
  const rate = number(form, "usd_per_gbp", RATE, errors);
  const stopLoss = number(
    form,
    "stop_loss_pct",
    { required: false, ok: (x) => x > 0 && x < 100, message: "Between 0% and 100%, or blank." },
    errors,
  );
  const trailingStop = number(
    form,
    "trailing_stop_pct",
    { required: false, ok: (x) => x > 0 && x < 100, message: "Between 0% and 100%, or blank." },
    errors,
  );
  const takeProfit = number(
    form,
    "take_profit_pct",
    { required: false, ok: (x) => x > 0, message: "More than 0%, or blank." },
    errors,
  );
  const note = (form.note ?? "").trim();
  if ([...note].length > NOTE_LIMIT) errors.note = `Keep the note to ${NOTE_LIMIT} characters.`;
  if (Object.keys(errors).length > 0 || boughtOn === null || shares === null || price === null) {
    return { ok: false, errors };
  }
  return {
    ok: true,
    value: {
      account: account as Account,
      bought_on: boughtOn,
      shares,
      price_usd: price,
      fees_gbp: fees ?? 0,
      usd_per_gbp: rate,
      stop_loss_pct: stopLoss,
      trailing_stop_pct: trailingStop,
      take_profit_pct: takeProfit,
      note,
    },
  };
}

export function parseSale(form: Form, boughtOn: Day, todayIs: Day): Parsed<SaleFields> {
  const errors: Errors = {};
  const soldOn = dayField(form, "sold_on", errors, boughtOn, todayIs);
  const price = number(
    form,
    "sold_price_usd",
    { required: true, ok: (x) => x > 0, message: "Enter the price per share you sold at." },
    errors,
  );
  const fees = number(form, "sold_fees_gbp", FEES, errors);
  const rate = number(form, "sold_usd_per_gbp", RATE, errors);
  if (Object.keys(errors).length > 0 || soldOn === null || price === null) {
    return { ok: false, errors };
  }
  return {
    ok: true,
    value: {
      sold_on: soldOn,
      sold_price_usd: price,
      sold_fees_gbp: fees ?? 0,
      sold_usd_per_gbp: rate,
    },
  };
}

export const NOT_SOLD: SaleFields = {
  sold_on: null,
  sold_price_usd: null,
  sold_fees_gbp: 0,
  sold_usd_per_gbp: null,
};

const text = (x: number | null): string => (x === null ? "" : String(x));

/** A lot's values as the form shows them. */
export function lotForm(lot: Lot): Form {
  return {
    account: lot.account,
    bought_on: lot.boughtOn,
    shares: text(lot.shares),
    price_usd: text(lot.priceUsd),
    fees_gbp: text(lot.feesGbp),
    usd_per_gbp: text(lot.usdPerGbp),
    stop_loss_pct: text(lot.stopLossPct),
    trailing_stop_pct: text(lot.trailingStopPct),
    take_profit_pct: text(lot.takeProfitPct),
    note: lot.note,
  };
}
