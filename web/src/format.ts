/** How numbers and dates are written on the site. Days are formatted by hand, so they read the
 * same in every browser. */

import type { Day } from "./market";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/** "11 Dec 2026", or "Fri 11 Dec 2026" with the weekday. */
export function formatDay(day: Day, weekday = false): string {
  const [y, m, d] = day.split("-").map(Number) as [number, number, number];
  const text = `${d} ${MONTHS[m - 1] ?? "?"} ${y}`;
  if (!weekday) return text;
  return `${WEEKDAYS[new Date(Date.UTC(y, m - 1, d)).getUTCDay()] ?? "?"} ${text}`;
}

/** A time from the database, such as "2026-12-16T22:47:05.123456+00:00". Postgres gives up
 * to six decimals of a second, and JavaScript's standard format has exactly three, which is
 * all some browsers read, so the decimals are made three. */
export function parseMoment(iso: string): Date {
  const three = (_: string, digits: string) => `.${digits.padEnd(3, "0").slice(0, 3)}`;
  return new Date(iso.replace(/\.(\d+)/, three));
}

/** A moment, in the reader's own time zone: "16 Dec 2026, 22:47". */
export function formatMoment(iso: string): string {
  const moment = parseMoment(iso);
  if (Number.isNaN(moment.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return (
    `${moment.getDate()} ${MONTHS[moment.getMonth()] ?? "?"} ${moment.getFullYear()}, ` +
    `${pad(moment.getHours())}:${pad(moment.getMinutes())}`
  );
}

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const usdSigned = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  signDisplay: "exceptZero",
});
const gbp = new Intl.NumberFormat("en-GB", { style: "currency", currency: "GBP" });
const gbpSigned = new Intl.NumberFormat("en-GB", {
  style: "currency",
  currency: "GBP",
  signDisplay: "exceptZero",
});

/** "$1,234.56"; with ``signed``, "+$1,234.56" or "-$1,234.56". */
export function formatUsd(x: number, signed = false): string {
  return (signed ? usdSigned : usd).format(x);
}

/** "£1,234.56"; with ``signed``, "+£1,234.56" or "-£1,234.56". */
export function formatGbp(x: number, signed = false): string {
  return (signed ? gbpSigned : gbp).format(x);
}

/** A fraction as a percentage: 0.1234 is "12.3%"; with ``signed``, "+12.3%". */
export function formatPct(x: number, digits = 1, signed = false): string {
  return new Intl.NumberFormat("en-GB", {
    style: "percent",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: signed ? "exceptZero" : "auto",
  }).format(x);
}

/** A number of shares: up to six decimals, without trailing zeros. */
export function formatShares(x: number): string {
  return x.toLocaleString("en-US", { maximumFractionDigits: 6 });
}

/** A user's own number as they typed it, for a form: no grouping, no trailing zeros. */
export function formatInput(x: number | null): string {
  return x === null ? "" : String(x);
}

/** A percentage the user set, such as a rule's 7.5%: "7.5%". */
export function formatSetting(pct: number): string {
  return `${String(pct)}%`;
}

/** "1.2681" dollars per pound. */
export function formatRate(rate: number): string {
  return rate.toFixed(4);
}

/** A secret in groups of four, so it is easier to type. */
export function grouped(secret: string): string {
  return secret.replace(/(.{4})(?=.)/g, "$1 ");
}
