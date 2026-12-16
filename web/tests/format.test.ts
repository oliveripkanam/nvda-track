import { describe, expect, it } from "vitest";

import {
  formatDay,
  formatGbp,
  formatPct,
  formatShares,
  formatUsd,
  grouped,
  parseMoment,
} from "../src/format";

describe("formatting", () => {
  it("reads the database's times, whatever their decimals", () => {
    const iso = (text: string) => parseMoment(text).toISOString();
    expect(iso("2026-12-16T22:47:05.123456+00:00")).toBe("2026-12-16T22:47:05.123Z");
    expect(iso("2026-12-16T22:47:05.1+00:00")).toBe("2026-12-16T22:47:05.100Z");
    expect(iso("2026-12-16T22:47:05+00:00")).toBe("2026-12-16T22:47:05.000Z");
    expect(iso("2026-12-16T23:47:05.999999+01:00")).toBe("2026-12-16T22:47:05.999Z");
    expect(Number.isNaN(parseMoment("not a time").getTime())).toBe(true);
  });

  it("writes days the same in every browser", () => {
    expect(formatDay("2026-12-11")).toBe("11 Dec 2026");
    expect(formatDay("2026-12-11", true)).toBe("Fri 11 Dec 2026");
    expect(formatDay("2024-02-29", true)).toBe("Thu 29 Feb 2024");
    expect(formatDay("2026-01-05", true)).toBe("Mon 5 Jan 2026");
  });

  it("writes money with its sign when asked", () => {
    expect(formatUsd(1234.5)).toBe("$1,234.50");
    expect(formatUsd(2000, true)).toBe("+$2,000.00");
    expect(formatUsd(-140, true)).toBe("-$140.00");
    expect(formatGbp(1595, true)).toBe("+£1,595.00");
    expect(formatGbp(-12, true)).toBe("-£12.00");
    expect(formatGbp(0, true)).toBe("£0.00");
  });

  it("writes percentages", () => {
    expect(formatPct(0.23, 0)).toBe("23%");
    expect(formatPct(0.497659906396256, 1, true)).toBe("+49.8%");
    expect(formatPct(-0.0625, 1, true)).toBe("-6.3%");
    expect(formatPct(0.4, 1)).toBe("40.0%");
  });

  it("writes shares without trailing zeros", () => {
    expect(formatShares(20)).toBe("20");
    expect(formatShares(1234.5)).toBe("1,234.5");
    expect(formatShares(0.1234567)).toBe("0.123457");
  });

  it("groups an authenticator key in fours", () => {
    expect(grouped("ABCDEFGHIJKLMNOP")).toBe("ABCD EFGH IJKL MNOP");
    expect(grouped("ABCDEF")).toBe("ABCD EF");
  });
});
