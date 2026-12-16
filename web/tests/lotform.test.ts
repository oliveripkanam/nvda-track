import { describe, expect, it } from "vitest";

import { FIRST_SESSION, parseLot, parseNumber, parseSale, today } from "../src/lotform";

const TODAY = "2026-12-16";
const GOOD = {
  account: "isa",
  bought_on: "2026-02-02",
  shares: "10",
  price_usd: "400",
  fees_gbp: "5",
  usd_per_gbp: "",
  stop_loss_pct: "10",
  trailing_stop_pct: "",
  take_profit_pct: "40",
  note: " first lot ",
};

describe("the lot form", () => {
  it("reads numbers as people type them", () => {
    expect(parseNumber("1,234.50")).toBe(1234.5);
    expect(parseNumber(" $400 ")).toBe(400);
    expect(parseNumber("£5")).toBe(5);
    expect(parseNumber(".5")).toBe(0.5);
    expect(parseNumber("")).toBeNull();
    expect(parseNumber("  ")).toBeNull();
    for (const bad of ["abc", "-5", "0x10", "1e3", "1.2.3", "Infinity"]) {
      expect(parseNumber(bad)).toBeNaN();
    }
  });

  it("turns a good form into the database's columns", () => {
    expect(parseLot(GOOD, TODAY)).toEqual({
      ok: true,
      value: {
        account: "isa",
        bought_on: "2026-02-02",
        shares: 10,
        price_usd: 400,
        fees_gbp: 5,
        usd_per_gbp: null,
        stop_loss_pct: 10,
        trailing_stop_pct: null,
        take_profit_pct: 40,
        note: "first lot",
      },
    });
  });

  it("counts blank fees as none", () => {
    const parsed = parseLot({ ...GOOD, fees_gbp: "" }, TODAY);
    expect(parsed.ok && parsed.value.fees_gbp).toBe(0);
  });

  it("explains each mistake, by field", () => {
    const parsed = parseLot(
      {
        ...GOOD,
        account: "toString",
        shares: "0",
        price_usd: "",
        usd_per_gbp: "-1",
        stop_loss_pct: "100",
        trailing_stop_pct: "0",
        take_profit_pct: "abc",
        note: "x".repeat(501),
      },
      TODAY,
    );
    expect(parsed.ok).toBe(false);
    expect(parsed.ok ? [] : Object.keys(parsed.errors).sort()).toEqual([
      "account",
      "note",
      "price_usd",
      "shares",
      "stop_loss_pct",
      "take_profit_pct",
      "trailing_stop_pct",
      "usd_per_gbp",
    ]);
  });

  it("only takes days NVDA could have been bought", () => {
    const early = parseLot({ ...GOOD, bought_on: "1999-01-21" }, TODAY);
    expect(early.ok ? null : early.errors.bought_on).toBe("NVDA's first trading day was 22 Jan 1999.");
    expect(parseLot({ ...GOOD, bought_on: FIRST_SESSION }, TODAY).ok).toBe(true);
    const later = parseLot({ ...GOOD, bought_on: "2026-12-17" }, TODAY);
    expect(later.ok ? null : later.errors.bought_on).toBe("That day hasn't come yet.");
    const wrong = parseLot({ ...GOOD, bought_on: "2026-02-30" }, TODAY);
    expect(wrong.ok ? null : wrong.errors.bought_on).toBe("Enter the date.");
  });

  it("counts the note's characters as the database does", () => {
    expect(parseLot({ ...GOOD, note: "📈".repeat(500) }, TODAY).ok).toBe(true);
  });
});

describe("the sale form", () => {
  const SALE = { sold_on: "2026-12-11", sold_price_usd: "150", sold_fees_gbp: "", sold_usd_per_gbp: "1.26" };

  it("turns a good sale into the database's columns", () => {
    expect(parseSale(SALE, "2026-02-02", TODAY)).toEqual({
      ok: true,
      value: { sold_on: "2026-12-11", sold_price_usd: 150, sold_fees_gbp: 0, sold_usd_per_gbp: 1.26 },
    });
  });

  it("can't sell before buying, or without a price", () => {
    const parsed = parseSale({ ...SALE, sold_on: "2026-02-01", sold_price_usd: "" }, "2026-02-02", TODAY);
    expect(parsed.ok ? null : parsed.errors).toEqual({
      sold_on: "You can't sell before the day you bought.",
      sold_price_usd: "Enter the price per share you sold at.",
    });
  });
});

describe("today", () => {
  it("is the reader's own date", () => {
    expect(today(new Date(2026, 11, 16, 23, 59))).toBe("2026-12-16");
    expect(today(new Date(2027, 0, 1, 0, 0))).toBe("2027-01-01");
  });
});
