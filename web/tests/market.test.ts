import { describe, expect, it } from "vitest";

import {
  adjustedCloses,
  isDay,
  lotMoney,
  lotState,
  monthsBefore,
  rateOn,
  sessionOnOrAfter,
  splitFactor,
  splitsAfter,
  totals,
  type Lot,
  type Price,
  type Split,
} from "../src/market";
import fixture from "./fixtures/rules.json";

const SPLITS: Split[] = fixture.splits.map((s) => ({ exDate: s.ex_date, ratio: s.ratio }));
const PRICES: Price[] = fixture.closes.map(([session, close]) => ({
  session: String(session),
  close: Number(close),
  usdPerGbp: null,
}));

const BASE: Lot = {
  id: 1,
  account: "taxable",
  boughtOn: "2024-06-06",
  shares: 2,
  priceUsd: 1150,
  feesGbp: 10,
  usdPerGbp: null,
  stopLossPct: null,
  trailingStopPct: null,
  takeProfitPct: null,
  soldOn: null,
  soldPriceUsd: null,
  soldFeesGbp: 0,
  soldUsdPerGbp: null,
  note: "",
};

describe("the same rules as the daily job (tests/fixtures/rules.json)", () => {
  it("adjusts closes for the splits after them", () => {
    const got = adjustedCloses(PRICES, SPLITS).map((p) => p.value);
    expect(got).toHaveLength(fixture.adjusted.length);
    got.forEach((value, i) => expect(value).toBeCloseTo(fixture.adjusted[i]!, 9));
  });

  for (const c of fixture.lots) {
    it(`checks lot ${c.lot.id}'s rules`, () => {
      const lot: Lot = {
        ...BASE,
        id: c.lot.id,
        boughtOn: c.lot.bought_on,
        shares: c.lot.shares,
        priceUsd: c.lot.price_usd,
        stopLossPct: c.lot.stop_loss_pct,
        trailingStopPct: c.lot.trailing_stop_pct,
        takeProfitPct: c.lot.take_profit_pct,
      };
      const state = lotState(lot, PRICES, SPLITS);
      if (c.expected === null) {
        expect(state).toBeNull();
        return;
      }
      expect(state).not.toBeNull();
      expect(state!.session).toBe("2024-06-12");
      expect(state!.factor).toBeCloseTo(c.expected.factor, 9);
      expect(state!.value).toBeCloseTo(c.expected.value, 9);
      expect(state!.peak).toBeCloseTo(c.expected.peak, 9);
      const rules = Object.fromEntries(state!.rules.map((r) => [r.rule, r]));
      expect(Object.keys(rules).sort()).toEqual(Object.keys(c.expected.rules).sort());
      for (const [name, want] of Object.entries(c.expected.rules)) {
        expect(rules[name]!.level).toBeCloseTo(want.level, 9);
        expect(rules[name]!.holds).toBe(want.holds);
      }
    });
  }
});

describe("splits", () => {
  const two: Split[] = [
    { exDate: "2021-07-20", ratio: 4 },
    { exDate: "2024-06-10", ratio: 10 },
  ];

  it("multiplies the ratios of the splits after a day", () => {
    expect(splitsAfter(two, "2021-07-19")).toBe(40);
    expect(splitsAfter(two, "2021-07-20")).toBe(10); // on its ex-date a split has happened
    expect(splitsAfter(two, "2024-06-09")).toBe(10);
    expect(splitsAfter(two, "2024-06-10")).toBe(1);
    expect(splitsAfter([], "2024-06-10")).toBe(1);
  });

  it("counts the shares each bought share has become", () => {
    expect(splitFactor(two, "2021-07-19", "2024-06-10")).toBe(40);
    expect(splitFactor(two, "2021-07-20", "2024-06-10")).toBe(10);
    expect(splitFactor(two, "2021-07-19", "2021-07-19")).toBe(1);
  });
});

describe("money", () => {
  const prices: Price[] = [
    { session: "2024-06-05", close: 1200, usdPerGbp: 1.25 },
    { session: "2024-06-06", close: 1210, usdPerGbp: null },
    { session: "2024-06-07", close: 1300, usdPerGbp: 1.28 },
    { session: "2024-06-10", close: 121, usdPerGbp: 1.27 },
    { session: "2024-06-11", close: 125, usdPerGbp: null },
    { session: "2024-06-12", close: 108, usdPerGbp: null },
  ];

  it("finds FRED's latest rate on or before a day", () => {
    expect(rateOn(prices, "2024-06-06")).toEqual({ rate: 1.25, session: "2024-06-05" });
    expect(rateOn(prices, "2024-06-12")).toEqual({ rate: 1.27, session: "2024-06-10" });
    expect(rateOn(prices, "2024-06-04")).toBeNull();
  });

  it("values an open lot at the latest close, in today's shares", () => {
    const m = lotMoney(BASE, prices, SPLITS)!;
    expect(m.session).toBe("2024-06-12");
    expect(m.sharesNow).toBe(20); // 2 shares, split 10 for 1
    expect(m.costUsd).toBe(2300);
    // no FRED rate on the day bought: the one before
    expect(m.buyRate).toEqual({ rate: 1.25, source: "fred", session: "2024-06-05" });
    expect(m.costGbp).toBeCloseTo(1850, 9); // 2300 / 1.25 + 10 of fees
    expect(m.valueUsd).toBe(2160); // 20 x 108
    expect(m.valueRate).toEqual({ rate: 1.27, source: "fred", session: "2024-06-10" });
    expect(m.valueGbp).toBeCloseTo(2160 / 1.27, 9);
    expect(m.gainUsd).toBe(-140);
    expect(m.gainGbp).toBeCloseTo(2160 / 1.27 - 1850, 9);
  });

  it("uses your own rate when you give one", () => {
    const m = lotMoney({ ...BASE, usdPerGbp: 1.3 }, prices, SPLITS)!;
    expect(m.buyRate).toEqual({ rate: 1.3, source: "yours", session: null });
    expect(m.costGbp).toBeCloseTo(2300 / 1.3 + 10, 9);
  });

  it("values a sold lot at its sale", () => {
    const sold: Lot = {
      ...BASE,
      soldOn: "2024-06-11",
      soldPriceUsd: 124,
      soldFeesGbp: 5,
      soldUsdPerGbp: null,
    };
    const m = lotMoney(sold, prices, SPLITS)!;
    expect(m.session).toBe("2024-06-11");
    expect(m.sharesNow).toBe(20);
    expect(m.valueUsd).toBe(2480); // 20 shares at 124
    expect(m.valueRate).toEqual({ rate: 1.27, source: "fred", session: "2024-06-10" });
    expect(m.valueGbp).toBeCloseTo(2480 / 1.27 - 5, 9);
    expect(m.gainUsd).toBe(180);
    const own = lotMoney({ ...sold, soldUsdPerGbp: 1.24 }, prices, SPLITS)!;
    expect(own.valueGbp).toBeCloseTo(2480 / 1.24 - 5, 9);
  });

  it("can't value an open lot before its first close", () => {
    expect(lotMoney({ ...BASE, boughtOn: "2024-06-13" }, prices, SPLITS)).toBeNull();
  });

  it("has no pound figures without a rate", () => {
    const m = lotMoney(BASE, PRICES, SPLITS)!; // the fixture's closes have no rates
    expect(m.buyRate).toBeNull();
    expect(m.costGbp).toBeNull();
    expect(m.valueGbp).toBeNull();
    expect(m.gainGbp).toBeNull();
    expect(m.gainUsd).toBe(-140);
  });

  it("adds up the open lots", () => {
    const a = lotMoney(BASE, prices, SPLITS)!;
    const b = lotMoney({ ...BASE, shares: 1, priceUsd: 1000, feesGbp: 0 }, prices, SPLITS)!;
    const t = totals([a, b]);
    expect(t.lots).toBe(2);
    expect(t.costUsd).toBe(3300);
    expect(t.valueUsd).toBe(3240);
    expect(t.gainUsd).toBe(-60);
    expect(t.costGbp).toBeCloseTo(1850 + 800, 9);
    expect(t.gainGbp).toBeCloseTo(3240 / 1.27 - 2650, 9);
    const c = lotMoney(BASE, PRICES, SPLITS)!; // no pound rate
    expect(totals([a, c]).gainGbp).toBeNull();
  });
});

describe("dates", () => {
  it("knows a real day", () => {
    expect(isDay("2024-02-29")).toBe(true);
    expect(isDay("2026-02-29")).toBe(false);
    expect(isDay("2026-13-01")).toBe(false);
    expect(isDay("2026-1-01")).toBe(false);
    expect(isDay("")).toBe(false);
  });

  it("goes back whole months within the month", () => {
    expect(monthsBefore("2026-03-31", 1)).toBe("2026-02-28");
    expect(monthsBefore("2024-03-31", 1)).toBe("2024-02-29");
    expect(monthsBefore("2026-01-15", 3)).toBe("2025-10-15");
    expect(monthsBefore("2026-12-11", 12)).toBe("2025-12-11");
    expect(monthsBefore("2026-12-11", 60)).toBe("2021-12-11");
  });

  it("finds the first session on or after a day", () => {
    const sessions = ["2024-06-07", "2024-06-10"];
    expect(sessionOnOrAfter(sessions, "2024-01-01")).toBe("2024-06-07");
    expect(sessionOnOrAfter(sessions, "2024-06-07")).toBe("2024-06-07");
    expect(sessionOnOrAfter(sessions, "2024-06-08")).toBe("2024-06-10");
    expect(sessionOnOrAfter(sessions, "2024-06-11")).toBeNull();
  });
});
