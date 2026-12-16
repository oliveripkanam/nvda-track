/** Everything the pages show that is worked out from the database's rows, computed once per
 * load. */

import type { Snapshot } from "./db";
import {
  adjustedCloses,
  lotMoney,
  lotState,
  rateOn,
  totals,
  type Day,
  type Lot,
  type LotMoney,
  type LotState,
  type Point,
  type Price,
  type Totals,
} from "./market";

export interface LotView {
  readonly lot: Lot;
  readonly state: LotState | null; // open lots only
  readonly money: LotMoney | null;
}

export interface Derived {
  readonly adjusted: readonly Point[]; // every close, in today's shares
  readonly latest: Price | null;
  readonly change: number | null; // the latest close against the one before, in today's shares
  readonly rate: { rate: number; session: Day } | null; // the pound's latest rate from FRED
  readonly open: readonly LotView[];
  readonly sold: readonly LotView[]; // the latest sale first
  readonly totals: Totals | null; // the open lots that have a close since they were bought
}

export function derive(s: Snapshot): Derived {
  const adjusted = adjustedCloses(s.prices, s.splits);
  const latest = s.prices.at(-1) ?? null;
  const last = adjusted.at(-1);
  const before = adjusted.at(-2);
  const views = s.lots.map((lot) => ({
    lot,
    state: lot.soldOn === null ? lotState(lot, s.prices, s.splits) : null,
    money: lotMoney(lot, s.prices, s.splits),
  }));
  const open = views.filter((v) => v.lot.soldOn === null);
  const sold = views
    .filter((v) => v.lot.soldOn !== null)
    .sort((a, b) => (b.lot.soldOn ?? "").localeCompare(a.lot.soldOn ?? ""));
  const valued = open.flatMap((v) => (v.money === null ? [] : [v.money]));
  return {
    adjusted,
    latest,
    change: last !== undefined && before !== undefined ? last.value / before.value - 1 : null,
    rate: latest === null ? null : rateOn(s.prices, latest.session),
    open,
    sold,
    totals: valued.length > 0 ? totals(valued) : null,
  };
}
