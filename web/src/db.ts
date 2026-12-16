/** The website's database (supabase/migrations): what the daily job publishes, your lots, and
 * the ledger. Row-level security shows all of it to a member signed in with both factors, and
 * nothing to anyone else. */

import { createClient, type SupabaseClient } from "@supabase/supabase-js";

import { SUPABASE_KEY, SUPABASE_URL } from "./config";
import { ACCOUNTS, isDay, type Account, type Day, type Lot, type Price, type Split } from "./market";

let client: SupabaseClient | null = null;

export function db(): SupabaseClient {
  client ??= createClient(SUPABASE_URL, SUPABASE_KEY, {
    auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: false },
  });
  return client;
}

export class DataError extends Error {
  constructor(what: string, detail: string) {
    super(`Couldn't ${what}: ${detail}`);
    this.name = "DataError";
  }
}

// --- reading the JSON the API sends ----------------------------------------------------------

type Json = Record<string, unknown>;

function isObject(x: unknown): x is Json {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function num(x: unknown): number | null {
  if (typeof x === "number") return Number.isFinite(x) ? x : null;
  if (typeof x === "string" && x.trim() !== "") {
    const value = Number(x);
    return Number.isFinite(value) ? value : null;
  }
  return null;
}

function str(x: unknown): string | null {
  return typeof x === "string" ? x : null;
}

function day(x: unknown): Day | null {
  return typeof x === "string" && isDay(x.slice(0, 10)) ? x.slice(0, 10) : null;
}

function rows(data: unknown): Json[] {
  return Array.isArray(data) ? data.filter(isObject) : [];
}

// --- what the daily job publishes ------------------------------------------------------------

export interface RiskNow {
  readonly session: Day;
  readonly closeUsd: number;
  readonly volatility: number | null; // annualised, over the last 63 sessions
  readonly fromHigh: number | null; // the close over the year's highest close, minus one
  readonly highUsd: number | null; // in today's shares
  readonly highOn: Day | null;
}

export interface Forecast {
  readonly decidedOn: Day;
  readonly pDd: number; // the chance of a fall of more than 20% from the peak within 13 weeks
  readonly modelVersion: string;
  readonly validUntil: Day | null;
}

export interface Frequencies {
  readonly yUp: number; // the share of weeks followed by 13 weeks that beat T-bills
  readonly yDd: number; // ... and by a fall of more than 20% from the peak
  readonly weeks: number;
  readonly first: Day;
  readonly last: Day;
}

/** What followed a weekly forecast, once its 13 weeks were over. */
export interface Outcome {
  readonly fell: boolean; // NVDA closed more than 20% below its highest close in that time
  readonly ends: Day; // the close the 13 weeks ended at
}

export interface SourceState {
  readonly name: string;
  readonly ok: boolean;
  readonly failures: number;
}

export interface Status {
  readonly asOf: Day | null; // the latest session whose close passed every check
  readonly checkedAt: string;
  readonly stale: boolean;
  readonly message: string;
  readonly expected: Day | null;
  readonly sources: readonly SourceState[];
  readonly risk: RiskNow | null;
  readonly forecast: Forecast | null;
  readonly frequencies: Frequencies | null;
  readonly outcomes: ReadonlyMap<Day, Outcome>; // by the day each forecast was made
  readonly nextRefit: Day | null;
}

function parseOutcomes(x: unknown): Map<Day, Outcome> {
  const found = new Map<Day, Outcome>();
  if (!isObject(x)) return found;
  for (const [key, value] of Object.entries(x)) {
    if (!isObject(value)) continue;
    const decided = day(key);
    const ends = day(value.ends);
    const fell = value.fell;
    if (decided === null || ends === null || typeof fell !== "boolean") continue;
    found.set(decided, { fell, ends });
  }
  return found;
}

export function parseStatus(row: Json): Status {
  const summary = isObject(row.summary) ? row.summary : {};
  const sources = isObject(summary.sources) ? summary.sources : {};
  const risk = isObject(summary.risk) ? summary.risk : null;
  const forecast = isObject(summary.forecast) ? summary.forecast : null;
  const frequencies = isObject(summary.frequencies) ? summary.frequencies : null;
  const model = isObject(summary.model) ? summary.model : null;
  const riskSession = day(risk?.session);
  const riskClose = num(risk?.close_usd);
  const decidedOn = day(forecast?.decided_on);
  const pDd = num(forecast?.p_dd);
  const yUp = num(frequencies?.y_up);
  const yDd = num(frequencies?.y_dd);
  const first = day(frequencies?.first);
  const last = day(frequencies?.last);
  return {
    asOf: day(row.as_of),
    checkedAt: str(row.checked_at) ?? "",
    stale: row.stale === true,
    message: str(row.message) ?? "",
    expected: day(summary.expected),
    sources: Object.entries(sources)
      .filter((entry): entry is [string, Json] => isObject(entry[1]))
      .map(([name, s]) => ({ name, ok: s.ok === true, failures: num(s.failures) ?? 0 })),
    risk:
      riskSession === null || riskClose === null
        ? null
        : {
            session: riskSession,
            closeUsd: riskClose,
            volatility: num(risk?.volatility),
            fromHigh: num(risk?.from_high),
            highUsd: num(risk?.high_usd),
            highOn: day(risk?.high_on),
          },
    forecast:
      decidedOn === null || pDd === null
        ? null
        : {
            decidedOn,
            pDd,
            modelVersion: str(forecast?.model_version) ?? "",
            validUntil: day(forecast?.valid_until),
          },
    frequencies:
      yUp === null || yDd === null || first === null || last === null
        ? null
        : { yUp, yDd, weeks: num(frequencies?.weeks) ?? 0, first, last },
    outcomes: parseOutcomes(summary.outcomes),
    nextRefit: day(model?.next_refit),
  };
}

export interface LedgerEntry {
  readonly id: number;
  readonly recordedAt: string;
  readonly decidedOn: Day;
  readonly config: string;
  readonly modelVersion: string;
  readonly pDd: number | null;
  readonly hash: string;
}

export interface LedgerCheck {
  readonly entries: number;
  readonly intact: boolean;
  readonly head: string;
}

export interface Alert {
  readonly id: number;
  readonly sentAt: string;
  readonly kind: string;
  readonly key: string;
  readonly lotId: number | null;
  readonly message: string;
  readonly delivered: boolean;
}

export interface Snapshot {
  readonly prices: readonly Price[];
  readonly splits: readonly Split[];
  readonly status: Status | null;
  readonly lots: readonly Lot[];
  readonly ledger: readonly LedgerEntry[];
  readonly check: LedgerCheck | null;
  readonly alerts: readonly Alert[];
}

// --- loading -----------------------------------------------------------------------------------

const PAGE = 1000; // the API sends at most this many rows a request, often fewer

/** Every row of a table, in ``order``: the first page tells how many there are and how many
 * the API sends at once, and the rest are asked for together. */
async function selectAll(table: string, columns: string, order: string): Promise<Json[]> {
  const first = await db()
    .from(table)
    .select(columns, { count: "exact" })
    .order(order, { ascending: true })
    .range(0, PAGE - 1);
  if (first.error) throw new DataError(`read ${table}`, first.error.message);
  const found = rows(first.data);
  const total = first.count ?? found.length;
  const step = found.length;
  if (step === 0 || found.length >= total) return found;
  const pages = [];
  for (let from = step; from < total; from += step) {
    pages.push(
      db()
        .from(table)
        .select(columns)
        .order(order, { ascending: true })
        .range(from, from + step - 1),
    );
  }
  for (const page of await Promise.all(pages)) {
    if (page.error) throw new DataError(`read ${table}`, page.error.message);
    found.push(...rows(page.data));
  }
  return found;
}

const LOT_COLUMNS =
  "id,account,bought_on,shares,price_usd,fees_gbp,usd_per_gbp,stop_loss_pct,trailing_stop_pct," +
  "take_profit_pct,sold_on,sold_price_usd,sold_fees_gbp,sold_usd_per_gbp,note";

function toLot(r: Json): Lot | null {
  const id = num(r.id);
  const boughtOn = day(r.bought_on);
  const shares = num(r.shares);
  const priceUsd = num(r.price_usd);
  if (id === null || boughtOn === null || shares === null || priceUsd === null) return null;
  const account =
    typeof r.account === "string" && Object.hasOwn(ACCOUNTS, r.account) ? r.account : "taxable";
  return {
    id,
    account: account as Account,
    boughtOn,
    shares,
    priceUsd,
    feesGbp: num(r.fees_gbp) ?? 0,
    usdPerGbp: num(r.usd_per_gbp),
    stopLossPct: num(r.stop_loss_pct),
    trailingStopPct: num(r.trailing_stop_pct),
    takeProfitPct: num(r.take_profit_pct),
    soldOn: day(r.sold_on),
    soldPriceUsd: num(r.sold_price_usd),
    soldFeesGbp: num(r.sold_fees_gbp) ?? 0,
    soldUsdPerGbp: num(r.sold_usd_per_gbp),
    note: str(r.note) ?? "",
  };
}

async function loadStatus(): Promise<Status | null> {
  const { data, error } = await db()
    .from("status")
    .select("as_of,checked_at,stale,message,summary")
    .eq("id", 1)
    .maybeSingle();
  if (error) throw new DataError("read the status", error.message);
  return isObject(data) ? parseStatus(data) : null;
}

async function loadAlerts(): Promise<Alert[]> {
  const { data, error } = await db()
    .from("alerts")
    .select("id,sent_at,kind,key,lot_id,message,delivered")
    .order("id", { ascending: false })
    .limit(100);
  if (error) throw new DataError("read the alerts", error.message);
  return rows(data).map((r) => ({
    id: num(r.id) ?? 0,
    sentAt: str(r.sent_at) ?? "",
    kind: str(r.kind) ?? "",
    key: str(r.key) ?? "",
    lotId: num(r.lot_id),
    message: str(r.message) ?? "",
    delivered: r.delivered === true,
  }));
}

async function loadCheck(): Promise<LedgerCheck | null> {
  const { data, error } = await db().rpc("ledger_check");
  if (error) throw new DataError("check the ledger", error.message);
  const found = rows(data)[0];
  const entries = num(found?.entries);
  const head = str(found?.head);
  return entries === null || head === null ? null : { entries, intact: found?.intact === true, head };
}

export async function loadSnapshot(): Promise<Snapshot> {
  const [prices, splits, status, lots, ledger, check, alerts] = await Promise.all([
    selectAll("prices", "session,close_usd,usd_per_gbp", "session"),
    selectAll("splits", "ex_date,ratio", "ex_date"),
    loadStatus(),
    selectAll("lots", LOT_COLUMNS, "id"),
    selectAll("ledger", "id,recorded_at,decided_on,config,model_version,details,hash", "id"),
    loadCheck(),
    loadAlerts(),
  ]);
  return {
    prices: prices.flatMap((r) => {
      const session = day(r.session);
      const close = num(r.close_usd);
      return session === null || close === null || close <= 0
        ? []
        : [{ session, close, usdPerGbp: num(r.usd_per_gbp) }];
    }),
    splits: splits.flatMap((r) => {
      const exDate = day(r.ex_date);
      const ratio = num(r.ratio);
      return exDate === null || ratio === null || ratio <= 0 ? [] : [{ exDate, ratio }];
    }),
    status,
    lots: lots.flatMap((r) => toLot(r) ?? []),
    ledger: ledger.flatMap((r) => {
      const id = num(r.id);
      const decidedOn = day(r.decided_on);
      if (id === null || decidedOn === null) return [];
      const details = isObject(r.details) ? r.details : {};
      return [
        {
          id,
          recordedAt: str(r.recorded_at) ?? "",
          decidedOn,
          config: str(r.config) ?? "",
          modelVersion: str(r.model_version) ?? "",
          pDd: num(details.p_dd),
          hash: str(r.hash) ?? "",
        },
      ];
    }),
    check,
    alerts,
  };
}

// --- your lots -----------------------------------------------------------------------------------

export interface LotFields {
  readonly account: Account;
  readonly bought_on: Day;
  readonly shares: number;
  readonly price_usd: number;
  readonly fees_gbp: number;
  readonly usd_per_gbp: number | null;
  readonly stop_loss_pct: number | null;
  readonly trailing_stop_pct: number | null;
  readonly take_profit_pct: number | null;
  readonly note: string;
}

export interface SaleFields {
  readonly sold_on: Day | null;
  readonly sold_price_usd: number | null;
  readonly sold_fees_gbp: number;
  readonly sold_usd_per_gbp: number | null;
}

/** Each write asks for the row back: row-level security refuses silently, by changing
 * nothing, so an empty answer means the write didn't happen. */
function changed(what: string, result: { data: unknown; error: { message: string } | null }): void {
  if (result.error) throw new DataError(what, result.error.message);
  if (rows(result.data).length !== 1) {
    throw new DataError(what, "the database changed nothing. Try signing out and in again.");
  }
}

export async function addLot(fields: LotFields): Promise<void> {
  changed("save the lot", await db().from("lots").insert(fields).select("id"));
}

export async function updateLot(id: number, fields: LotFields | SaleFields): Promise<void> {
  changed("save the lot", await db().from("lots").update(fields).eq("id", id).select("id"));
}

export async function deleteLot(id: number): Promise<void> {
  changed("delete the lot", await db().from("lots").delete().eq("id", id).select("id"));
}
