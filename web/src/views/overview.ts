/** The first page: how fresh the data is, NVDA's price, your position and your nearest rules. */

import { priceChart, type Level, type Marker } from "../chart";
import type { Alert, Status } from "../db";
import type { Derived } from "../derive";
import { h } from "../dom";
import {
  formatDay,
  formatGbp,
  formatMoment,
  formatPct,
  formatRate,
  formatSetting,
  formatUsd,
  parseMoment,
} from "../format";
import { RULES, sessionOnOrAfter } from "../market";
import { card, muted, type Context, type View } from "./common";

const LATE_AFTER_HOURS = 30; // the job runs twice a day, every day

export function freshness(status: Status | null, now: Date): HTMLElement {
  if (status === null) {
    return h(
      "p",
      { class: "notice warn", "data-testid": "freshness" },
      "Nothing has been published yet. The daily job fills this in on its first run. If it has ",
      'run, check that your account is in the member list (README, "Website").',
    );
  }
  const hours = (now.getTime() - parseMoment(status.checkedAt).getTime()) / 3.6e6;
  const late = !(hours <= LATE_AFTER_HOURS);
  return h(
    "div",
    { class: `notice ${status.stale || late ? "warn" : "ok"}`, "data-testid": "freshness" },
    h("p", {}, status.message, ` Last checked ${formatMoment(status.checkedAt)}.`),
    late
      ? h(
          "p",
          {},
          "The daily job hasn't run since then. GitHub may have paused its schedule, or a run ",
          'failed: see README, "Daily job".',
        )
      : null,
  );
}

function priceHead(d: Derived): HTMLElement | null {
  if (d.latest === null) return null;
  return h(
    "section",
    { class: "headline" },
    h("p", { class: "ticker" }, "NVDA"),
    h("p", { class: "price", "data-testid": "price" }, formatUsd(d.latest.close)),
    d.change === null
      ? null
      : h(
          "p",
          { class: d.change < 0 ? "down" : "up", "data-testid": "change" },
          `${formatPct(d.change, 1, true)} on the day`,
        ),
    muted(`Close on ${formatDay(d.latest.session, true)}`),
  );
}

export function noEdge(): HTMLElement {
  return h(
    "section",
    { class: "card note", "data-testid": "no-edge" },
    h("h2", {}, "No validated edge"),
    h(
      "p",
      {},
      "The tests found no rule for when to buy or sell NVDA that beat simply holding it, so ",
      "this site makes no buy or sell calls. It watches your own rules and shows the risk. ",
      h("a", { href: "#/about" }, "How it was tested"),
    ),
  );
}

function markersAndLevels(d: Derived): { markers: Marker[]; levels: Level[] } {
  const sessions = d.adjusted.map((p) => p.session);
  const markers: Marker[] = [];
  const levels: Level[] = [];
  for (const v of d.open) {
    const at = sessionOnOrAfter(sessions, v.lot.boughtOn);
    if (at !== null) markers.push({ session: at, text: `Lot ${v.lot.id}`, kind: "buy" });
    if (v.state === null) continue;
    for (const r of v.state.rules) {
      // the chart is in today's shares, as is the level divided by the splits since buying
      levels.push({
        price: r.level / v.state.factor,
        title: `Lot ${v.lot.id} ${RULES[r.rule].toLowerCase()}`,
        kind: r.rule === "take_profit" ? "target" : "stop",
      });
    }
  }
  return { markers, levels };
}

function position(d: Derived): HTMLElement {
  if (d.open.length === 0) {
    return card(
      "Your NVDA",
      h("p", {}, "No open lots. ", h("a", { href: "#/lots" }, "Add the shares you hold"), "."),
    );
  }
  const t = d.totals;
  return card(
    "Your NVDA",
    t === null
      ? h("p", {}, "No close since you bought yet.")
      : [
          h(
            "p",
            { class: "big", "data-testid": "position-value" },
            formatUsd(t.valueUsd),
            t.valueGbp === null ? null : ` · ${formatGbp(t.valueGbp)}`,
          ),
          h(
            "p",
            { "data-testid": "position-gain" },
            t.gainGbp === null || t.costGbp === null
              ? null
              : `${formatGbp(t.gainGbp, true)} (${formatPct(t.gainGbp / t.costGbp, 1, true)}) after fees and exchange rates · `,
            `${formatUsd(t.gainUsd, true)} (${formatPct(t.gainUsd / t.costUsd, 1, true)}) on the price`,
          ),
          muted(
            `${t.lots} open lot${t.lots === 1 ? "" : "s"}`,
            d.rate === null
              ? ""
              : `. Pounds at $${formatRate(d.rate.rate)} per £ (FRED, ${formatDay(d.rate.session)}).`,
          ),
        ],
    h("p", {}, h("a", { href: "#/lots" }, "Your lots")),
  );
}

/** Each open lot's rules, those already crossed first, then the nearest. */
function nearest(d: Derived): HTMLElement | null {
  const items = d.open.flatMap(({ lot, state }) => {
    if (state === null) return [];
    return state.rules.map((rule) => ({
      lot,
      rule,
      today: rule.level / state.factor, // in today's shares
      distance: rule.level / state.value - 1, // from the latest close
    }));
  });
  if (items.length === 0) return null;
  items.sort(
    (a, b) =>
      Number(b.rule.holds) - Number(a.rule.holds) || Math.abs(a.distance) - Math.abs(b.distance),
  );
  return card(
    "Your rules",
    h(
      "ul",
      { class: "rules", "data-testid": "nearest-rules" },
      items.slice(0, 6).map((i) =>
        h(
          "li",
          { class: i.rule.holds ? "crossed" : "" },
          `Lot ${i.lot.id} · ${RULES[i.rule.rule]} ${formatSetting(i.rule.pct)} · ${formatUsd(i.today)} · `,
          i.rule.holds
            ? "crossed"
            : `${formatPct(Math.abs(i.distance))} ${i.distance < 0 ? "below" : "above"} the close`,
        ),
      ),
    ),
    muted("Checked at each close. The daily job alerts you when one is crossed."),
  );
}

export function alertItem(a: Alert): HTMLElement {
  return h(
    "li",
    { class: "alert" },
    h(
      "p",
      { class: "muted" },
      formatMoment(a.sentAt),
      a.delivered ? "" : " · not delivered to your phone",
    ),
    h("p", { class: "message" }, a.message),
  );
}

function recent(alerts: readonly Alert[]): HTMLElement {
  return card(
    "Latest alerts",
    alerts.length === 0
      ? muted("None yet.")
      : h("ul", { class: "alerts" }, alerts.slice(0, 5).map(alertItem)),
    h("p", {}, h("a", { href: "#/record" }, "Every alert")),
  );
}

export function overview(ctx: Context): View {
  const { snapshot: s, derived: d } = ctx;
  const element = h("div", { class: "stack" });
  element.append(freshness(s.status, ctx.now));
  const head = priceHead(d);
  if (head) element.append(head);
  element.append(noEdge());
  let dispose: (() => void) | undefined;
  if (d.adjusted.length > 1) {
    const { markers, levels } = markersAndLevels(d);
    const chart = priceChart(d.adjusted, markers, levels);
    dispose = chart.dispose;
    element.append(card(null, chart.element, muted("Closes in today's shares: earlier ones are divided by the splits since.")));
  }
  element.append(position(d));
  const rules = nearest(d);
  if (rules) element.append(rules);
  element.append(recent(s.alerts));
  return dispose === undefined ? { element } : { element, dispose };
}
