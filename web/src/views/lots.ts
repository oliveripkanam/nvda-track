/** Your lots: add, edit, mark as sold or delete them, with each one's value and rules. */

import { addLot, deleteLot, updateLot } from "../db";
import type { LotView } from "../derive";
import { h, type Child } from "../dom";
import {
  formatDay,
  formatGbp,
  formatPct,
  formatRate,
  formatSetting,
  formatShares,
  formatUsd,
} from "../format";
import { NOT_SOLD, lotForm, parseLot, parseSale, today, type Form, type Parsed } from "../lotform";
import { ACCOUNTS, RULES, type Lot, type LotMoney, type LotState, type Rate } from "../market";
import { card, muted, pairs, type Context, type View } from "./common";

interface FieldSpec {
  readonly name: string;
  readonly label: string;
  readonly hint?: string;
  readonly kind?: "date" | "account" | "note";
  readonly placeholder?: string;
}

const RATE_HINT = "Optional. Leave it blank to use FRED's rate for that day.";

const LOT_FIELDS: readonly FieldSpec[] = [
  { name: "account", label: "Account", kind: "account" },
  { name: "bought_on", label: "Bought on", kind: "date" },
  { name: "shares", label: "Shares", hint: "As you bought them. Later splits are applied for you." },
  { name: "price_usd", label: "Price per share (USD)" },
  { name: "fees_gbp", label: "Fees (GBP)", hint: "Commission and currency fees.", placeholder: "0" },
  { name: "usd_per_gbp", label: "Your exchange rate (USD per £)", hint: RATE_HINT },
  {
    name: "stop_loss_pct",
    label: "Stop loss (%)",
    hint: "Optional. You get an alert when NVDA closes this far below your price.",
  },
  {
    name: "trailing_stop_pct",
    label: "Trailing stop (%)",
    hint:
      "Optional. You get an alert when NVDA closes this far below its highest close since " +
      "you bought (or your price, if that is higher).",
  },
  {
    name: "take_profit_pct",
    label: "Take profit (%)",
    hint: "Optional. You get an alert when NVDA closes this far above your price.",
  },
  { name: "note", label: "Note", kind: "note", hint: "Optional, up to 500 characters." },
];

const SALE_FIELDS: readonly FieldSpec[] = [
  { name: "sold_on", label: "Sold on", kind: "date" },
  { name: "sold_price_usd", label: "Price per share (USD)", hint: "As traded on the day you sold." },
  { name: "sold_fees_gbp", label: "Fees (GBP)", placeholder: "0" },
  { name: "sold_usd_per_gbp", label: "Your exchange rate (USD per £)", hint: RATE_HINT },
];

function control(field: FieldSpec, id: string, value: string): HTMLElement {
  if (field.kind === "account") {
    return h(
      "select",
      { id, name: field.name },
      Object.entries(ACCOUNTS).map(([key, label]) =>
        h("option", { value: key, selected: key === value }, label),
      ),
    );
  }
  if (field.kind === "note") return h("textarea", { id, name: field.name, rows: 2 }, value);
  return h("input", {
    id,
    name: field.name,
    type: field.kind === "date" ? "date" : "text",
    inputmode: field.kind === "date" ? null : "decimal",
    autocomplete: "off",
    value,
    placeholder: field.placeholder ?? null,
  });
}

/** A form for ``fields``: checked by ``parse`` before ``save`` sends it. */
function editor<T>(
  title: string,
  fields: readonly FieldSpec[],
  initial: Form,
  parse: (form: Form) => Parsed<T>,
  save: (value: T) => Promise<void>,
  close: () => void,
): HTMLFormElement {
  const problems = new Map<string, HTMLElement>();
  const rows = fields.map((field) => {
    const id = `field-${field.name}`;
    const problem = h("p", { class: "problem", "aria-live": "polite" });
    problems.set(field.name, problem);
    return h(
      "div",
      { class: "field" },
      h("label", { for: id }, field.label),
      control(field, id, initial[field.name] ?? ""),
      field.hint === undefined ? null : h("p", { class: "hint" }, field.hint),
      problem,
    );
  });
  const general = h("p", { class: "problem", role: "alert" });
  const submit = h("button", { type: "submit" }, "Save");
  const form: HTMLFormElement = h(
    "form",
    {
      class: "card editor",
      novalidate: true,
      onsubmit: async (event) => {
        event.preventDefault();
        for (const p of problems.values()) p.textContent = "";
        general.textContent = "";
        const values: Record<string, string> = {};
        for (const [name, value] of new FormData(form).entries()) {
          values[name] = typeof value === "string" ? value : "";
        }
        const parsed = parse(values);
        if (!parsed.ok) {
          for (const [name, text] of Object.entries(parsed.errors)) {
            const p = problems.get(name);
            if (p) p.textContent = text;
            else general.textContent = text;
          }
          return;
        }
        submit.disabled = true;
        try {
          await save(parsed.value);
        } catch (error) {
          general.textContent = error instanceof Error ? error.message : String(error);
        } finally {
          submit.disabled = false;
        }
      },
    },
    h("h2", {}, title),
    rows,
    h(
      "div",
      { class: "actions" },
      submit,
      h("button", { type: "button", class: "secondary", onclick: () => close() }, "Cancel"),
    ),
    general,
  );
  return form;
}

function rateText(rate: Rate | null): string {
  if (rate === null) return "no exchange rate yet";
  const per = `$${formatRate(rate.rate)} per £`;
  if (rate.source === "yours") return `your rate, ${per}`;
  return rate.session === null ? `${per} (FRED)` : `${per} (FRED, ${formatDay(rate.session)})`;
}

function gainText(m: LotMoney): string {
  const usd = `${formatUsd(m.gainUsd, true)} (${formatPct(m.gainUsd / m.costUsd, 1, true)}) on the price`;
  if (m.gainGbp === null || m.costGbp === null) return usd;
  const gbp = formatGbp(m.gainGbp, true);
  return `${gbp} (${formatPct(m.gainGbp / m.costGbp, 1, true)}) after fees and exchange rates · ${usd}`;
}

function ruleWhat(lot: Lot, state: LotState, rule: LotState["rules"][number]): string {
  const pct = formatSetting(rule.pct);
  if (rule.rule === "stop_loss") return `${pct} below your price`;
  if (rule.rule === "take_profit") return `${pct} above your price`;
  if (Math.abs(rule.reference / lot.priceUsd - 1) <= 1e-12) {
    return `${pct} below your price, which no close has beaten`;
  }
  return `${pct} below ${formatUsd(rule.reference / state.factor)}, the highest close since you bought`;
}

function rulesTable(lot: Lot, state: LotState | null): HTMLElement {
  if (lot.stopLossPct === null && lot.trailingStopPct === null && lot.takeProfitPct === null) {
    return muted("No rules set. Edit the lot to add a stop loss, trailing stop or take-profit level.");
  }
  if (state === null) return muted("Your rules are checked from the first close after you bought.");
  return h(
    "table",
    { class: "rules" },
    h("thead", {}, h("tr", {}, h("th", {}, "Rule"), h("th", {}, "Level"), h("th", {}, "Now"))),
    h(
      "tbody",
      {},
      state.rules.map((rule) => {
        const distance = rule.level / state.value - 1;
        return h(
          "tr",
          { class: rule.holds ? "crossed" : "", "data-rule": rule.rule },
          h("td", {}, RULES[rule.rule], h("br"), h("span", { class: "muted" }, ruleWhat(lot, state, rule))),
          h("td", {}, formatUsd(rule.level / state.factor)),
          h(
            "td",
            {},
            rule.holds
              ? "crossed"
              : `${formatPct(Math.abs(distance))} ${distance < 0 ? "below" : "above"} the close`,
          ),
        );
      }),
    ),
  );
}

interface Actions {
  readonly edit: (lot: Lot) => void;
  readonly sell: (lot: Lot) => void;
  readonly unsell: (lot: Lot) => void;
  readonly remove: (lot: Lot) => void;
}

function button(label: string, onclick: () => void, kind = "secondary"): HTMLButtonElement {
  return h("button", { type: "button", class: kind, onclick: () => onclick() }, label);
}

function lotCard(v: LotView, actions: Actions): HTMLElement {
  const { lot, state, money } = v;
  const sold = lot.soldOn !== null;
  const rows: [string, Child | readonly Child[]][] = [
    ["Bought", `${formatShares(lot.shares)} shares at ${formatUsd(lot.priceUsd)} on ${formatDay(lot.boughtOn)}`],
  ];
  if (money !== null) {
    const factor = money.sharesNow / lot.shares;
    if (Math.abs(factor - 1) > 1e-12) {
      rows.push([
        "After splits",
        `${formatShares(money.sharesNow)} shares at ${formatUsd(lot.priceUsd / factor)}`,
      ]);
    }
    rows.push([
      "Cost",
      money.costGbp === null
        ? formatUsd(money.costUsd)
        : `${formatUsd(money.costUsd)} · ${formatGbp(money.costGbp)} (${rateText(money.buyRate)}, with ${formatGbp(lot.feesGbp)} fees)`,
    ]);
    if (sold) {
      rows.push([
        "Sold",
        `at ${formatUsd(lot.soldPriceUsd ?? 0)} a share on ${formatDay(money.session)}: ` +
          `${formatUsd(money.valueUsd)}` +
          (money.valueGbp === null
            ? ""
            : ` · ${formatGbp(money.valueGbp)} (${rateText(money.valueRate)}, less ${formatGbp(lot.soldFeesGbp)} fees)`),
      ]);
    } else {
      rows.push([
        "Worth",
        `${formatUsd(money.valueUsd)}` +
          (money.valueGbp === null ? "" : ` · ${formatGbp(money.valueGbp)}`) +
          ` at the close on ${formatDay(money.session)}`,
      ]);
    }
    rows.push(["Gain", gainText(money)]);
  } else {
    rows.push(["Worth", "No close since you bought yet."]);
  }
  if (lot.note !== "") rows.push(["Note", lot.note]);
  return h(
    "section",
    { class: "card lot", "data-testid": `lot-${lot.id}` },
    h("h2", {}, `Lot ${lot.id} · ${ACCOUNTS[lot.account]}`),
    pairs(rows),
    sold ? null : rulesTable(lot, state),
    h(
      "div",
      { class: "actions" },
      button("Edit", () => actions.edit(lot)),
      button(sold ? "Edit the sale" : "Sold…", () => actions.sell(lot)),
      sold ? button("Not sold", () => actions.unsell(lot)) : null,
      button("Delete", () => actions.remove(lot), "danger"),
    ),
  );
}

export function lots(ctx: Context): View {
  const { derived: d } = ctx;
  const slot = h("div", { "data-testid": "editor" });
  const problem = h("p", { class: "problem", role: "alert" });
  const close = () => slot.replaceChildren();
  const show = (form: HTMLFormElement) => {
    problem.textContent = "";
    slot.replaceChildren(form);
    form.scrollIntoView({ block: "start" });
    form.querySelector<HTMLElement>("input, select")?.focus();
  };
  const run = async (task: () => Promise<void>) => {
    problem.textContent = "";
    try {
      await task();
      await ctx.reload();
    } catch (error) {
      problem.textContent = error instanceof Error ? error.message : String(error);
    }
  };
  const todayIs = today(ctx.now);
  const actions: Actions = {
    edit: (lot) =>
      show(
        editor(
          `Edit lot ${lot.id}`,
          LOT_FIELDS,
          lotForm(lot),
          (form) => parseLot(form, todayIs),
          async (fields) => {
            await updateLot(lot.id, fields);
            await ctx.reload();
          },
          close,
        ),
      ),
    sell: (lot) =>
      show(
        editor(
          `Lot ${lot.id} sold`,
          SALE_FIELDS,
          {
            sold_on: lot.soldOn ?? todayIs,
            sold_price_usd: lot.soldPriceUsd === null ? "" : String(lot.soldPriceUsd),
            sold_fees_gbp: String(lot.soldFeesGbp),
            sold_usd_per_gbp: lot.soldUsdPerGbp === null ? "" : String(lot.soldUsdPerGbp),
          },
          (form) => parseSale(form, lot.boughtOn, todayIs),
          async (fields) => {
            await updateLot(lot.id, fields);
            await ctx.reload();
          },
          close,
        ),
      ),
    unsell: (lot) => {
      if (window.confirm(`Mark lot ${lot.id} as not sold?`)) void run(() => updateLot(lot.id, NOT_SOLD));
    },
    remove: (lot) => {
      if (window.confirm(`Delete lot ${lot.id}? This can't be undone.`)) void run(() => deleteLot(lot.id));
    },
  };
  const add = button(
    "Add a lot",
    () =>
      show(
        editor(
          "Add a lot",
          LOT_FIELDS,
          { account: "taxable", fees_gbp: "0" },
          (form) => parseLot(form, todayIs),
          async (fields) => {
            await addLot(fields);
            await ctx.reload();
          },
          close,
        ),
      ),
    "primary",
  );
  const element = h(
    "div",
    { class: "stack" },
    h("div", { class: "page-head" }, h("h1", {}, "Your lots"), add),
    problem,
    slot,
    d.open.length === 0 && d.sold.length === 0
      ? card(null, h("p", {}, "No lots yet. Add the NVDA shares you hold to track their value and your rules."))
      : null,
    d.open.map((v) => lotCard(v, actions)),
    d.sold.length > 0 ? h("h2", { class: "section" }, "Sold") : null,
    d.sold.map((v) => lotCard(v, actions)),
    card(
      "How your rules work",
      h(
        "p",
        {},
        "Each rule is checked at every close, on the price per share you bought, with any splits ",
        "since applied. When a close crosses one, the daily job sends you an alert that evening. ",
        "Levels are shown in today's shares. These are your own rules, not the model's: no buy or ",
        "sell rule passed the tests.",
      ),
    ),
  );
  return { element };
}
