/** Pieces several pages share. */

import type { Snapshot } from "../db";
import type { Derived } from "../derive";
import { h, type Child } from "../dom";

export interface Context {
  readonly snapshot: Snapshot;
  readonly derived: Derived;
  readonly now: Date;
  readonly reload: () => Promise<void>;
}

export interface View {
  readonly element: HTMLElement;
  readonly dispose?: () => void;
}

export function card(title: string | null, ...children: (Child | readonly Child[])[]): HTMLElement {
  return h("section", { class: "card" }, title === null ? null : h("h2", {}, title), ...children);
}

export function muted(...children: Child[]): HTMLElement {
  return h("p", { class: "muted" }, ...children);
}

/** A row of label and value, for the definition lists on the cards. */
export function pairs(rows: readonly (readonly [string, Child | readonly Child[]])[]): HTMLElement {
  return h(
    "dl",
    { class: "pairs" },
    rows.flatMap(([label, value]) => [h("dt", {}, label), h("dd", {}, ...[value].flat())]),
  );
}

export const NOT_A_SIGNAL =
  "This is information, not a signal: no buy-or-sell rule passed the tests.";
