/** The signed-in site: the menu, the pages and loading the data. */

import { loadSnapshot } from "./db";
import { derive } from "./derive";
import { h } from "./dom";
import { about } from "./views/about";
import type { Context, View } from "./views/common";
import { lots } from "./views/lots";
import { overview } from "./views/overview";
import { record } from "./views/record";
import { risk } from "./views/risk";

const PAGES: readonly (readonly [string, string, (ctx: Context) => View])[] = [
  ["#/", "Overview", overview],
  ["#/lots", "Lots", lots],
  ["#/risk", "Risk", risk],
  ["#/record", "Record", record],
  ["#/about", "About", about],
];

const STALE_AFTER_MS = 10 * 60 * 1000; // reload when you come back to the page after this long

export class App {
  private ctx: Context | null = null;
  private view: View | null = null;
  private readonly nav = h("nav", { "aria-label": "Pages" });
  private readonly main = h("main", { id: "main" });

  constructor(private readonly root: HTMLElement) {
    window.addEventListener("hashchange", () => this.render());
    document.addEventListener("visibilitychange", () => {
      const loaded = this.ctx?.now.getTime() ?? 0;
      if (document.visibilityState === "visible" && Date.now() - loaded > STALE_AFTER_MS) {
        void this.reload();
      }
    });
  }

  async start(): Promise<void> {
    this.root.replaceChildren(
      h("header", { class: "top" }, h("a", { href: "#/", class: "brand" }, "nvda-track"), this.nav),
      this.main,
      h("footer", {}, "Not financial advice. Information only: no buy-or-sell rule passed the tests."),
    );
    await this.reload();
  }

  async reload(): Promise<void> {
    this.view?.dispose?.();
    this.view = null;
    this.main.replaceChildren(h("p", { class: "muted", "aria-busy": "true" }, "Loading…"));
    try {
      const snapshot = await loadSnapshot();
      this.ctx = { snapshot, derived: derive(snapshot), now: new Date(), reload: () => this.reload() };
    } catch (error) {
      const retry = h("button", { type: "button", onclick: () => this.reload() }, "Try again");
      this.main.replaceChildren(
        h(
          "section",
          { class: "card" },
          h("h2", {}, "Couldn't load your data"),
          h("p", { class: "problem" }, error instanceof Error ? error.message : String(error)),
          retry,
        ),
      );
      return;
    }
    this.render();
  }

  private render(): void {
    if (this.ctx === null) return;
    this.view?.dispose?.();
    const hash = window.location.hash || "#/";
    const page = PAGES.find(([path]) => path === hash) ?? PAGES[0]!;
    this.nav.replaceChildren(
      ...PAGES.map(([path, label]) =>
        h("a", { href: path, "aria-current": path === page[0] ? "page" : null }, label),
      ),
    );
    this.view = page[2](this.ctx);
    this.main.replaceChildren(this.view.element);
  }
}
