/** The site starts here: sign in with both factors, then the pages. */

import "./style.css";

import { App } from "./app";
import { authState, codeScreen, enrolmentScreen, signInScreen } from "./auth";
import { CONFIGURED } from "./config";
import { db } from "./db";
import { h } from "./dom";

let app: App | null = null;

function screen(root: HTMLElement, content: HTMLElement): void {
  root.replaceChildren(h("main", { class: "centre" }, content));
}

async function route(root: HTMLElement): Promise<void> {
  const next = () => route(root);
  try {
    const state = await authState();
    if (state.kind === "signed-out") screen(root, signInScreen(next));
    else if (state.kind === "needs-code") screen(root, codeScreen(state.factorId, next));
    else if (state.kind === "needs-enrolment") screen(root, await enrolmentScreen(next));
    else {
      app ??= new App(root);
      await app.start();
    }
  } catch (error) {
    screen(
      root,
      h(
        "section",
        { class: "card narrow" },
        h("h1", {}, "Something went wrong"),
        h("p", { class: "problem" }, error instanceof Error ? error.message : String(error)),
        h("button", { type: "button", onclick: () => window.location.reload() }, "Reload"),
      ),
    );
  }
}

function start(): void {
  const root = document.getElementById("app");
  if (root === null) return;
  if (window.top !== window.self) {
    root.textContent = "This page can't be shown inside another site.";
    return;
  }
  if (!CONFIGURED) {
    root.textContent = 'This copy of the site was built without its database settings (README, "Website").';
    return;
  }
  // signed out in another tab, or the session ended: start again from the sign-in page
  db().auth.onAuthStateChange((event) => {
    if (event === "SIGNED_OUT") window.location.reload();
  });
  void route(root);
}

start();
