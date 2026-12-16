/** Signing in: your password, then a code from an authenticator app. The database shows
 * nothing until both are given (private.is_member in supabase/migrations). */

import { db } from "./db";
import { h } from "./dom";
import { grouped } from "./format";

export type AuthState =
  | { readonly kind: "signed-out" }
  | { readonly kind: "needs-code"; readonly factorId: string }
  | { readonly kind: "needs-enrolment" }
  | { readonly kind: "ready" };

export async function authState(): Promise<AuthState> {
  const { data, error } = await db().auth.getSession();
  if (error || data.session === null) return { kind: "signed-out" };
  const level = await db().auth.mfa.getAuthenticatorAssuranceLevel();
  if (level.error) throw level.error;
  if (level.data.currentLevel === "aal2") return { kind: "ready" };
  const factors = await db().auth.mfa.listFactors();
  if (factors.error) throw factors.error;
  const verified = factors.data.totp.find((f) => f.status === "verified");
  return verified ? { kind: "needs-code", factorId: verified.id } : { kind: "needs-enrolment" };
}

function message(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error);
  if (/invalid login credentials/i.test(text)) return "That email and password don't match.";
  if (/invalid totp code|invalid mfa|code.*(invalid|expired)/i.test(text)) {
    return "That code didn't work. Check the time on your phone and try the next one.";
  }
  return text;
}

function field(
  id: string,
  label: string,
  attrs: Record<string, string | boolean>,
): [HTMLLabelElement, HTMLInputElement] {
  return [h("label", { for: id }, label), h("input", { id, name: id, required: true, ...attrs })];
}

function codeInput(): HTMLInputElement {
  return h("input", {
    id: "code",
    name: "code",
    required: true,
    inputmode: "numeric",
    autocomplete: "one-time-code",
    pattern: "[0-9]{6}",
    maxlength: 6,
  });
}

/** A form whose submit runs ``action``, with its button disabled and errors shown below. */
function form(
  title: string,
  intro: (Node | string)[],
  fields: Node[],
  button: string,
  action: () => Promise<void>,
): HTMLFormElement {
  const problem = h("p", { class: "problem", role: "alert" });
  const submit = h("button", { type: "submit" }, button);
  return h(
    "form",
    {
      class: "card narrow",
      onsubmit: async (event) => {
        event.preventDefault();
        submit.disabled = true;
        problem.textContent = "";
        try {
          await action();
        } catch (error) {
          problem.textContent = message(error);
        } finally {
          submit.disabled = false;
        }
      },
    },
    h("h1", {}, title),
    intro.length > 0 ? h("p", {}, ...intro) : null,
    ...fields,
    submit,
    problem,
  );
}

export function signInScreen(done: () => Promise<void>): HTMLElement {
  const [emailLabel, email] = field("email", "Email", { type: "email", autocomplete: "username" });
  const [passwordLabel, password] = field("password", "Password", {
    type: "password",
    autocomplete: "current-password",
  });
  return form("nvda-track", [], [emailLabel, email, passwordLabel, password], "Sign in", async () => {
    const { error } = await db().auth.signInWithPassword({
      email: email.value.trim(),
      password: password.value,
    });
    if (error) throw error;
    await done();
  });
}

function signOutLink(done: () => Promise<void>): HTMLButtonElement {
  return h(
    "button",
    {
      type: "button",
      class: "link",
      onclick: async () => {
        await db().auth.signOut();
        await done();
      },
    },
    "Sign out",
  );
}

export function codeScreen(factorId: string, done: () => Promise<void>): HTMLElement {
  const code = codeInput();
  const screen = form(
    "Your code",
    ["Enter the 6-digit code from your authenticator app."],
    [h("label", { for: "code" }, "Code"), code],
    "Continue",
    async () => {
      const { error } = await db().auth.mfa.challengeAndVerify({ factorId, code: code.value.trim() });
      if (error) throw error;
      await done();
    },
  );
  screen.append(signOutLink(done));
  return screen;
}

/** The QR code as an image's source. Supabase sends SVG markup, which its client puts after
 * "data:image/svg+xml;utf-8," as it is: a "#" in it would cut the image short, so raw markup
 * is encoded here. */
function qrSource(qr: string): string {
  const markup = qr.startsWith("data:") ? qr.slice(qr.indexOf(",") + 1) : qr;
  return markup.trimStart().startsWith("<")
    ? `data:image/svg+xml;charset=utf-8,${encodeURIComponent(markup)}`
    : qr;
}

export async function enrolmentScreen(done: () => Promise<void>): Promise<HTMLElement> {
  // a factor from a set-up that wasn't finished would block a new one with the same name
  const { data: user } = await db().auth.getUser();
  for (const factor of user.user?.factors ?? []) {
    if (factor.factor_type === "totp" && factor.status !== "verified") {
      await db().auth.mfa.unenroll({ factorId: factor.id });
    }
  }
  const { data, error } = await db().auth.mfa.enroll({
    factorType: "totp",
    friendlyName: "nvda-track",
  });
  if (error) throw error;
  const qr = qrSource(data.totp.qr_code);
  const code = codeInput();
  const screen = form(
    "Add a second step",
    [
      "Your lots stay hidden until you also give a code from an authenticator app (such as ",
      "Google Authenticator, Microsoft Authenticator or 1Password). Add this site to the app, ",
      "then enter the code it shows.",
    ],
    [
      h("p", {}, h("a", { href: data.totp.uri, class: "button" }, "Open in your authenticator app")),
      h("p", { class: "muted" }, "On another device, scan this code instead:"),
      h("img", { src: qr, alt: "QR code for your authenticator app", class: "qr", width: 200 }),
      h(
        "p",
        { class: "muted" },
        "Or type this key into the app. Keep a copy of it somewhere safe, such as your password ",
        "manager: with it you can add the site to a new phone.",
      ),
      h("p", { class: "secret", "data-testid": "totp-secret" }, grouped(data.totp.secret)),
      h("label", { for: "code" }, "Code"),
      code,
    ],
    "Turn it on",
    async () => {
      const verified = await db().auth.mfa.challengeAndVerify({
        factorId: data.id,
        code: code.value.trim(),
      });
      if (verified.error) throw verified.error;
      await done();
    },
  );
  screen.append(signOutLink(done));
  return screen;
}
