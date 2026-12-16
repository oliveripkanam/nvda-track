/** Whether the ledger is the one that was anchored in public: the same checks as the daily
 * job's (research/nvtrack/live/ledger.py, ``check``), against the anchor on the repository's
 * ledger branch. */

import type { LedgerCheck } from "./db";

export interface Anchor {
  readonly entries: number;
  readonly head: string;
}

const HASH = /^[0-9a-f]{64}$/;

/** The anchor file's contents, or null if it isn't one. */
export function parseAnchor(data: unknown): Anchor | null {
  if (typeof data !== "object" || data === null) return null;
  const { entries, head } = data as Record<string, unknown>;
  if (typeof entries !== "number" || !Number.isInteger(entries) || entries < 0) return null;
  if (typeof head !== "string" || !HASH.test(head)) return null;
  return { entries, head };
}

export type Integrity =
  | { readonly ok: true; readonly text: string }
  | { readonly ok: false; readonly text: string };

/** ``anchor`` is null when the site has no repository to read it from, and "unreachable" when
 * it couldn't be read. ``hashAt`` gives the database's hash at an entry. */
export function integrity(
  check: LedgerCheck | null,
  anchor: Anchor | "unreachable" | null,
  hashAt: (id: number) => string | undefined,
): Integrity {
  if (check === null) return { ok: false, text: "The ledger couldn't be checked." };
  if (!check.intact) {
    return { ok: false, text: `The ledger's chain breaks after entry ${check.entries}.` };
  }
  const chained = `${check.entries} ${check.entries === 1 ? "entry" : "entries"}, each chained to the one before.`;
  if (anchor === null) return { ok: true, text: chained };
  if (anchor === "unreachable") {
    return { ok: true, text: `${chained} The public anchor couldn't be read, so it wasn't compared.` };
  }
  if (check.entries < anchor.entries) {
    return {
      ok: false,
      text: `The ledger has ${check.entries} entries, fewer than the ${anchor.entries} anchored in public.`,
    };
  }
  if (anchor.entries > 0 && hashAt(anchor.entries) !== anchor.head) {
    return { ok: false, text: `Entry ${anchor.entries} isn't the one anchored in public.` };
  }
  return {
    ok: true,
    text: `${chained} The first ${anchor.entries} match the anchor published on GitHub.`,
  };
}
