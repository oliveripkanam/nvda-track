import { describe, expect, it } from "vitest";

import { integrity, parseAnchor } from "../src/integrity";

const A = "a".repeat(64);
const B = "b".repeat(64);
const CHECK = { entries: 3, intact: true, head: B };
const hashes = new Map([
  [1, "1".repeat(64)],
  [2, A],
  [3, B],
]);
const hashAt = (id: number) => hashes.get(id);

describe("the ledger's integrity", () => {
  it("reads only a well-formed anchor", () => {
    expect(parseAnchor({ entries: 2, head: A })).toEqual({ entries: 2, head: A });
    expect(parseAnchor({ entries: 0, head: "0".repeat(64) })).toEqual({ entries: 0, head: "0".repeat(64) });
    for (const bad of [null, "x", [], { entries: -1, head: A }, { entries: 1.5, head: A }, { entries: 2, head: "A".repeat(64) }, { entries: 2 }]) {
      expect(parseAnchor(bad)).toBeNull();
    }
  });

  it("trusts a chain that checks out and matches the anchor", () => {
    expect(integrity(CHECK, { entries: 2, head: A }, hashAt)).toEqual({
      ok: true,
      text: "3 entries, each chained to the one before. The first 2 match the anchor published on GitHub.",
    });
    expect(integrity(CHECK, { entries: 3, head: B }, hashAt).ok).toBe(true);
    expect(integrity(CHECK, { entries: 0, head: "0".repeat(64) }, hashAt).ok).toBe(true);
  });

  it("says when there was no anchor to compare", () => {
    expect(integrity(CHECK, null, hashAt)).toEqual({
      ok: true,
      text: "3 entries, each chained to the one before.",
    });
    expect(integrity({ entries: 1, intact: true, head: A }, null, hashAt).text).toBe(
      "1 entry, each chained to the one before.",
    );
    expect(integrity(CHECK, "unreachable", hashAt).text).toBe(
      "3 entries, each chained to the one before. The public anchor couldn't be read, so it wasn't compared.",
    );
  });

  it("flags a broken, shortened or rewritten ledger", () => {
    expect(integrity(null, null, hashAt)).toEqual({ ok: false, text: "The ledger couldn't be checked." });
    expect(integrity({ entries: 2, intact: false, head: A }, null, hashAt)).toEqual({
      ok: false,
      text: "The ledger's chain breaks after entry 2.",
    });
    expect(integrity(CHECK, { entries: 4, head: A }, hashAt)).toEqual({
      ok: false,
      text: "The ledger has 3 entries, fewer than the 4 anchored in public.",
    });
    expect(integrity(CHECK, { entries: 2, head: B }, hashAt)).toEqual({
      ok: false,
      text: "Entry 2 isn't the one anchored in public.",
    });
  });
});
