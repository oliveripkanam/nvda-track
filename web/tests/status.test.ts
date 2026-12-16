import { describe, expect, it } from "vitest";

import { parseStatus } from "../src/db";

describe("the daily job's status", () => {
  it("reads what followed each forecast, leaving out anything malformed", () => {
    const status = parseStatus({
      as_of: "2026-12-11",
      checked_at: "2026-12-16T22:47:05.123456+00:00",
      stale: false,
      message: "Up to date with the close on Fri 11 Dec 2026.",
      summary: {
        outcomes: {
          "2026-08-21": { fell: false, ends: "2026-11-23" },
          "2026-08-28": { fell: true, ends: "2026-11-30" },
          "2026-09-04": { fell: "yes", ends: "2026-12-07" },
          "2026-09-11": { fell: true },
          "not a day": { fell: true, ends: "2026-12-14" },
          "2026-09-18": null,
        },
      },
    });
    expect([...status.outcomes]).toEqual([
      ["2026-08-21", { fell: false, ends: "2026-11-23" }],
      ["2026-08-28", { fell: true, ends: "2026-11-30" }],
    ]);
  });

  it("has none until the job publishes some", () => {
    expect(parseStatus({ summary: {} }).outcomes.size).toBe(0);
    expect(parseStatus({ summary: { outcomes: null } }).outcomes.size).toBe(0);
    expect(parseStatus({}).outcomes.size).toBe(0);
  });
});
