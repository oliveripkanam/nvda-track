import { describe, expect, it } from "vitest";

import type { LedgerEntry, Outcome } from "../src/db";
import type { Day } from "../src/market";
import { followed, scored } from "../src/outcomes";

function week(id: number, decidedOn: Day, pDd: number | null): LedgerEntry {
  return {
    id,
    recordedAt: `${decidedOn}T22:47:05.123456+00:00`,
    decidedOn,
    config: "no-edge",
    modelVersion: "y_dd-r97-abcdef123456",
    pDd,
    hash: String(id).padStart(64, "0"),
  };
}

const weeks = [
  week(1, "2026-08-07", 0.22),
  week(2, "2026-09-04", 0.2),
  week(3, "2026-09-11", null), // a week whose forecast couldn't be made
  week(4, "2026-12-11", 0.23),
];
const fell: Outcome = { fell: true, ends: "2026-11-09" };
const held: Outcome = { fell: false, ends: "2026-12-07" };

describe("what followed each forecast", () => {
  it("says so for each row of the table", () => {
    expect(followed(undefined)).toBe("not known yet");
    expect(followed(fell)).toBe("a fall of over 20%");
    expect(followed(held)).toBe("no such fall");
  });

  it("says nothing until a forecast's 13 weeks are over", () => {
    expect(scored(weeks, new Map())).toBeNull();
    expect(scored([], new Map([["2026-08-07", fell]]))).toBeNull();
    // what followed a week without a forecast doesn't count
    expect(scored(weeks, new Map([["2026-09-11", fell]]))).toBeNull();
  });

  it("speaks of the first one on its own", () => {
    expect(scored(weeks, new Map([["2026-08-07", fell]]))).toBe(
      "One forecast's 13 weeks are over, and it was followed by a fall of more than 20%. It had " +
        "put the chance of such a fall at 22%. It takes years of these to judge the model.",
    );
    expect(scored(weeks, new Map([["2026-09-04", held]]))).toBe(
      "One forecast's 13 weeks are over, and it wasn't followed by a fall of more than 20%. It " +
        "had put the chance of such a fall at 20%. It takes years of these to judge the model.",
    );
  });

  it("compares how often the fall followed with the forecasts' average chance of it", () => {
    const outcomes = new Map([
      ["2026-08-07", fell],
      ["2026-09-04", held],
      ["2026-09-11", fell],
    ]);
    expect(scored(weeks, outcomes)).toBe(
      "Of 2 forecasts whose 13 weeks are over, 1 was followed by a fall of more than 20%. On " +
        "average they had put the chance of such a fall at 21%. It takes years of these to judge " +
        "the model.",
    );
    const none = new Map([
      ["2026-08-07", held],
      ["2026-09-04", held],
    ]);
    expect(scored(weeks, none)).toMatch(/^Of 2 forecasts whose 13 weeks are over, 0 were followed /);
    const both = new Map([
      ["2026-08-07", fell],
      ["2026-09-04", fell],
    ]);
    expect(scored(weeks, both)).toMatch(/^Of 2 forecasts whose 13 weeks are over, 2 were followed /);
  });
});
