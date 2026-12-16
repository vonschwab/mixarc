import { describe, expect, it } from "vitest";
import { formatJobTime } from "./jobTime";

const at = (y: number, mo: number, d: number, h: number, mi: number) => new Date(y, mo - 1, d, h, mi).getTime() / 1000;
const now = new Date(2026, 11, 16, 14, 0);

describe("formatJobTime", () => {
  it("shows only the time for a job from today", () => {
    const text = formatJobTime(at(2026, 12, 16, 8, 15), now, "en-US");
    expect(text).toMatch(/^8:15/);
    expect(text).not.toMatch(/Dec/);
  });

  it("adds the date when the job is from another day", () => {
    const text = formatJobTime(at(2026, 12, 14, 20, 5), now, "en-US");
    expect(text).toMatch(/Dec 14/);
    expect(text).toMatch(/8:05/);
  });

  it("treats just-after-midnight yesterday as another day", () => {
    expect(formatJobTime(at(2026, 12, 15, 23, 59), now, "en-US")).toMatch(/Dec 15/);
  });

  it("adds the year when the job is from another year", () => {
    expect(formatJobTime(at(2025, 12, 30, 9, 0), now, "en-US")).toMatch(/2025/);
  });

  it("is empty without a timestamp", () => {
    expect(formatJobTime(null, now)).toBe("");
    expect(formatJobTime(undefined, now)).toBe("");
  });
});
