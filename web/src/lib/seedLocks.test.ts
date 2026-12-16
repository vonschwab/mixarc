import { describe, it, expect } from "vitest";
import { sanitizeSeedLocks, toggleSeedLock } from "./seedLocks";

describe("toggleSeedLock", () => {
  it("locks a seed first (0) or last (-1)", () => {
    expect(toggleSeedLock({}, "a", "first")).toEqual({ a: 0 });
    expect(toggleSeedLock({}, "a", "last")).toEqual({ a: -1 });
  });

  it("moves First to another seed", () => {
    expect(toggleSeedLock({ a: 0 }, "b", "first")).toEqual({ b: 0 });
  });

  it("moves Last to another seed and leaves First alone", () => {
    expect(toggleSeedLock({ a: 0, b: -1 }, "c", "last")).toEqual({ a: 0, c: -1 });
  });

  it("releases a lock when its active button is pressed again", () => {
    expect(toggleSeedLock({ a: 0, b: -1 }, "a", "first")).toEqual({ b: -1 });
    expect(toggleSeedLock({ a: 0, b: -1 }, "b", "last")).toEqual({ a: 0 });
  });

  it("switches one seed from First to Last, freeing First", () => {
    expect(toggleSeedLock({ a: 0, b: -1 }, "a", "last")).toEqual({ a: -1 });
  });

  it("does not mutate its input", () => {
    const before = { a: 0 as const };
    toggleSeedLock(before, "b", "first");
    expect(before).toEqual({ a: 0 });
  });
});

describe("sanitizeSeedLocks", () => {
  it("keeps valid locks for seeds still in the list", () => {
    expect(sanitizeSeedLocks({ a: 0, b: -1 }, ["a", "b", "c"])).toEqual({ a: 0, b: -1 });
  });

  it("drops a lock whose seed is gone", () => {
    expect(sanitizeSeedLocks({ a: 0, gone: -1 }, ["a", "b"])).toEqual({ a: 0 });
  });

  it("drops everything below two seeds", () => {
    expect(sanitizeSeedLocks({ a: 0 }, ["a"])).toEqual({});
    expect(sanitizeSeedLocks({}, [])).toEqual({});
  });

  it("drops values other than 0 and -1", () => {
    const junk = { a: 1, b: "first", c: null, d: -1 } as unknown;
    expect(sanitizeSeedLocks(junk, ["a", "b", "c", "d"])).toEqual({ d: -1 });
  });

  it("keeps at most one First and one Last", () => {
    expect(sanitizeSeedLocks({ a: 0, b: 0, c: -1, d: -1 }, ["a", "b", "c", "d"])).toEqual({ a: 0, c: -1 });
  });

  it("returns an empty object for non-object input", () => {
    expect(sanitizeSeedLocks(null, ["a", "b"])).toEqual({});
    expect(sanitizeSeedLocks([0, -1], ["a", "b"])).toEqual({});
    expect(sanitizeSeedLocks("x", ["a", "b"])).toEqual({});
  });
});
