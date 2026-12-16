import { afterEach, describe, expect, it } from "vitest";
import { migrateStyleSettings, ONE_EACH_KEY } from "./oneEach";

afterEach(() => localStorage.clear());

describe("migrateStyleSettings", () => {
  it("keeps One Each for someone who had it selected (legacy index 5)", () => {
    localStorage.setItem("pg_diversity_level", "5");
    expect(migrateStyleSettings()).toBe(true);
    expect(localStorage.getItem(ONE_EACH_KEY)).toBe("true");
    expect(localStorage.getItem("pg_diversity_level")).toBeNull();
  });

  it.each(["0", "1", "2", "3", "4"])("turns it off for legacy level %s", (level) => {
    localStorage.setItem("pg_diversity_level", level);
    expect(migrateStyleSettings()).toBe(false);
    expect(localStorage.getItem(ONE_EACH_KEY)).toBe("false");
    expect(localStorage.getItem("pg_diversity_level")).toBeNull();
  });

  it("turns it off for an unreadable legacy value", () => {
    localStorage.setItem("pg_diversity_level", "not json");
    expect(migrateStyleSettings()).toBe(false);
    expect(localStorage.getItem("pg_diversity_level")).toBeNull();
  });

  it("defaults to off with nothing stored, and stores nothing", () => {
    expect(migrateStyleSettings()).toBe(false);
    expect(localStorage.getItem(ONE_EACH_KEY)).toBeNull();
  });

  it("never overrides a value the new checkbox already stored", () => {
    localStorage.setItem(ONE_EACH_KEY, "false");
    localStorage.setItem("pg_diversity_level", "5");
    expect(migrateStyleSettings()).toBe(false);
    expect(localStorage.getItem("pg_diversity_level")).toBeNull();
  });

  it("is idempotent (React may run initializers twice)", () => {
    localStorage.setItem("pg_diversity_level", "5");
    expect(migrateStyleSettings()).toBe(true);
    expect(migrateStyleSettings()).toBe(true);
  });

  it("drops the stored Spread choice", () => {
    localStorage.setItem("pg_artist_variety", JSON.stringify("sprawling"));
    migrateStyleSettings();
    expect(localStorage.getItem("pg_artist_variety")).toBeNull();
  });
});
