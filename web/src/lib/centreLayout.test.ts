import { describe, it, expect } from "vitest";
import { DEFAULT_LAYOUT, fitHeights, nextHeight, sanitizeLayout, settingsFolded } from "./centreLayout";

describe("sanitizeLayout", () => {
  it("falls back to the defaults for a missing or non-object value", () => {
    expect(sanitizeLayout(null)).toEqual(DEFAULT_LAYOUT);
    expect(sanitizeLayout(undefined)).toEqual(DEFAULT_LAYOUT);
    expect(sanitizeLayout("garbage")).toEqual(DEFAULT_LAYOUT);
    expect(sanitizeLayout(42)).toEqual(DEFAULT_LAYOUT);
    expect(sanitizeLayout([1, 2])).toEqual(DEFAULT_LAYOUT);
  });

  it("repairs each bad field on its own", () => {
    expect(sanitizeLayout({ seedsH: "x", mapH: -5, folded: 7 })).toEqual({ ...DEFAULT_LAYOUT, mapH: 120 });
  });

  it("clamps heights into [minimum, 2000] and keeps valid choices", () => {
    expect(
      sanitizeLayout({ seedsH: 9999, mapH: 10, folded: { seeds: true }, settingsFoldedWithPlaylist: false }),
    ).toEqual({
      seedsH: 2000,
      mapH: 120,
      folded: { seeds: true, map: false, tracks: false },
      settingsFoldedWithPlaylist: false,
    });
  });

  it("never yields a section with no height", () => {
    for (const bad of [0, -1, NaN, Infinity, -Infinity, null, "0", {}]) {
      const l = sanitizeLayout({ seedsH: bad, mapH: bad });
      expect(l.seedsH).toBeGreaterThanOrEqual(72);
      expect(l.mapH).toBeGreaterThanOrEqual(120);
      expect(Number.isFinite(l.seedsH)).toBe(true);
      expect(Number.isFinite(l.mapH)).toBe(true);
    }
  });

  it("ignores non-boolean fold flags and settings choices", () => {
    const l = sanitizeLayout({ folded: { seeds: "yes", map: 1, tracks: true }, settingsFoldedWithPlaylist: "no" });
    expect(l.folded).toEqual({ seeds: false, map: false, tracks: true });
    expect(l.settingsFoldedWithPlaylist).toBeNull();
  });

  it("does not hand back the shared default object", () => {
    const l = sanitizeLayout(null);
    expect(l).not.toBe(DEFAULT_LAYOUT);
    expect(l.folded).not.toBe(DEFAULT_LAYOUT.folded);
  });
});

describe("nextHeight", () => {
  it("stops growing when the room is used up", () => {
    expect(nextHeight({ start: 166, delta: 60, min: 72, room: 40 })).toBe(206);
  });
  it("never goes under the minimum", () => {
    expect(nextHeight({ start: 166, delta: -500, min: 72, room: 40 })).toBe(72);
  });
  it("cannot grow with no room", () => {
    expect(nextHeight({ start: 166, delta: 30, min: 72, room: -10 })).toBe(166);
  });
  it("rounds to a whole pixel", () => {
    expect(nextHeight({ start: 166, delta: 10.6, min: 72, room: 100 })).toBe(177);
  });
});

describe("fitHeights", () => {
  it("leaves the wanted heights alone when everything fits", () => {
    expect(fitHeights({ free: 600, seeds: 166, map: 224, tracksOpen: true })).toEqual({ seeds: 166, map: 224 });
  });
  it("squeezes the Map first", () => {
    expect(fitHeights({ free: 400, seeds: 166, map: 224, tracksOpen: true })).toEqual({ seeds: 166, map: 138 });
  });
  it("then squeezes Seeds once the Map is at its minimum", () => {
    expect(fitHeights({ free: 300, seeds: 166, map: 224, tracksOpen: true })).toEqual({ seeds: 84, map: 120 });
  });
  it("stops at both minimums", () => {
    expect(fitHeights({ free: 100, seeds: 166, map: 224, tracksOpen: true })).toEqual({ seeds: 72, map: 120 });
  });
  it("keeps a folded or absent section null and needs no room for a folded Tracks", () => {
    expect(fitHeights({ free: 300, seeds: null, map: 224, tracksOpen: false })).toEqual({ seeds: null, map: 224 });
    expect(fitHeights({ free: 200, seeds: null, map: 224, tracksOpen: true })).toEqual({ seeds: null, map: 120 });
  });
  it("treats free <= 0 as not measured", () => {
    expect(fitHeights({ free: 0, seeds: 166, map: 224, tracksOpen: true })).toEqual({ seeds: 166, map: 224 });
    expect(fitHeights({ free: -20, seeds: 166, map: 224, tracksOpen: true })).toEqual({ seeds: 166, map: 224 });
  });
});

describe("settingsFolded", () => {
  it("without a playlist follows the session state", () => {
    expect(settingsFolded(false, true, false)).toBe(false);
    expect(settingsFolded(false, null, true)).toBe(true);
  });
  it("with a playlist follows his choice, folded when he never chose", () => {
    expect(settingsFolded(true, null, false)).toBe(true);
    expect(settingsFolded(true, false, true)).toBe(false);
    expect(settingsFolded(true, true, false)).toBe(true);
  });
});
