// Pure rules for the centre column's remembered layout: no React, no DOM, no storage.

export const LAYOUT_KEY = "pg_centre_layout";
export const SEEDS_MIN = 72;
export const MAP_MIN = 120;
export const TRACKS_MIN = 96;
export const KEY_STEP = 16;
export const HEIGHT_MAX = 2000;

export type SectionId = "seeds" | "map" | "tracks";

export interface CentreLayout {
  seedsH: number; // wanted body heights, px
  mapH: number;
  folded: Record<SectionId, boolean>;
  /** His own choice while a playlist is on screen; null = never chosen. */
  settingsFoldedWithPlaylist: boolean | null;
}

export const DEFAULT_LAYOUT: CentreLayout = {
  seedsH: 166,
  mapH: 224,
  folded: { seeds: false, map: false, tracks: false },
  settingsFoldedWithPlaylist: null,
};

function height(raw: unknown, min: number, fallback: number): number {
  if (typeof raw !== "number" || Number.isNaN(raw)) return fallback;
  return Math.min(HEIGHT_MAX, Math.max(min, Math.round(raw)));
}

/** Whatever came out of storage becomes a usable layout; each bad field falls back alone. */
export function sanitizeLayout(raw: unknown): CentreLayout {
  const r = raw !== null && typeof raw === "object" && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {};
  const f = r.folded !== null && typeof r.folded === "object" ? (r.folded as Record<string, unknown>) : {};
  const flag = (k: SectionId) => (typeof f[k] === "boolean" ? (f[k] as boolean) : DEFAULT_LAYOUT.folded[k]);
  return {
    seedsH: height(r.seedsH, SEEDS_MIN, DEFAULT_LAYOUT.seedsH),
    mapH: height(r.mapH, MAP_MIN, DEFAULT_LAYOUT.mapH),
    folded: { seeds: flag("seeds"), map: flag("map"), tracks: flag("tracks") },
    settingsFoldedWithPlaylist:
      typeof r.settingsFoldedWithPlaylist === "boolean" ? r.settingsFoldedWithPlaylist : null,
  };
}

/** A drag or key step: start + delta, never under `min`, never past the room left. */
export function nextHeight(a: { start: number; delta: number; min: number; room: number }): number {
  const upper = a.start + Math.max(a.room, 0);
  return Math.round(Math.max(a.min, Math.min(upper, a.start + a.delta)));
}

/**
 * Make the wanted Seeds and Map heights fit in `free` px (all three bodies together).
 * Map gives way first down to MAP_MIN, then Seeds down to SEEDS_MIN. null stays null.
 * free <= 0 means the column has not been measured yet: nothing changes.
 */
export function fitHeights(a: {
  free: number;
  seeds: number | null;
  map: number | null;
  tracksOpen: boolean;
}): { seeds: number | null; map: number | null } {
  if (a.free <= 0) return { seeds: a.seeds, map: a.map };
  let over = (a.seeds ?? 0) + (a.map ?? 0) + (a.tracksOpen ? TRACKS_MIN : 0) - a.free;
  let map = a.map;
  let seeds = a.seeds;
  if (over > 0 && map !== null) {
    const give = Math.min(over, Math.max(map - MAP_MIN, 0));
    map -= give;
    over -= give;
  }
  if (over > 0 && seeds !== null) {
    seeds -= Math.min(over, Math.max(seeds - SEEDS_MIN, 0));
  }
  return { seeds, map };
}

/** Is the Settings section folded? With a playlist it is his choice (folded until he chooses). */
export function settingsFolded(hasPlaylist: boolean, choice: boolean | null, sessionFolded: boolean): boolean {
  return hasPlaylist ? (choice ?? true) : sessionFolded;
}
