import type { TrackOut } from "./types";

/** A handoff under this score is weak (the spec's line; exactly 0.70 is not). */
export const WEAK_HANDOFF = 0.7;
/** The Map marks at most this many handoffs, the weakest ones. */
export const MAX_BADGES = 5;
/** The energy axis never spans less than this many z-score units, so a calm playlist stays calm. */
const MIN_SPAN = 1.5;
const MARGIN = 0.1;

export type MapState = "ok" | "no-energy" | "before-map" | "empty";

export interface MapPoint {
  index: number;
  x: number;
  energy: number | null;
  isSeed: boolean;
  handoff: number | null;
  title: string;
  artist: string;
}
/** Inclusive track indices; `n` counts from 1. */
export interface MapBridge { n: number; start: number; end: number }
/** `score` is the handoff INTO track `index`. */
export interface MapBadge { index: number; score: number }
export interface MapModel {
  state: MapState;
  points: MapPoint[];
  bridges: MapBridge[];
  badges: MapBadge[];
  weakest: number | null;
  scale: { lo: number; hi: number } | null;
}
export type MapSelection =
  | { kind: "seed"; index: number }
  | { kind: "bridge"; bridge: number }
  | { kind: "track"; index: number };

const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

function scaleOf(energies: number[]): { lo: number; hi: number } {
  const low = Math.min(...energies);
  const high = Math.max(...energies);
  const pad = (high - low) * MARGIN;
  let lo = low - pad;
  let hi = high + pad;
  const missing = MIN_SPAN - (hi - lo);
  if (missing > 0) {
    lo -= missing / 2;
    hi += missing / 2;
  }
  return { lo, hi };
}

/** Turns a playlist into what the Map draws. Absent and null fields both mean "not known". */
export function buildMapModel(tracks: TrackOut[]): MapModel {
  const empty: MapModel = { state: "empty", points: [], bridges: [], badges: [], weakest: null, scale: null };
  if (!tracks.length) return empty;

  const last = tracks.length - 1;
  const points: MapPoint[] = tracks.map((track, index) => ({
    index,
    x: last === 0 ? 0.5 : index / last,
    energy: isNumber(track.energy) ? track.energy : null,
    isSeed: track.is_seed === true,
    handoff: index > 0 && isNumber(track.transition_score) ? track.transition_score : null,
    title: track.title,
    artist: track.artist,
  }));

  const hasSeedFlag = tracks.some((track) => typeof track.is_seed === "boolean");
  const energies = points.map((point) => point.energy).filter((energy): energy is number => energy !== null);
  const state: MapState = energies.length ? "ok" : hasSeedFlag ? "no-energy" : "before-map";

  const bridges: MapBridge[] = [];
  if (points.some((point) => point.isSeed)) {
    let start = -1;
    points.forEach((point, index) => {
      if (!point.isSeed && start < 0) start = index;
      if (point.isSeed && start >= 0) {
        bridges.push({ n: bridges.length + 1, start, end: index - 1 });
        start = -1;
      }
    });
    if (start >= 0) bridges.push({ n: bridges.length + 1, start, end: last });
  }

  const handoffs = points
    .filter((point): point is MapPoint & { handoff: number } => point.handoff !== null)
    .map((point) => ({ index: point.index, score: point.handoff }));
  const badges = handoffs
    .filter((handoff) => handoff.score < WEAK_HANDOFF)
    .sort((a, b) => a.score - b.score || a.index - b.index)
    .slice(0, MAX_BADGES)
    .sort((a, b) => a.index - b.index);
  const weakest = handoffs.length ? Math.min(...handoffs.map((handoff) => handoff.score)) : null;

  return { state, points, bridges, badges, weakest, scale: state === "ok" ? scaleOf(energies) : null };
}

/** The track rows a Map selection stands for, or null when it points at nothing. */
export function selectionRange(model: MapModel, selection: MapSelection | null): { start: number; end: number } | null {
  if (!selection) return null;
  if (selection.kind === "bridge") {
    const bridge = model.bridges[selection.bridge];
    return bridge ? { start: bridge.start, end: bridge.end } : null;
  }
  const { index } = selection;
  return index >= 0 && index < model.points.length ? { start: index, end: index } : null;
}
