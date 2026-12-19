// Pure geometry for the Map: where things go in pixels, which labels fit, and the words that
// describe a dot or a band. No React and no DOM, so every rule here is unit-tested directly.
import type { MapBadge, MapBridge, MapPoint } from "./playlistMap";

/** Space kept free at the left and right edge, so a seed dot and its label are never cut off. */
export const PAD_X = 14;
/** Top strip of the plot: the "Bridge n" labels live here and no energy line enters it. */
export const TOP_LANE = 24;
/** Bottom strip: a track with no energy sits on the bottom edge, clear of the lowest energy. */
export const BOTTOM_LANE = 22;
export const NULL_FROM_BOTTOM = 10;
/** The most a dot's click area is ever given (width and height). */
export const MAX_HIT = 24;
export const SEED_R = 6;
export const BADGE_H = 16;
export const LABEL_H = 14;
export const MAX_SEED_LABEL_W = 112;
/** Two kept seed labels are at least this far apart, and none comes closer than this to the box's edge. */
const LABEL_GAP = 6;
const LABEL_EDGE = 6;
/** What the plot is assumed to measure where nothing can be measured (jsdom). */
export const FALLBACK_BOX = { w: 800, h: 200 };

interface Rect { left: number; top: number; width: number; height: number }
const overlaps = (a: Rect, b: Rect) =>
  a.left < b.left + b.width && b.left < a.left + a.width && a.top < b.top + b.height && b.top < a.top + a.height;
const clamp = (n: number, lo: number, hi: number) => Math.min(Math.max(n, lo), Math.max(lo, hi));

/** Pixel x of a track whose position along the playlist is `x` (0..1). */
export function plotX(x: number, width: number): number {
  return PAD_X + x * Math.max(width - 2 * PAD_X, 0);
}

/** Pixel y of an energy reading: higher energy is higher on the plot. */
export function plotY(energy: number, scale: { lo: number; hi: number }, height: number): number {
  const top = TOP_LANE;
  const bottom = Math.max(height - BOTTOM_LANE, top + 1);
  const span = scale.hi - scale.lo || 1;
  return bottom - ((energy - scale.lo) / span) * (bottom - top);
}

export const nullY = (height: number) => height - NULL_FROM_BOTTOM;

/** Distance in px between two neighbouring tracks (0 for a lone track). */
export function stepOf(count: number, width: number): number {
  return count > 1 ? Math.max(width - 2 * PAD_X, 0) / (count - 1) : 0;
}

/**
 * Click width of a dot: the largest that cannot reach a neighbour's (each dot owns half a step on
 * each side), capped at 24 px. The same track can also be chosen through its table row, and the
 * same bridge through its band, so a small dot in a very dense playlist costs nothing.
 */
export function hitWidth(step: number): number {
  return step > 0 ? Math.min(MAX_HIT, step) : MAX_HIT;
}

/**
 * Click width of every dot. An ordinary dot keeps `hitWidth(step)`. A seed's is at least as wide as
 * its visible dot (a click on something visible must select it), up to 24 px, and is stacked above
 * the ordinary dots; it is held back only so two seeds' click areas never overlap (each seed keeps
 * at most half the distance to the next seed on either side).
 */
export function hitWidths(xs: number[], isSeed: boolean[], step: number): number[] {
  const base = hitWidth(step);
  const seeds = xs.map((_, i) => i).filter((i) => isSeed[i]);
  const widths = xs.map(() => base);
  seeds.forEach((i, k) => {
    const wanted = Math.max(SEED_R * 2, base);
    const left = k > 0 ? xs[i] - xs[seeds[k - 1]] : Infinity;
    const right = k < seeds.length - 1 ? xs[seeds[k + 1]] - xs[i] : Infinity;
    widths[i] = Math.max(Math.min(wanted, left, right), 0.5);
  });
  return widths;
}

/** A seed is drawn large; an ordinary track shrinks with the room it has. */
export function dotRadius(step: number, isSeed: boolean): number {
  return isSeed ? SEED_R : Math.max(1.5, Math.min(3.5, step * 0.4));
}

/** Runs of two or more neighbouring tracks that all have an energy value: what the line draws. */
export function energyRuns(energies: (number | null)[]): number[][] {
  const runs: number[][] = [];
  let run: number[] = [];
  const close = () => { if (run.length >= 2) runs.push(run); run = []; };
  energies.forEach((energy, index) => {
    if (energy === null) close();
    else run.push(index);
  });
  close();
  return runs;
}

const num = (n: number) => String(+n.toFixed(2));

export function linePath(runs: number[][], xs: number[], ys: number[]): string {
  return runs.map((run) => run.map((i, k) => `${k === 0 ? "M" : "L"}${num(xs[i])} ${num(ys[i])}`).join("")).join("");
}

/** A bridge's band: from half a step before its first track to half a step after its last. */
export function bandSpan(bridge: MapBridge, xs: number[], step: number, width: number): { left: number; right: number } {
  const half = step > 0 ? step / 2 : 4;
  return { left: Math.max(0, xs[bridge.start] - half), right: Math.min(width, xs[bridge.end] + half) };
}

export function bandLabelFits(bandWidth: number, label: string, charW: number): boolean {
  return bandWidth >= label.length * charW + 8;
}

export interface SeedLabel { index: number; text: string; left: number; width: number }

/** Seed labels left to right: each one stays inside the box (a little in from its edges) and is dropped if it would touch the one before. */
export function keepSeedLabels(seeds: { index: number; x: number; text: string }[], width: number, charW: number): SeedLabel[] {
  const kept: SeedLabel[] = [];
  let previousRight = -Infinity;
  for (const seed of seeds) {
    const w = Math.min(MAX_SEED_LABEL_W, Math.ceil(seed.text.length * charW) + 2);
    const left = clamp(seed.x - w / 2, LABEL_EDGE, width - w - LABEL_EDGE);
    if (left < previousRight + LABEL_GAP) continue;
    kept.push({ index: seed.index, text: seed.text, left, width: w });
    previousRight = left + w;
  }
  return kept;
}

export interface PlacedBadge extends Rect { index: number; score: number }

/**
 * Badges sit above their handoff (between the two tracks it joins). A badge that would land on
 * another badge, a dot or a band label tries below the line, then further out, and the first free
 * spot inside the plot wins.
 */
export function placeBadges(a: {
  badges: MapBadge[];
  xs: number[];
  ys: number[];
  radii: number[];
  height: number;
  width: number;
  charW: number;
  obstacles: Rect[];
}): PlacedBadge[] {
  const dots: Rect[] = a.xs.map((x, i) => ({ left: x - a.radii[i], top: a.ys[i] - a.radii[i], width: a.radii[i] * 2, height: a.radii[i] * 2 }));
  const placed: PlacedBadge[] = [];
  for (const badge of a.badges) {
    const i = badge.index;
    if (i < 1 || i >= a.xs.length) continue;
    const text = badge.score.toFixed(2);
    const width = Math.ceil(text.length * a.charW) + 10;
    const left = clamp((a.xs[i - 1] + a.xs[i]) / 2 - width / 2, 0, a.width - width);
    const lo = Math.min(a.ys[i - 1], a.ys[i]);
    const hi = Math.max(a.ys[i - 1], a.ys[i]);
    const reach = Math.max(a.radii[i - 1], a.radii[i]) + 3;
    const step = BADGE_H + 2;
    const tops: number[] = [];
    for (let k = 0; k < 4; k++) tops.push(lo - reach - BADGE_H - k * step, hi + reach + k * step);
    const inside = tops.filter((top) => top >= 0 && top + BADGE_H <= a.height);
    const rect = (top: number): Rect => ({ left, top, width, height: BADGE_H });
    const free = inside.find((top) => ![...placed, ...a.obstacles, ...dots].some((other) => overlaps(rect(top), other)));
    const top = free ?? inside[0] ?? clamp(tops[0], 0, a.height - BADGE_H);
    placed.push({ index: i, score: badge.score, ...rect(top) });
  }
  return placed;
}

/** Energy with a sign and one decimal; a reading that rounds to nothing is plain 0.0. */
export function formatEnergy(energy: number): string {
  const rounded = Math.round(energy * 10) / 10;
  if (rounded === 0) return "0.0";
  return `${rounded > 0 ? "+" : "-"}${Math.abs(rounded).toFixed(1)}`;
}

/** What a dot says (its aria-label, title and the caption), leaving out what is unknown. */
export function dotLabel(point: MapPoint): string {
  const parts = [`Track ${point.index + 1}: ${point.title} by ${point.artist}`];
  if (point.energy !== null) parts.push(`energy ${formatEnergy(point.energy)}`);
  if (point.handoff !== null) parts.push(`handoff ${point.handoff.toFixed(2)}`);
  return parts.join(", ");
}

export function bandLabel(bridge: MapBridge): string {
  return `Bridge ${bridge.n}, tracks ${bridge.start + 1} to ${bridge.end + 1}`;
}
