import { expect, it } from "vitest";
import { buildMapModel, selectionRange } from "./playlistMap";
import type { TrackOut } from "./types";

const t = (i: number, o: Partial<TrackOut> = {}): TrackOut =>
  ({ position: i, rating_key: `k${i}`, artist: `A${i}`, title: `T${i}`, album: "", duration_ms: 1, file_path: "", genres: [], ...o });

it("splits a playlist into seeds and the bridges between them", () => {
  const m = buildMapModel([
    t(0, { is_seed: true, energy: 0 }), t(1, { is_seed: false, energy: 0.2, transition_score: 0.9 }),
    t(2, { is_seed: false, energy: 0.4, transition_score: 0.8 }), t(3, { is_seed: true, energy: 1, transition_score: 0.6 }),
    t(4, { is_seed: false, energy: 0.5, transition_score: 0.75 }), t(5, { is_seed: true, energy: 0, transition_score: 0.95 }),
  ]);
  expect(m.state).toBe("ok");
  expect(m.bridges).toEqual([{ n: 1, start: 1, end: 2 }, { n: 2, start: 4, end: 4 }]);
  expect(m.badges).toEqual([{ index: 3, score: 0.6 }]);
  expect(m.weakest).toBe(0.6);
  expect(m.points.map((p) => p.x)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
});
it("marks only the five weakest handoffs under 0.70, in track order", () => {
  const scores = [0.69, 0.5, 0.68, 0.4, 0.67, 0.3, 0.66, 0.2];   // eight under the line
  const m = buildMapModel([t(0, { energy: 0 }), ...scores.map((s, i) => t(i + 1, { energy: 0, transition_score: s }))]);
  expect(m.badges.map((b) => b.score)).toEqual([0.5, 0.4, 0.3, 0.66, 0.2]);
});
it("does not mark a handoff of exactly 0.70", () => {
  expect(buildMapModel([t(0, { energy: 0 }), t(1, { energy: 0, transition_score: 0.7 })]).badges).toEqual([]);
});
it("ignores the score on the first track", () => {
  expect(buildMapModel([t(0, { energy: 0, transition_score: 0.1 }), t(1, { energy: 0, transition_score: 0.9 })]).weakest).toBe(0.9);
});
it("says when the playlist predates the map", () => { expect(buildMapModel([t(0), t(1)]).state).toBe("before-map"); });
it("says when no track has an energy reading", () => {
  expect(buildMapModel([t(0, { is_seed: true, energy: null }), t(1, { is_seed: false, energy: null })]).state).toBe("no-energy");
});
it("keeps a gap for a track without energy", () => {
  const m = buildMapModel([t(0, { energy: 0 }), t(1, { energy: null }), t(2, { energy: 1 })]);
  expect(m.state).toBe("ok"); expect(m.points[1].energy).toBeNull();
});
it("draws one track without dividing by zero", () => {
  const m = buildMapModel([t(0, { is_seed: true, energy: 0.3 })]);
  expect(m.points[0].x).toBe(0.5); expect(m.bridges).toEqual([]); expect(m.badges).toEqual([]);
  expect(Number.isFinite(m.scale!.lo) && Number.isFinite(m.scale!.hi)).toBe(true);
});
it("never gives a flat playlist a zero-height scale", () => {
  const m = buildMapModel([t(0, { energy: 0.3 }), t(1, { energy: 0.3 })]);
  expect(m.scale!.hi - m.scale!.lo).toBeGreaterThanOrEqual(1.5);
  expect((m.scale!.hi + m.scale!.lo) / 2).toBeCloseTo(0.3);
});
it("has no bridges when no track is marked as a seed", () => {
  expect(buildMapModel([t(0, { energy: 0 }), t(1, { energy: 1 })]).bridges).toEqual([]);
});
it("handles 200 tracks", () => {
  const m = buildMapModel(Array.from({ length: 200 }, (_, i) => t(i, { is_seed: i % 25 === 0, energy: Math.sin(i), transition_score: 0.6 })));
  expect(m.points).toHaveLength(200); expect(m.badges).toHaveLength(5);
});
it("turns a selection into track rows", () => {
  const m = buildMapModel([t(0, { is_seed: true, energy: 0 }), t(1, { is_seed: false, energy: 0 }), t(2, { is_seed: false, energy: 0 }), t(3, { is_seed: true, energy: 0 })]);
  expect(selectionRange(m, { kind: "seed", index: 3 })).toEqual({ start: 3, end: 3 });
  expect(selectionRange(m, { kind: "bridge", bridge: 0 })).toEqual({ start: 1, end: 2 });
  expect(selectionRange(m, { kind: "track", index: 2 })).toEqual({ start: 2, end: 2 });
  expect(selectionRange(m, { kind: "bridge", bridge: 9 })).toBeNull();
  expect(selectionRange(m, null)).toBeNull();
});
