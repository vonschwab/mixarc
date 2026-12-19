import { describe, expect, it } from "vitest";
import {
  PAD_X, MAX_HIT, BADGE_H,
  plotX, plotY, nullY, stepOf, hitWidth, dotRadius, energyRuns, linePath, bandSpan,
  keepSeedLabels, bandLabelFits, placeBadges, dotLabel, bandLabel, formatEnergy, hitWidths, SEED_R,
} from "./playlistMapLayout";
import type { MapPoint } from "./playlistMap";

const point = (index: number, over: Partial<MapPoint> = {}): MapPoint =>
  ({ index, x: 0, energy: 0, isSeed: false, handoff: null, title: `T${index}`, artist: `A${index}`, ...over });

describe("playlistMapLayout: positions", () => {
  it("puts the first and last track one margin in from the edges, and a lone track in the middle", () => {
    expect(plotX(0, 800)).toBe(PAD_X);
    expect(plotX(1, 800)).toBe(800 - PAD_X);
    expect(plotX(0.5, 800)).toBe(400);
  });

  it("never returns NaN for a box that is narrower than its margins", () => {
    expect(Number.isFinite(plotX(0.5, 10))).toBe(true);
    expect(Number.isFinite(stepOf(30, 10))).toBe(true);
  });

  it("puts higher energy higher on the plot and keeps it inside the box", () => {
    const scale = { lo: -1, hi: 1 };
    expect(plotY(1, scale, 200)).toBeLessThan(plotY(-1, scale, 200));
    for (const e of [-1, 0, 1]) {
      const y = plotY(e, scale, 84);
      expect(y).toBeGreaterThan(0);
      expect(y).toBeLessThan(84);
    }
    expect(nullY(84)).toBeGreaterThan(plotY(-1, scale, 84));
  });
});

describe("playlistMapLayout: hit areas", () => {
  it("gives a dot the full 24 px when there is room and the step otherwise", () => {
    expect(hitWidth(26.6)).toBe(MAX_HIT);
    expect(hitWidth(3.5)).toBe(3.5);
    expect(hitWidth(0)).toBe(MAX_HIT); // a lone track has no neighbour
  });

  it.each([2, 30, 200])("never lets neighbouring hit areas overlap, with %i tracks", (count) => {
    const step = stepOf(count, 700);
    const w = hitWidth(step);
    for (let i = 1; i < count; i++) {
      const left = plotX(i / (count - 1), 700) - w / 2;
      const previousRight = plotX((i - 1) / (count - 1), 700) + w / 2;
      expect(left).toBeGreaterThanOrEqual(previousRight - 1e-9);
    }
  });

  it("draws a seed bigger than any other track and shrinks ordinary dots in a dense playlist", () => {
    expect(dotRadius(25, true)).toBeGreaterThan(dotRadius(25, false));
    expect(dotRadius(3, false)).toBeLessThan(dotRadius(25, false));
    expect(dotRadius(0.1, false)).toBeGreaterThan(0);
  });
});

describe("playlistMapLayout: seed hit areas", () => {
  const layout = (count: number, seeds: number[], width = 700) => {
    const step = stepOf(count, width);
    const xs = Array.from({ length: count }, (_, i) => plotX(i / (count - 1), width));
    const isSeed = xs.map((_, i) => seeds.includes(i));
    return { step, xs, isSeed, widths: hitWidths(xs, isSeed, step) };
  };

  it("makes a seed's click area at least as wide as its dot at 200 tracks, where an ordinary dot's is a few px", () => {
    const { widths } = layout(200, [0, 14, 28, 42, 199]);
    for (const i of [0, 14, 28, 42, 199]) expect(widths[i]).toBeGreaterThanOrEqual(SEED_R * 2);
    expect(widths[5]).toBeLessThan(5);
  });

  it("keeps ordinary dots at min(24, step) and gives a seed the full 24 px when there is room", () => {
    const { widths, step } = layout(30, [0, 10, 29], 800);
    expect(widths[3]).toBe(hitWidth(step));
    expect(widths[10]).toBe(24);
  });

  it("never lets two seeds' click areas overlap, even when the seeds are neighbours", () => {
    const { widths, xs } = layout(200, [10, 11, 12, 50, 52, 120]);
    const seeds = [10, 11, 12, 50, 52, 120];
    for (let k = 1; k < seeds.length; k++) {
      const a = seeds[k - 1], b = seeds[k];
      expect(xs[b] - widths[b] / 2).toBeGreaterThanOrEqual(xs[a] + widths[a] / 2 - 1e-9);
    }
  });

  it("returns one finite positive width per track", () => {
    const { widths } = layout(2, [0, 1]);
    expect(widths).toHaveLength(2);
    for (const w of widths) { expect(Number.isFinite(w)).toBe(true); expect(w).toBeGreaterThan(0); }
  });
});

describe("playlistMapLayout: the line", () => {
  it("breaks at a track with no energy and draws runs of two or more", () => {
    expect(energyRuns([1, 2, null, 3, 4])).toEqual([[0, 1], [3, 4]]);
  });
  it("draws nothing for a lone track with energy between two without", () => {
    expect(energyRuns([null, 1, null, 2, 3])).toEqual([[3, 4]]);
    expect(energyRuns([1])).toEqual([]);
    expect(energyRuns([null, null])).toEqual([]);
  });
  it("writes one sub-path per run", () => {
    const d = linePath([[0, 1], [3, 4]], [0, 10, 20, 30, 40], [5, 6, 7, 8, 9]);
    expect(d.match(/M/g)).toHaveLength(2);
    expect(d).toBe("M0 5L10 6M30 8L40 9");
  });
});

describe("playlistMapLayout: bands", () => {
  it("spans from half a step before the first track to half a step after the last, inside the box", () => {
    const xs = [14, 40, 66, 92, 118];
    expect(bandSpan({ n: 1, start: 1, end: 2 }, xs, 26, 132)).toEqual({ left: 27, right: 79 });
    expect(bandSpan({ n: 2, start: 4, end: 4 }, xs, 26, 132)).toEqual({ left: 105, right: 131 });
  });
  it("labels a band only when its text fits", () => {
    expect(bandLabelFits(80, "Bridge 3", 6)).toBe(true);
    expect(bandLabelFits(30, "Bridge 3", 6)).toBe(false);
  });
});

describe("playlistMapLayout: seed labels", () => {
  const seeds = (xs: number[]) => xs.map((x, i) => ({ index: i, x, text: "Some Artist" }));

  it("keeps every label that fits and drops the one that would touch the previous one", () => {
    const kept = keepSeedLabels(seeds([14, 40, 400, 786]), 800, 6);
    expect(kept.map((k) => k.index)).toEqual([0, 2, 3]);
  });

  it("keeps labels inside the box, a little in from both edges", () => {
    const kept = keepSeedLabels(seeds([14, 786]), 800, 6);
    expect(kept[0].left).toBe(6);
    expect(kept[1].left + kept[1].width).toBeLessThanOrEqual(794);
  });

  it("never lets two kept labels overlap", () => {
    const kept = keepSeedLabels(seeds(Array.from({ length: 40 }, (_, i) => 14 + i * 19)), 800, 6);
    for (let i = 1; i < kept.length; i++) expect(kept[i].left).toBeGreaterThanOrEqual(kept[i - 1].left + kept[i - 1].width);
  });

  it("caps a long artist name", () => {
    const [label] = keepSeedLabels([{ index: 0, x: 400, text: "A".repeat(80) }], 800, 6);
    expect(label.width).toBeLessThanOrEqual(120);
  });
});

describe("playlistMapLayout: badges", () => {
  const rectsOverlap = (a: { left: number; top: number; width: number; height: number }, b: typeof a) =>
    a.left < b.left + b.width && b.left < a.left + a.width && a.top < b.top + b.height && b.top < a.top + a.height;

  it("puts a badge between its two tracks, above the line", () => {
    const [badge] = placeBadges({
      badges: [{ index: 1, score: 0.45 }], xs: [100, 130], ys: [90, 90], radii: [3, 3], height: 200, width: 300, charW: 6, obstacles: [],
    });
    expect(badge.left + badge.width / 2).toBeCloseTo(115);
    expect(badge.top + badge.height).toBeLessThanOrEqual(90 - 3);
    expect(badge.height).toBe(BADGE_H);
  });

  it("moves a badge below the line when there is no room above it", () => {
    const [badge] = placeBadges({
      badges: [{ index: 1, score: 0.45 }], xs: [100, 130], ys: [10, 10], radii: [3, 3], height: 200, width: 300, charW: 6, obstacles: [],
    });
    expect(badge.top).toBeGreaterThan(10);
  });

  it("keeps five neighbouring badges apart from each other, from dots, and inside the box", () => {
    const xs = Array.from({ length: 8 }, (_, i) => 14 + i * 26);
    const ys = xs.map(() => 60);
    const radii = xs.map(() => 3.5);
    const badges = [1, 2, 3, 4, 5].map((index) => ({ index, score: 0.4 }));
    const placed = placeBadges({ badges, xs, ys, radii, height: 120, width: 300, charW: 6, obstacles: [] });
    expect(placed).toHaveLength(5);
    for (let i = 0; i < placed.length; i++) {
      expect(placed[i].top).toBeGreaterThanOrEqual(0);
      expect(placed[i].top + placed[i].height).toBeLessThanOrEqual(120);
      for (let j = i + 1; j < placed.length; j++) expect(rectsOverlap(placed[i], placed[j]), `${i} vs ${j}`).toBe(false);
      xs.forEach((x, k) => {
        const dot = { left: x - radii[k], top: ys[k] - radii[k], width: radii[k] * 2, height: radii[k] * 2 };
        expect(rectsOverlap(placed[i], dot), `badge ${i} on dot ${k}`).toBe(false);
      });
    }
  });
});

describe("playlistMapLayout: words", () => {
  it("writes energy with a sign and one decimal", () => {
    expect(formatEnergy(0.44)).toBe("+0.4");
    expect(formatEnergy(-0.44)).toBe("-0.4");
    expect(formatEnergy(0.01)).toBe("0.0");
  });

  it("describes a dot and leaves out what is unknown", () => {
    expect(dotLabel(point(1, { energy: 0.4, handoff: 0.823 }))).toBe("Track 2: T1 by A1, energy +0.4, handoff 0.82");
    expect(dotLabel(point(2, { energy: null }))).toBe("Track 3: T2 by A2");
    expect(dotLabel(point(0, { energy: -0.2 }))).toBe("Track 1: T0 by A0, energy -0.2");
  });

  it("describes a bridge by its tracks", () => {
    expect(bandLabel({ n: 2, start: 4, end: 6 })).toBe("Bridge 2, tracks 5 to 7");
    expect(bandLabel({ n: 1, start: 3, end: 3 })).toBe("Bridge 1, tracks 4 to 4");
  });
});
