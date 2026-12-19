import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, within } from "@testing-library/react";
import { PlaylistMap } from "./PlaylistMap";
import type { MapSelection } from "../lib/playlistMap";
import type { TrackOut } from "../lib/types";

afterEach(() => cleanup());

const t = (i: number, o: Partial<TrackOut> = {}): TrackOut =>
  ({ position: i, rating_key: `k${i}`, artist: `A${i}`, title: `T${i}`, album: "", duration_ms: 1, file_path: "", genres: [], ...o });

// Task 2's six-track playlist: seeds at 0, 3 and 5, bridges of two tracks and one, one weak handoff.
const SIX = [
  t(0, { is_seed: true, energy: 0 }), t(1, { is_seed: false, energy: 0.2, transition_score: 0.9 }),
  t(2, { is_seed: false, energy: 0.4, transition_score: 0.8 }), t(3, { is_seed: true, energy: 1, transition_score: 0.6 }),
  t(4, { is_seed: false, energy: 0.5, transition_score: 0.75 }), t(5, { is_seed: true, energy: 0, transition_score: 0.95 }),
];

function renderMap(tracks: TrackOut[], over: { selection?: MapSelection | null; onSelect?: (s: MapSelection | null) => void; interactive?: boolean } = {}) {
  const onSelect = over.onSelect ?? vi.fn();
  render(<PlaylistMap tracks={tracks} selection={over.selection ?? null} onSelect={onSelect} interactive={over.interactive} />);
  return { onSelect };
}

const box = (el: HTMLElement) => ({ left: parseFloat(el.style.left), width: parseFloat(el.style.width) });

describe("PlaylistMap drawing", () => {
  it("draws one dot per track, bigger filled seeds, a band per bridge, a badge on the weak handoff and a label per seed", () => {
    renderMap(SIX);
    expect(screen.getByTestId("map-plot")).toBeTruthy();
    expect(screen.getAllByTestId("map-dot")).toHaveLength(6);
    expect(screen.getAllByTestId("map-dot").filter((d) => d.getAttribute("data-seed") === "true")).toHaveLength(3);
    expect(screen.getAllByTestId("map-band")).toHaveLength(2);
    expect(screen.getAllByTestId("map-badge").map((b) => b.textContent)).toEqual(["0.60"]);
    expect(screen.getAllByTestId("map-seed-label").map((l) => l.textContent)).toEqual(["A0", "A3", "A5"]);
    expect(screen.getByTestId("map-line").getAttribute("data-segments")).toBe("1");
  });

  it("labels a band Bridge n when there is room", () => {
    renderMap(SIX);
    expect(screen.getAllByTestId("map-band")[0].textContent).toContain("Bridge 1");
  });

  it("breaks the line at a track with no energy and still draws that track", () => {
    renderMap([0, 1, 2, 3, 4].map((i) => t(i, { is_seed: i === 0 || i === 4, energy: i === 2 ? null : i / 4 })));
    expect(screen.getAllByTestId("map-dot")).toHaveLength(5);
    expect(screen.getByTestId("map-line").getAttribute("data-segments")).toBe("2");
    const bare = screen.getAllByTestId("map-dot")[2];
    expect(bare.getAttribute("data-energy")).toBe("none");
  });

  it("draws no line for a lone track with energy between two without", () => {
    renderMap([t(0, { is_seed: true, energy: null }), t(1, { is_seed: false, energy: 0.3 }), t(2, { is_seed: true, energy: null })]);
    expect(screen.getAllByTestId("map-dot")).toHaveLength(3);
    expect(screen.getByTestId("map-line").getAttribute("data-segments")).toBe("0");
  });

  it("draws 200 tracks with the five weakest handoffs marked", () => {
    renderMap(Array.from({ length: 200 }, (_, i) => t(i, { is_seed: i % 25 === 0, energy: Math.sin(i), transition_score: 0.6 })));
    expect(screen.getAllByTestId("map-dot")).toHaveLength(200);
    expect(screen.getAllByTestId("map-badge")).toHaveLength(5);
  });

  it("draws a lone track as one dot with no badge", () => {
    renderMap([t(0, { is_seed: true, energy: 0.1, transition_score: 0.1 })]);
    expect(screen.getAllByTestId("map-dot")).toHaveLength(1);
    expect(screen.queryAllByTestId("map-badge")).toHaveLength(0);
  });

  it("gives each ordinary dot a hit area that never overlaps its neighbour, at most 24 px (a seed's is wider and stacked above)", () => {
    renderMap(Array.from({ length: 200 }, (_, i) => t(i, { is_seed: i % 25 === 0, energy: Math.sin(i / 7), transition_score: 0.9 })));
    const all = screen.getAllByTestId("map-dot");
    const plain = all.filter((d) => d.getAttribute("data-seed") !== "true").map(box);
    // Neighbours in the playlist (not across a seed, whose own area sits above its two neighbours).
    all.forEach((d, i) => {
      if (i === 0 || d.getAttribute("data-seed") === "true" || all[i - 1].getAttribute("data-seed") === "true") return;
      const a = box(all[i - 1]);
      expect(box(d).left).toBeGreaterThanOrEqual(a.left + a.width - 1e-6);
    });
    for (const d of plain) expect(d.width).toBeLessThanOrEqual(24);
    for (const d of all.map(box)) expect(d.width).toBeLessThanOrEqual(24);
  });

  it("gives every dot the full 24 px in a 30-track playlist", () => {
    renderMap(Array.from({ length: 30 }, (_, i) => t(i, { is_seed: i % 5 === 0, energy: Math.sin(i), transition_score: 0.9 })));
    for (const d of screen.getAllByTestId("map-dot").map(box)) expect(d.width).toBe(24);
  });

  it("never lets two seed labels overlap in a dense playlist", () => {
    renderMap(Array.from({ length: 200 }, (_, i) => t(i, { is_seed: i % 6 === 0, artist: `Artist number ${i}`, energy: Math.sin(i), transition_score: 0.9 })));
    const labels = screen.getAllByTestId("map-seed-label").map(box);
    expect(labels.length).toBeGreaterThan(2);
    expect(labels.length).toBeLessThan(34);
    for (let i = 1; i < labels.length; i++) expect(labels[i].left).toBeGreaterThanOrEqual(labels[i - 1].left + labels[i - 1].width);
    for (const l of labels) { expect(l.left).toBeGreaterThanOrEqual(0); expect(l.left + l.width).toBeLessThanOrEqual(800); }
  });
});

describe("PlaylistMap selecting", () => {
  it("selects the second bridge by clicking its band", () => {
    const { onSelect } = renderMap(SIX);
    fireEvent.click(screen.getAllByTestId("map-band")[1]);
    expect(onSelect).toHaveBeenCalledWith({ kind: "bridge", bridge: 1 });
  });

  it("selects a seed with Enter, once", () => {
    const { onSelect } = renderMap(SIX);
    const seed = screen.getAllByTestId("map-dot")[3];
    seed.focus();
    fireEvent.keyDown(seed, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledTimes(1);
    expect(onSelect).toHaveBeenCalledWith({ kind: "seed", index: 3 });
  });

  it("ignores a held-down Enter: it selects once, not on every key repeat", () => {
    const { onSelect } = renderMap(SIX);
    const seed = screen.getAllByTestId("map-dot")[3];
    fireEvent.keyDown(seed, { key: "Enter" });
    fireEvent.keyDown(seed, { key: "Enter", repeat: true });
    fireEvent.keyDown(seed, { key: "Enter", repeat: true });
    expect(onSelect).toHaveBeenCalledTimes(1);
  });

  it("selects an ordinary track by clicking its dot", () => {
    const { onSelect } = renderMap(SIX);
    fireEvent.click(screen.getAllByTestId("map-dot")[1]);
    expect(onSelect).toHaveBeenCalledWith({ kind: "track", index: 1 });
  });

  it("presses the selected seed, says so in the caption, and clears on a second click", () => {
    const { onSelect } = renderMap(SIX, { selection: { kind: "seed", index: 3 } });
    const dot = screen.getAllByTestId("map-dot")[3];
    expect(dot.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getAllByTestId("map-dot").filter((d) => d.getAttribute("aria-pressed") === "true")).toHaveLength(1);
    const caption = screen.getByTestId("map-caption");
    expect(caption.textContent).toBe("Track 4: T3 by A3, energy +1.0, handoff 0.60");
    expect(caption.getAttribute("aria-live")).toBe("polite");
    fireEvent.click(dot);
    expect(onSelect).toHaveBeenCalledWith(null);
  });

  it("marks the dot of a track chosen in the table", () => {
    renderMap(SIX, { selection: { kind: "track", index: 2 } });
    expect(screen.getAllByTestId("map-dot")[2].getAttribute("aria-pressed")).toBe("true");
  });

  it("presses the selected band and describes it in the caption", () => {
    const { onSelect } = renderMap(SIX, { selection: { kind: "bridge", bridge: 0 } });
    const band = screen.getAllByTestId("map-band")[0];
    expect(band.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getAllByTestId("map-band")[1].getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByTestId("map-caption").textContent).toBe("Bridge 1, tracks 2 to 3");
    fireEvent.click(band);
    expect(onSelect).toHaveBeenCalledWith(null);
  });

  it("has an empty caption when nothing is selected, and none for a selection that points at nothing", () => {
    renderMap(SIX);
    expect(screen.getByTestId("map-caption").textContent).toBe("");
    cleanup();
    renderMap(SIX, { selection: { kind: "track", index: 99 } });
    expect(screen.getByTestId("map-caption").textContent).toBe("");
  });

  it("names every dot and band for assistive technology and gives the same words as a title", () => {
    renderMap(SIX);
    const dot = screen.getAllByTestId("map-dot")[1];
    expect(dot.getAttribute("aria-label")).toBe("Track 2: T1 by A1, energy +0.2, handoff 0.90");
    expect(dot.getAttribute("title")).toBe(dot.getAttribute("aria-label"));
    const band = screen.getAllByTestId("map-band")[1];
    expect(band.getAttribute("aria-label")).toBe("Bridge 2, tracks 5 to 5");
    expect(band.getAttribute("title")).toBe(band.getAttribute("aria-label"));
  });

  it("leaves out what is unknown", () => {
    renderMap([t(0, { is_seed: true, energy: 0.5 }), t(1, { is_seed: false, energy: null })]);
    expect(screen.getAllByTestId("map-dot")[1].getAttribute("aria-label")).toBe("Track 2: T1 by A1");
  });

  it("makes every dot and band a button", () => {
    renderMap(SIX);
    expect(screen.getAllByRole("button")).toHaveLength(8);
  });

  it("gives the caption its full text as a tooltip, since a long one is clipped", () => {
    renderMap(SIX, { selection: { kind: "seed", index: 3 } });
    expect(screen.getByTestId("map-caption").getAttribute("title")).toBe("Track 4: T3 by A3, energy +1.0, handoff 0.60");
    cleanup();
    renderMap(SIX);
    expect(screen.getByTestId("map-caption").hasAttribute("title")).toBe(false);
  });

  it("is display-only when not interactive: no buttons, no caption, nothing to select", () => {
    const { onSelect } = renderMap(SIX, { interactive: false });
    expect(screen.queryAllByRole("button")).toHaveLength(0);
    expect(screen.getAllByTestId("map-dot")).toHaveLength(6);
    expect(screen.getAllByTestId("map-band")).toHaveLength(2);
    fireEvent.click(screen.getAllByTestId("map-dot")[1]);
    expect(onSelect).not.toHaveBeenCalled();
  });
});

describe("PlaylistMap keyboard: two tab stops", () => {
  const stops = (id: string) => screen.getAllByTestId(id).filter((el) => el.getAttribute("tabindex") === "0");
  const others = (id: string) => screen.getAllByTestId(id).filter((el) => el.getAttribute("tabindex") === "-1");

  it("makes the bands one tab stop and the dots another, each in a named group", () => {
    renderMap(SIX);
    expect(stops("map-band")).toEqual([screen.getAllByTestId("map-band")[0]]);
    expect(others("map-band")).toHaveLength(1);
    expect(stops("map-dot")).toEqual([screen.getAllByTestId("map-dot")[0]]);
    expect(others("map-dot")).toHaveLength(5);
    expect(screen.getByRole("group", { name: "Bridges" })).toBeTruthy();
    expect(screen.getByRole("group", { name: "Tracks" })).toBeTruthy();
    expect(screen.getByRole("group", { name: "Bridges" }).contains(screen.getAllByTestId("map-band")[1])).toBe(true);
    expect(screen.getByRole("group", { name: "Tracks" }).contains(screen.getAllByTestId("map-dot")[5])).toBe(true);
  });

  it("puts the tab stop on the selected member of a group", () => {
    renderMap(SIX, { selection: { kind: "seed", index: 3 } });
    expect(stops("map-dot")).toEqual([screen.getAllByTestId("map-dot")[3]]);
    expect(stops("map-band")).toEqual([screen.getAllByTestId("map-band")[0]]);
    cleanup();
    renderMap(SIX, { selection: { kind: "bridge", bridge: 1 } });
    expect(stops("map-band")).toEqual([screen.getAllByTestId("map-band")[1]]);
    expect(stops("map-dot")).toEqual([screen.getAllByTestId("map-dot")[0]]);
  });

  it("moves between dots with the arrow keys, Home and End, without selecting", () => {
    const { onSelect } = renderMap(SIX);
    const dots = screen.getAllByTestId("map-dot");
    dots[0].focus();
    fireEvent.keyDown(dots[0], { key: "ArrowRight" });
    expect(document.activeElement).toBe(dots[1]);
    fireEvent.keyDown(dots[1], { key: "ArrowRight" });
    expect(document.activeElement).toBe(dots[2]);
    fireEvent.keyDown(dots[2], { key: "ArrowLeft" });
    expect(document.activeElement).toBe(dots[1]);
    fireEvent.keyDown(dots[1], { key: "End" });
    expect(document.activeElement).toBe(dots[5]);
    fireEvent.keyDown(dots[5], { key: "ArrowRight" }); // stops at the end
    expect(document.activeElement).toBe(dots[5]);
    fireEvent.keyDown(dots[5], { key: "Home" });
    expect(document.activeElement).toBe(dots[0]);
    fireEvent.keyDown(dots[0], { key: "ArrowLeft" });
    expect(document.activeElement).toBe(dots[0]);
    expect(onSelect).not.toHaveBeenCalled();
  });

  it("moves between bands the same way, and never from one group to the other", () => {
    renderMap(SIX);
    const bands = screen.getAllByTestId("map-band");
    bands[0].focus();
    fireEvent.keyDown(bands[0], { key: "ArrowRight" });
    expect(document.activeElement).toBe(bands[1]);
    fireEvent.keyDown(bands[1], { key: "ArrowRight" });
    expect(document.activeElement).toBe(bands[1]);
    fireEvent.keyDown(bands[1], { key: "Home" });
    expect(document.activeElement).toBe(bands[0]);
  });

  it("keeps the tab stop on the member that was last focused", () => {
    renderMap(SIX);
    const dots = screen.getAllByTestId("map-dot");
    dots[0].focus();
    fireEvent.keyDown(dots[0], { key: "ArrowRight" });
    fireEvent.keyDown(dots[1], { key: "ArrowRight" });
    expect(stops("map-dot")).toEqual([dots[2]]);
    expect(others("map-dot")).toHaveLength(5);
  });

  it("follows a selection made elsewhere (a table row) with its tab stop", () => {
    const view = render(<PlaylistMap tracks={SIX} selection={null} onSelect={() => {}} />);
    expect(stops("map-dot")).toEqual([screen.getAllByTestId("map-dot")[0]]);
    view.rerender(<PlaylistMap tracks={SIX} selection={{ kind: "track", index: 4 }} onSelect={() => {}} />);
    expect(stops("map-dot")).toEqual([screen.getAllByTestId("map-dot")[4]]);
  });

  it("leaves the other keys alone, so Tab and typing still work", () => {
    renderMap(SIX);
    const dots = screen.getAllByTestId("map-dot");
    dots[0].focus();
    expect(fireEvent.keyDown(dots[0], { key: "Tab" })).toBe(true); // not default-prevented
    expect(document.activeElement).toBe(dots[0]);
  });

  it("has no tab stops at all when display-only", () => {
    renderMap(SIX, { interactive: false });
    expect(screen.queryByRole("group", { name: "Bridges" })).toBeNull();
    expect(screen.queryByRole("group", { name: "Tracks" })).toBeNull();
    for (const el of screen.getAllByTestId("map-dot")) expect(el.hasAttribute("tabindex")).toBe(false);
  });
});

describe("PlaylistMap seed click areas", () => {
  it("gives a seed's button at least its dot's width at 200 tracks, above the ordinary dots", () => {
    renderMap(Array.from({ length: 200 }, (_, i) => t(i, { is_seed: i % 14 === 0, energy: Math.sin(i / 7), transition_score: 0.9 })));
    const dots = screen.getAllByTestId("map-dot");
    const seeds = dots.filter((d) => d.getAttribute("data-seed") === "true");
    for (const seed of seeds) expect(parseFloat(seed.style.width)).toBeGreaterThanOrEqual(12);
    for (const seed of seeds) expect(seed.className).toContain("z-10");
    expect(parseFloat(dots[5].style.width)).toBeLessThan(5);
    const boxes = seeds.map(box);
    for (let i = 1; i < boxes.length; i++) expect(boxes[i].left).toBeGreaterThanOrEqual(boxes[i - 1].left + boxes[i - 1].width - 1e-6);
  });
});

describe("PlaylistMap without a plot", () => {
  it("says so for a playlist made before the map existed", () => {
    renderMap([t(0), t(1)]);
    expect(screen.getByTestId("map-message").textContent).toBe(
      "No map for this playlist. It was made before the map existed, or MixArc has not been restarted since the map was added. Generate again to see it.",
    );
    expect(screen.queryByTestId("map-plot")).toBeNull();
  });

  it("says so when no track has an energy reading", () => {
    renderMap([t(0, { is_seed: true, energy: null }), t(1, { is_seed: false, energy: null })]);
    expect(screen.getByTestId("map-message").textContent).toBe("None of these tracks has an energy reading, so there is no line to draw.");
    expect(screen.queryByTestId("map-plot")).toBeNull();
  });

  it("shows nothing for an empty playlist", () => {
    const { container } = render(<PlaylistMap tracks={[]} selection={null} onSelect={() => {}} />);
    expect(container.textContent).toBe("");
    expect(within(container).queryByTestId("map-plot")).toBeNull();
  });
});
