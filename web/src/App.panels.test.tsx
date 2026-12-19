import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, act } from "@testing-library/react";

// Desktop centre column: Settings folds to a reminder line, and the choice is remembered.

const fixtures = vi.hoisted(() => {
  // What a generation returns: a second playlist, with the map fields.
  const second = {
    name: "Second mix", track_count: 3, metrics: {},
    tracks: ["Uno", "Dos", "Tres"].map((title, position) => ({
      position, rating_key: `n${position}`, artist: "Other Artist", title, album: "Album", duration_ms: 1000,
      file_path: `x/${position}.flac`, genres: [], is_seed: position !== 1, energy: position / 2,
      transition_score: position === 0 ? null : 0.9,
    })),
  };
  const impl: Record<string, ReturnType<typeof vi.fn>> = {
    generate: vi.fn(async () => ({ job_id: "j-2" })),
    job: vi.fn(async () => ({ job_id: "j-2", status: "success", stage: "done", playlist: second })),
    jobs: vi.fn(async () => []),
    savePlaylist: vi.fn(async () => ({ job_id: "j-1", edited: true, replacement_count: 1, updated_at: 1 })),
    replaceSuggestions: vi.fn(async () => ({
      position: 2,
      candidates: [{
        track_id: "new-1", title: "Newcomer", artist: "By Newcomer", artist_key: "new-1", album: "New", genres: [],
        file_path: "/new-1.flac", duration_ms: 1000, incoming_transition: 0.6, outgoing_transition: 0.7, fit_score: 0.65, energy: 0.3,
      }],
    })),
    autocomplete: vi.fn(async () => ({ items: [], has_more: false })),
  };
  const api = new Proxy(impl, {
    get: (t, p: string) => (t[p] ??= vi.fn(async () => ({}))),
  });
  return { api: api as typeof impl };
});

vi.mock("./lib/api", () => ({ api: fixtures.api }));

import App from "./App";

class DeadWebSocket {
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  readyState = 0;
  constructor() {}
  send() {}
  close() {}
}

const STORED_PLAYLIST = {
  name: "Acetone — mix",
  track_count: 1,
  job_id: "j-1",
  tracks: [
    { position: 0, rating_key: "t1", artist: "Acetone", title: "Sundown", album: "York Blvd", duration_ms: 1000, file_path: "x/y.flac", genres: [] },
  ],
  metrics: {},
};

async function mountApp() {
  const view = render(<App />);
  // Flush the setup gate: until getSetupStatus resolves the generator tree is not mounted.
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  return view;
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("WebSocket", DeadWebSocket);
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  Element.prototype.scrollIntoView = () => {};
  window.matchMedia = vi.fn().mockImplementation((query: string) => ({
    matches: true,
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe("desktop Settings fold", () => {
  it("starts open when there is no playlist", async () => {
    await mountApp();
    expect(screen.getByTestId("fold-settings").getAttribute("aria-expanded")).toBe("true");
  });

  it("starts folded when a playlist is on screen", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(STORED_PLAYLIST));
    await mountApp();
    expect(screen.getByTestId("fold-settings").getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByTestId("settings-summary")).toBeTruthy();
  });

  it("remembers the listener's choice across a reload", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(STORED_PLAYLIST));
    const view = await mountApp();
    fireEvent.click(screen.getByTestId("fold-settings"));
    expect(screen.getByTestId("fold-settings").getAttribute("aria-expanded")).toBe("true");
    view.unmount();
    await mountApp();
    expect(screen.getByTestId("fold-settings").getAttribute("aria-expanded")).toBe("true");
  });

  it("keeps an artist typed before folding", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(STORED_PLAYLIST));
    await mountApp();
    fireEvent.click(screen.getByTestId("fold-settings")); // open
    fireEvent.change(screen.getByTestId("seed-input"), { target: { value: "Acetone" } });
    fireEvent.click(screen.getByTestId("fold-settings")); // fold
    fireEvent.click(screen.getByTestId("fold-settings")); // open again
    expect((screen.getByTestId("seed-input") as HTMLInputElement).value).toBe("Acetone");
  });
});

describe("desktop Seeds section", () => {
  const seeds = [
    { track_id: "a", title: "Alpha", artist: "Artist a", album: "Album a", genres: [], duration_ms: 1000, file_path: "/a.flac" },
    { track_id: "b", title: "Bravo", artist: "Artist b", album: "Album b", genres: [], duration_ms: 1000, file_path: "/b.flac" },
  ];

  it("shows the seed list as a foldable section in Seeds mode", async () => {
    localStorage.setItem("pg_mode", JSON.stringify("seeds"));
    localStorage.setItem("pg_seed_tracks", JSON.stringify(seeds));
    await mountApp();
    expect(screen.getByTestId("section-seeds")).toBeTruthy();
    expect(screen.getAllByTestId("seed-row")).toHaveLength(2);
    expect(screen.getByTestId("fold-seeds").textContent).toContain("2 seeds");
    fireEvent.click(screen.getByTestId("fold-seeds"));
    expect(screen.getByTestId("fold-seeds").getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByTestId("body-seeds").hasAttribute("hidden")).toBe(true);
    expect(screen.queryByTestId("resize-seeds")).toBeNull();
  });

  it("has no Seeds section in the other modes", async () => {
    localStorage.setItem("pg_mode", JSON.stringify("artist"));
    await mountApp();
    expect(screen.queryByTestId("section-seeds")).toBeNull();
    expect(screen.getByTestId("centre-stack")).toBeTruthy();
  });
});

describe("desktop Tracks warning mark", () => {
  const withRelaxation = {
    ...STORED_PLAYLIST,
    relaxations: [{ bridge: "a to b", relaxed: ["min_gap"], severity: "guideline" }],
  };
  const foldedTracks = { seedsH: 166, mapH: 224, folded: { seeds: false, map: false, tracks: true }, settingsFoldedWithPlaylist: null };

  it("stops counting a relaxation notice the listener dismissed", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(withRelaxation));
    localStorage.setItem("pg_centre_layout", JSON.stringify(foldedTracks));
    await mountApp();
    expect(screen.getByTestId("tracks-warnings").textContent).toBe("\u26a0 1");
    fireEvent.click(screen.getByTestId("fold-tracks")); // open
    fireEvent.click(screen.getByLabelText("Dismiss"));
    expect(screen.queryByText(/Relaxed to fit/)).toBeNull();
    fireEvent.click(screen.getByTestId("fold-tracks")); // fold again
    expect(screen.queryByTestId("tracks-warnings")).toBeNull();
  });
});

describe("desktop Map section", () => {
  // Seeds at 0 and 3 and 5 (as in the Map's own tests): two bridges, one weak handoff.
  const MAPPED = {
    name: "Mapped mix", track_count: 6, job_id: "j-1", metrics: {},
    tracks: [0, 1, 2, 3, 4, 5].map((position) => ({
      position, rating_key: `m${position}`, artist: `Artist ${position}`, title: `Song ${position}`, album: "Album",
      duration_ms: 1000, file_path: `x/${position}.flac`, genres: [],
      is_seed: [0, 3, 5].includes(position), energy: [0, 0.2, 0.4, 1, 0.5, 0][position],
      transition_score: position === 0 ? null : [0, 0.9, 0.8, 0.6, 0.75, 0.95][position],
    })),
  };
  const rows = () => screen.getAllByRole("row").slice(1);
  const lit = () => rows().filter((r) => r.getAttribute("data-highlighted") === "true").map((r) => r.textContent?.match(/Song \d/)?.[0]);

  it("shows the Map between Seeds and Tracks with its summary", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(MAPPED));
    await mountApp();
    expect(screen.getByTestId("section-map")).toBeTruthy();
    expect(screen.getByTestId("fold-map").textContent).toContain("6 tracks \u00b7 weakest handoff 0.60");
    expect(screen.getAllByTestId("map-dot")).toHaveLength(6);
  });

  it("highlights a bridge's rows when its band is clicked, and marks a row's dot when the row is clicked", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(MAPPED));
    await mountApp();
    expect(lit()).toEqual([]);
    fireEvent.click(screen.getAllByTestId("map-band")[0]);
    expect(lit()).toEqual(["Song 1", "Song 2"]);
    expect(screen.getByTestId("map-caption").textContent).toBe("Bridge 1, tracks 2 to 3");
    fireEvent.click(screen.getAllByTestId("map-band")[0]); // again: cleared
    expect(lit()).toEqual([]);

    fireEvent.click(rows()[4]);
    expect(lit()).toEqual(["Song 4"]);
    expect(screen.getAllByTestId("map-dot")[4].getAttribute("aria-pressed")).toBe("true");
    // A seed row marks its seed dot.
    fireEvent.click(rows()[3]);
    expect(screen.getAllByTestId("map-dot")[3].getAttribute("aria-pressed")).toBe("true");
    expect(screen.getAllByTestId("map-dot")[4].getAttribute("aria-pressed")).toBe("false");
  });

  it("clears the highlight when a different playlist is generated", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(MAPPED));
    await mountApp();
    fireEvent.click(screen.getAllByTestId("map-band")[1]);
    expect(lit()).toEqual(["Song 4"]);

    fireEvent.click(screen.getByTestId("fold-settings")); // open Settings to reach Generate
    fireEvent.change(screen.getByTestId("seed-input"), { target: { value: "Acetone" } });
    fireEvent.click(screen.getByRole("button", { name: "▸ Generate" }));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    await act(async () => { await vi.advanceTimersByTimeAsync(1500); });

    expect(screen.getByText("Uno")).toBeTruthy();
    expect(screen.getAllByTestId("map-dot")).toHaveLength(3);
    expect(rows().filter((r) => r.getAttribute("data-highlighted") === "true")).toEqual([]);
    expect(screen.getByTestId("map-caption").textContent).toBe("");
    expect(screen.queryAllByTestId("map-dot").filter((d) => d.getAttribute("aria-pressed") === "true")).toEqual([]);
  });

  it("keeps the picked bridge on its slots when one of its tracks is replaced", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(MAPPED));
    await mountApp();
    fireEvent.click(screen.getAllByTestId("map-band")[0]);
    expect(lit()).toEqual(["Song 1", "Song 2"]);
    fireEvent.contextMenu(screen.getByText("Song 2").closest("tr")!);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    fireEvent.click(screen.getByText("Replace this track…"));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    fireEvent.click(screen.getByRole("button", { name: "Newcomer" }));
    fireEvent.click(screen.getByRole("button", { name: "Replace" }));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByText("Newcomer")).toBeTruthy();
    expect(rows().filter((r) => r.getAttribute("data-highlighted") === "true").map((r) => r.textContent?.match(/Song 1|Newcomer/)?.[0])).toEqual(["Song 1", "Newcomer"]);
    expect(screen.getAllByTestId("map-band")[0].getAttribute("aria-pressed")).toBe("true");
  });

  it("says there is no map for a playlist without map fields, and still shows the tracks", async () => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(STORED_PLAYLIST));
    await mountApp();
    expect(screen.getByTestId("map-message").textContent).toContain("No map for this playlist");
    expect(screen.queryByTestId("map-plot")).toBeNull();
    expect(screen.getByTestId("track-table")).toBeTruthy();
    expect(screen.getByText("Sundown")).toBeTruthy();
    expect(screen.getByTestId("fold-map").textContent).toContain("1 track");
  });

  it("has no Map section before there is a playlist", async () => {
    await mountApp();
    expect(screen.queryByTestId("section-map")).toBeNull();
  });
});
