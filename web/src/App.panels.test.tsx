import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, act } from "@testing-library/react";

// Desktop centre column: Settings folds to a reminder line, and the choice is remembered.

const fixtures = vi.hoisted(() => {
  const impl: Record<string, ReturnType<typeof vi.fn>> = {
    generate: vi.fn(async () => ({ job_id: "j-1" })),
    jobs: vi.fn(async () => []),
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
