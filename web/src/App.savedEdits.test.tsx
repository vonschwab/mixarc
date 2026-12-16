import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, act, within } from "@testing-library/react";

// Replacing a track saves the edited playlist for its job; the Jobs list is the
// server's list; restoring brings back the saved (edited) version.

const fixtures = vi.hoisted(() => {
  const track = (position: number, title: string, id = `k${position}`) => ({
    position, rating_key: id, artist: `Artist ${position}`, artist_key: `a${position}`, title, album: "Alb",
    duration_ms: 1000, file_path: `/${id}.flac`, genres: [], transition_score: position ? 0.5 : null,
  });
  const playlist = (name = "Mix") => ({
    name, track_count: 4, job_id: "j-1", metrics: { mean_transition: 0.5 },
    tracks: [track(0, "Crown"), track(1, "Disarm"), track(2, "Commercial"), track(3, "Slap")],
  });
  const candidate = (id: string, title: string) => ({
    track_id: id, title, artist: `By ${title}`, artist_key: id, album: "New", genres: [],
    file_path: `/${id}.flac`, duration_ms: 1000, incoming_transition: 0.6, outgoing_transition: 0.7, fit_score: 0.65,
  });
  const impl: Record<string, ReturnType<typeof vi.fn>> = {
    jobs: vi.fn(async (): Promise<unknown[]> => []),
    job: vi.fn(async (): Promise<unknown> => ({})),
    savePlaylist: vi.fn(async () => ({ job_id: "j-1", edited: true, replacement_count: 1, updated_at: 1 })),
    deleteJob: vi.fn(async () => ({ deleted: "x" })),
    clearJobs: vi.fn(async () => ({ cleared: 0, kept_edited: 0 })),
    replaceSuggestions: vi.fn(async () => ({ position: 1, candidates: [] as unknown[] })),
    autocomplete: vi.fn(async () => ({ items: [], has_more: false })),
  };
  const api = new Proxy(impl, { get: (t, p: string) => (t[p] ??= vi.fn(async () => ({}))) });
  return { track, playlist, candidate, api: api as typeof impl };
});

vi.mock("./lib/api", () => ({ api: fixtures.api }));

import App from "./App";

class DeadWebSocket {
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  readyState = 0;
  send() {}
  close() {}
}

const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(0); });

async function mountWithStoredPlaylist(stored: object = fixtures.playlist()) {
  localStorage.setItem("pg_current_playlist", JSON.stringify(stored));
  render(<App />);
  await tick();
  fireEvent.click(screen.getByTestId("tab-mobile-playlist"));
}

/** Right-click a track row, choose Replace, pick the candidate, confirm. */
async function replaceTrack(rowTitle: string, candidateId: string, candidateTitle: string, position: number) {
  fixtures.api.replaceSuggestions.mockResolvedValueOnce({
    position, candidates: [fixtures.candidate(candidateId, candidateTitle)],
  });
  fireEvent.contextMenu(screen.getByText(rowTitle).closest("tr")!);
  await tick();
  fireEvent.click(screen.getByText("Replace this track…"));
  await tick();
  await tick();
  fireEvent.click(screen.getByRole("button", { name: candidateTitle }));
  fireEvent.click(screen.getByRole("button", { name: "Replace" }));
  await tick();
}

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

const savedAs = (call: number) => fixtures.api.savePlaylist.mock.calls[call] as [string, ReturnType<typeof fixtures.playlist> & { edited?: boolean }];

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("WebSocket", DeadWebSocket);
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  Element.prototype.scrollIntoView = () => {};
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  for (const fn of Object.values(fixtures.api)) fn.mockClear();
  fixtures.api.savePlaylist.mockImplementation(async () => ({ job_id: "j-1", edited: true, replacement_count: 1, updated_at: 1 }));
  fixtures.api.jobs.mockImplementation(async () => []);
  fixtures.api.job.mockImplementation(async () => ({}));
});

describe("saving a replacement", () => {
  it("saves the edited playlist for its job", async () => {
    await mountWithStoredPlaylist();
    await replaceTrack("Disarm", "new-1", "Bus", 1);
    expect(screen.getByText("Bus")).toBeTruthy();
    expect(fixtures.api.savePlaylist).toHaveBeenCalledTimes(1);
    const [jobId, saved] = savedAs(0);
    expect(jobId).toBe("j-1");
    expect(saved.edited).toBe(true);
    expect(saved.tracks.map((t) => t.rating_key)).toEqual(["k0", "new-1", "k2", "k3"]);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("saves quick successive replacements in order with the last one winning", async () => {
    const first = deferred<unknown>();
    fixtures.api.savePlaylist.mockImplementationOnce(() => first.promise as never);
    await mountWithStoredPlaylist();
    await replaceTrack("Disarm", "new-1", "Bus", 1);
    await replaceTrack("Commercial", "new-2", "Reins", 2);
    // The first request is still in flight: the second waits behind it.
    expect(fixtures.api.savePlaylist).toHaveBeenCalledTimes(1);
    await act(async () => { first.resolve({}); await vi.advanceTimersByTimeAsync(0); });
    expect(fixtures.api.savePlaylist).toHaveBeenCalledTimes(2);
    expect(savedAs(1)[1].tracks.map((t) => t.rating_key)).toEqual(["k0", "new-1", "new-2", "k3"]);
  });

  it("keeps the change on screen and says plainly when saving fails", async () => {
    fixtures.api.savePlaylist.mockRejectedValueOnce(Object.assign(new Error("MixArc could not reach its saved playlists."), { status: 503 }));
    await mountWithStoredPlaylist();
    await replaceTrack("Disarm", "new-1", "Bus", 1);
    expect(screen.getByText("Bus")).toBeTruthy();
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toMatch(/couldn.t save your replacement/i);
    expect(alert.textContent).toMatch(/still on screen/i);
    // The next replacement carries the whole playlist, so it saves both.
    await replaceTrack("Commercial", "new-2", "Reins", 2);
    expect(fixtures.api.savePlaylist).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("explains a playlist from before saving was added, and keeps working", async () => {
    fixtures.api.savePlaylist.mockRejectedValueOnce(Object.assign(new Error("Job not found"), { status: 404 }));
    await mountWithStoredPlaylist();
    await replaceTrack("Disarm", "new-1", "Bus", 1);
    const alert = screen.getByRole("alert").textContent ?? "";
    expect(alert).toMatch(/before saving was added/);
    expect(alert).toMatch(/only in this browser/);
    expect(alert).not.toMatch(/Job not found/);
    expect(screen.getByText("Bus")).toBeTruthy();
    // The edited playlist still survives a reload from this browser.
    expect(JSON.parse(localStorage.getItem("pg_current_playlist")!).tracks[1].rating_key).toBe("new-1");
  });
});

describe("the Jobs list", () => {
  const summary = (id: string, over: Record<string, unknown> = {}) => ({
    job_id: id, status: "success", stage: "done", created_at: Date.now() / 1000 - Number(id.replace(/\D/g, "") || 0),
    request_params: { mode: "artist" },
    playlist_summary: { name: `Mix ${id}`, track_count: 30, metrics: {} }, ...over,
  });

  async function openJobs() {
    render(<App />);
    await tick();
    fireEvent.click(screen.getByTestId("tab-mobile-jobs"));
    await tick();
  }

  it("is the server's list: no 30-row cap, nothing resurrected from old browser storage", async () => {
    localStorage.setItem("pg_jobs_history", JSON.stringify([{ job_id: "zombie", status: "running", stage: "x" }]));
    fixtures.api.jobs.mockResolvedValue(Array.from({ length: 45 }, (_, i) => summary(`s${i + 1}`)));
    await openJobs();
    expect(screen.getAllByTestId("job-row")).toHaveLength(45);
    expect(screen.queryByText("zombie")).toBeNull();
    expect(localStorage.getItem("pg_jobs_history")).toBeNull();
  });

  it("marks an edited playlist", async () => {
    fixtures.api.jobs.mockResolvedValue([summary("s1", { playlist_summary: { name: "Edited mix", track_count: 30, metrics: {}, edited: true } })]);
    await openJobs();
    expect(within(screen.getByTestId("job-row")).getByText("edited")).toBeTruthy();
  });

  it("removes one row through the server, then shows the server's list", async () => {
    fixtures.api.jobs.mockResolvedValueOnce([summary("s1"), summary("s2")]);
    await openJobs();
    fixtures.api.jobs.mockResolvedValue([summary("s2")]);
    fireEvent.click(within(screen.getAllByTestId("job-row")[0]).getByTestId("job-remove"));
    await tick();
    expect(fixtures.api.deleteJob).toHaveBeenCalledWith("s1");
    expect(screen.getAllByTestId("job-row")).toHaveLength(1);
    expect(screen.queryByText("Mix s1")).toBeNull();
  });

  it("says why a removal failed and leaves the row", async () => {
    fixtures.api.jobs.mockResolvedValue([summary("s1")]);
    await openJobs();
    fixtures.api.deleteJob.mockRejectedValueOnce(Object.assign(new Error("That job is still running."), { status: 409 }));
    fireEvent.click(screen.getByTestId("job-remove"));
    await tick();
    expect(screen.getAllByText(/still running/).length).toBeGreaterThan(0);
    expect(screen.getAllByTestId("job-row")).toHaveLength(1);
  });

  it("after Clear shows what the server kept", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const edited = summary("s3", { playlist_summary: { name: "Kept", track_count: 30, metrics: {}, edited: true } });
    fixtures.api.jobs.mockResolvedValueOnce([summary("s1"), summary("s2"), edited]);
    await openJobs();
    fixtures.api.jobs.mockResolvedValue([edited]);
    fireEvent.click(screen.getByTestId("jobs-clear"));
    await tick();
    expect(fixtures.api.clearJobs).toHaveBeenCalledTimes(1);
    const rows = screen.getAllByTestId("job-row");
    expect(rows).toHaveLength(1);
    expect(rows[0].textContent).toContain("Kept");
  });
});
