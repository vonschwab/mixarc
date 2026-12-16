import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, act } from "@testing-library/react";

// Restoring a job brings back its saved version, replacements included. A
// confirmation is only for an on-screen edit that was never saved.

const fixtures = vi.hoisted(() => {
  const track = (title: string) => ({
    position: 0, rating_key: title, artist: "Acetone", title, album: "York Blvd",
    duration_ms: 1000, file_path: "x/y.flac", genres: ["slowcore"],
  });
  // What the server returns for the job: the saved (edited) version.
  const saved = { name: "Saved", track_count: 1, tracks: [track("Sundown")], metrics: {}, edited: true };
  const summary = { name: "Saved", track_count: 1, metrics: {}, edited: true };
  const listed = { job_id: "j-1", status: "success", stage: "done", playlist_summary: summary, request_params: { mode: "artist" } };
  const full = { ...listed, playlist: saved };
  const impl: Record<string, ReturnType<typeof vi.fn>> = {
    jobs: vi.fn(async () => [listed]),
    job: vi.fn(async () => full),
    autocomplete: vi.fn(async () => ({ items: [], has_more: false })),
  };
  const api = new Proxy(impl, { get: (t, p: string) => (t[p] ??= vi.fn(async () => ({}))) });
  return { track, listed, full, api: api as typeof impl };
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

async function restoreJob() {
  fireEvent.click(screen.getByRole("button", { name: "restore" }));
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  fireEvent.click(screen.getByTestId("tab-mobile-playlist"));
}

async function openJobsWithCurrent(opts: { edited: boolean; unsaved?: boolean }) {
  localStorage.setItem("pg_current_playlist", JSON.stringify({
    name: "On screen", track_count: 1, job_id: "j-1", edited: opts.edited, metrics: {}, tracks: [fixtures.track("Replacement")],
  }));
  if (opts.unsaved) localStorage.setItem("pg_unsaved_edit", JSON.stringify("j-1"));
  render(<App />);
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  fireEvent.click(screen.getByTestId("tab-mobile-jobs"));
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("WebSocket", DeadWebSocket);
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  fixtures.api.job.mockClear();
});

describe("restoring a job", () => {
  it("shows the saved version without asking when the on-screen edit was saved", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await openJobsWithCurrent({ edited: true });
    await restoreJob();
    expect(confirm).not.toHaveBeenCalled();
    expect(screen.getByText("Sundown")).toBeTruthy();
  });

  it("fetches the full playlist, because the list only carries a summary", async () => {
    await openJobsWithCurrent({ edited: false });
    await restoreJob();
    expect(fixtures.api.job).toHaveBeenCalledWith("j-1");
    expect(screen.getByText("Sundown")).toBeTruthy();
  });

  it("asks first when an on-screen edit was never saved, and keeps it on a no", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await openJobsWithCurrent({ edited: true, unsaved: true });
    await restoreJob();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(confirm.mock.calls[0][0]).toMatch(/haven.t been saved/);
    expect(screen.getByText("Replacement")).toBeTruthy();
    expect(screen.queryByText("Sundown")).toBeNull();
  });

  it("restores after the owner agrees to lose the unsaved edit, and stops asking", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    await openJobsWithCurrent({ edited: true, unsaved: true });
    await restoreJob();
    expect(screen.getByText("Sundown")).toBeTruthy();
    expect(localStorage.getItem("pg_unsaved_edit")).not.toBe(JSON.stringify("j-1"));
    fireEvent.click(screen.getByTestId("tab-mobile-jobs"));
    await restoreJob();
    expect(confirm).toHaveBeenCalledTimes(1);
  });

  it("says so when the playlist is gone, and keeps the one on screen", async () => {
    fixtures.api.job.mockRejectedValueOnce(Object.assign(new Error("Job not found"), { status: 404 }));
    await openJobsWithCurrent({ edited: false });
    await restoreJob();
    expect(screen.getAllByText(/no longer saved/).length).toBeGreaterThan(0);
    expect(screen.getByText("Replacement")).toBeTruthy();
  });
});
