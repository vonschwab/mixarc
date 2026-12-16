import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, act } from "@testing-library/react";

// Restoring a job from the Jobs panel reloads the job's stored original, so it
// must not silently drop track replacements made since.

const fixtures = vi.hoisted(() => {
  const track = (title: string) => ({
    position: 0, rating_key: title, artist: "Acetone", title, album: "York Blvd",
    duration_ms: 1000, file_path: "x/y.flac", genres: ["slowcore"],
  });
  const original = { name: "Original", track_count: 1, tracks: [track("Sundown")], metrics: {} };
  const job = { job_id: "j-1", status: "success", stage: "done", playlist: original, request_params: { mode: "artist" } };
  const impl: Record<string, ReturnType<typeof vi.fn>> = {
    jobs: vi.fn(async () => [job]),
    job: vi.fn(async () => job),
    autocomplete: vi.fn(async () => ({ items: [], has_more: false })),
  };
  const api = new Proxy(impl, { get: (t, p: string) => (t[p] ??= vi.fn(async () => ({}))) });
  return { track, job, api: api as typeof impl };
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

async function openJobsWithCurrent(edited: boolean) {
  localStorage.setItem("pg_current_playlist", JSON.stringify({
    name: "Edited", track_count: 1, job_id: "j-1", edited, metrics: {}, tracks: [fixtures.track("Replacement")],
  }));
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
});

describe("restoring a job over an edited playlist", () => {
  it("asks first and keeps the edited playlist when declined", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await openJobsWithCurrent(true);
    await restoreJob();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(confirm.mock.calls[0][0]).toMatch(/replacements will be lost/);
    expect(screen.getByText("Replacement")).toBeTruthy();
    expect(screen.queryByText("Sundown")).toBeNull();
  });

  it("restores the original once the owner agrees", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    await openJobsWithCurrent(true);
    await restoreJob();
    expect(screen.getByText("Sundown")).toBeTruthy();
  });

  it("does not ask when nothing was edited", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await openJobsWithCurrent(false);
    await restoreJob();
    expect(confirm).not.toHaveBeenCalled();
    expect(screen.getByText("Sundown")).toBeTruthy();
  });
});
