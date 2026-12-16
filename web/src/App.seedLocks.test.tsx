import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, act } from "@testing-library/react";

// Seed locks (First / Last) through the whole App: pressing, persistence across a
// reload, cleanup when seeds go, and what reaches POST /api/generate.

const fixtures = vi.hoisted(() => {
  const impl: Record<string, ReturnType<typeof vi.fn>> = {
    generate: vi.fn(async () => ({ job_id: "j-1" })),
    job: vi.fn(async (): Promise<unknown> => ({ job_id: "j-1", status: "running" })),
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
  send() {}
  close() {}
}

function seedRow(id: string, title: string) {
  return { track_id: id, title, artist: `Artist ${id}`, album: `Album ${id}`, genres: [], duration_ms: 1000, file_path: `/${id}.flac` };
}

const SEEDS = [seedRow("a", "Alpha"), seedRow("b", "Bravo"), seedRow("c", "Charlie")];

function stage(seeds = SEEDS, locks?: unknown) {
  localStorage.setItem("pg_mode", JSON.stringify("seeds"));
  localStorage.setItem("pg_seed_tracks", JSON.stringify(seeds));
  if (locks !== undefined) localStorage.setItem("pg_seed_locks", JSON.stringify(locks));
}

async function mount() {
  render(<App />);
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
}

const first = (title: string) => screen.getByRole("button", { name: `First: open the playlist with ${title}` });
const last = (title: string) => screen.getByRole("button", { name: `Last: close the playlist with ${title}` });
const pressed = (el: HTMLElement) => el.getAttribute("aria-pressed") === "true";

async function generateBody(): Promise<Record<string, unknown>> {
  fixtures.api.generate.mockClear();
  fireEvent.click(screen.getByTestId("generate-playlist"));
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  expect(fixtures.api.generate).toHaveBeenCalledTimes(1);
  return (fixtures.api.generate.mock.calls[0] as unknown[])[0] as Record<string, unknown>;
}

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
  vi.clearAllMocks();
});

describe("seed locks in the App", () => {
  it("locks First and Last and sends them as seed_positions", async () => {
    stage();
    await mount();
    fireEvent.click(first("Bravo"));
    fireEvent.click(last("Charlie"));
    expect(pressed(first("Bravo"))).toBe(true);
    expect(pressed(last("Charlie"))).toBe(true);
    const body = await generateBody();
    expect(body.seed_positions).toEqual({ b: 0, c: -1 });
    expect(body.seed_track_ids).toEqual(["a", "b", "c"]);
  });

  it("moves a lock to another seed", async () => {
    stage();
    await mount();
    fireEvent.click(first("Alpha"));
    fireEvent.click(first("Charlie"));
    expect(pressed(first("Alpha"))).toBe(false);
    expect(pressed(first("Charlie"))).toBe(true);
    expect((await generateBody()).seed_positions).toEqual({ c: 0 });
  });

  it("releases a lock and then omits the field", async () => {
    stage();
    await mount();
    fireEvent.click(last("Bravo"));
    fireEvent.click(last("Bravo"));
    expect(pressed(last("Bravo"))).toBe(false);
    expect(await generateBody()).not.toHaveProperty("seed_positions");
  });

  it("switches a seed from First to Last", async () => {
    stage();
    await mount();
    fireEvent.click(first("Alpha"));
    fireEvent.click(last("Alpha"));
    expect(pressed(first("Alpha"))).toBe(false);
    expect(pressed(last("Alpha"))).toBe(true);
    expect((await generateBody()).seed_positions).toEqual({ a: -1 });
  });

  it("drops the lock of a removed seed", async () => {
    stage();
    await mount();
    fireEvent.click(first("Alpha"));
    fireEvent.click(last("Charlie"));
    fireEvent.click(screen.getByRole("button", { name: "Remove seed Alpha" }));
    expect(screen.queryByRole("button", { name: "First: open the playlist with Alpha" })).toBeNull();
    expect((await generateBody()).seed_positions).toEqual({ c: -1 });
    expect(JSON.parse(localStorage.getItem("pg_seed_locks") ?? "null")).toEqual({ c: -1 });
  });

  it("drops every lock when the seeds are cleared, and a re-added seed starts unlocked", async () => {
    stage();
    await mount();
    fireEvent.click(first("Alpha"));
    fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
    expect(JSON.parse(localStorage.getItem("pg_seed_locks") ?? "null")).toEqual({});
    // Back to a staged list: the old lock must not return.
    localStorage.setItem("pg_seed_tracks", JSON.stringify(SEEDS));
    cleanup();
    await mount();
    expect(pressed(first("Alpha"))).toBe(false);
    expect(await generateBody()).not.toHaveProperty("seed_positions");
  });

  it("drops all locks when removal leaves a single seed", async () => {
    stage(SEEDS.slice(0, 2));
    await mount();
    fireEvent.click(first("Alpha"));
    fireEvent.click(screen.getByRole("button", { name: "Remove seed Bravo" }));
    expect(screen.queryByRole("button", { name: /First: open the playlist with/ })).toBeNull();
    expect(JSON.parse(localStorage.getItem("pg_seed_locks") ?? "null")).toEqual({});
  });

  it("keeps locks across a reload together with the seeds", async () => {
    stage();
    await mount();
    fireEvent.click(first("Charlie"));
    fireEvent.click(last("Alpha"));
    cleanup();
    await mount();
    expect(pressed(first("Charlie"))).toBe(true);
    expect(pressed(last("Alpha"))).toBe(true);
    expect((await generateBody()).seed_positions).toEqual({ c: 0, a: -1 });
  });

  it("never sends a stale lock for a seed that is not in the stored list", async () => {
    stage(SEEDS, { a: 0, ghost: -1 });
    await mount();
    expect(pressed(first("Alpha"))).toBe(true);
    expect((await generateBody()).seed_positions).toEqual({ a: 0 });
  });

  it("ignores a stored lock set that is malformed", async () => {
    stage(SEEDS, { a: 0, b: 0, c: "last" });
    await mount();
    expect(pressed(first("Alpha"))).toBe(true);
    expect(pressed(first("Bravo"))).toBe(false);
    expect((await generateBody()).seed_positions).toEqual({ a: 0 });
  });

  it("sends no seed_positions outside seeds mode, and keeps the locks for when it returns", async () => {
    stage(SEEDS, { a: 0 });
    localStorage.setItem("pg_mode", JSON.stringify("artist"));
    await mount();
    fireEvent.change(screen.getByTestId("seed-input"), { target: { value: "Acetone" } });
    expect(await generateBody()).not.toHaveProperty("seed_positions");
    expect(JSON.parse(localStorage.getItem("pg_seed_locks") ?? "null")).toEqual({ a: 0 });
  });

  it("shows no lock buttons with a single seed and omits the field", async () => {
    stage(SEEDS.slice(0, 1), { a: 0 });
    await mount();
    expect(screen.queryByRole("button", { name: /First: open the playlist with/ })).toBeNull();
    expect(await generateBody()).not.toHaveProperty("seed_positions");
  });

  it("re-running a saved job posts its request, locks included", async () => {
    const request = { mode: "seeds", tracks: 30, seed_track_ids: ["x", "y"], seed_positions: { x: 0, y: -1 } };
    localStorage.setItem("pg_jobs_history", JSON.stringify([{ job_id: "prior", status: "success", request_params: request }]));
    await mount();
    fireEvent.click(screen.getByTestId("tab-mobile-jobs"));
    fireEvent.click(screen.getByTestId("job-rerun"));
    expect(fixtures.api.generate).toHaveBeenCalledWith(request);
  });
});
