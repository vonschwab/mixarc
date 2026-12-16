import { describe, expect, it, vi } from "vitest";
import { createPlaylistSaver, type SaveOutcome } from "./playlistSaver";
import type { PlaylistOut } from "./types";

const pl = (jobId: string | undefined, marker: string): PlaylistOut => ({
  job_id: jobId, name: marker, track_count: 0, tracks: [], metrics: {},
});

function deferred() {
  let resolve!: () => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<void>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

const flush = () => new Promise((r) => setTimeout(r, 0));

describe("createPlaylistSaver", () => {
  it("sends saves for one job in order, one at a time, and the last one wins", async () => {
    const gates = [deferred(), deferred(), deferred()];
    const sent: string[] = [];
    let active = 0;
    let overlap = 0;
    const put = vi.fn(async (_id: string, p: PlaylistOut) => {
      active++; overlap = Math.max(overlap, active);
      sent.push(p.name);
      await gates[sent.length - 1].promise;
      active--;
    });
    const saver = createPlaylistSaver(put, () => {});
    saver.save(pl("j", "one"));
    saver.save(pl("j", "two"));
    saver.save(pl("j", "three"));
    await flush();
    expect(sent).toEqual(["one"]);
    gates[0].resolve();
    await flush();
    // The intermediate edit is skipped: each save carries the whole playlist, so
    // "three" already contains "two".
    expect(sent).toEqual(["one", "three"]);
    gates[1].resolve();
    await flush();
    expect(sent).toEqual(["one", "three"]);
    expect(overlap).toBe(1);
  });

  it("reports each outcome with the playlist it was for", async () => {
    const outcomes: Array<[string, SaveOutcome, string]> = [];
    const saver = createPlaylistSaver(async () => {}, (id, outcome, p) => outcomes.push([id, outcome, p.name]));
    saver.save(pl("j", "one"));
    await flush();
    expect(outcomes).toEqual([["j", { ok: true }, "one"]]);
  });

  it("reports a failure with its status and still sends later saves", async () => {
    const calls: string[] = [];
    const put = vi.fn(async (_id: string, p: PlaylistOut) => {
      calls.push(p.name);
      if (p.name === "one") throw Object.assign(new Error("Job not found"), { status: 404 });
    });
    const outcomes: SaveOutcome[] = [];
    const saver = createPlaylistSaver(put, (_id, outcome) => outcomes.push(outcome));
    saver.save(pl("j", "one"));
    await flush();
    saver.save(pl("j", "two"));
    await flush();
    expect(calls).toEqual(["one", "two"]);
    expect(outcomes[0]).toMatchObject({ ok: false, status: 404 });
    expect(outcomes[1]).toEqual({ ok: true });
  });

  it("keeps different jobs independent", async () => {
    const gate = deferred();
    const sent: string[] = [];
    const put = vi.fn(async (id: string) => {
      sent.push(id);
      if (id === "a") await gate.promise;
    });
    const saver = createPlaylistSaver(put, () => {});
    saver.save(pl("a", "x"));
    saver.save(pl("b", "y"));
    await flush();
    expect(sent).toEqual(["a", "b"]);
    gate.resolve();
  });

  it("ignores a playlist that has no job to save to", async () => {
    const put = vi.fn(async () => {});
    createPlaylistSaver(put, () => {}).save(pl(undefined, "x"));
    await flush();
    expect(put).not.toHaveBeenCalled();
  });

  it("lets a caller wait until everything handed over has been answered", async () => {
    const gate = deferred();
    const saver = createPlaylistSaver(() => gate.promise, () => {});
    let idle = false;
    saver.save(pl("j", "one"));
    saver.save(pl("j", "two"));
    void saver.whenIdle().then(() => { idle = true; });
    await flush();
    expect(idle).toBe(false);
    gate.resolve();
    await flush();
    expect(idle).toBe(true);
  });
});
