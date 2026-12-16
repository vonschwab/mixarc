import type { PlaylistOut } from "./types";

export type SaveOutcome = { ok: true } | { ok: false; status?: number; error: unknown };

/**
 * Saves an edited playlist to the server, in order.
 *
 * Every save carries the WHOLE playlist, so when several edits arrive while one
 * request is still in flight only the newest is sent next: the last edit wins and
 * an older request can never land after a newer one. Jobs are independent.
 */
export function createPlaylistSaver(
  put: (jobId: string, playlist: PlaylistOut) => Promise<unknown>,
  onSettled: (jobId: string, outcome: SaveOutcome, playlist: PlaylistOut) => void,
) {
  const lanes = new Map<string, { running: boolean; next: PlaylistOut | null }>();
  const draining = new Set<Promise<void>>();

  async function drain(jobId: string, lane: { running: boolean; next: PlaylistOut | null }) {
    lane.running = true;
    while (lane.next) {
      const playlist = lane.next;
      lane.next = null;
      let outcome: SaveOutcome;
      try {
        await put(jobId, playlist);
        outcome = { ok: true };
      } catch (error) {
        outcome = { ok: false, status: (error as { status?: number })?.status, error };
      }
      onSettled(jobId, outcome, playlist);
    }
    lane.running = false;
  }

  return {
    save(playlist: PlaylistOut) {
      const jobId = playlist.job_id;
      if (!jobId) return;
      let lane = lanes.get(jobId);
      if (!lane) lanes.set(jobId, (lane = { running: false, next: null }));
      lane.next = playlist;
      if (!lane.running) {
        const run = drain(jobId, lane).finally(() => draining.delete(run));
        draining.add(run);
      }
    },
    /** Resolves once every save already handed over has been sent and answered. */
    async whenIdle(): Promise<void> {
      while (draining.size) await Promise.all([...draining]);
    },
  };
}
