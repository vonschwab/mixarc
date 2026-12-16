import { useCallback, useEffect, useRef } from "react";
import { api, type ApiError } from "./api";
import type { JobOut } from "./types";

const TERMINAL = new Set(["success", "failed", "cancelled"]);

/**
 * Backstop for the WS-done race.
 *
 * Panels track a running job by storing its `job_id` in state after the POST
 * that starts it resolves, then clearing it when the matching WS `done` event
 * arrives. But a fast job can emit `done` BEFORE React has stored the id, so the
 * WS handler's `e.job_id === jobId` guard drops the event and the panel waits
 * forever (the scan button never re-enables).
 *
 * While `jobId` is set, this polls the authoritative job registry and fires
 * `onTerminal` once the job reaches a terminal status — or can't be found (e.g.
 * the server restarted). The WS path stays the low-latency norm; this guarantees
 * recovery when it's missed. `onTerminal` must be idempotent (clearing `jobId`
 * stops the poll) since the WS handler may also fire.
 */
export function useJobReconcile(
  jobId: string | null,
  onTerminal: (jobId: string, job: JobOut | null) => void,
  intervalMs = 700,
) {
  const cb = useRef(onTerminal);
  cb.current = onTerminal;
  const checkNow = useRef<(() => void) | null>(null);
  useEffect(() => {
    if (!jobId) return;
    const requestedJobId = jobId;
    let stopped = false;
    let inFlight = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    function finish(job: JobOut | null) {
      if (stopped) return;
      stopped = true;
      cb.current(requestedJobId, job);
    }
    const tick = async () => {
      if (stopped || inFlight) return;
      clearTimeout(timer);
      inFlight = true;
      try {
        const job = await api.job(requestedJobId);
        if (TERMINAL.has(job.status)) finish(job);
      } catch (error) {
        if ((error as ApiError)?.status === 404) finish(null);
      } finally {
        inFlight = false;
        if (!stopped) timer = setTimeout(tick, intervalMs);
      }
    };
    checkNow.current = tick;
    const wake = () => { if (document.visibilityState === "visible") void tick(); };
    document.addEventListener("visibilitychange", wake);
    window.addEventListener("pageshow", wake);
    window.addEventListener("online", wake);
    timer = setTimeout(tick, intervalMs);
    return () => {
      stopped = true;
      clearTimeout(timer);
      checkNow.current = null;
      document.removeEventListener("visibilitychange", wake);
      window.removeEventListener("pageshow", wake);
      window.removeEventListener("online", wake);
    };
  }, [jobId, intervalMs]);
  return useCallback(() => checkNow.current?.(), []);
}
