import { formatJobTime } from "../lib/jobTime";
import type { GenerateRequestBody, JobOut } from "../lib/types";
import { btnRowAccent, btnRowDanger, btnRowNeutral } from "../lib/ui";

const dot: Record<string, string> = {
  success: "text-accent", running: "text-warn", failed: "text-danger",
  cancelled: "text-muted", pending: "text-muted",
};

const inFlight = (j: JobOut) => j.status === "running" || j.status === "pending";
const isEdited = (j: JobOut) => Boolean((j.playlist ?? j.playlist_summary)?.edited);

export function JobsPanel({
  jobs,
  onSelect,
  onCancel,
  onRerun,
  onClear,
  onRemove,
  busy = false,
  loading = false,
  loadFailed = false,
}: {
  jobs: JobOut[];
  onSelect: (j: JobOut) => void;
  onCancel: (j: JobOut) => void;
  onRerun: (params: GenerateRequestBody) => void;
  onClear: () => void;
  onRemove: (j: JobOut) => void;
  busy?: boolean;
  loading?: boolean;
  loadFailed?: boolean;
}) {
  // Clear drops every finished playlist that was never edited; edited ones stay.
  const clearCount = jobs.filter((j) => !inFlight(j) && !isEdited(j)).length;
  const keptCount = jobs.filter((j) => !inFlight(j) && isEdited(j)).length;

  function confirmClear() {
    const kept = keptCount > 0
      ? `${keptCount} edited ${keptCount === 1 ? "playlist is" : "playlists are"} kept.`
      : "Edited playlists are always kept.";
    const ok = window.confirm(
      `Clear ${clearCount} finished ${clearCount === 1 ? "entry" : "entries"} from this list? ${kept}`,
    );
    if (ok) onClear();
  }

  function confirmRemove(j: JobOut) {
    if (isEdited(j)) {
      const name = (j.playlist ?? j.playlist_summary)?.name ?? "this playlist";
      const ok = window.confirm(
        `Remove “${name}”? You replaced tracks in it, and those replacements will be lost.`,
      );
      if (!ok) return;
    }
    onRemove(j);
  }

  return (
    <div className="h-full overflow-auto overscroll-contain" data-testid="jobs-panel">
      <div className="flex items-center justify-between px-3 py-2 border-b border-border">
        <span className="text-2xs uppercase tracking-wide text-faint">Jobs</span>
        {clearCount > 0 && (
          <button
            data-testid="jobs-clear"
            onClick={confirmClear}
            title="Clear finished jobs (edited playlists are kept)"
            className="inline-flex items-center justify-center px-2 min-h-6 pointer-coarse:min-h-11 pointer-coarse:px-3 rounded text-xs text-faint hover:text-danger"
          >
            Clear
          </button>
        )}
      </div>
      {loadFailed && (
        <div role="status" className="px-3 py-2 border-b border-border text-xs text-warn">
          Couldn’t load your saved playlists. Reload the page to try again.
        </div>
      )}
      {loading && jobs.length === 0 && (
        <div className="px-4 py-8 text-center text-faint text-xs">Loading your playlists…</div>
      )}
      {!loading && !loadFailed && jobs.length === 0 && (
        <div className="px-4 py-8 text-center text-faint text-xs">
          No jobs yet — playlists you generate appear here.
        </div>
      )}
      {jobs.map((j) => {
        const playlist = j.playlist ?? j.playlist_summary;
        const meanT = playlist?.metrics?.mean_transition;
        const tracks = playlist?.track_count;
        const mode = j.request_params?.mode;
        const when = formatJobTime(j.created_at);
        return (
          <div key={j.job_id} data-testid="job-row" className="px-3 py-2 border-b border-hairline">
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-1.5">
                <div className="text-xs text-text truncate">{playlist?.name ?? j.stage ?? "Playlist"}</div>
                {playlist?.edited && (
                  <span className="shrink-0 rounded border border-info/40 px-1 text-2xs text-info">edited</span>
                )}
              </div>
              <span className={`text-2xs ${dot[j.status] ?? "text-muted"}`}>{j.status}</span>
            </div>
            <div className="text-2xs text-faint mt-0.5">
              {tracks != null ? `${tracks} tracks` : "—"}
              {typeof meanT === "number" ? ` · T̄ ${meanT.toFixed(2)}` : ""}
              {when ? ` · ${when}` : ""}
            </div>
            <div className="flex flex-wrap gap-1.5 mt-1.5">
              {j.status === "running" && (
                <button data-testid="job-cancel" onClick={() => onCancel(j)} className={btnRowDanger}>✕ cancel</button>
              )}
              {!inFlight(j)
                && (mode === "artist" || mode === "genre" || mode === "seeds") && (
                <button data-testid="job-rerun" disabled={busy}
                  onClick={() => onRerun(j.request_params as unknown as GenerateRequestBody)}
                  className={btnRowAccent}>↺ re-run</button>
              )}
              {playlist && (
                <button onClick={() => onSelect(j)} className={btnRowNeutral}>restore</button>
              )}
              {!inFlight(j) && (
                <button data-testid="job-remove" onClick={() => confirmRemove(j)}
                  aria-label="remove" title="Remove this entry from the list"
                  className={`${btnRowNeutral} ml-auto min-w-6 pointer-coarse:min-w-11`}>✕</button>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
