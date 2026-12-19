import { DegradedNotice } from "./DegradedNotice";
import { RelaxationNotice } from "./RelaxationNotice";
import type { PlaylistOut } from "../lib/types";

type SaveProblem = { jobId: string; message: string } | null;

const saveProblemApplies = (playlist: PlaylistOut | null, saveProblem: SaveProblem) =>
  saveProblem !== null && saveProblem.jobId === playlist?.job_id;

/** How many of the four notices are showing for this playlist, one each: 0 to 4. */
// The count sits beside the component it describes (one place knows what a notice is).
// eslint-disable-next-line react-refresh/only-export-components
export function noticeCount(
  playlist: PlaylistOut | null,
  saveProblem: SaveProblem,
  relaxationsDismissed = false,
): number {
  return (
    ((playlist?.warnings?.length ?? 0) > 0 ? 1 : 0) +
    (playlist?.history_status?.stale ? 1 : 0) +
    ((playlist?.relaxations?.length ?? 0) > 0 && !relaxationsDismissed ? 1 : 0) +
    (saveProblemApplies(playlist, saveProblem) ? 1 : 0)
  );
}

/** The notices between the stats and the track list. Renders nothing for a clean playlist. */
export function PlaylistNotices({ playlist, saveProblem, relaxationsDismissed = false, onDismissRelaxations }: {
  playlist: PlaylistOut | null;
  saveProblem: SaveProblem;
  relaxationsDismissed?: boolean; // owned by the caller, which also counts the notices for a folded header
  onDismissRelaxations?: () => void;
}) {
  return (
    <>
      <DegradedNotice warnings={playlist?.warnings ?? []} />
      {playlist?.history_status?.stale && (
        <p role="status" className="border-b border-border px-3 py-2 text-xs text-warn">
          Last.fm history was incomplete when this playlist was built. Some recent plays may be missing.
        </p>
      )}
      {!relaxationsDismissed && (
        <RelaxationNotice relaxations={playlist?.relaxations ?? []} onDismiss={onDismissRelaxations} />
      )}
      {saveProblem && saveProblemApplies(playlist, saveProblem) && (
        <p role="alert" data-testid="save-problem" className="border-b border-border bg-warn/10 px-3 py-2 text-xs text-warn">
          {saveProblem.message}
        </p>
      )}
    </>
  );
}
