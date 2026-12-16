import * as Dialog from "@radix-ui/react-dialog";
import { useEffect, useRef, useState, type RefObject } from "react";
// Unmodified horizontal white RGB logo from the Logo & Fonts kit at https://tidal.com/press.
import tidalLogo from "../assets/tidal-wide-white-rgb.png";
import { api, type ApiError } from "../lib/api";
import { friendlyError } from "../lib/errors";
import { btnGhost, btnPrimary } from "../lib/ui";
import type {
  TidalConfirmRequest,
  TidalConnection,
  TidalExportResult,
  TidalPreview,
  TidalPreviewRequest,
  TidalPreviewRow,
  TidalRecording,
  TidalResultRow,
  TrackOut,
} from "../lib/types";

const ATTEMPT_KEY = "mixarc_tidal_export_attempt";
const MAX_TRACKS = 500;
const MAX_TITLE_LENGTH = 250;

interface PreviewSelection {
  request: TidalPreviewRequest;
  preview: TidalPreview;
  choices: Record<number, string>;
}

interface Attempt {
  request: TidalConfirmRequest;
  rows: TidalPreviewRow[];
  result?: TidalExportResult;
}

function canResumeAttempt(attempt: Attempt) {
  return !attempt.result || attempt.result.can_retry === true || attempt.result.status === "in_progress";
}

function needsReview(attempt: Attempt) {
  return canResumeAttempt(attempt) || attempt.result?.status === "uncertain";
}

function loadRecovery(): Attempt[] {
  try {
    const saved = sessionStorage.getItem(ATTEMPT_KEY);
    const parsed = saved ? JSON.parse(saved) as Attempt | Attempt[] | null : null;
    const attempts = Array.isArray(parsed) ? parsed : parsed ? [parsed] : [];
    return attempts.filter((attempt) => attempt?.request?.preview_id && needsReview(attempt));
  } catch {
    return [];
  }
}

function saveRecovery(attempts: Attempt[]) {
  try {
    if (attempts.length) sessionStorage.setItem(ATTEMPT_KEY, JSON.stringify(attempts));
    else sessionStorage.removeItem(ATTEMPT_KEY);
  } catch {
    // The open app keeps the attempt in memory when browser storage is unavailable.
  }
}

function sameSelection(left: TidalPreviewRequest, right: TidalPreviewRequest) {
  return left.title === right.title && left.track_ids.length === right.track_ids.length
    && left.track_ids.every((id, index) => id === right.track_ids[index]);
}

const matchLabels = {
  matched: "Matched",
  ambiguous: "Ambiguous version",
  missing: "No match",
  unavailable: "Lookup unavailable",
};

const exportLabels = {
  added: "Added",
  excluded: "Excluded",
  skipped: "Skipped by TIDAL",
  pending: "Pending",
  uncertain: "Unverified",
};

function formatDuration(duration: number | null | undefined) {
  const seconds = duration == null ? null : Math.round(duration / 1000);
  return seconds == null ? null : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function recordingLabel({ title, artist, album, version, duration_ms }: TidalRecording) {
  return [title, version, artist, album, formatDuration(duration_ms)].filter(Boolean).join(" · ");
}

function VersionPicker({ row, selected, onChoose, disabled }: {
  row: TidalPreviewRow;
  selected?: string;
  onChoose: (position: number, recordingId: string) => void;
  disabled?: boolean;
}) {
  const versions = (row.candidates ?? []).map((recording) => ({ id: recording.id, label: recordingLabel(recording) }));
  const localRelease = [row.local_album, formatDuration(row.local_duration_ms)].filter(Boolean).join(" · ");
  const options = [...versions, { id: "", label: "Skip this track" }];
  return (
    <details className="mt-1">
      <summary className="min-h-11 cursor-pointer rounded px-2 py-3 text-sm text-accent focus-visible:outline-2 focus-visible:outline-accent">
        {versions.length === 1 ? "Review TIDAL match" : selected ? "Change TIDAL version" : "Choose TIDAL version"}
      </summary>
      <fieldset disabled={disabled} className="space-y-1 pb-1">
        <legend className="sr-only">TIDAL version for track {row.position}, {row.title}</legend>
        {localRelease && <p className="wrap-anywhere px-2 pb-1 text-xs text-muted">Local release · {localRelease}</p>}
        {options.map(({ id, label }) => (
          <label key={id} className="flex min-h-11 cursor-pointer items-center gap-2 rounded border border-border px-2 py-2 text-text has-checked:border-accent">
            <input type="radio" name={`tidal-version-${row.position}`}
              className="size-4 shrink-0 appearance-none rounded-full border-2 border-muted checked:border-[5px] checked:border-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent forced-colors:appearance-auto"
              checked={(selected ?? "") === id} onChange={() => onChoose(row.position, id)} />
            <span className="wrap-anywhere min-w-0">
              {label}{versions.filter((version) => version.label === label).length > 1 && ` · Track ID ${id}`}
            </span>
          </label>
        ))}
      </fieldset>
    </details>
  );
}

function PreviewRows({ rows, choices, onChoose, disabled }: {
  rows: (TidalPreviewRow | TidalResultRow)[];
  choices?: Record<number, string>;
  onChoose?: (position: number, recordingId: string) => void;
  disabled?: boolean;
}) {
  return (
    <ol aria-label="Tracks in playlist order" className="list-decimal space-y-2 pl-7 marker:font-mono marker:text-faint">
      {rows.map((row) => {
        const outcome = "export_status" in row ? row : null;
        const selected = choices?.[row.position];
        const match = row.match ?? row.candidates?.find((recording) => recording.id === selected);
        const chosen = Boolean(selected || row.chosen_by_user);
        const label = row.status === "ambiguous" && row.candidates?.length === 1 ? "Review match" : matchLabels[row.status];
        return (
          <li key={row.position} value={row.position} className="border-b border-border pb-2 pl-1 text-sm last:border-b-0">
            <p className="wrap-anywhere text-text">{row.title || "Unknown track"}{row.artist && ` · ${row.artist}`}</p>
            <p className="text-xs text-muted">
              <span className={match ? "text-accent" : "text-warn"}>{chosen ? "Version chosen" : label}</span>
              {!chosen && row.reason && ` · ${row.reason}`}
            </p>
            {match && <p className="wrap-anywhere text-xs text-muted">TIDAL · {recordingLabel(match)}</p>}
            {onChoose && row.status === "ambiguous" && Boolean(row.candidates?.length) && (
              <VersionPicker row={row} selected={selected} onChoose={onChoose} disabled={disabled} />
            )}
            {outcome && (
              <p className={outcome.export_status === "added" ? "text-xs text-accent" : "text-xs text-warn"}>
                {exportLabels[outcome.export_status]}{outcome.export_reason && ` · ${outcome.export_reason}`}
              </p>
            )}
          </li>
        );
      })}
    </ol>
  );
}

const resultLabels = {
  complete: "Export complete",
  partial: "Export partially completed",
  pending: "Export needs attention",
  uncertain: "Export outcome unverified",
  in_progress: "Export still in progress",
};

interface ExportTidalDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  authorizationFailed: boolean;
  triggerRef: RefObject<HTMLButtonElement | null>;
  tracks: TrackOut[];
  defaultName: string;
}

export function ExportTidalDialog({ open, onOpenChange, authorizationFailed, triggerRef, tracks, defaultName }: ExportTidalDialogProps) {
  const [name, setName] = useState<string | null>(null);
  const [connection, setConnection] = useState<TidalConnection | null>(null);
  const [connectionError, setConnectionError] = useState("");
  const [selection, setSelection] = useState<PreviewSelection | null>(null);
  const [attempt, setAttempt] = useState<Attempt | null>(null);
  const [recovery, setRecovery] = useState(loadRecovery);
  const [action, setAction] = useState<"connect" | "preview" | "confirm" | null>(null);
  const inFlight = useRef(false);
  const [error, setError] = useState("");
  const [statusCheck, setStatusCheck] = useState(0);

  const checkConnection = () => setStatusCheck((count) => count + 1);
  useEffect(() => {
    if (!open) return;
    let current = true;
    api.tidalStatus().then((status) => {
      if (current) {
        setConnection(status);
        setConnectionError("");
      }
    }).catch((err: unknown) => {
      if (current) {
        setConnection(null);
        setConnectionError(friendlyError(err));
      }
    });
    return () => { current = false; };
  }, [open, statusCheck]);

  const title = name ?? defaultName;
  const currentRequest: TidalPreviewRequest = { title: title.trim(), track_ids: tracks.map((track) => track.rating_key || null) };
  const currentSelection = selection && sameSelection(selection.request, currentRequest) ? selection : null;
  const currentPreview = currentSelection?.preview;
  const choices = currentSelection?.choices;
  const matched = currentPreview?.rows.filter((row) => row.status === "matched" || choices?.[row.position]).length ?? 0;
  const hasChoices = currentPreview?.can_choose_versions && currentPreview.rows.some((row) => Boolean(row.candidates?.length));
  const hasUnavailable = currentPreview?.rows.some((row) => row.status === "unavailable");
  const result = attempt?.result;
  const canResume = attempt && canResumeAttempt(attempt);
  const canConfirm = Boolean(connection?.connected && !action && currentPreview && matched);

  function updateRecovery(next: Attempt, keep = needsReview(next)) {
    const others = recovery.filter((saved) => saved.request.preview_id !== next.request.preview_id);
    const updated = keep ? [next, ...others] : others;
    saveRecovery(updated);
    setRecovery(updated);
  }

  function showAttempt(next: Attempt | null) {
    setAttempt(next);
    setError("");
  }

  function close() {
    if (action === "connect") return;
    setAttempt(null);
    if (!inFlight.current) {
      setName(null);
      setSelection(null);
      setConnection(null);
      setConnectionError("");
      setError("");
    }
    onOpenChange(false);
  }

  async function perform(operation: Exclude<typeof action, null>, call: () => Promise<void>) {
    if (inFlight.current) return;
    inFlight.current = true;
    setAction(operation);
    setError("");
    try {
      await call();
    } catch (err) {
      const status = (err as ApiError)?.status;
      if (status === 401 || (status === 409 && operation === "confirm")) {
        setConnection((current) => current && { ...current, connected: false });
        setError(status === 401 ? "Reconnect TIDAL to continue." : friendlyError(err));
      } else {
        setError(friendlyError(err));
      }
    } finally {
      inFlight.current = false;
      setAction(null);
    }
  }

  function preview() {
    setSelection(null);
    return perform("preview", async () => {
      const preview = await api.previewTidal(currentRequest);
      setSelection({ request: currentRequest, choices: {}, preview: {
        ...preview,
        rows: preview.rows.map((row, index) => ({
          ...row,
          title: row.title || tracks[index]?.title || "",
          artist: row.artist || tracks[index]?.artist || "",
        })),
      } });
    });
  }

  function finish(confirmed: Attempt) {
    return perform("confirm", async () => {
      function recordResult(result: TidalExportResult) {
        const receipt = { ...confirmed, result };
        updateRecovery(receipt);
        setAttempt((current) => current?.request.preview_id === receipt.request.preview_id ? receipt : current);
      }

      setAttempt(confirmed);
      updateRecovery(confirmed);
      try {
        const result = await api.confirmTidal(confirmed.request);
        recordResult({
          ...result,
          rows: result.rows.map((row, index) => ({
            ...row,
            title: row.title || confirmed.rows[index]?.title || "",
            artist: row.artist || confirmed.rows[index]?.artist || "",
          })),
        });
        if (result.can_retry) checkConnection();
      } catch (err) {
        const status = (err as ApiError)?.status;
        if (status === 404 || status === 410) {
          recordResult({
            status: "uncertain",
            playlist_url: confirmed.result?.playlist_url,
            message: "MixArc can no longer retrieve this export. Check your TIDAL playlists before creating another.",
            rows: confirmed.result?.rows.map((row) => ({
              ...row,
              export_status: row.export_status === "pending" ? "uncertain" : row.export_status,
            })) ?? confirmed.rows.map((row) => ({ ...row, export_status: row.status === "matched" ? "uncertain" : "excluded" })),
          });
        } else {
          throw err;
        }
      }
    });
  }

  function chooseVersion(position: number, recordingId: string) {
    setSelection((previous) => {
      if (!previous || previous.preview.preview_id !== currentPreview?.preview_id) return previous;
      const choices = { ...previous.choices };
      if (recordingId) choices[position] = recordingId;
      else delete choices[position];
      return { ...previous, choices };
    });
  }

  function confirm() {
    if (inFlight.current || !canConfirm || !currentPreview) return;
    const rows = currentPreview.rows.map((row) => {
      const match = row.candidates?.find((recording) => recording.id === choices?.[row.position]);
      if (!match) return { ...row, candidates: undefined };
      return { ...row, status: "matched" as const, match, candidates: undefined, chosen_by_user: true, reason: null };
    });
    const confirmedChoices = rows.flatMap((row) => row.chosen_by_user && row.match
      ? [{ position: row.position, recording_id: row.match.id }] : []);
    setSelection(null);
    return finish({
      request: {
        ...currentRequest, preview_id: currentPreview.preview_id,
        choices: confirmedChoices.length ? confirmedChoices : undefined,
      },
      rows,
    });
  }

  return (
    <Dialog.Root open={open} onOpenChange={(next) => { if (!next) close(); }}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content
          data-testid="export-tidal-dialog"
          onCloseAutoFocus={(event) => {
            if (triggerRef.current) {
              event.preventDefault();
              triggerRef.current.focus();
            }
          }}
          className="fixed left-1/2 top-1/2 z-50 flex max-h-[85dvh] w-[36rem] max-w-[92vw] -translate-x-1/2 -translate-y-1/2 flex-col rounded-lg border border-border bg-panel shadow-2xl"
        >
          <header className="flex flex-wrap items-center justify-between border-b border-border px-4 py-3 sm:px-5">
            <div className="min-w-32 flex-1">
              <Dialog.Title className="text-sm font-semibold text-text">Export to TIDAL</Dialog.Title>
              <Dialog.Description className="text-xs text-muted">
                Create a new unlisted playlist. Anyone with the link may be able to open it.
              </Dialog.Description>
            </div>
            {(currentPreview || attempt) && (
              <a href="https://tidal.com/" target="_blank" rel="noreferrer" aria-label="Open TIDAL" className="inline-flex px-8 py-5">
                <img src={tidalLogo} width={753} height={100} className="h-4 w-auto" alt="TIDAL" />
              </a>
            )}
          </header>
          <div className="min-h-0 space-y-3 overflow-y-auto overscroll-contain px-4 py-3 sm:px-5">
            {authorizationFailed && (
              <p role="alert" className="text-sm text-warn">
                TIDAL sign-in did not finish.{connection?.connected ? " Your previous account is still connected." : " Try connecting again."}
              </p>
            )}
            {connectionError && <p role="alert" className="text-sm text-danger">{connectionError}</p>}
            {error && <p role="alert" className="text-sm text-danger">{error}</p>}
            {connection?.message && <p className="text-sm text-muted">{connection.message}</p>}
            {!connection && !connectionError && <p role="status" className="text-sm text-muted">Checking TIDAL connection…</p>}
            {connection?.configured && !connection.connected && !connection.message && (
              <p className="text-sm text-muted">Connect your TIDAL account to check the catalogue and export playlists.</p>
            )}
            {attempt ? (
              <>
                <p className="wrap-anywhere font-semibold text-text">{attempt.request.title}</p>
                <p role="status" className="text-sm text-text">
                  {action === "confirm" ? "Exporting the confirmed tracks…" : result ? resultLabels[result.status] : "Export awaiting a result"}
                </p>
                {result?.message && <p className="text-sm text-muted">{result.message}</p>}
                {result?.playlist_url && (
                  <a href={result.playlist_url} target="_blank" rel="noreferrer" className="inline-flex min-h-11 items-center text-sm text-accent underline">
                    Open playlist on TIDAL
                  </a>
                )}
                <PreviewRows rows={result?.rows ?? attempt.rows} />
              </>
            ) : connection?.connected && (
              <>
                <label className="block text-sm text-text">
                  Playlist name
                  <input
                    type="text"
                    value={title}
                    maxLength={MAX_TITLE_LENGTH}
                    onChange={(event) => setName(event.target.value)}
                    className="mt-1 min-h-11 w-full rounded border border-border bg-panel2 px-2.5 text-base text-text"
                  />
                </label>
                {!tracks.length && <p className="text-sm text-muted">Generate a playlist to preview its TIDAL matches.</p>}
                {tracks.length > MAX_TRACKS && <p role="alert" className="text-sm text-danger">TIDAL preview supports up to {MAX_TRACKS} tracks at a time.</p>}
                {action === "preview" && <p role="status" className="text-sm text-muted">Checking the TIDAL catalogue…</p>}
                {selection && !currentPreview && <p role="status" className="text-sm text-warn">The playlist changed. Get a new preview before creating it on TIDAL.</p>}
                {currentPreview && (
                  <>
                    <p role="status" className="text-sm text-text">
                      {matched ? `${matched} of ${currentPreview.rows.length} tracks will be added in the order shown.`
                        : hasChoices ? "Choose a TIDAL version below to include a track." : "No confident matches yet."}
                      {matched > 0 && matched < currentPreview.rows.length && " The other tracks will be excluded."}
                      {hasUnavailable && " Some lookups were unavailable. Refresh the preview to try those again."}
                    </p>
                    <PreviewRows rows={currentPreview.rows} choices={choices} onChoose={hasChoices ? chooseVersion : undefined} disabled={Boolean(action)} />
                  </>
                )}
              </>
            )}
            {!attempt && recovery.length > 0 && (
              <details className="border-t border-border pt-1">
                <summary className="min-h-11 cursor-pointer py-3 text-sm text-muted">Previous exports to review</summary>
                <ul className="space-y-1">
                  {recovery.map((saved) => (
                    <li key={saved.request.preview_id}>
                      <button type="button" disabled={Boolean(action)} className={`${btnGhost} min-h-11 w-full wrap-anywhere text-left`}
                        onClick={() => showAttempt(saved)}>
                        Review export · {saved.request.title}
                      </button>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
          <footer className="flex flex-wrap justify-end gap-2 border-t border-border bg-panel2 px-4 py-3 sm:px-5">
            <Dialog.Close disabled={action === "connect"} className={`${btnGhost} min-h-11`}>Close</Dialog.Close>
            {connectionError && <button type="button" className={`${btnGhost} min-h-11`} onClick={checkConnection}>Check connection</button>}
            {connection?.configured && (!connection.connected || authorizationFailed) && (
              <button type="button" disabled={Boolean(action)} className={`${btnPrimary} min-h-11`} onClick={() => void perform("connect", async () => {
                const { authorization_url: url } = await api.connectTidal();
                window.location.assign(url);
              })}>{action === "connect" ? "Opening TIDAL…" : connection.connected ? "Reconnect TIDAL" : "Connect TIDAL"}</button>
            )}
            {attempt && canResume && connection?.connected && (
              <button type="button" disabled={Boolean(action)} className={`${btnPrimary} min-h-11`} onClick={() => void finish(attempt)}>
                {action === "confirm" ? "Exporting…" : "Resume export"}
              </button>
            )}
            {attempt && !action && (
              <button type="button" className={`${btnGhost} min-h-11`} onClick={() => showAttempt(null)}>Back to playlist export</button>
            )}
            {attempt && result?.status === "uncertain" && !canResume && !action && (
              <button type="button" className={`${btnGhost} min-h-11`} onClick={() => { updateRecovery(attempt, false); showAttempt(null); }}>
                Dismiss receipt
              </button>
            )}
            {connection?.connected && !attempt && (
              <>
                <button
                  type="button"
                  disabled={Boolean(action) || !currentRequest.title || currentRequest.title.length > MAX_TITLE_LENGTH || !tracks.length || tracks.length > MAX_TRACKS}
                  className={`${currentPreview && matched ? btnGhost : btnPrimary} min-h-11`}
                  onClick={() => void preview()}
                >
                  {currentPreview ? "Refresh preview" : "Preview matches"}
                </button>
                {currentPreview && (
                  <button type="button" disabled={!canConfirm} className={`${btnPrimary} min-h-11`} onClick={() => void confirm()}>
                    Create on TIDAL
                  </button>
                )}
              </>
            )}
          </footer>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
