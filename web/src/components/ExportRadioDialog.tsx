import * as Dialog from "@radix-ui/react-dialog";
import { useEffect, useMemo, useState } from "react";
import { api, type ApiError } from "../lib/api";
import { friendlyError } from "../lib/errors";
import { localDateStamp } from "../lib/playlistName";
import type { RadioChannel, RadioJob, RadioPreview, RadioProgramming, RadioRequest, TrackOut } from "../lib/types";
import { btnGhost, btnPrimary } from "../lib/ui";
import { tagSlots } from "../lib/radioTags";
import { RadioShowOptions, type StagedCover } from "./RadioShowOptions";

const jobKey = "mixarc-radio-job";
const field = "w-full min-w-0 rounded border border-border bg-well px-2.5 py-1.5 text-xs text-text pointer-coarse:min-h-11";
const working = (job: RadioJob) => job.status === "rendering" || job.status === "uploading";

function runtime(ms: number): string {
  const seconds = Math.floor(ms / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  defaultName: string;
  tracks: TrackOut[];
  channel?: RadioChannel | null;
  /** The channel's rules as applied when this playlist was generated: its seeds and
   *  any seed kept as an explicit override. Recorded with the episode. */
  programming?: RadioProgramming | null;
  onExportTidal: (title: string) => void;
}

export function ExportRadioDialog({ open, onOpenChange, defaultName, tracks, channel, programming, onExportTidal }: Props) {
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [audioFormat, setAudioFormat] = useState<RadioRequest["audio_format"]>("flac");
  const [unlisted, setUnlisted] = useState(true);
  const [airedOn, setAiredOn] = useState(localDateStamp);
  const [preview, setPreview] = useState<{ key: string; data: RadioPreview }>();
  // The last export this tab started. It is not necessarily for the playlist on screen.
  const [storedId, setJobId] = useState(() => sessionStorage.getItem(jobKey));
  const [stored, setJob] = useState<RadioJob>();
  // True while the listener has asked to look at an earlier show from another playlist.
  const [viewingEarlier, setViewingEarlier] = useState(false);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  // Tracks the listener chose here to keep although a channel rule would exclude them.
  const [keptAnyway, setKeptAnyway] = useState<string[]>([]);
  // null = not touched yet: the defaults below apply.
  const [chosenTags, setChosenTags] = useState<string[] | null>(null);
  const [cover, setCover] = useState<StagedCover | null>(null);
  const [coverRemoved, setCoverRemoved] = useState(false);
  const ids = useMemo(() => tracks.map((track) => track.rating_key || null), [tracks]);
  // Only what is still in the edited tracklist counts: a replaced seed is no longer a seed.
  const seedIds = useMemo(
    () => (programming?.seed_track_ids ?? []).filter((id) => ids.includes(id)), [programming, ids]);
  const overrideIds = useMemo(() => {
    const fromSeeds = (programming?.seed_conflicts ?? []).flatMap((c) => (c.overridden && c.track_id ? [c.track_id] : []));
    return [...new Set([...fromSeeds, ...keptAnyway])].filter((id) => ids.includes(id));
  }, [programming, keptAnyway, ids]);
  const request = useMemo<RadioRequest>(() => ({
    title: title.trim(), description: description.trim(), track_ids: ids, audio_format: audioFormat,
    unlisted, upload: false, radio_channel_id: channel?.id,
    ...(channel && seedIds.length ? { seed_track_ids: seedIds } : {}),
    ...(channel && overrideIds.length ? { override_track_ids: overrideIds } : {}),
  }), [title, description, ids, audioFormat, unlisted, channel, seedIds, overrideIds]);
  const currentKey = JSON.stringify(request);
  // The dialog follows the playlist on screen. A finished export of some other
  // playlist (another channel, or a different running order) is set aside so
  // this one gets its own form; a render or upload still running is always
  // shown, since nothing else can start until it ends.
  const sameOrder = !!stored && (stored.channel_id ?? null) === (channel?.id ?? null)
    && JSON.stringify(stored.track_ids) === JSON.stringify(ids);
  const earlier = stored && !sameOrder && !working(stored) && !viewingEarlier ? stored : undefined;
  const job = earlier ? undefined : stored;
  const jobId = earlier ? null : storedId;
  const checked = preview?.key === currentKey ? preview.data : undefined;
  const uploading = job?.status === "uploading";
  const channelName = job ? job.channel_name : channel?.name;
  const suggestions = (job ? job.genre_tags : checked?.genre_tags) ?? [];
  // A rendered show starts from the tags saved with it; a new one from its most common genres.
  const tags = chosenTags ?? (job
    ? (job.tags ?? []).filter((tag) => tag.toLowerCase() !== (channelName ?? "").toLowerCase())
    : suggestions.filter((s) => s.name.toLowerCase() !== (channelName ?? "").toLowerCase())
        .slice(0, tagSlots(channelName)).map((s) => s.name));
  const canUpload = job?.status === "ready" && !job.archived && job.upload_available;

  useEffect(() => {
    if (open) setTitle(defaultName.slice(0, 250));
    else setViewingEarlier(false);
  }, [open, defaultName]);

  useEffect(() => {
    if (!open || jobId || !request.title || !request.track_ids.length) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setError("");
      void api.previewRadio(request, controller.signal).then((data) => {
        if (!controller.signal.aborted) setPreview({ key: currentKey, data });
      }).catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(friendlyError(cause));
      });
    }, 250);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, jobId, request, currentKey]);

  useEffect(() => {
    if (!open || !storedId) return;
    let active = true;
    let timer: number | undefined;
    async function refresh(id: string) {
      try {
        const state = await api.radioJob(id);
        if (!active) return;
        setJob(state);
        if (working(state)) timer = window.setTimeout(() => void refresh(id), 1000);
      } catch (cause) {
        if (!active) return;
        if ((cause as ApiError).status === 404) {
          sessionStorage.removeItem(jobKey);
          setJobId(null);
          setJob(undefined);
        }
        setError(friendlyError(cause));
      }
    }
    void refresh(storedId);
    return () => { active = false; window.clearTimeout(timer); };
  }, [open, storedId, uploading]);

  async function submit(upload: boolean) {
    setError("");
    setSubmitting(true);
    try {
      const state = await (job
        ? api.uploadRadio(job.id, { tags, ...(cover ? { cover_id: cover.id } : coverRemoved ? { remove_cover: true } : {}) })
        : api.startRadio({ ...request, upload, tags, ...(cover ? { cover_id: cover.id } : {}) }));
      sessionStorage.setItem(jobKey, state.id);
      setJobId(state.id);
      setJob(state);
      // The show now carries these; later edits start from what was saved with it,
      // and the next show's form starts clean.
      setChosenTags(null);
      setCover(null);
      setCoverRemoved(false);
      if (!job) {
        setDescription("");
        setKeptAnyway([]);
        setAiredOn(localDateStamp());
      }
    } catch (cause) {
      setError(friendlyError(cause));
    } finally {
      setSubmitting(false);
    }
  }

  function newExport() {
    sessionStorage.removeItem(jobKey);
    setJobId(null);
    setJob(undefined);
    setViewingEarlier(false);
    setPreview(undefined);
    setError("");
    setDescription("");
    setUnlisted(true);
    setAiredOn(localDateStamp());
    setKeptAnyway([]);
    setChosenTags(null);
    setCover(null);
    setCoverRemoved(false);
  }

  const showOptions = (savedCoverUrl?: string) => (
    <RadioShowOptions channelName={channelName} suggestions={suggestions} tags={tags} onTagsChange={setChosenTags}
      cover={cover} savedCoverUrl={coverRemoved ? undefined : savedCoverUrl}
      onCoverChange={(next) => { setCover(next); setCoverRemoved(next === null); }} />
  );

  const ready = !!checked?.render_available && checked.issues.length === 0 && !submitting;
  const canMarkAired = job && job.has_playlist && !working(job) && !job.archived;
  // Rotation / cooldown conflicts that still block the export and may be overridden.
  const overridable = checked?.can_override ? (checked.conflicts ?? []).filter((c) => !c.overridden) : [];

  async function markAired(id: string) {
    setSubmitting(true);
    setError("");
    try { setJob(await api.archiveRadioJob(id, airedOn)); } catch (cause) { setError(friendlyError(cause)); }
    finally { setSubmitting(false); }
  }

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 flex max-h-[85dvh] w-[470px] max-w-[92vw] -translate-x-1/2 -translate-y-1/2 flex-col rounded-lg border border-border bg-panel shadow-2xl">
          <header className="flex shrink-0 items-center justify-between border-b border-border px-4 py-2 sm:px-5">
            <Dialog.Title className="text-sm font-semibold text-text">Radio Mode</Dialog.Title>
            <Dialog.Close aria-label="Close Radio Mode" className="grid size-6 place-items-center rounded text-lg text-muted hover:text-text pointer-coarse:size-11">×</Dialog.Close>
          </header>
          <div className="min-h-0 space-y-3 overflow-y-auto overscroll-contain px-4 py-4 text-xs text-muted sm:px-5">
            <Dialog.Description>Render the current playlist as one music-only Mixcloud show.</Dialog.Description>
            {!jobId && <>
              {channel && <p className="wrap-anywhere">Radio channel · {channel.name}
                {checked?.episode_number ? ` · Episode ${String(checked.episode_number).padStart(3, "0")}` : ""}</p>}
              <label className="block space-y-1"><span>Show title</span>
                <input className={field} maxLength={250} value={title} onChange={(e) => setTitle(e.target.value)} />
              </label>
              <label className="block space-y-1"><span>Description</span>
                <textarea className={field} rows={2} maxLength={1000} value={description}
                  onChange={(e) => setDescription(e.target.value)} />
              </label>
              <div className="grid gap-3 min-[480px]:grid-cols-2">
                <label className="space-y-1"><span>Audio format</span>
                  <select className={field} value={audioFormat}
                    onChange={(e) => setAudioFormat(e.target.value === "mp3" ? "mp3" : "flac")}>
                    <option value="flac">FLAC · lossless</option><option value="mp3">MP3 · 320 kbps</option>
                  </select>
                </label>
                <label className="space-y-1"><span>Mixcloud visibility</span>
                  <select className={field} value={unlisted ? "unlisted" : "public"}
                    onChange={(e) => setUnlisted(e.target.value === "unlisted")}>
                    <option value="unlisted">Anyone with the link</option><option value="public">Public</option>
                  </select>
                </label>
              </div>
              {showOptions()}
              {earlier && !earlier.archived && <p className="flex flex-wrap items-center gap-2">
                <span className="wrap-anywhere">An earlier show, {earlier.title}, is not finalized yet.</span>
                <button type="button" className={btnGhost} onClick={() => setViewingEarlier(true)}>Go to it</button>
              </p>}
              {checked && <p>{tracks.length} tracks · {runtime(checked.duration_ms)} estimated runtime · 90 min target</p>}
              {!checked && title.trim() && !error && <p role="status">Checking the Mixcloud rules…</p>}
              {checked?.issues.length ? <ul role="alert" className="list-disc space-y-1 pl-5 text-warn">
                {checked.issues.map((issue) => <li key={issue}>{issue}</li>)}
              </ul> : null}
              {overridable.length > 0 && <button type="button" className={btnGhost}
                onClick={() => setKeptAnyway((kept) => [...new Set([...kept, ...overridable.map((c) => c.track_id)])])}>
                Keep {overridable.length === 1 ? "this track" : `these ${new Set(overridable.map((c) => c.track_id)).size} tracks`} anyway (recorded as an override)
              </button>}
              {checked?.notices?.length ? <ul className="list-disc space-y-1 pl-5">
                {checked.notices.map((notice) => <li key={notice}>{notice}</li>)}
              </ul> : null}
              {checked && !checked.render_available && <p role="alert">Install FFmpeg and ffprobe on the MixArc host.</p>}
              {checked && !checked.upload_available && <p className="wrap-anywhere">Set <code>MIXARC_MIXCLOUD_ACCESS_TOKEN</code> to enable upload.</p>}
            </>}
            {jobId && !job && !error && <p role="status">Loading the Radio export…</p>}
            {job && <>
              <p className="font-medium text-text">{job.title}</p>
              {job.channel_name && <p className="wrap-anywhere">Radio channel · {job.channel_name}</p>}
              {job.status === "rendering" && <p role="status">Rendering track {Math.max(1, job.position)} of {job.count}…</p>}
              {job.status === "uploading" && <p role="status">Uploading to Mixcloud…</p>}
              {job.duration_ms !== null && <p>{job.count} tracks · {runtime(job.duration_ms)}</p>}
              {job.archived && <p>Finalized: recorded in this channel’s history.</p>}
              {job.status === "uploaded" && !job.archived && job.channel_id && <p>Confirm the air date once listeners can play this show.</p>}
              {canMarkAired && <label className="block space-y-1"><span>Air date</span>
                <input className={field} type="date" value={airedOn} max={localDateStamp()}
                  onChange={(e) => setAiredOn(e.target.value)} />
              </label>}
              {canUpload && showOptions(job.cover ? `/api/export/radio/jobs/${job.id}/cover` : undefined)}
              {!canUpload && job.tags?.length ? <p className="wrap-anywhere">Mixcloud tags · {job.tags.join(", ")}</p> : null}
              {job.error && <p role="alert" className="text-warn">{job.error}</p>}
              {job.status === "ready" && !job.upload_available && <p>Mixcloud upload needs a read-and-write token.</p>}
              {job.url && <a className="text-accent underline" href={job.url} target="_blank" rel="noreferrer">Open on Mixcloud</a>}
              {job.has_audio && <div className="flex flex-wrap gap-3">
                <a className="text-accent underline" href={`/api/export/radio/jobs/${job.id}/audio`}>Download audio</a>
                <a className="text-accent underline" href={`/api/export/radio/jobs/${job.id}/tracklist`}>Download tracklist</a>
                {job.has_playlist && <a className="text-accent underline"
                  href={`/api/export/radio/jobs/${job.id}/playlist`}>Download M3U8</a>}
              </div>}
            </>}
            {error && <p role="alert" className="text-warn">{error}</p>}
          </div>
          <footer className="flex shrink-0 flex-wrap justify-end gap-2 rounded-b-lg border-t border-border bg-panel2 px-4 py-3 sm:px-5">
            {!jobId && <>
              <button type="button" className={btnGhost} disabled={!ready} onClick={() => void submit(false)}>Render locally</button>
              <button type="button" className={btnPrimary} disabled={!ready || !checked?.upload_available}
                onClick={() => void submit(true)}>Render and upload</button>
            </>}
            {job?.status === "ready" && !job.archived && job.upload_available && <button type="button" className={btnPrimary} disabled={submitting}
              onClick={() => void submit(true)}>Upload to Mixcloud</button>}
            {canMarkAired && <button type="button" className={btnGhost}
              disabled={submitting || !airedOn || airedOn > localDateStamp()} onClick={() => void markAired(job.id)}>Mark as aired</button>}
            {job?.has_audio && sameOrder && !working(job) && <button type="button" className={btnGhost}
              onClick={() => onExportTidal(job.title)}>Export to TIDAL</button>}
            {((job && !working(job)) || (!job && jobId && error)) && <button type="button" className={btnGhost}
              onClick={newExport}>New export</button>}
          </footer>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
