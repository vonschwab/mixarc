import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { friendlyError } from "./lib/errors";
import { Shell } from "./components/Shell";
import { AdvancedPanel } from "./components/AdvancedPanel";
import { GenerateControls } from "./components/GenerateControls";
import { SeedTrackSection } from "./components/SeedTrackSection";
import { CentreStack } from "./components/CentreStack";
import { PlaylistMap } from "./components/PlaylistMap";
import { Section } from "./components/Section";
import { TrackTable } from "./components/TrackTable";
import { ExportButtons, PlaylistStats, QualityStats, ReceiptLine } from "./components/QualityStats";
import { PlaylistNotices, noticeCount } from "./components/PlaylistNotices";
import { LogPanel } from "./components/LogPanel";
import { JobsPanel } from "./components/JobsPanel";
import { ToolsPanel } from "./components/ToolsPanel";
import { PlayerProvider } from "./contexts/PlayerContext";
import { MiniPlayer } from "./components/MiniPlayer";
import { api } from "./lib/api";
import { useWorkerEvents } from "./lib/ws";
import { useJobReconcile } from "./lib/useJobReconcile";
import { useLocalStorage } from "./lib/useLocalStorage";
import { useMediaQuery } from "./lib/useMediaQuery";
import { useCentreLayout } from "./lib/useCentreLayout";
import type { CandidateOut, GenerateRequestBody, JobOut, Mode, PlaylistOut, SeedPositions, SeedTrack, SetupStatus, TrackOut, WsEvent } from "./lib/types";
import { sanitizeSeedLocks, toggleSeedLock, type SeedLockSlot } from "./lib/seedLocks";
import { TrackContextMenu, type MenuTarget } from "./components/TrackContextMenu";
import { ReplaceDialog } from "./components/ReplaceDialog";
import { QuitMixarc } from "./components/QuitMixarc";
import { RestartMixarc } from "./components/RestartMixarc";
import { EditGenresDialog } from "./components/EditGenresDialog";
import { ExportPlexDialog } from "./components/ExportPlexDialog";
import { ExportTidalDialog } from "./components/ExportTidalDialog";
import { ExportRadioDialog } from "./components/ExportRadioDialog";
import { ExportM3U8Dialog } from "./components/ExportM3U8Dialog";
import { GeneratingIndicator } from "./components/GeneratingIndicator";
import { defaultPlaylistName, defaultRadioShowName } from "./lib/playlistName";
import { replacePlaylistTrack } from "./lib/playlistEdit";
import { buildMapModel, selectionRange, type MapSelection } from "./lib/playlistMap";
import { createPlaylistSaver, type SaveOutcome } from "./lib/playlistSaver";
import SetupPage from "./components/SetupPage";

// The last generated playlist, persisted so it survives a page reload.
const PLAYLIST_KEY = "pg_current_playlist";
function loadStoredPlaylist(): PlaylistOut | null {
  try {
    const raw = localStorage.getItem(PLAYLIST_KEY);
    return raw ? (JSON.parse(raw) as PlaylistOut) : null;
  } catch {
    return null;
  }
}

// The phone's Map: a display-only strip under the notices. It starts folded every time it appears
// (nothing is remembered), has no drag bar, and its dots are not targets (they could not be 24 px).
function PhoneMap(p: { tracks: TrackOut[]; summary: string }) {
  const [folded, setFolded] = useState(true);
  return (
    <div className="shrink-0">
      <Section
        id="map-phone"
        title="Map"
        summary={p.summary}
        folded={folded}
        onToggle={() => setFolded((f) => !f)}
        bodyHeight={160}
        bodyMin={160}
        bodyScrolls={false}
        tallHeader
      >
        <PlaylistMap tracks={p.tracks} selection={null} onSelect={() => {}} interactive={false} />
      </Section>
    </div>
  );
}

const sentence = (text: string) => (/[.!?]$/.test(text) ? text : `${text}.`);

export default function App() {
  // Setup gate (Task 5): fetched once on mount, alongside the rest of the
  // app's fetch-on-mount state. `needs_setup` renders SetupPage instead of
  // the generator tree; `needs_analyze`/`ready` fall through unchanged.
  const [setupStatus, setSetupStatus] = useState<SetupStatus | null>(null);
  const [setupLoading, setSetupLoading] = useState(true);
  useEffect(() => {
    api.getSetupStatus()
      .then((s: SetupStatus) => setSetupStatus(s))
      // A rejected fetch or non-ok response leaves setupStatus null, which the
      // render below treats as "not needs_setup" — the app renders normally
      // rather than blocking behind a gate the server can't answer. Never
      // worse than pre-gate behavior.
      .catch(() => setSetupStatus(null))
      .finally(() => setSetupLoading(false));
  }, []);
  // I2: the wizard's Analyze step calls this ONLY on a successful terminal
  // analyze job (never mid-wizard, never on Review's config write) — a
  // re-fetch right after config write would flip state to needs_analyze,
  // which still isn't "needs_setup" but would be wrong regardless; the only
  // safe trigger is "the wizard is fully done." This re-fetch is what lets
  // needs_setup -> ready happen without the user manually reloading MixArc.
  const refetchSetupStatus = useCallback(() => {
    api.getSetupStatus().then((s: SetupStatus) => setSetupStatus(s)).catch(() => {});
  }, []);

  const [mode, setMode] = useLocalStorage<Mode>("pg_mode", "artist");
  const [seedTracks, setSeedTracks] = useLocalStorage<SeedTrack[]>("pg_seed_tracks", []);
  const addSeed = useCallback((t: SeedTrack) => {
    setSeedTracks(seedTracks.some((s) => s.track_id === t.track_id) ? seedTracks : [...seedTracks, t]);
  }, [seedTracks, setSeedTracks]);
  // First/Last locks live beside the seed list and persist with it. They are
  // always read through sanitizeSeedLocks, so a lock for a seed that is no longer
  // staged (or a malformed stored value) is never shown or sent.
  const [storedLocks, setStoredLocks] = useLocalStorage<SeedPositions>("pg_seed_locks", {});
  const seedLocks = useMemo(
    () => sanitizeSeedLocks(storedLocks, seedTracks.map((t) => t.track_id)),
    [storedLocks, seedTracks],
  );
  const toggleLock = useCallback((id: string, slot: SeedLockSlot) => {
    setStoredLocks(toggleSeedLock(seedLocks, id, slot));
  }, [seedLocks, setStoredLocks]);
  const removeSeed = useCallback((id: string) => {
    const remaining = seedTracks.filter((t) => t.track_id !== id);
    setSeedTracks(remaining);
    setStoredLocks(sanitizeSeedLocks(seedLocks, remaining.map((t) => t.track_id)));
  }, [seedTracks, seedLocks, setSeedTracks, setStoredLocks]);
  const clearSeeds = useCallback(() => {
    setSeedTracks([]);
    setStoredLocks({});
  }, [setSeedTracks, setStoredLocks]);

  const [tab, setTab] = useState<"generate" | "tools">("generate");
  const [busy, setBusy] = useState(false);
  const [playlist, setPlaylist] = useState<PlaylistOut | null>(loadStoredPlaylist);
  // The playlist on screen, readable the moment an edit is applied (a second edit
  // must build on the first even before React has re-rendered).
  const playlistRef = useRef(playlist);
  playlistRef.current = playlist;
  // The job whose on-screen edit never reached the server (a failed save). It is
  // kept in browser storage so a reload still knows the edit is only here.
  const [unsavedJobId, setUnsavedJobId] = useLocalStorage<string | null>("pg_unsaved_edit", null);
  const unsavedJobRef = useRef(unsavedJobId);
  unsavedJobRef.current = unsavedJobId;
  // The playlist (by job) whose relaxation notice he dismissed; a new playlist shows it again.
  const [dismissedRelaxationsFor, setDismissedRelaxationsFor] = useState<string | null>(null);
  const [saveProblem, setSaveProblem] = useState<{ jobId: string; message: string } | null>(null);
  // What the Map has picked (a seed, a bridge or a track). A different playlist clears it (see
  // showPlaylist); a replacement keeps the same playlist, so the pick stays on its slot.
  const [mapSelection, setMapSelection] = useState<MapSelection | null>(null);
  const mapModel = useMemo(() => buildMapModel(playlist?.tracks ?? []), [playlist]);
  const displayedTrackIds = useMemo(() => playlist?.tracks.map((track) => track.rating_key ?? "") ?? [], [playlist]);
  // Persist the current playlist so it survives a reload; clear on reset.
  useEffect(() => {
    try {
      if (playlist) localStorage.setItem(PLAYLIST_KEY, JSON.stringify(playlist));
      else localStorage.removeItem(PLAYLIST_KEY);
    } catch {
      // The current playlist still works when browser storage is unavailable.
    }
  }, [playlist]);
  // On the phone, the payoff owns the viewport (discipline S5): when a
  // playlist arrives, the generate controls collapse into a summary bar.
  // Same breakpoint as the Shell's desktop/mobile swap.
  const isDesktop = useMediaQuery("(min-width: 1024px)");
  const desktopRef = useRef(isDesktop);
  desktopRef.current = isDesktop;
  const restoreRequest = useRef(0);
  // Start collapsed when a playlist was restored, so a reloaded phone shows the
  // playlist (not the controls) straight away; desktop ignores collapse.
  const [controlsOpen, setControlsOpen] = useState(() => playlist == null);
  const showPlaylist = useCallback((pl: PlaylistOut, jobId: string) => {
    restoreRequest.current++;
    // Whatever was only on screen is gone now, so there is nothing left to warn about.
    if (unsavedJobRef.current) setUnsavedJobId(null);
    setSaveProblem(null);
    setMapSelection(null);
    setPlaylist({ ...pl, job_id: jobId });
    if (!desktopRef.current) setControlsOpen(false);
  }, [setUnsavedJobId]);
  const controlsCollapsed = !isDesktop && !controlsOpen && playlist != null;
  const { layout, settingsFolded, toggleSettings, toggleFold, setHeight } = useCentreLayout(playlist != null);
  const [logs, setLogs] = useState<string[]>([]);
  const logRequest = useRef(0);
  // The Jobs list is the server's list (live jobs plus saved playlists); nothing is
  // rebuilt from browser storage, so a removed or cleared entry cannot come back.
  const [jobs, setJobs] = useState<JobOut[]>([]);
  const [jobsLoaded, setJobsLoaded] = useState(false);
  const [jobsFailed, setJobsFailed] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuTarget, setMenuTarget] = useState<MenuTarget | null>(null);
  const [menuPos, setMenuPos] = useState({ x: 0, y: 0 });
  const [blacklisted, setBlacklisted] = useState<Set<string>>(new Set());
  const [pendingJobId, setPendingJobId] = useState<string | null>(null);
  const submitInFlight = useRef(false);
  const [replacement, setReplacement] = useState<{ playlist: PlaylistOut; position: number } | null>(null);
  const [editGenresOpen, setEditGenresOpen] = useState(false);
  const [editTarget, setEditTarget] = useState<{ artist: string; album: string; genres: string[] }>({ artist: "", album: "", genres: [] });
  const [plexOpen, setPlexOpen] = useState(false);
  const [tidalReturn, setTidalReturn] = useState(() => new URLSearchParams(window.location.search).get("tidal"));
  const [tidalOpen, setTidalOpen] = useState(tidalReturn === "connected" || tidalReturn === "error");
  const tidalButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!tidalReturn) return;
    const url = new URL(window.location.href);
    url.searchParams.delete("tidal");
    window.history.replaceState(window.history.state, "", url);
  }, [tidalReturn]);
  const [m3u8Open, setM3u8Open] = useState(false);
  const [radioOpen, setRadioOpen] = useState(false);
  const [radioTidalName, setRadioTidalName] = useState<string>();

  const jobsRequest = useRef(0);
  const adoptJobs = useCallback((serverJobs: JobOut[]) => {
    setJobs([...serverJobs].sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0)));
    setJobsLoaded(true);
    setJobsFailed(false);
  }, []);
  // Newest request wins, so a slow older answer can never put back a removed row.
  const refreshJobs = useCallback(() => {
    const request = ++jobsRequest.current;
    api.jobs().then((serverJobs) => {
      if (jobsRequest.current === request) adoptJobs(serverJobs);
    }).catch(() => {
      if (jobsRequest.current === request) { setJobsFailed(true); setJobsLoaded(true); }
    });
  }, [adoptJobs]);
  useEffect(() => {
    // The browser no longer keeps its own copy of the list; drop the one older versions left.
    try { localStorage.removeItem("pg_jobs_history"); } catch { /* storage unavailable */ }
    refreshJobs();
  }, [refreshJobs]);

  // Saves go out one at a time per playlist, the newest edit last (see playlistSaver).
  const handleSaveSettled = useCallback((jobId: string, outcome: SaveOutcome) => {
    if (outcome.ok) {
      if (unsavedJobRef.current === jobId) setUnsavedJobId(null);
      setSaveProblem((p) => (p?.jobId === jobId ? null : p));
      refreshJobs();
      return;
    }
    // A save that finishes after the listener moved to another playlist concerns nothing on screen.
    if (playlistRef.current?.job_id !== jobId) return;
    setUnsavedJobId(jobId);
    setSaveProblem({
      jobId,
      message: outcome.status === 404
        ? "This playlist is from before saving was added (or was removed from the list), so your replacement is kept only in this browser."
        : `Couldn't save your replacement. ${sentence(friendlyError(outcome.error))} It is still on screen, and your next replacement will try saving again.`,
    });
  }, [refreshJobs, setUnsavedJobId]);
  const settledRef = useRef(handleSaveSettled);
  settledRef.current = handleSaveSettled;
  const [saver] = useState(() => createPlaylistSaver(
    (jobId, pl) => api.savePlaylist(jobId, pl),
    (jobId, outcome) => settledRef.current(jobId, outcome),
  ));

  const handleCancel = useCallback(async (j: JobOut) => {
    try { await api.cancelJob(j.job_id); refreshJobs(); }
    catch (e) { setError(friendlyError(e)); }
  }, [refreshJobs]);

  // Clear finished (and dead-"running") jobs. The server keeps a genuinely in-flight
  // job and every edited playlist; we then adopt its post-clear list as the truth, so
  // a dead "running" entry the server no longer tracks goes too.
  const handleClearJobs = useCallback(async () => {
    try { await api.clearJobs(); }
    catch (e) { setError(friendlyError(e)); return; }
    const request = ++jobsRequest.current;
    try {
      const serverJobs = await api.jobs();
      if (jobsRequest.current === request) adoptJobs(serverJobs);
    } catch {
      setJobs((prev) => prev.filter((j) => j.status === "running" || j.status === "pending"
        || Boolean((j.playlist ?? j.playlist_summary)?.edited)));
    }
  }, [adoptJobs]);

  const handleRemoveJob = useCallback(async (job: JobOut) => {
    try {
      await api.deleteJob(job.job_id);
    } catch (e) {
      // Already gone on the server: the list should say so too.
      if ((e as { status?: number })?.status !== 404) { setError(friendlyError(e)); return; }
    }
    setJobs((prev) => prev.filter((j) => j.job_id !== job.job_id));
    refreshJobs();
  }, [refreshJobs]);

  const handleRestore = useCallback(async (job: JobOut) => {
    // Let a save that is still on its way land first, so the restored copy is current.
    await saver.whenIdle();
    const shown = playlistRef.current;
    if (shown?.job_id && unsavedJobRef.current === shown.job_id && !window.confirm(
      "The replacements on screen haven't been saved, so restoring this playlist will lose them. Continue?",
    )) return;
    const request = ++restoreRequest.current;
    try {
      // The list only carries summaries; the saved playlist (edited version) comes from the job itself.
      const result = (await api.job(job.job_id)).playlist;
      if (restoreRequest.current !== request) return;
      if (result) showPlaylist(result, job.job_id);
      else setError("That playlist is no longer saved.");
    } catch (err) {
      if (restoreRequest.current !== request) return;
      if ((err as { status?: number })?.status === 404) {
        setError("That playlist is no longer saved. It may have been removed.");
        refreshJobs();
      } else {
        setError(friendlyError(err));
      }
    }
  }, [saver, showPlaylist, refreshJobs]);

  const openMenu = useCallback((track: TrackOut, index: number, x: number, y: number) => {
    const last = (playlist?.tracks.length ?? 0) - 1;
    setMenuTarget({ track, index, isPier: index === 0 || index === last });
    setMenuPos({ x, y });
    setMenuOpen(true);
  }, [playlist]);

  const markBlacklisted = useCallback((ids: string[]) => {
    setBlacklisted((prev) => { const n = new Set(prev); ids.forEach((i) => n.add(i)); return n; });
  }, []);

  const handleBlacklistTrack = useCallback(async (t: MenuTarget) => {
    setMenuOpen(false);
    try {
      await api.blacklist({ track_ids: [t.track.rating_key ?? ""], enabled: true });
      markBlacklisted([t.track.rating_key ?? ""]);
    } catch (e) { setError(friendlyError(e)); }
  }, [markBlacklisted]);

  const handleBlacklistAlbum = useCallback(async (t: MenuTarget) => {
    setMenuOpen(false);
    try {
      await api.blacklist({ scope: "album", value: t.track.album, artist: t.track.artist, enabled: true });
    } catch (e) { setError(friendlyError(e)); }
  }, []);

  const handleBlacklistArtist = useCallback(async (t: MenuTarget) => {
    setMenuOpen(false);
    try {
      await api.blacklist({ scope: "artist", value: t.track.artist, enabled: true });
    } catch (e) { setError(friendlyError(e)); }
  }, []);

  const handleMarkAlbumLive = useCallback(async (t: MenuTarget) => {
    setMenuOpen(false);
    try {
      await api.setLiveAlbum({ artist: t.track.artist, album: t.track.album, enabled: true });
    } catch (e) { setError(friendlyError(e)); }
  }, []);

  const handleReplace = useCallback((t: MenuTarget) => {
    setMenuOpen(false);
    if (!playlist?.job_id || displayedTrackIds.some((id) => !id)) {
      setError("Replacement is unavailable for this playlist. Re-run it to find new candidates.");
      return;
    }
    setReplacement({ playlist, position: t.index });
  }, [playlist, displayedTrackIds]);

  const applyReplacement = useCallback((position: number, cand: CandidateOut) => {
    const current = playlistRef.current;
    if (!current || current !== replacement?.playlist) return;
    const next = replacePlaylistTrack(current, position, cand);
    if (next === current) return;
    playlistRef.current = next;
    setPlaylist(next);
    saver.save(next);
  }, [replacement, saver]);

  const handleEditGenres = useCallback((t: MenuTarget) => {
    setMenuOpen(false);
    setEditTarget({ artist: t.track.artist, album: t.track.album, genres: t.track.genres });
    setEditGenresOpen(true);
  }, []);

  const applyGenreEdit = useCallback((artist: string, album: string, genres: string[]) => {
    setPlaylist((pl) => {
      if (!pl) return pl;
      const tracks = pl.tracks.map((tr) =>
        (tr.album === album && tr.artist === artist) ? { ...tr, genres } : tr
      );
      return { ...pl, tracks };
    });
  }, []);

  const finishGenerate = useCallback((jid: string, job: JobOut | null) => {
    submitInFlight.current = false;
    setPendingJobId(null);
    setBusy(false);
    if (job?.status === "success" && job.playlist) showPlaylist(job.playlist, jid);
    if (job?.status === "failed") setError(friendlyError(job.error ?? "Generation failed"));
    if (!job) setError("The generation is no longer available. You can run it again.");
    if (job) {
      const request = ++logRequest.current;
      api.jobLogs(jid).then(({ logs: lines }) => {
        if (logRequest.current === request && Array.isArray(lines)) setLogs(lines);
      }).catch(() => {});
    }
    refreshJobs();
  }, [refreshJobs, showPlaylist]);
  const checkGeneration = useJobReconcile(pendingJobId, finishGenerate);
  useWorkerEvents(useCallback((e: WsEvent) => {
    if (pendingJobId && e.job_id === pendingJobId) {
      if (e.type === "log") setLogs((l) => [...l, `${e["level"] ?? "INFO"}: ${e["msg"] ?? ""}`].slice(-500));
      if (e.type === "done") void checkGeneration();
    } else if (e.type === "done" && e.job_id) {
      refreshJobs();
    }
  }, [checkGeneration, pendingJobId, refreshJobs]));

  async function submit(body: GenerateRequestBody) {
    if (submitInFlight.current) return;
    submitInFlight.current = true;
    logRequest.current++;
    setError(null); setBusy(true); setLogs([]);
    try {
      const { job_id } = await api.generate(body);
      setJobs((prev) => [{
        job_id,
        status: "pending",
        stage: "queued",
        created_at: Date.now() / 1000,
        request_params: body as unknown as Record<string, unknown>,
        playlist: null,
      } as JobOut, ...prev.filter((j) => j.job_id !== job_id)]);
      setPendingJobId(job_id);
      refreshJobs();
    } catch (err) {
      submitInFlight.current = false;
      setError(friendlyError(err)); setBusy(false);
    }
  }

  if (setupLoading) {
    return (
      <div className="h-dvh w-full bg-bg">
        <GeneratingIndicator label="Checking setup…" />
      </div>
    );
  }
  if (setupStatus?.state === "needs_setup") {
    return <SetupPage status={setupStatus} onSetupComplete={refetchSetupStatus} />;
  }

  const relaxationKey = playlist?.job_id ?? "";
  const noticeProps = {
    playlist,
    saveProblem,
    relaxationsDismissed: playlist != null && dismissedRelaxationsFor === relaxationKey,
    onDismissRelaxations: () => setDismissedRelaxationsFor(relaxationKey),
  };

  const trackTable = (desktop: boolean) => (
    <TrackTable
      tracks={playlist?.tracks ?? []}
      blacklisted={blacklisted}
      onContextAction={openMenu}
      stickyHeader={desktop}
      showing={!desktop || !layout.folded.tracks}
      highlight={desktop ? selectionRange(mapModel, mapSelection) : null}
      onRowSelect={desktop ? (index) => setMapSelection({ kind: "track", index }) : undefined}
    />
  );

  // "30 tracks · weakest handoff 0.47"; no score, no second half.
  const mapSummary = playlist
    ? `${playlist.tracks.length} ${playlist.tracks.length === 1 ? "track" : "tracks"}${
      mapModel.weakest !== null ? ` \u00b7 weakest handoff ${mapModel.weakest.toFixed(2)}` : ""}`
    : "";
  const desktopMap = playlist
    ? {
      summary: mapSummary,
      body: <PlaylistMap tracks={playlist.tracks} selection={mapSelection} onSelect={setMapSelection} />,
    }
    : null;

  // Desktop: the Tracks section. The header carries the stats and the exports; the body is the
  // receipt line, the notices and the one scroll area that holds the table.
  const tracksSection = {
    header: {
      summary: !playlist
        ? "No playlist yet"
        : playlist.metrics && playlist.track_count > 0
          ? <PlaylistStats
              metrics={playlist.metrics}
              count={playlist.track_count}
              tracks={playlist.tracks}
              radioChannelName={playlist.radio_channel?.name}
            />
          : `${playlist.track_count} tracks`,
      right: playlist && (
        <ExportButtons
          disabled={playlist.tracks.length === 0}
          onExportM3U8={() => setM3u8Open(true)}
          onExportPlex={() => setPlexOpen(true)}
          onExportTidal={() => setTidalOpen(true)}
          onExportRadio={() => setRadioOpen(true)}
          tidalButtonRef={tidalButton}
        />
      ),
      warnings: noticeCount(playlist, saveProblem, noticeProps.relaxationsDismissed),
    },
    body: (
      <div className="flex h-full min-h-0 flex-col">
        <div className="shrink-0 px-3 empty:hidden"><ReceiptLine receipt={playlist?.receipt} /></div>
        <div data-testid="tracks-notices" className="max-h-[50%] shrink-0 overflow-y-auto overscroll-contain empty:hidden">
          <PlaylistNotices {...noticeProps} />
        </div>
        <div data-testid="tracks-scroll" className="isolate min-h-0 flex-1 overflow-auto overscroll-contain">
          {trackTable(true)}
        </div>
      </div>
    ),
  };

  // The phone: the old structure, stats then notices then the list (once a playlist is open).
  const phoneBelowControls = busy ? (
    <div className="min-h-0 flex-1 overflow-auto overscroll-contain">
      <GeneratingIndicator status={logs[logs.length - 1]} />
    </div>
  ) : controlsCollapsed && (
    <>
      <QualityStats
        metrics={playlist?.metrics}
        receipt={playlist?.receipt}
        count={playlist?.track_count ?? 0}
        tracks={playlist?.tracks ?? []}
        onExportM3U8={() => setM3u8Open(true)}
        onExportPlex={() => setPlexOpen(true)}
        onExportTidal={() => setTidalOpen(true)}
        onExportRadio={() => setRadioOpen(true)}
        radioChannelName={playlist?.radio_channel?.name}
        tidalButtonRef={tidalButton}
      />
      <PlaylistNotices {...noticeProps} />
      {playlist && <PhoneMap tracks={playlist.tracks} summary={mapSummary} />}
      <div className="min-h-0 flex-1 overflow-auto overscroll-contain">{trackTable(false)}</div>
    </>
  );

  return (
    <PlayerProvider>
      <Shell
        topBar={
          <>
            <div className="font-bold text-sm"><span className="text-accent">◆</span> MixArc</div>
            <div className="flex items-center gap-1 lg:ml-4">
              {(["generate", "tools"] as const).map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  className={[
                    "px-2.5 py-1 pointer-coarse:min-h-11 text-xs rounded transition-colors capitalize lg:px-3",
                    tab === t
                      ? "bg-border text-text"
                      : "text-faint hover:text-muted",
                  ].join(" ")}
                >
                  {t}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1">
              <RestartMixarc />
              <QuitMixarc />
            </div>
            {error && <div className="text-danger text-xs ml-auto">{error}</div>}
          </>
        }
        jobs={<JobsPanel
          jobs={jobs} onSelect={handleRestore} onCancel={handleCancel} onRerun={submit}
          onClear={handleClearJobs} onRemove={handleRemoveJob} busy={busy}
          loading={!jobsLoaded} loadFailed={jobsFailed}
        />}
        center={
          tab === "tools" ? (
            <ToolsPanel externalBusy={busy} refreshJobs={refreshJobs} />
          ) : (
            <div className={`flex h-full min-h-0 min-w-0 flex-col ${
              isDesktop ? "overflow-y-auto overflow-x-hidden overscroll-contain" : "overflow-hidden"}`}>
              {controlsCollapsed && !busy && (
                <div
                  data-testid="controls-summary"
                  className="flex shrink-0 items-center justify-between gap-2 px-4 py-2 bg-panel border-b border-border"
                >
                  <div className="text-xs text-muted truncate">
                    <span className="text-text font-medium">{playlist?.name ?? "Playlist"}</span>
                    {playlist ? ` — ${playlist.track_count} tracks` : ""}
                  </div>
                  <button
                    data-testid="controls-summary-open"
                    onClick={() => setControlsOpen(true)}
                    className="border border-accent text-accent text-xs px-3 py-1 pointer-coarse:min-h-11 rounded whitespace-nowrap"
                  >
                    New playlist
                  </button>
                </div>
              )}
              {!isDesktop && !controlsCollapsed && playlist && !busy && (
                <div className="shrink-0 border-b border-border bg-panel px-4">
                  <button
                    type="button"
                    className="min-h-11 text-sm text-accent"
                    onClick={() => setControlsOpen(false)}
                  >
                    Back to playlist
                  </button>
                </div>
              )}
              {/* Hidden, not unmounted: the form state must survive the collapse. */}
              <div className={controlsCollapsed || (!isDesktop && busy)
                ? "hidden"
                : isDesktop ? "shrink-0" : "flex min-h-0 flex-1 flex-col"}>
                <GenerateControls
                  mode={mode}
                  onModeChange={setMode}
                  seedTrackIds={seedTracks.map((t) => t.track_id)}
                  seedDisplays={seedTracks.map((t) => `${t.title} - ${t.artist}`)}
                  seedPositions={seedLocks}
                  onSubmit={submit}
                  busy={busy}
                  mobile={!isDesktop}
                  fold={isDesktop ? { folded: settingsFolded, onToggle: toggleSettings } : undefined}
                  playlistRequest={isDesktop
                    ? (busy ? null : (jobs.find((j) => j.job_id === playlist?.job_id)?.request_params ?? null))
                    : undefined}
                >
                  {mode === "seeds" && !isDesktop && (
                    <SeedTrackSection
                      tracks={seedTracks}
                      onAdd={addSeed}
                      onRemove={removeSeed}
                      onClear={clearSeeds}
                      locks={seedLocks}
                      onToggleLock={toggleLock}
                    />
                  )}
                </GenerateControls>
              </div>
              {isDesktop ? (
                <CentreStack
                  layout={layout}
                  toggleFold={toggleFold}
                  setHeight={setHeight}
                  seeds={mode === "seeds"
                    ? (panel) => (
                      <SeedTrackSection
                        tracks={seedTracks}
                        onAdd={addSeed}
                        onRemove={removeSeed}
                        onClear={clearSeeds}
                        locks={seedLocks}
                        onToggleLock={toggleLock}
                        panel={panel}
                      />
                    )
                    : null}
                  busy={busy}
                  busyStatus={logs[logs.length - 1]}
                  map={desktopMap}
                  tracks={tracksSection}
                />
              ) : phoneBelowControls}
            </div>
          )
        }
        right={<AdvancedPanel playlist={playlist} />}
        logs={<LogPanel lines={logs} />}
        player={<MiniPlayer />}
      />
      <TrackContextMenu
        open={menuOpen}
        onOpenChange={setMenuOpen}
        target={menuTarget}
        pos={menuPos}
        onReplace={handleReplace}
        onBlacklistTrack={handleBlacklistTrack}
        onBlacklistAlbum={handleBlacklistAlbum}
        onBlacklistArtist={handleBlacklistArtist}
        onMarkAlbumLive={handleMarkAlbumLive}
        onEditGenres={handleEditGenres}
      />
      <ReplaceDialog
        open={replacement != null && replacement.playlist === playlist}
        onOpenChange={(open) => { if (!open) setReplacement(null); }}
        playlist={playlist}
        jobId={playlist?.job_id ?? ""}
        playlistTrackIds={displayedTrackIds}
        position={replacement?.position ?? 0}
        onConfirm={applyReplacement}
      />
      <EditGenresDialog
        open={editGenresOpen}
        onOpenChange={setEditGenresOpen}
        artist={editTarget.artist}
        album={editTarget.album}
        initialGenres={editTarget.genres}
        onSaved={applyGenreEdit}
      />
      <ExportPlexDialog
        open={plexOpen}
        onOpenChange={setPlexOpen}
        tracks={playlist?.tracks ?? []}
        defaultName={defaultPlaylistName(playlist)}
      />
      <ExportTidalDialog
        open={tidalOpen}
        onOpenChange={(open) => {
          setTidalOpen(open);
          if (!open) {
            setTidalReturn(null);
            setRadioTidalName(undefined);
          }
        }}
        authorizationFailed={tidalReturn === "error"}
        triggerRef={tidalButton}
        tracks={playlist?.tracks ?? []}
        defaultName={radioTidalName ?? defaultPlaylistName(playlist)}
      />
      <ExportRadioDialog
        open={radioOpen}
        onOpenChange={setRadioOpen}
        tracks={playlist?.tracks ?? []}
        channel={playlist?.radio_channel}
        programming={playlist?.radio_programming}
        defaultName={defaultRadioShowName(playlist)}
        onExportTidal={(title) => {
          setRadioTidalName(title);
          setRadioOpen(false);
          setTidalOpen(true);
        }}
      />
      <ExportM3U8Dialog
        open={m3u8Open}
        onOpenChange={setM3u8Open}
        tracks={playlist?.tracks ?? []}
        defaultName={defaultPlaylistName(playlist)}
      />
    </PlayerProvider>
  );
}
