import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { friendlyError } from "./lib/errors";
import { Shell } from "./components/Shell";
import { AdvancedPanel } from "./components/AdvancedPanel";
import { GenerateControls } from "./components/GenerateControls";
import { SeedTrackSection } from "./components/SeedTrackSection";
import { TrackTable } from "./components/TrackTable";
import { QualityStats } from "./components/QualityStats";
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
import { DegradedNotice } from "./components/DegradedNotice";
import { RelaxationNotice } from "./components/RelaxationNotice";
import { GeneratingIndicator } from "./components/GeneratingIndicator";
import { defaultPlaylistName, defaultRadioShowName } from "./lib/playlistName";
import { replacePlaylistTrack } from "./lib/playlistEdit";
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
    setPlaylist({ ...pl, job_id: jobId });
    if (!desktopRef.current) setControlsOpen(false);
  }, []);
  const controlsCollapsed = !isDesktop && !controlsOpen && playlist != null;
  const [logs, setLogs] = useState<string[]>([]);
  const logRequest = useRef(0);
  const [jobs, setJobs] = useState<JobOut[]>(() => {
    try {
      const raw = localStorage.getItem("pg_jobs_history");
      if (!raw) return [];
      return (JSON.parse(raw) as Array<Omit<JobOut, "playlist">>).map((j) => ({ ...j, playlist: null }));
    } catch { return []; }
  });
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

  // Persist slim job history (no playlist payload) across server restarts.
  useEffect(() => {
    try {
      const slim = jobs.slice(0, 30).map((job) => ({ ...job, playlist: undefined, playlist_summary: undefined }));
      localStorage.setItem("pg_jobs_history", JSON.stringify(slim));
    } catch {
      // Keep the in-memory history when browser storage is unavailable.
    }
  }, [jobs]);

  // Merge server jobs into local history; server wins for the same job_id.
  const refreshJobs = useCallback(() => {
    api.jobs().then((serverJobs) => {
      setJobs((prev) => {
        const byId = new Map(prev.map((j) => [j.job_id, j]));
        for (const sj of serverJobs) byId.set(sj.job_id, sj);
        return [...byId.values()]
          .sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0))
          .slice(0, 30);
      });
    }).catch(() => {});
  }, []);
  useEffect(() => { refreshJobs(); }, [refreshJobs]);

  const handleCancel = useCallback(async (j: JobOut) => {
    try { await api.cancelJob(j.job_id); refreshJobs(); }
    catch (e) { setError(friendlyError(e)); }
  }, [refreshJobs]);

  // Clear finished (and dead-"running") jobs. The server keeps only a genuinely
  // in-flight job; we then adopt its post-clear list as the truth so client-only
  // stale entries (a "running" job localStorage kept across a worker death, which
  // the server no longer tracks) are dropped too — a plain status filter would
  // leave those zombies behind.
  const handleClearJobs = useCallback(async () => {
    try { await api.clearJobs(); }
    catch (e) { setError(friendlyError(e)); return; }
    try { setJobs(await api.jobs()); }
    catch { setJobs((prev) => prev.filter((j) => j.status === "running" || j.status === "pending")); }
  }, []);

  const handleRestore = useCallback(async (job: JobOut) => {
    // The job's stored copy is the original, so restoring drops replacements made since.
    if (playlist?.edited && !window.confirm(
      "Restoring this job replaces the playlist you edited here, and your track replacements will be lost. Continue?",
    )) return;
    const request = ++restoreRequest.current;
    try {
      const result = job.playlist ?? (await api.job(job.job_id)).playlist;
      if (result && restoreRequest.current === request) showPlaylist(result, job.job_id);
    } catch (err) {
      if (restoreRequest.current === request) setError(friendlyError(err));
    }
  }, [playlist, showPlaylist]);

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
    setPlaylist((current) => current && current === replacement?.playlist
      ? replacePlaylistTrack(current, position, cand) : current);
  }, [replacement]);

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
      setJobs((prev) => {
        const pending: JobOut = {
          job_id,
          status: "pending",
          stage: "queued",
          created_at: Date.now() / 1000,
          request_params: body as unknown as Record<string, unknown>,
          playlist: null,
        };
        const byId = new Map(prev.map((j) => [j.job_id, j]));
        byId.set(job_id, pending);
        return [...byId.values()]
          .sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0))
          .slice(0, 30);
      });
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
        jobs={<JobsPanel jobs={jobs} onSelect={handleRestore} onCancel={handleCancel} onRerun={submit} onClear={handleClearJobs} busy={busy} />}
        center={
          tab === "tools" ? (
            <ToolsPanel externalBusy={busy} refreshJobs={refreshJobs} />
          ) : (
            <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden">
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
                : isDesktop ? "contents" : "flex min-h-0 flex-1 flex-col"}>
                <GenerateControls
                  mode={mode}
                  onModeChange={setMode}
                  seedTrackIds={seedTracks.map((t) => t.track_id)}
                  seedDisplays={seedTracks.map((t) => `${t.title} - ${t.artist}`)}
                  seedPositions={seedLocks}
                  onSubmit={submit}
                  busy={busy}
                  mobile={!isDesktop}
                >
                  {mode === "seeds" && (
                    <SeedTrackSection
                      tracks={seedTracks}
                      onAdd={addSeed}
                      onRemove={removeSeed}
                      onClear={clearSeeds}
                      locks={seedLocks}
                      onToggleLock={toggleLock}
                      mobile={!isDesktop}
                    />
                  )}
                </GenerateControls>
              </div>
              {busy ? (
                <div className="min-h-0 flex-1 overflow-auto overscroll-contain">
                  <GeneratingIndicator status={logs[logs.length - 1]} />
                </div>
              ) : (isDesktop || controlsCollapsed) && (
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
                  <DegradedNotice warnings={playlist?.warnings ?? []} />
                  {playlist?.history_status?.stale && (
                    <p role="status" className="border-b border-border px-3 py-2 text-xs text-warn">
                      Last.fm history was incomplete when this playlist was built. Some recent plays may be missing.
                    </p>
                  )}
                  <RelaxationNotice relaxations={playlist?.relaxations ?? []} />
                  <div className="min-h-0 flex-1 overflow-auto overscroll-contain">
                    <TrackTable
                      tracks={playlist?.tracks ?? []}
                      blacklisted={blacklisted}
                      onContextAction={openMenu}
                    />
                  </div>
                </>
              )}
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
