import * as Dialog from "@radix-ui/react-dialog";
import { friendlyError } from "../lib/errors";
import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import { replacePlaylistTrack } from "../lib/playlistEdit";
import { fmtScore, transitionColor } from "../lib/transition";
import { btnGhost, btnPrimary } from "../lib/ui";
import { useTrackPreview, type PreviewTrack } from "../lib/useTrackPreview";
import { usePlayer } from "../contexts/PlayerContext";
import { PlayTime, SeekBar } from "./SeekBar";
import type { CandidateOut, PlaylistOut } from "../lib/types";

export interface ReplaceDialogProps {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  playlist: PlaylistOut | null;
  jobId: string;
  playlistTrackIds: string[];
  position: number;
  onConfirm: (position: number, candidate: CandidateOut) => void;
}

type Score = number | null | undefined;
type SortBy = "average" | "weaker";

const average = (a: Score, b: Score) => (a == null || b == null ? null : (a + b) / 2);
const weaker = (c: CandidateOut) => Math.min(c.incoming_transition ?? 0, c.outgoing_transition ?? 0);

function ScoreCells({ incoming, outgoing }: { incoming: Score; outgoing: Score }) {
  const cell = (id: string, score: Score) => (
    <td data-testid={id} className="px-2 py-2 font-mono text-right" style={score == null ? undefined : { color: transitionColor(score) }}>
      {fmtScore(score)}
    </td>
  );
  return (
    <>
      {cell("score-in", incoming)}
      {cell("score-out", outgoing)}
      <td className="pl-2 pr-4 py-2 font-mono text-right text-muted">{fmtScore(average(incoming, outgoing))}</td>
    </>
  );
}

export function ReplaceDialog(props: ReplaceDialogProps) {
  const [candidates, setCandidates] = useState<CandidateOut[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<SortBy>("average");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const preview = useTrackPreview();
  const { setPlaying: setMainPlaying } = usePlayer();
  const stopPreview = preview.stop;

  useEffect(() => {
    if (!props.open) return;
    let active = true;
    setLoading(true); setErr(null); setSelectedId(null); setCandidates([]);
    api.replaceSuggestions(props.jobId, props.position, 20, props.playlistTrackIds)
      .then((r) => { if (active) setCandidates(r.candidates); })
      .catch((e) => { if (active) setErr(friendlyError(e)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; stopPreview(); };
  }, [props.open, props.jobId, props.position, props.playlistTrackIds, stopPreview]);

  const rows = useMemo(() => [...candidates].sort((a, b) =>
    sortBy === "weaker" ? weaker(b) - weaker(a) : b.fit_score - a.fit_score), [candidates, sortBy]);
  const selected = candidates.find((c) => c.track_id === selectedId);

  const tracks = props.playlist?.tracks ?? [];
  const current = tracks[props.position];
  const prevTitle = tracks[props.position - 1]?.title ?? "";
  const next = tracks[props.position + 1];
  const before = props.playlist?.metrics;
  const after = props.playlist && selected
    ? replacePlaylistTrack(props.playlist, props.position, selected).metrics : null;

  const playBtn = (track: PreviewTrack) => {
    const loaded = preview.track?.id === track.id;
    const playing = loaded && preview.playing;
    return (
      <button
        type="button"
        aria-label={`${playing ? "Pause" : "Play"} ${track.title}`}
        title={playing ? "Pause" : "Play"}
        onClick={(e) => {
          e.stopPropagation();
          setMainPlaying(false);
          preview.toggle(track);
        }}
        className={`inline-flex h-7 w-7 items-center justify-center text-sm pointer-coarse:min-w-11 pointer-coarse:min-h-11 ${loaded ? "text-accent" : "text-muted hover:text-text"}`}
      >
        {playing ? "❚❚" : "▶"}
      </button>
    );
  };

  const sortBtn = (key: SortBy, label: string) => (
    <button
      type="button"
      aria-pressed={sortBy === key}
      onClick={() => setSortBy(key)}
      className={`rounded px-2 py-0.5 pointer-coarse:min-h-11 ${sortBy === key ? "bg-bg text-accent" : "text-muted hover:text-text"}`}
    >
      {label}
    </button>
  );

  return (
    <Dialog.Root open={props.open} onOpenChange={props.onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/60 z-40" />
        <Dialog.Content
          data-testid="replace-dialog"
          aria-describedby={undefined}
          className="fixed left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 z-50 w-[640px] max-w-[94vw] max-h-[85dvh] flex flex-col bg-panel border border-border rounded-lg shadow-2xl"
        >
          <div className="px-5 py-3 border-b border-border flex items-baseline justify-between">
            <div>
              <Dialog.Title className="text-text text-sm font-semibold">Replace track</Dialog.Title>
              <div className="text-muted text-xs mt-0.5">
                Position {props.position + 1} · between <span className="text-text">{prevTitle}</span> and <span className="text-text">{next?.title ?? ""}</span>
              </div>
            </div>
            <Dialog.Close aria-label="Close" className="text-faint text-lg leading-none p-1 -m-1 inline-flex items-center justify-center pointer-coarse:min-w-11 pointer-coarse:min-h-11">×</Dialog.Close>
          </div>

          <div className="px-5 py-2 bg-panel2 border-b border-border text-2xs text-faint flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
            <span>{loading ? "Loading candidates…" : `${candidates.length} candidates`}</span>
            <div role="group" aria-label="Sort candidates" className="flex items-center gap-1">
              <span>Sort by</span>
              {sortBtn("average", "Average")}
              {sortBtn("weaker", "Weaker handoff")}
            </div>
          </div>

          {err && <div className="px-5 py-3 text-danger text-xs">{err}</div>}

          <div className="min-h-0 flex-1 overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-panel text-2xs text-faint">
                <tr className="border-b border-border">
                  <th className="w-px pl-3" aria-label="Play" />
                  <th className="pl-1 pr-2 py-1.5 text-left font-medium">Track</th>
                  <th className="px-2 py-1.5 text-right font-medium" title={`Handoff from ${prevTitle}`}>In</th>
                  <th className="px-2 py-1.5 text-right font-medium" title={`Handoff into ${next?.title ?? "the next track"}`}>Out</th>
                  <th className="pl-2 pr-4 py-1.5 text-right font-medium">Avg</th>
                </tr>
              </thead>
              <tbody>
                {current && (
                  <tr data-testid="replace-current" className="border-b border-border bg-panel2">
                    <td className="pl-3">
                      {current.rating_key && playBtn({ id: current.rating_key, title: current.title, artist: current.artist })}
                    </td>
                    <td className="pl-1 pr-2 py-2">
                      <div className="text-text">{current.title}</div>
                      <div className="text-muted text-2xs">{current.artist} · in the playlist now</div>
                    </td>
                    <ScoreCells incoming={current.transition_score} outgoing={next?.transition_score} />
                  </tr>
                )}
                {rows.map((c) => (
                  <tr
                    key={c.track_id}
                    data-testid="replace-candidate"
                    onClick={() => setSelectedId(c.track_id)}
                    className={`border-b border-hairline cursor-pointer ${selectedId === c.track_id ? "bg-rowsel" : "hover:bg-rowsel"}`}
                  >
                    <td className="pl-3">{playBtn({ id: c.track_id, title: c.title, artist: c.artist })}</td>
                    <td className="pl-1 pr-2 py-2">
                      <div className="text-text">
                        <button
                          type="button"
                          aria-pressed={selectedId === c.track_id}
                          className="text-left"
                          onClick={() => setSelectedId(c.track_id)}
                        >
                          {c.title}
                        </button>
                        {c.genres.slice(0, 2).map((g) => (
                          <span key={g} className="ml-1.5 bg-chip text-chipText text-2xs px-1.5 py-0.5 rounded-full max-sm:hidden">{g}</span>
                        ))}
                      </div>
                      <div className="text-muted text-2xs">{c.artist} · {c.album}</div>
                    </td>
                    <ScoreCells incoming={c.incoming_transition} outgoing={c.outgoing_transition} />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {preview.track && (
            <div data-testid="preview-bar" className="flex items-center gap-2 border-t border-border px-3 py-1">
              {playBtn(preview.track)}
              <div className="min-w-0 flex-1">
                <div className="truncate text-2xs text-text">{preview.track.title} — {preview.track.artist}</div>
                {preview.failed
                  ? <div className="py-1 text-2xs text-danger">This file can't be played.</div>
                  : <SeekBar testId="preview-seek" elapsed={preview.elapsed} duration={preview.duration} onSeek={preview.seek} />}
              </div>
              {!preview.failed && <PlayTime elapsed={preview.elapsed} duration={preview.duration} />}
            </div>
          )}

          <div className="px-5 py-3 border-t border-border flex flex-wrap items-center justify-between gap-2 bg-panel2">
            <div data-testid="replace-preview" aria-live="polite" className="text-2xs text-muted">
              {after ? (
                <>
                  Playlist after swap: mean <span className="font-mono text-text">{fmtScore(before?.mean_transition)} → {fmtScore(after.mean_transition)}</span>
                  {" · "}lowest <span className="font-mono text-text">{fmtScore(before?.min_transition)} → {fmtScore(after.min_transition)}</span>
                </>
              ) : "Select a track to preview the playlist's scores"}
            </div>
            <div className="flex gap-2">
              <Dialog.Close className={btnGhost}>Cancel</Dialog.Close>
              <button
                disabled={loading || !selected}
                onClick={() => { if (selected) props.onConfirm(props.position, selected); props.onOpenChange(false); }}
                className={btnPrimary}
              >
                Replace
              </button>
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
