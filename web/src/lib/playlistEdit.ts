import type { CandidateOut, PlaylistOut, Receipt, TrackOut } from "./types";

function percentile(ordered: number[], fraction: number): number {
  const position = (ordered.length - 1) * fraction;
  const lower = Math.floor(position);
  return ordered[lower] + (ordered[Math.ceil(position)] - ordered[lower]) * (position - lower);
}

/** Mirrors the builder's BPM summary (population std over tracks with a tempo). */
function paceOf(tracks: TrackOut[]): Receipt["pace"] {
  const bpms = tracks.map((track) => track.bpm).filter((bpm): bpm is number => typeof bpm === "number");
  if (!bpms.length || tracks.some((track) => track.bpm === undefined)) {
    return { bpm_mean: null, bpm_std: null, n: null, total: null };
  }
  const mean = bpms.reduce((sum, bpm) => sum + bpm, 0) / bpms.length;
  const std = Math.sqrt(bpms.reduce((sum, bpm) => sum + (bpm - mean) ** 2, 0) / bpms.length);
  return { bpm_mean: mean, bpm_std: std, n: bpms.length, total: tracks.length };
}

export function replacePlaylistTrack(playlist: PlaylistOut, position: number, candidate: CandidateOut): PlaylistOut {
  if (position <= 0 || position >= playlist.tracks.length - 1) return playlist;
  const tracks = [...playlist.tracks];
  tracks[position] = {
    position,
    rating_key: candidate.track_id,
    title: candidate.title,
    artist: candidate.artist,
    artist_key: candidate.artist_key,
    album: candidate.album,
    genres: candidate.genres,
    duration_ms: candidate.duration_ms,
    file_path: candidate.file_path,
    transition_score: candidate.incoming_transition ?? null,
    bpm: candidate.bpm ?? null,
    energy: candidate.energy ?? null,
    // The slot keeps its role; a playlist that never recorded seeds stays unknown.
    is_seed: playlist.tracks[position].is_seed ?? null,
  };
  tracks[position + 1] = { ...tracks[position + 1], transition_score: candidate.outgoing_transition ?? null };

  const edges = tracks.slice(1).map((track) => track.transition_score)
    .filter((score): score is number => typeof score === "number" && Number.isFinite(score))
    .sort((a, b) => a - b);
  const complete = edges.length === tracks.length - 1;
  const worst = complete ? edges[0] : null;
  const mean = complete ? edges.reduce((sum, score) => sum + score, 0) / edges.length : null;
  const artistKeys = tracks.map((track) => track.artist_key);

  return {
    ...playlist,
    edited: true,
    tracks,
    metrics: {
      ...playlist.metrics,
      min_transition: worst,
      mean_transition: mean,
      p10_transition: complete ? percentile(edges, 0.1) : null,
      p90_transition: complete ? percentile(edges, 0.9) : null,
      distinct_artists: artistKeys.every(Boolean) ? new Set(artistKeys).size : null,
    },
    receipt: playlist.receipt ? {
      ...playlist.receipt,
      flow: { worst, mean },
      pace: paceOf(tracks),
    } : playlist.receipt,
  };
}
