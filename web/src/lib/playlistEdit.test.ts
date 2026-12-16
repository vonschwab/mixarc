import { expect, it } from "vitest";
import { replacePlaylistTrack } from "./playlistEdit";
import type { PlaylistOut } from "./types";

it("updates both neighboring edges, the export path, and playlist metrics", () => {
  const playlist: PlaylistOut = {
    name: "Mix", track_count: 4, job_id: "older",
    tracks: [null, 0.4, 0.5, 0.8].map((transition_score, position) => ({
      position,
      transition_score,
      rating_key: String(position),
      title: "Track",
      artist: "Display credit",
      artist_key: String(position),
      album: "",
      genres: [],
      file_path: "old.flac",
      duration_ms: 40,
    })),
    metrics: { mean_transition: 0.56, min_transition: 0.4, distinct_artists: 4 },
  };
  const result = replacePlaylistTrack(playlist, 1, {
    track_id: "replacement", title: "Replacement", artist: "Different display credit",
    artist_key: "3", album: "", genres: [], file_path: "new.flac", duration_ms: 50,
    incoming_transition: 0.7, outgoing_transition: 0.9, fit_score: 0.8,
  });
  expect(result.job_id).toBe("older");
  expect(result.tracks.map((track) => track.transition_score)).toEqual([null, 0.7, 0.9, 0.8]);
  expect(result.tracks[1].file_path).toBe("new.flac");
  expect(result.metrics.min_transition).toBe(0.7);
  expect(result.metrics.mean_transition).toBeCloseTo(0.8);
  expect(result.metrics.p10_transition).toBeCloseTo(0.72);
  expect(result.metrics.distinct_artists).toBe(3);
  expect(playlist.tracks[2].transition_score).toBe(0.5);
  expect(result.edited).toBe(true);
  expect(playlist.edited).toBeUndefined();
});

function pacedPlaylist(bpms: Array<number | null | undefined>): PlaylistOut {
  return {
    name: "Mix", track_count: bpms.length,
    tracks: bpms.map((bpm, position) => ({
      position, bpm, transition_score: position ? 0.5 : null, rating_key: String(position),
      title: "Track", artist: "A", album: "", genres: [], file_path: "", duration_ms: 1,
    })),
    metrics: {},
    receipt: {
      range: { pool: 1, considered: 1 }, flow: { worst: 0.5, mean: 0.5 },
      pace: { bpm_mean: 1, bpm_std: 1, n: 1, total: 1 }, notes: [],
    },
  };
}
const swap = {
  track_id: "new", title: "New", artist: "B", album: "", genres: [], file_path: "", duration_ms: 1,
  incoming_transition: 0.5, outgoing_transition: 0.5, fit_score: 0.5, bpm: 120,
};

it("recomputes pace from the new tracklist, skipping tracks without a tempo", () => {
  const pace = replacePlaylistTrack(pacedPlaylist([100, 80, null, 140]), 1, swap).receipt!.pace;
  expect(pace.n).toBe(3);
  expect(pace.total).toBe(4);
  expect(pace.bpm_mean).toBeCloseTo(120);
  expect(pace.bpm_std).toBeCloseTo(16.33, 2);
});

it("leaves pace blank for a playlist saved before tracks carried a tempo", () => {
  const pace = replacePlaylistTrack(pacedPlaylist([undefined, undefined, undefined]), 1, swap).receipt!.pace;
  expect(pace.bpm_std).toBeNull();
});
