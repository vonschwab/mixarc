import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { defaultPlaylistName, defaultRadioShowName } from "./playlistName";
import type { PlaylistOut, TrackOut } from "./types";

function track(artist: string): TrackOut {
  return {
    position: 0,
    artist,
    title: "T",
    album: "",
    duration_ms: 0,
    file_path: "/x.mp3",
    genres: [],
  };
}

function playlist(...artists: string[]): PlaylistOut {
  return {
    name: "",
    track_count: artists.length,
    tracks: artists.map(track),
    metrics: {},
  };
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date("2026-06-25T12:00:00Z"));
});
afterEach(() => vi.useRealTimers());

describe("defaultPlaylistName", () => {
  it("formats as '<first track artist> — <YYYY-MM-DD>' (em-dash)", () => {
    expect(defaultPlaylistName(playlist("Alvvays", "Slowdive"))).toBe("Alvvays — 2026-06-25");
  });

  it("falls back to 'Playlist' when the playlist is null", () => {
    expect(defaultPlaylistName(null)).toBe("Playlist — 2026-06-25");
  });

  it("falls back to 'Playlist' when there are no tracks", () => {
    expect(defaultPlaylistName(playlist())).toBe("Playlist — 2026-06-25");
  });
});

describe("default names use the local calendar day", () => {
  it("names an evening playlist for today, not for the next UTC day", () => {
    vi.setSystemTime(new Date(2026, 5, 25, 21, 30));
    expect(defaultPlaylistName(playlist("Alvvays"))).toBe("Alvvays — 2026-06-25");
    vi.setSystemTime(new Date(2026, 5, 25, 0, 10));
    expect(defaultPlaylistName(playlist("Alvvays"))).toBe("Alvvays — 2026-06-25");
  });
});

describe("defaultRadioShowName", () => {
  const channel = { id: "c", name: "Bummer Camp" };

  it("names the show after its channel and episode, not the first artist", () => {
    const programming = { episode_number: 2 } as PlaylistOut["radio_programming"];
    expect(defaultRadioShowName({ ...playlist("22º Halo"), radio_channel: channel, radio_programming: programming }))
      .toBe("Bummer Camp — Episode 002");
  });

  it("uses the channel and the local date when the episode number is unknown", () => {
    expect(defaultRadioShowName({ ...playlist("22º Halo"), radio_channel: channel })).toBe("Bummer Camp — 2026-06-25");
  });

  it("keeps the shared default for a playlist with no channel", () => {
    expect(defaultRadioShowName(playlist("Alvvays"))).toBe("Alvvays — 2026-06-25");
    expect(defaultRadioShowName(null)).toBe("Playlist — 2026-06-25");
  });
});
