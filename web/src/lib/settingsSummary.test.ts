import { describe, expect, it } from "vitest";
import { sameRequest, summarizeFolded } from "./settingsSummary";
import type { GenerateRequestBody } from "./types";

const base: GenerateRequestBody = {
  mode: "seeds", tracks: 20, range_dial: "open", flow_dial: "normal", pace_dial: "natural",
  recency_enabled: true, recency_days: 14, recency_plays_threshold: 1, exclude_seed_tracks_from_recency: false,
  instrumental: false, exclude_live: true, artist_spacing: "normal", artist_diversity_mode: "weighted",
  artist_presence: "medium", include_collaborations: false, popular_seeds_mode: "off", popularity_mode: "off", seed_epoch: 0,
};

describe("summarizeFolded", () => {
  it("always says how fresh, and nothing else when everything is at its default", () => {
    expect(summarizeFolded(base, {})).toBe("Freshness 14d");
  });

  it("lists a channel, freshness off, a stronger gap and One Each in order", () => {
    expect(
      summarizeFolded(
        { ...base, radio_channel_id: "a".repeat(32), recency_enabled: false, artist_spacing: "strong", artist_diversity_mode: "one_per_artist" },
        { radioChannelName: "Bummer Camp" },
      ),
    ).toBe("Radio: Bummer Camp · Freshness off · Artist gap strong · One Each");
  });

  it("lists the skip, instrumental and live switches that are on", () => {
    expect(summarizeFolded({ ...base, exclude_seed_tracks_from_recency: true, instrumental: true, exclude_live: false }, {}))
      .toBe("Freshness 14d · Skip recent seeds · Instrumental · Live included");
  });

  it("names a selected channel even before its name is known", () => {
    expect(summarizeFolded({ ...base, radio_channel_id: "b".repeat(32) }, {}))
      .toBe("Radio: Saved Radio channel · Freshness 14d");
  });

  it("says a multi-word gap in words", () => {
    expect(summarizeFolded({ ...base, artist_spacing: "very_strong" }, {})).toBe("Freshness 14d · Artist gap very strong");
  });

  it("lists the non-default artist options in artist mode only", () => {
    const artist: GenerateRequestBody = {
      ...base, mode: "artist", artist_presence: "very_high", include_collaborations: true, popular_seeds_mode: "fire",
    };
    expect(summarizeFolded(artist, {}))
      .toBe("Artist presence very high · Include collaborations · Popular seeds 🔥 · Freshness 14d");
    expect(summarizeFolded({ ...artist, popular_seeds_mode: "on" }, {}))
      .toBe("Artist presence very high · Include collaborations · Popular seeds on · Freshness 14d");
    expect(summarizeFolded({ ...artist, mode: "seeds" }, {})).toBe("Freshness 14d");
    expect(summarizeFolded({ ...base, mode: "artist" }, {})).toBe("Freshness 14d");
  });

  it("names the Style tags a folded Artist row hides, after the other artist options", () => {
    const artist: GenerateRequestBody = { ...base, mode: "artist", artist: "X", steering_tags: ["shoegaze", "slowcore"] };
    expect(summarizeFolded(artist, {})).toBe("Style: shoegaze, slowcore · Freshness 14d");
    expect(summarizeFolded({ ...artist, mode: "seeds" }, {})).toBe("Freshness 14d");
    expect(summarizeFolded({ ...artist, artist_presence: "high", include_collaborations: true }, {}))
      .toBe("Artist presence high · Include collaborations · Style: shoegaze, slowcore · Freshness 14d");
    expect(summarizeFolded({ ...artist, steering_tags: [] }, {})).toBe("Freshness 14d");
  });

  it("does not repeat a popular-seeds value that Oops, All Bangers forced", () => {
    expect(summarizeFolded({ ...base, mode: "artist", popularity_mode: "oops", popular_seeds_mode: "fire" }, {}))
      .toBe("Freshness 14d");
  });
});

describe("sameRequest", () => {
  const stored = {
    ...base, artist: null, artists: [], genre: null, genre_strategy: null, seed_tracks: ["x - y"], seed_track_ids: ["a"],
    seed_positions: null, steering_tags: [], radio_channel_id: null,
  };
  const current: GenerateRequestBody = { ...base, seed_tracks: ["x - y"], seed_track_ids: ["a"] };

  it("treats what the server fills in as the same as what the browser left out", () => {
    expect(sameRequest(current, stored)).toBe(true);
  });

  it("sees a changed dial", () => {
    expect(sameRequest({ ...current, pace_dial: "free" }, stored)).toBe(false);
  });

  it("ignores the re-roll counter and the seed display strings", () => {
    expect(sameRequest({ ...current, seed_epoch: 3 }, stored)).toBe(true);
    expect(sameRequest({ ...current, seed_tracks: ["other - one"] }, stored)).toBe(true);
  });

  it("sees changed seeds and locks", () => {
    expect(sameRequest({ ...current, seed_track_ids: ["a", "b"] }, stored)).toBe(false);
    expect(sameRequest({ ...current, seed_positions: { a: 0 } }, stored)).toBe(false);
  });

  it("sees a field the stored copy has and the browser now leaves out", () => {
    expect(sameRequest(current, { ...stored, radio_channel_id: "c".repeat(32) })).toBe(false);
    expect(sameRequest(current, { ...stored, steering_tags: ["dream pop"] })).toBe(false);
  });
});
