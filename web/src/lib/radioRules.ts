import type { RadioProgramming, RadioRules } from "./types";

/** What a channel does until its rules are changed (mirrors the server defaults). */
export const DEFAULT_RADIO_RULES: RadioRules = {
  artist_rotation_enabled: true, artist_cooldown_episodes: 1, track_cooldown_enabled: true,
  track_cooldown_days: 90, allow_seed_overrides: true,
};

const episodes = (n: number) => `previous ${n} episode${n === 1 ? "" : "s"}`;
const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;

/** The channel's active programming constraints, one short phrase per rule. */
export function programmingLines(plan: RadioProgramming, freshnessEnabled: boolean): string[] {
  const { rules } = plan;
  return [
    rules.artist_rotation_enabled
      ? `Artist rotation: ${episodes(rules.artist_cooldown_episodes)} · ${count(plan.artists_excluded, "artist")} excluded`
      : "Artist rotation: off",
    rules.track_cooldown_enabled
      ? `Track cooldown: ${count(rules.track_cooldown_days, "day")} · ${count(plan.cooldown_tracks_excluded, "track")} excluded`
      : "Track cooldown: off",
    `Personal freshness: ${freshnessEnabled ? "on" : "off"}`,
  ];
}
