// Pure helpers for the folded Settings section: the reminder line and the check that
// says whether the controls still describe the playlist on screen. No React, no DOM.

import type { GenerateRequestBody } from "./types";

const DEFAULT_PRESENCE = "medium";
const DEFAULT_GAP = "normal";
const SAVED_CHANNEL = "Saved Radio channel"; // what the channel select itself says before the name is known

const words = (value: string) => value.replace(/_/g, " ");

/**
 * What the rows that fold away hold, in the words their labels use. Each part appears only when
 * it was stated, except freshness, which is always present.
 */
export function summarizeFolded(body: GenerateRequestBody, ctx: { radioChannelName?: string | null }): string {
  const parts: string[] = [];
  if (body.radio_channel_id) parts.push(`Radio: ${ctx.radioChannelName || SAVED_CHANNEL}`);
  if (body.mode === "artist") {
    if (body.artist_presence && body.artist_presence !== DEFAULT_PRESENCE) {
      parts.push(`Artist presence ${words(body.artist_presence)}`);
    }
    if (body.include_collaborations) parts.push("Include collaborations");
    // Oops, All Bangers forces this to fire; that is the Bangers dial's doing, not a stated choice.
    if (body.popularity_mode !== "oops" && body.popular_seeds_mode && body.popular_seeds_mode !== "off") {
      parts.push(`Popular seeds ${body.popular_seeds_mode === "fire" ? "🔥" : body.popular_seeds_mode}`);
    }
    // The Style popover lives in the Artist-options row, so chosen tags fold away with it. (In
    // Seeds mode it is in the dials row, which never folds.)
    if (body.steering_tags && body.steering_tags.length > 0) parts.push(`Style: ${body.steering_tags.join(", ")}`);
  }
  parts.push(body.recency_enabled === false ? "Freshness off" : `Freshness ${body.recency_days ?? 14}d`);
  if (body.exclude_seed_tracks_from_recency) parts.push("Skip recent seeds");
  if (body.instrumental) parts.push("Instrumental");
  if (body.exclude_live === false) parts.push("Live included");
  if (body.artist_spacing && body.artist_spacing !== DEFAULT_GAP) parts.push(`Artist gap ${words(body.artist_spacing)}`);
  if (body.artist_diversity_mode === "one_per_artist") parts.push("One Each");
  return parts.join(" · ");
}

// The browser leaves out what the server fills in as nothing at all.
function isEmpty(value: unknown): boolean {
  if (value === undefined || value === null || value === "") return true;
  if (Array.isArray(value)) return value.length === 0;
  if (typeof value === "object") return Object.keys(value as object).length === 0;
  return false;
}

function same(a: unknown, b: unknown): boolean {
  if (isEmpty(a) || isEmpty(b)) return isEmpty(a) && isEmpty(b);
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => same(v, b[i]));
  }
  if (typeof a === "object" && typeof b === "object") {
    const x = a as Record<string, unknown>;
    const y = b as Record<string, unknown>;
    return [...new Set([...Object.keys(x), ...Object.keys(y)])].every((k) => same(x[k], y[k]));
  }
  return a === b;
}

// The re-roll counter changes on every New Seeds, and the seed display strings are only the
// fuzzy-match fallback for ids already compared.
const IGNORED = new Set(["seed_epoch", "seed_tracks"]);

/** True when the controls would make the same request the stored playlist was made from. */
// Known limit: a stored request holds the server's defaults (`model_dump()`), so a playlist stored before
// the browser began always sending some field compares as "changed" on that field.
export function sameRequest(current: GenerateRequestBody, stored: Record<string, unknown>): boolean {
  const now = current as unknown as Record<string, unknown>;
  const keys = new Set([...Object.keys(now), ...Object.keys(stored)]);
  for (const key of keys) {
    if (IGNORED.has(key)) continue;
    if (!same(now[key], stored[key])) return false;
  }
  return true;
}
