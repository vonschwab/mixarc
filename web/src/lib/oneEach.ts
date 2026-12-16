// "One Each" (at most one track per artist across the playlist) replaced the
// six-level Artist diversity dropdown. Only its last level, stored as index 5
// under `pg_diversity_level`, ever changed what generation did.

export const ONE_EACH_KEY = "pg_one_each";
const LEGACY_DIVERSITY_KEY = "pg_diversity_level";
const LEGACY_ONE_EACH_LEVEL = 5;
// The removed Spread control's stored choice.
const LEGACY_VARIETY_KEY = "pg_artist_variety";

function readJson(raw: string | null): unknown {
  if (raw === null) return undefined;
  try { return JSON.parse(raw); } catch { return undefined; }
}

/**
 * Returns the saved One Each choice, carrying over the old dropdown's value:
 * someone who had "one each" selected keeps it; everyone else starts off. The
 * old keys are removed. Safe to run more than once.
 */
export function migrateStyleSettings(): boolean {
  try {
    const stored = readJson(localStorage.getItem(ONE_EACH_KEY));
    let oneEach = stored === true;
    if (stored === undefined) {
      const legacy = localStorage.getItem(LEGACY_DIVERSITY_KEY);
      oneEach = Number(readJson(legacy)) === LEGACY_ONE_EACH_LEVEL;
      if (legacy !== null) localStorage.setItem(ONE_EACH_KEY, JSON.stringify(oneEach));
    }
    localStorage.removeItem(LEGACY_DIVERSITY_KEY);
    localStorage.removeItem(LEGACY_VARIETY_KEY);
    return oneEach;
  } catch {
    return false; // storage unavailable (private mode): the in-memory value still holds
  }
}
