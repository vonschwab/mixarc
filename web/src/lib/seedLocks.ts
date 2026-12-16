import type { SeedPositions } from "./types";

// A seed can be locked to open the playlist ("first", wire value 0) or to close
// it ("last", wire value -1). At most one seed holds each; every other seed is
// placed by the engine wherever the playlist flows best.
export type SeedLockSlot = "first" | "last";

const SLOT_VALUE: Record<SeedLockSlot, 0 | -1> = { first: 0, last: -1 };

// Pressing a slot's button: take the slot (moving it off any other seed and
// off this seed's other slot), or release it if this seed already holds it.
export function toggleSeedLock(locks: SeedPositions, id: string, slot: SeedLockSlot): SeedPositions {
  const value = SLOT_VALUE[slot];
  const next: SeedPositions = {};
  for (const [key, held] of Object.entries(locks)) {
    if (key !== id && held !== value) next[key] = held;
  }
  if (locks[id] !== value) next[id] = value;
  return next;
}

// What may be shown and sent: locks of seeds still in `seedIds`, only 0 / -1,
// at most one of each, and none at all below two seeds.
export function sanitizeSeedLocks(raw: unknown, seedIds: readonly string[]): SeedPositions {
  const clean: SeedPositions = {};
  if (seedIds.length < 2 || typeof raw !== "object" || raw === null || Array.isArray(raw)) return clean;
  const present = new Set(seedIds);
  const taken = new Set<number>();
  for (const [id, value] of Object.entries(raw)) {
    if (!present.has(id) || (value !== 0 && value !== -1) || taken.has(value)) continue;
    taken.add(value);
    clean[id] = value;
  }
  return clean;
}
