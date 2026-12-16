"""Playlist-wide artist cap accounting ("One Each").

`max_non_seed_tracks_per_artist` is the GUI's "Artist diversity: One Each"
(policy.py sets it to 1). It is a cap on how many tracks one artist may have in
the WHOLE playlist, and every track counts toward it -- explicit seeds, piers,
mini-pier waypoints and bridge picks alike.

What the cap never does is remove a seed: seeds are placed unconditionally, so
two seeds by one artist both stay. It only decides whether the generator may
pick a FURTHER track by that artist on its own, and with seeds already at or
over the cap the answer is no.

History: until 2026-12-14 the ledger only counted bridge picks (hence the
legacy "non_seed" in the config key). A seed artist was kept out of its own two
adjacent segments by `disallow_pier_artists_in_interiors` and out of a
`min_gap` window either side, but anywhere further along the playlist it had a
count of zero -- Bummer Camp run 284c768a put a second Early Day Miners track
13 slots after the Early Day Miners seed with One Each on.

Keys are the canonical artist identities from
`artist_identity_resolver.resolve_canonical_artist_keys` (alias-resolved, one
key per collaboration participant), so a collaboration spends every
participant's allowance.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Set


def resolve_artist_cap(raw: Any) -> Optional[int]:
    """The configured cap as a positive int, or None when no cap is active.

    Mirrors the acceptance rule in `pier_bridge_overrides.apply_pier_bridge_overrides`
    (an int > 0). `bool` is rejected explicitly: `True` is an int in Python and
    would otherwise read as a cap of 1.
    """
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return int(raw) if int(raw) > 0 else None


class ArtistCapLedger:
    """Counts tracks per canonical artist identity across the whole playlist."""

    def __init__(self, cap: Any) -> None:
        self.cap: Optional[int] = resolve_artist_cap(cap)
        self._counts: Dict[str, int] = {}

    @property
    def active(self) -> bool:
        return self.cap is not None

    @property
    def counts(self) -> Dict[str, int]:
        return dict(self._counts)

    def add(self, keys: Iterable[str]) -> None:
        """Record one placed track (its full set of identity keys)."""
        for key in {str(k) for k in keys if k}:
            self._counts[key] = self._counts.get(key, 0) + 1

    def blocked_keys(self) -> Set[str]:
        """Identities with no allowance left. Empty when no cap is active."""
        if self.cap is None:
            return set()
        return {key for key, count in self._counts.items() if count >= self.cap}

    def would_exceed(self, *tracks: Iterable[str]) -> bool:
        """Would placing ALL of ``tracks`` (one key set each) breach the cap?

        Used where more than one slot is decided at once (tail-DP re-opens the
        last two slots of a segment), so a pair that is individually fine but
        shares an artist is still refused.
        """
        if self.cap is None:
            return False
        pending: Dict[str, int] = {}
        for keys in tracks:
            for key in {str(k) for k in keys if k}:
                pending[key] = pending.get(key, 0) + 1
        return any(
            self._counts.get(key, 0) + extra > self.cap for key, extra in pending.items()
        )

    def describe(self) -> str:
        """One-line policy description for the generation log."""
        if self.cap is None:
            return "weighted (no per-artist cap; soft diversity bonus only)"
        label = "one_each" if self.cap == 1 else "capped"
        return (
            f"{label} (max {self.cap} track(s) per artist across the whole playlist; "
            "seed/pier artists count toward the cap)"
        )
