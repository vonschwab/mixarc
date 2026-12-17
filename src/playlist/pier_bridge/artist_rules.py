"""Artist diversity rules of a pier-bridge build.

``ArtistRules`` answers every "may this artist go here" question the segment stages
ask: the canonical artist identities of a track, the min_gap proximity window (the
boundary artists of the previous segment plus upcoming piers), and the playlist-wide
artist cap ("One Each") with its ledger.  It is built once from the request, the
config and the seed plan, and the ledger starts with every pier on the books.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set

from src.playlist.artist_aliases import resolve_alias
from src.playlist.artist_identity_resolver import resolve_canonical_artist_keys
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.artist_cap import ArtistCapLedger
from src.playlist.pier_bridge.build_context import (
    BuildRequest,
    ResolvedSeeds,
    SeedPlan,
    logger,
)
from src.playlist.pier_bridge.config import PierBridgeConfig


def _pier_nominal_positions(segment_lengths: "Sequence[int]") -> list[int]:
    """Cumulative NOMINAL (pre-``variable_bridge_length``-flex) position of every
    pier in ``ordered_seeds``, index-aligned (``len(segment_lengths) + 1`` entries:
    one per pier, including both endpoints of every segment).

    Used only to estimate forward pier-to-pier distance for cross-segment min_gap
    enforcement (see ``_forward_pier_gap_block_indices``); ``variable_bridge_length``
    only ever LENGTHENS a segment (add-only), so nominal positions are a safe
    (conservative-short) lower bound on the real distance -- using them can only
    over-block a borderline-safe candidate, never miss a real violation.
    """
    positions = [0]
    for length in segment_lengths:
        positions.append(positions[-1] + int(length) + 1)
    return positions


def _forward_pier_gap_block_indices(
    pier_positions: "Sequence[int]", seg_idx: int, min_gap: int,
) -> list[int]:
    """Indices of UPCOMING piers (beyond this segment's own two boundary piers)
    whose nominal position lands within ``min_gap`` of this segment's LAST
    interior slot -- the interior track closest to them.

    Root-cause fix (Phase 1 min_gap investigation, 2026-07-18): cross-segment
    min_gap enforcement (``recent_boundary_artists``, fixed 2026-06-01) only ever
    looked BACKWARD at already-placed tracks. ``ordered_seeds`` -- the full pier
    sequence, including mini-pier waypoints (SP3, 2026-06-30) -- is entirely fixed
    BEFORE the segment loop starts, so a segment built early can freely place an
    interior track by the same artist as a not-yet-built pier/waypoint only a few
    positions later; nothing ever re-checked that placement once the later pier
    was committed, because piers are placed unconditionally (never gated on
    novelty). This is a pre-existing hole (predates corridor pooling entirely --
    ``recent_boundary_artists`` and mini-piers are both older than the
    corridor-phase1-pooling branch), exposed here for the first time by a
    5-seed fixture whose mini-pier subdivision packs waypoints close enough
    together to collide with an earlier segment's own interior pick.

    ``seg_idx + 2`` is the first index NOT already covered by
    ``disallow_pier_artists_in_interiors`` (which bans this segment's own
    ``ordered_seeds[seg_idx]``/``ordered_seeds[seg_idx + 1]`` locally).

    The beam can only ban an artist from the WHOLE segment interior, so the early
    slots of a long segment are blocked more than strictly needed; that costs one
    artist's tracks in one segment's pool, which the corridor pool absorbs.
    """
    if min_gap <= 0:
        return []
    last_interior = int(pier_positions[seg_idx + 1]) - 1
    blocked: list[int] = []
    for j in range(seg_idx + 2, len(pier_positions)):
        if int(pier_positions[j]) - last_interior >= int(min_gap):
            break  # positions strictly increase -- every later pier is further still
        blocked.append(j)
    return blocked


def _derive_seed_artist_keys(
    bundle, seed_indices: Sequence[int], *, override: Optional[Sequence[str]] = None
) -> frozenset:
    """Artist keys blocked from bridge interiors.

    A SET so the multi-artist blend can block every named artist. The DEFAULT
    derivation is deliberately unchanged from the single-key original: exactly
    the FIRST seed's artist key. Tag-steering anchor injection puts OTHER
    artists into seed_indices, so deriving from all of them would newly exclude
    those artists from interiors and silently change existing output.

    ``override`` replaces the derivation wholesale -- the multi-artist path
    passes every chip artist.
    """
    if override is not None:
        return frozenset(str(k) for k in override if k)
    try:
        if seed_indices:
            key = identity_keys_for_index(bundle, int(seed_indices[0])).artist_key
            return frozenset({key}) if key else frozenset()
    except Exception:
        pass
    return frozenset()


class ArtistRules:
    """The artist diversity rules of one build: identities, proximity window, playlist-wide cap."""

    def __init__(
        self, request: BuildRequest, cfg: PierBridgeConfig, seeds: ResolvedSeeds, plan: SeedPlan
    ) -> None:
        bundle = request.bundle
        seed_indices = seeds.indices
        ordered_seeds = plan.ordered_seeds
        self._bundle = bundle
        self._artist_identity_cfg = request.artist_identity_cfg
        self._ordered_seeds = ordered_seeds

        self.seed_artist_keys = _derive_seed_artist_keys(
            bundle, seed_indices, override=request.seed_artist_keys_override,
        )

        # Cross-segment min_gap constraint (see RunState.recent_boundary_artists).
        # Segments are typically <= min_gap long, so a flat block of the boundary
        # window matches min_gap semantics without over-blocking.
        self.min_gap_window = max(1, int(request.min_gap))
        # Forward-looking half of cross-segment min_gap enforcement (see
        # _forward_pier_gap_block_indices's docstring): ordered_seeds (all piers,
        # including mini-pier waypoints) is fixed before the segment loop starts, so
        # nominal pier positions can be computed once, up front.
        self._pier_positions_nominal = _pier_nominal_positions(plan.segment_lengths)

        # Artists exempt from min_gap's proximity-based blocking (see
        # PierBridgeConfig.min_gap_exempt_artist_keys docstring) -- normally just
        # the seed artist on a same-artist multi-seed playlist. Subtracting these
        # from every keys_for_cap() result makes that track invisible to
        # every min_gap consumer (forward-pier block, tail-DP's recent-key
        # window, the choke-point pair check) without touching disallow_pier_
        # artists_in_interiors/disallow_seed_artist_in_interiors, which are
        # separate mechanisms and read the artist identity directly, not through
        # this helper.
        # Canonicalised (alias-resolved) so the exemption still matches when the
        # seed artist is a member of an alias group -- every key it is compared
        # against comes from identity_keys, which is alias-resolved.
        self._min_gap_exempt_keys: Set[str] = set(
            resolve_alias(str(k).strip().lower())
            for k in (getattr(cfg, "min_gap_exempt_artist_keys", None) or ())
            if str(k or "").strip()
        )

        self._artist_identity_cache: Dict[int, frozenset] = {}

        # Playlist-wide artist cap ("One Each" = max_non_seed_tracks_per_artist: 1).
        # EVERY track counts toward it -- so the ledger starts with every pier
        # (explicit seeds, tag anchors, mini-pier waypoints) already on the books,
        # and each segment's bridge picks are added as that segment is committed.
        # Piers are placed unconditionally, so repeated explicit seeds by one artist
        # are untouched; the ledger only governs what the generator ADDS on its own.
        # Root-cause fix (2026-12-14, Bummer Camp run 284c768a): the ledger used to
        # hold bridge picks only, so a seed artist was "fresh" in every segment more
        # than min_gap away from its own pier. See pier_bridge/artist_cap.py.
        self.ledger = ArtistCapLedger(cfg.max_non_seed_tracks_per_artist)
        for _pier_idx in dict.fromkeys(int(i) for i in ordered_seeds):
            self.ledger.add(self.identity_keys(_pier_idx))
        logger.info(
            "Artist diversity policy: %s | artist_gap(min_gap)=%d | piers on the cap ledger=%d",
            self.ledger.describe(),
            int(request.min_gap),
            len(dict.fromkeys(int(i) for i in ordered_seeds)),
        )

    def identity_keys(self, idx: int) -> frozenset:
        """Canonical artist identities of one track: alias-resolved, one key per
        collaboration participant, NO min_gap exemption applied. The single
        identity every diversity constraint in this build compares on (it is the
        same resolution the beam uses for `used_artists`). Pure per index, so
        memoised for the build."""
        bundle = self._bundle
        artist_identity_cfg = self._artist_identity_cfg
        i = int(idx)
        cached = self._artist_identity_cache.get(i)
        if cached is not None:
            return cached
        keys: Set[str] = set()
        if artist_identity_cfg is not None and artist_identity_cfg.enabled:
            artist_str = ""
            if bundle is not None and bundle.track_artists is not None:
                try:
                    artist_str = str(bundle.track_artists[i] or "")
                except Exception:
                    artist_str = ""
            if artist_str:
                keys = set(resolve_canonical_artist_keys(artist_str, artist_identity_cfg))
        if not keys:
            try:
                artist_key = identity_keys_for_index(bundle, i).artist_key
            except Exception:
                artist_key = ""
            keys = {str(artist_key)} if artist_key else set()
        frozen = frozenset(keys)
        self._artist_identity_cache[i] = frozen
        return frozen

    def keys_for_cap(self, idx: int) -> Set[str]:
        """Artist keys as the min_gap consumers see them: the canonical
        identities minus the min_gap exemption. The exemption only ever relaxes
        PROXIMITY -- it never un-blocks an artist that has spent its cap, so an
        exempt key that is cap-blocked is left in."""
        keys = set(self.identity_keys(idx))
        if self._min_gap_exempt_keys:
            exempt = self._min_gap_exempt_keys
            if self.ledger.active:
                exempt = exempt - self.ledger.blocked_keys()
            keys -= exempt
        return keys

    def drop_cap_blocked(self, indices: "Iterable[int]") -> List[int]:
        """Remove candidates whose artist has no cap allowance left. A no-op
        (same list, same order) when no cap is active."""
        blocked = self.ledger.blocked_keys()
        if not blocked:
            return [int(i) for i in indices]
        return [int(i) for i in indices if not (self.identity_keys(int(i)) & blocked)]

    def recent_for_segment(
        self, seg_idx: int, recent_boundary_artists: List[str]
    ) -> Optional[List[str]]:
        """PROXIMITY-blocked artist keys for a segment (min_gap, both
        directions). The playlist-wide cap is deliberately NOT folded in here:
        the beam derives sibling-group spacing from this list, and a
        cap-spent artist's siblings are separate artists that only need
        spacing, not a playlist-wide ban. Cap eligibility is `drop_cap_blocked`
        / `ledger`, applied wherever candidates enter a segment."""
        ordered_seeds = self._ordered_seeds
        artists: List[str] = []
        if seg_idx > 0:
            artists.extend(recent_boundary_artists)
        # Forward half of cross-segment min_gap enforcement: block any UPCOMING
        # pier (real seed or mini-pier waypoint) whose fixed position lands
        # within min_gap of this segment's last interior slot (see
        # _forward_pier_gap_block_indices).
        # This segment's own two boundary piers are already banned locally via
        # disallow_pier_artists_in_interiors; this only reaches further ahead.
        for _j in _forward_pier_gap_block_indices(
            self._pier_positions_nominal, seg_idx, self.min_gap_window
        ):
            artists.extend(self.keys_for_cap(int(ordered_seeds[_j])))
        return list(dict.fromkeys(artists)) or None
