"""Stage 3 of the pier-bridge build: the pier sequence and the segment lengths.

Splits the seeds into artist piers and tag-steering anchors, resolves seed locks,
orders the artist piers, places the anchors into the interior gaps, inserts
mini-pier waypoints, and divides the playlist length over the segments.  It needs
the config, the seeds, the track universe and the scoring spaces; it appends
config notes to the run's ``warnings`` and hands on a ``SeedPlan``.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge.artist_cap import resolve_artist_cap
from src.playlist.pier_bridge.audit_summary import _compute_bridgeability_score
from src.playlist.pier_bridge.build_context import (
    BuildRequest,
    ResolvedSeeds,
    ScoringSpaces,
    SeedPlan,
    TrackUniverse,
    logger,
)
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge.seed_locks import (
    apply_locks_to_fixed_order,
    describe_seed_locks,
    resolve_seed_slots,
)
from src.playlist.pier_bridge.seeds import _order_seeds_by_bridgeability
from src.playlist.replacement_memory import full_strength_indices
from src.playlist.spacing import make_spacing_key_getter


def seed_label(bundle: ArtifactBundle, tid: str) -> str:
    """Label a seed as "Artist - Title"; the id itself when it cannot be named."""
    _i = bundle.track_id_to_index.get(str(tid))
    if _i is None or bundle.track_titles is None or bundle.track_artists is None:
        return str(tid)
    return f"{bundle.track_artists[_i]} - {bundle.track_titles[_i]}"


def _seed_ordering_mode(cfg: PierBridgeConfig, warnings: list[dict[str, Any]]) -> str:
    """The seed ordering mode ("auto" or "fixed"); an unknown value is noted and becomes "auto"."""
    # Order seeds by bridgeability (or preserve order if fixed)
    seed_ordering = str(cfg.dj_seed_ordering or "auto").strip().lower()
    if seed_ordering not in {"auto", "fixed"}:
        warnings.append({
            "type": "seed_ordering_invalid",
            "scope": "anchors",
            "message": f"Unknown seed_ordering '{seed_ordering}', defaulting to auto.",
        })
        seed_ordering = "auto"
    return seed_ordering


def _split_anchors(request: BuildRequest, seed_indices: List[int]) -> Tuple[List[int], List[int]]:
    """The tag-steering anchors among the piers and the remaining artist piers."""
    bundle = request.bundle
    tag_anchor_gap_insertion = request.tag_anchor_gap_insertion
    tag_anchor_track_ids = request.tag_anchor_track_ids

    # Tag-steering anchors are ordered SEPARATELY (spec 2026-07-27): the artist
    # piers alone define the sequence and its terminals, then anchors are inserted
    # into the interior gaps. Appending them and re-ordering everything as
    # co-equals is what let three anchors cluster and one take the closing seat
    # (Sonic Youth, 2026-07-27). Empty anchor set => this whole block is inert and
    # ordering is byte-identical to the legacy path.
    _anchor_indices: List[int] = []
    _artist_pier_indices: List[int] = list(seed_indices)
    if tag_anchor_gap_insertion and tag_anchor_track_ids:
        _anchor_row_set = {
            idx
            for idx in (
                bundle.track_id_to_index.get(str(tid)) for tid in tag_anchor_track_ids
            )
            if idx is not None
        }
        # Selection rank == order of appearance among the piers (playlist_generator
        # appends anchors in rank order and every hop preserves it).
        _anchor_indices = [i for i in seed_indices if i in _anchor_row_set]
        _artist_pier_indices = [i for i in seed_indices if i not in _anchor_row_set]
        if not _anchor_indices:
            logger.warning(
                "Tag steering anchor placement: %d anchor id(s) supplied but NONE "
                "matched a pier -- gap insertion cannot act; falling back to legacy "
                "co-equal ordering.",
                len(tag_anchor_track_ids),
            )
        elif len(_artist_pier_indices) < 2:
            logger.warning(
                "Tag steering anchor placement: only %d artist pier(s) -- no interior "
                "gap exists; falling back to legacy co-equal ordering for %d anchor(s).",
                len(_artist_pier_indices), len(_anchor_indices),
            )
            _anchor_indices = []
            _artist_pier_indices = list(seed_indices)
        elif len(tag_anchor_track_ids) > len(_anchor_indices):
            # Task 6 (2026-07-27): some anchors matched a pier (the branches above
            # didn't fire), but not ALL of them did -- a partial loss. By this point
            # playlist_generator has already narrowed tag_anchor_track_ids to ids it
            # believed were still piers (blacklist exclusion, the only known benign
            # cause, is filtered out upstream), so anything still missing here is a
            # genuine anomaly worth naming, not a routine occurrence. Report the two
            # loss categories distinctly: ids that never resolved to a bundle row at
            # all, vs. ids that resolved but weren't among this run's piers.
            _seed_index_set = set(seed_indices)
            _unresolved_ids: List[str] = []
            _resolved_not_pier_ids: List[str] = []
            for _tid in tag_anchor_track_ids:
                _tid_s = str(_tid)
                _idx = bundle.track_id_to_index.get(_tid_s)
                if _idx is None:
                    _unresolved_ids.append(_tid_s)
                elif _idx not in _seed_index_set:
                    _resolved_not_pier_ids.append(_tid_s)
            logger.warning(
                "Tag steering anchor placement: %d of %d supplied anchor id(s) were lost "
                "before placement -- unresolved_in_bundle=%s resolved_but_not_pier=%s; "
                "proceeding with the %d matched anchor(s). This is unexpected (known benign "
                "causes are filtered upstream) -- investigate if it recurs.",
                len(_unresolved_ids) + len(_resolved_not_pier_ids),
                len(tag_anchor_track_ids),
                sorted(_unresolved_ids),
                sorted(_resolved_not_pier_ids),
                len(_anchor_indices),
            )
    return _anchor_indices, _artist_pier_indices


def _resolve_locks(
    request: BuildRequest, _to_order: List[int]
) -> Tuple[Dict[str, int], Dict[int, int], List[str]]:
    """Seed locks as slots of the artist piers: (slot by seed id, slot by bundle row, notices)."""
    bundle = request.bundle
    seed_locks = request.seed_locks

    # Seed locks pin seeds (never tag anchors) to slots of the ordered seed piers.
    _seed_lock_notices: List[str] = []
    _locked_slots: Dict[int, int] = {}
    _lock_slot_by_id: Dict[str, int] = {}
    if seed_locks:
        _seed_label = partial(seed_label, bundle)

        _lock_slot_by_id, _seed_lock_notices = resolve_seed_slots(
            seed_locks,
            [str(bundle.track_ids[i]) for i in _to_order],
            label_of=_seed_label,
        )
        _locked_slots = {
            int(bundle.track_id_to_index[sid]): slot for sid, slot in _lock_slot_by_id.items()
        }
        for _notice in _seed_lock_notices:
            logger.warning("Seed locks: %s", _notice)
        if _lock_slot_by_id:
            logger.info(
                "Seed locks: %s",
                describe_seed_locks(_lock_slot_by_id, len(_to_order), _seed_label),
            )
    return _lock_slot_by_id, _locked_slots, _seed_lock_notices


def _order_artist_piers(
    cfg: PierBridgeConfig,
    _to_order: List[int],
    X_full_norm: np.ndarray,
    X_genre_norm: Optional[np.ndarray],
    seed_ordering: str,
    _locked_slots: Dict[int, int],
) -> List[int]:
    """The artist piers in playlist order (locks honored)."""
    if bool(cfg.dj_bridging_enabled) and seed_ordering == "fixed":
        ordered_seeds = (
            apply_locks_to_fixed_order(_to_order, _locked_slots)
            if _locked_slots else list(_to_order)
        )
    else:
        if bool(cfg.dj_bridging_enabled):
            ordered_seeds = _order_seeds_by_bridgeability(
                _to_order,
                X_full_norm,
                X_genre_norm,
                weight_sonic=float(cfg.dj_seed_ordering_weight_sonic),
                weight_genre=float(cfg.dj_seed_ordering_weight_genre),
                weight_bridge=float(cfg.dj_seed_ordering_weight_bridge),
                min_bottleneck=bool(cfg.roam_corridors_enabled),
                locked_slots=_locked_slots or None,
            )
        else:
            ordered_seeds = _order_seeds_by_bridgeability(
                _to_order, X_full_norm,
                min_bottleneck=bool(cfg.roam_corridors_enabled),
                locked_slots=_locked_slots or None,
            )
    return ordered_seeds


def _place_anchors(
    request: BuildRequest,
    ordered_seeds: List[int],
    _anchor_indices: List[int],
    _artist_pier_indices: List[int],
    X_full_norm: np.ndarray,
) -> List[int]:
    """The pier order with the tag-steering anchors inserted into the interior gaps."""
    bundle = request.bundle
    tag_anchor_min_bridge = request.tag_anchor_min_bridge

    from src.playlist.pier_bridge.anchor_placement import place_anchors_in_gaps

    def _anchor_pair_score(a: int, b: int) -> float:
        return _compute_bridgeability_score(int(a), int(b), X_full_norm)

    _placement = place_anchors_in_gaps(
        ordered_seeds,
        _anchor_indices,
        _anchor_pair_score,
        min_bridge=float(tag_anchor_min_bridge),
    )
    ordered_seeds = list(_placement.sequence)
    logger.info(
        "Tag steering anchor placement: %d/%d anchor(s) placed into gaps %s "
        "(artist piers=%d)",
        len(_placement.placed), len(_anchor_indices),
        [g for _a, g in _placement.placed], len(_artist_pier_indices),
    )
    if _placement.dropped_clamped:
        logger.info(
            "Tag steering anchor placement: dropped %d anchor(s) -- only %d "
            "interior gap(s) for %d anchor(s) (K <= P-1): %s",
            len(_placement.dropped_clamped), len(_artist_pier_indices) - 1,
            len(_anchor_indices),
            [str(bundle.track_ids[i]) for i in _placement.dropped_clamped],
        )
    if _placement.dropped_unbridgeable:
        logger.info(
            "Tag steering anchor placement: dropped %d anchor(s) with no gap "
            "clearing min_bridge=%.2f: %s",
            len(_placement.dropped_unbridgeable), float(tag_anchor_min_bridge),
            [str(bundle.track_ids[i]) for i in _placement.dropped_unbridgeable],
        )
    if _placement.dropped_displaced:
        logger.info(
            "Tag steering anchor placement: dropped %d anchor(s) that cleared "
            "min_bridge=%.2f but lost their gap to a higher-scoring anchor: %s",
            len(_placement.dropped_displaced), float(tag_anchor_min_bridge),
            [str(bundle.track_ids[i]) for i in _placement.dropped_displaced],
        )
    return ordered_seeds


def _insert_mini_piers(
    request: BuildRequest,
    cfg: PierBridgeConfig,
    tracks: TrackUniverse,
    seed_indices: List[int],
    ordered_seeds: List[int],
    X_full_norm: np.ndarray,
    _piers_before_mini: int,
) -> List[int]:
    """The pier order with mini-pier waypoints inserted between far-apart piers."""
    bundle = request.bundle
    candidate_pool_indices = request.candidate_pool_indices
    total_tracks = request.total_tracks
    artist_identity_cfg = request.artist_identity_cfg
    min_gap = request.min_gap
    sonic_tag_affinity = request.sonic_tag_affinity
    tag_steering_waypoint_top_fraction = request.tag_steering_waypoint_top_fraction
    on_tag_guarantee_indices = tracks.on_tag_guarantee_indices
    replacement_penalty = tracks.replacement_penalty
    replacement_weight = tracks.replacement_weight

    from src.playlist.pier_bridge.mini_pier_select import plan_pier_sequence
    # Waypoints must stay off the original artists, including aliases
    # and collaboration participants. Siblings constrain proximity only.
    _waypoint_spacing_keys = make_spacing_key_getter(bundle, artist_identity_cfg)
    _pier_artist_keys = {
        key for i in ordered_seeds for key in _waypoint_spacing_keys(int(i))
        if not key.startswith("sibling:")
    }
    exclude_base = frozenset(int(i) for i in candidate_pool_indices
                             if _waypoint_spacing_keys(int(i)) & _pier_artist_keys)
    # A generated waypoint becomes a pier, which no later pass scores: keep a
    # full-strength replaced track out of that seat.
    exclude_base = exclude_base | frozenset(
        int(i) for i in full_strength_indices(replacement_penalty, replacement_weight)
    )
    _waypoint_fraction = min(1.0, max(0.0, float(tag_steering_waypoint_top_fraction)))
    _waypoint_prefer = sonic_tag_affinity if _waypoint_fraction < 1.0 else None
    ordered_seeds = plan_pier_sequence(
        ordered_seeds, total_tracks, candidate_pool_indices, X_full_norm,
        max_interior=int(cfg.mini_pier_max_interior),
        margin=float(cfg.mini_pier_smoothness_margin),
        k_broad=150, exclude_base=exclude_base,
        # SAFETY BACKSTOP: roughly one waypoint per 4 tracks.
        # Primary terminators are "interior ≤ K" and "no feasible waypoint";
        # this cap rarely binds in practice.
        max_waypoints=max(0, total_tracks // 4),
        balance_gaps=bool(getattr(cfg, "mini_pier_balance_gaps", False)),
        spacing_keys_of=_waypoint_spacing_keys,
        min_gap=int(min_gap),
        # Playlist-wide artist cap (One Each): a waypoint is a
        # generated track, so two waypoints may not share an artist
        # however far apart they land. Sibling tokens are proximity
        # only and are not artist identity.
        artist_keys_of=lambda i: frozenset(
            key for key in _waypoint_spacing_keys(int(i))
            if not key.startswith("sibling:")
        ),
        artist_cap=resolve_artist_cap(cfg.max_non_seed_tracks_per_artist),
        prefer_score=_waypoint_prefer,
        prefer_top_fraction=_waypoint_fraction,
    )
    logger.info("Mini-piers: %d waypoint(s) inserted (piers now %d)",
                len(ordered_seeds) - _piers_before_mini, len(ordered_seeds))
    if sonic_tag_affinity is not None:
        # Tag steering is active: say how far the waypoints followed it.
        # A low mean affinity means nothing tag-like sat smoothly between
        # the piers, so the bridges get little pull from this lever --
        # which the track list alone does not explain.
        _pier_set_before = set(int(i) for i in seed_indices)
        _waypoints = [int(i) for i in ordered_seeds if int(i) not in _pier_set_before]
        _wp_aff = [float(sonic_tag_affinity[i]) for i in _waypoints]
        logger.info(
            "Tag steering waypoints: top_fraction=%.2f%s waypoints=%d carrying_tag=%s "
            "mean_affinity=%s (library p50=%.3f p90=%.3f)",
            _waypoint_fraction, "" if _waypoint_prefer is not None else " (off)",
            len(_waypoints),
            (sum(1 for i in _waypoints if i in on_tag_guarantee_indices)
             if on_tag_guarantee_indices else "n/a"),
            f"{float(np.mean(_wp_aff)):.3f}" if _wp_aff else "n/a",
            float(np.percentile(sonic_tag_affinity, 50)),
            float(np.percentile(sonic_tag_affinity, 90)),
        )
    return ordered_seeds


def _segment_lengths(total_interior: int, num_segments: int) -> List[int]:
    """The interior length of each segment (even split, remainder to the earlier ones)."""
    # Even split with remainder distributed to earlier segments
    base_length = total_interior // num_segments
    remainder = total_interior % num_segments
    segment_lengths = [
        base_length + (1 if i < remainder else 0)
        for i in range(num_segments)
    ]

    logger.info("Pier+Bridge: segment lengths = %s (total_interior=%d)",
               segment_lengths, total_interior)
    return segment_lengths


def plan_seeds(
    request: BuildRequest,
    cfg: PierBridgeConfig,
    seeds: ResolvedSeeds,
    tracks: TrackUniverse,
    spaces: ScoringSpaces,
    warnings: list[dict[str, Any]],
) -> SeedPlan:
    """Order the piers (locks, tag anchors, mini-pier waypoints) and size the segments."""
    bundle = request.bundle
    total_tracks = request.total_tracks
    seed_indices = seeds.indices
    num_seeds = seeds.count
    X_full_norm = spaces.X_full_norm
    X_genre_norm = spaces.X_genre_norm

    seed_ordering = _seed_ordering_mode(cfg, warnings)
    _anchor_indices, _artist_pier_indices = _split_anchors(request, seed_indices)

    _to_order = _artist_pier_indices

    _lock_slot_by_id, _locked_slots, _seed_lock_notices = _resolve_locks(request, _to_order)

    ordered_seeds = _order_artist_piers(
        cfg, _to_order, X_full_norm, X_genre_norm, seed_ordering, _locked_slots
    )

    if _anchor_indices:
        ordered_seeds = _place_anchors(
            request, ordered_seeds, _anchor_indices, _artist_pier_indices, X_full_norm
        )

    logger.info("Pier+Bridge: seed order = %s%s",
               [str(bundle.track_ids[i]) for i in ordered_seeds],
               (f" (locked: {sorted(_lock_slot_by_id.items(), key=lambda kv: kv[1])})"
                if _lock_slot_by_id else ""))

    # Handle single seed as both start AND end pier (arc structure)
    # This creates a playlist that starts from seed, explores, and returns to seed-similar sounds
    is_single_seed_arc = (num_seeds == 1)
    if is_single_seed_arc:
        # Duplicate the seed as both start and end pier
        ordered_seeds = [ordered_seeds[0], ordered_seeds[0]]
        num_segments = 1
        total_interior = total_tracks - 1  # Only one seed in final output
        # Single unique seed pier, duplicated at both ends -- exactly one seed
        # reaches the final playlist. Anchor gap insertion cannot engage here
        # (its fallback requires >=2 artist piers), so this count is never
        # affected by a dropped anchor.
        _expected_seed_pier_count = 1
        logger.info("Pier+Bridge: single-seed arc mode (seed is both start and end pier)")
    else:
        _piers_before_mini = len(ordered_seeds)
        # The number of seed piers (artist piers + any anchors gap-insertion
        # actually placed) that should land in the final playlist. Captured
        # BEFORE mini-pier waypoint insertion, since those are non-seed
        # interior tracks. Review fix (spec 2026-07-27): a dropped anchor
        # previously inflated the downstream "expected" count via the
        # untouched pre-drop seed_indices/seed_id_set, firing a false "seed
        # count mismatch" warning and overcounting stats["num_seeds"].
        _expected_seed_pier_count = _piers_before_mini
        if bool(getattr(cfg, "mini_pier_enabled", False)):
            ordered_seeds = _insert_mini_piers(
                request, cfg, tracks, seed_indices, ordered_seeds, X_full_norm, _piers_before_mini
            )
        num_segments = len(ordered_seeds) - 1
        total_interior = total_tracks - len(ordered_seeds)

    segment_lengths = _segment_lengths(total_interior, num_segments)

    return SeedPlan(
        ordered_seeds=ordered_seeds,
        num_segments=num_segments,
        segment_lengths=segment_lengths,
        is_single_seed_arc=is_single_seed_arc,
        expected_seed_pier_count=_expected_seed_pier_count,
        seeds_to_order=_to_order,
        lock_slot_by_id=_lock_slot_by_id,
        lock_notices=_seed_lock_notices,
    )
