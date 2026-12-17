"""The candidate pool of one pier-bridge segment.

``build_corridor_segment_pool`` narrows the track universe to the tracks that may
still be used (not placed yet, inside the allowed set, not by a barred artist, not a
repeat song) and lets the corridor builder keep those that lie between the two piers.
It reads the used sets and the config from the build context at call time, and hands
the beam the candidates, their artist keys and a diagnostics entry for the segment.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.playlist.candidate_pool import compute_duration_penalty
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import BuildContext
from src.playlist.pier_bridge.corridor import CorridorResult, build_corridor


def _available_mask(
    ctx: BuildContext, idx_arr: np.ndarray, pier_a_ak: Optional[str], pier_b_ak: Optional[str]
) -> np.ndarray:
    """Which rows of the corridor universe pass every structural exclusion, as one boolean mask."""
    cfg = ctx.cfg
    seed_artist_keys = ctx.artists.seed_artist_keys
    allowed_set_indices = ctx.spaces.allowed_set_indices
    global_used = ctx.state.used_tracks
    used_track_keys = ctx.state.used_track_keys
    corridor_artist_keys = ctx.tracks.artist_keys
    corridor_track_keys = ctx.tracks.track_keys

    _pier_artist_block = (
        {pier_a_ak, pier_b_ak} if cfg.disallow_pier_artists_in_interiors else None
    )
    _disallow_seed = bool(cfg.disallow_seed_artist_in_interiors) and bool(seed_artist_keys)
    _allowed = allowed_set_indices

    def _row_ok(i: int, ak: str, tk: Tuple[str, str]) -> bool:
        if i in global_used:
            return False
        if _allowed is not None and i not in _allowed:
            return False
        if _disallow_seed and ak in seed_artist_keys:
            return False
        if _pier_artist_block is not None and ak in _pier_artist_block:
            return False
        if tk in used_track_keys:
            return False
        return True

    mask = np.fromiter(
        (
            _row_ok(int(i), ak, tk)
            for i, ak, tk in zip(idx_arr.tolist(), corridor_artist_keys, corridor_track_keys)
        ),
        dtype=bool,
        count=len(idx_arr),
    )
    return mask


def _mean_corridor_duration_penalty(ctx: BuildContext, result: CorridorResult) -> float:
    """Mean duration-rank penalty factor over a segment's accepted corridor (diagnostics only)."""
    cfg = ctx.cfg
    bundle = ctx.request.bundle
    voice_prob = ctx.request.voice_prob
    seed_indices = ctx.seeds.indices
    _corridor_duration_reference_ms = ctx.tracks.duration_reference_ms
    _corridor_duration_penalty_weight = ctx.tracks.duration_penalty_weight

    # C1 rehome (Task 2): mean duration-rank penalty, diagnostics only.
    # The beam owns C1's SELECTION effect since f142677
    # (duration_penalty_values threaded additively into
    # _beam_search_segment's per-edge scoring, the same pattern as C10's
    # instrumental lean) -- multiplying a penalty vector into
    # `rank_scores` here too would double-apply it at the
    # segment_pool_max cap margin, violating single-enforcement (Phase 1
    # Task 8 review finding; see CLAUDE.md Layer 3 item 18's
    # "single-enforcement" discipline).
    #
    # Computed directly over THIS segment's small (final_candidates-
    # sized) accepted corridor, not the whole eligible universe:
    # `EligibleUniverse.duration_rank_penalty` used to carry a REAL
    # per-row factor computed for every eligible track in the whole
    # library (tens of thousands of rows) purely so this mean could look
    # up the handful (~2-30) that ended up here -- a dead full-universe
    # pass (final-review finding, corridor-phase1-pooling, 2026-07-18;
    # see eligible_universe.py's module docstring). The vector field
    # stays on `EligibleUniverse` (a structural placeholder, always
    # 1.0 -- nothing else reads it) but the real math now lives here,
    # where it's cheap.
    _duration_seed_set = set(int(i) for i in seed_indices)
    _result_penalties: List[float] = []
    for _i in result.indices.tolist():
        _factor = 1.0
        if int(_i) not in _duration_seed_set:
            if (
                _corridor_duration_reference_ms is not None
                and _corridor_duration_penalty_weight > 0.0
                and getattr(bundle, "durations_ms", None) is not None
            ):
                _dur = float(bundle.durations_ms[int(_i)])
                if _dur > 0.0 and _dur > float(_corridor_duration_reference_ms):
                    _dp = compute_duration_penalty(
                        _dur, float(_corridor_duration_reference_ms),
                        float(_corridor_duration_penalty_weight),
                    )
                    if _dp > 0:
                        _factor *= max(0.0, 1.0 - _dp)
            if (
                bool(cfg.instrumental_enabled)
                and float(cfg.instrumental_penalty_weight) > 0.0
                and voice_prob is not None
            ):
                from src.playlist.pier_bridge.pace_gate import compute_instrumental_penalty
                _ip = compute_instrumental_penalty(
                    voice_prob, cand=int(_i), weight=float(cfg.instrumental_penalty_weight)
                )
                if _ip > 0:
                    _factor *= max(0.0, 1.0 - _ip)
        _result_penalties.append(_factor)
    _mean_duration_penalty = float(np.mean(_result_penalties)) if _result_penalties else 1.0
    return _mean_duration_penalty


def _pool_diagnostics(
    ctx: BuildContext,
    result: CorridorResult,
    final_candidates: List[int],
    seg_idx: int,
    mean_duration_penalty: float,
) -> Dict[str, Any]:
    """The per-segment corridor diagnostics entry (summary numbers only, never member ids)."""
    on_tag_guarantee_indices = ctx.tracks.on_tag_guarantee_indices
    _mean_duration_penalty = mean_duration_penalty

    support_a = float(result.stats.get("anchor_support_a", 0.0))
    support_b = float(result.stats.get("anchor_support_b", 0.0))
    # Tag-guarantee summary count (Task 5): how many of the on-tag
    # guarantee ids actually landed in THIS segment's corridor -- a
    # diagnostics-route summary count, never a member-id list (worker
    # NDJSON line-size trap, same discipline as every other corridor_
    # segments field).
    _forced_included = (
        len(set(int(i) for i in on_tag_guarantee_indices) & set(final_candidates))
        if on_tag_guarantee_indices else 0
    )
    seg_diag: Dict[str, Any] = {
        "seg": int(seg_idx),
        "size": int(len(final_candidates)),
        "threshold": float(result.threshold),
        "width": float(result.width_percentile),
        "support_a": support_a,
        "support_b": support_b,
        "capped": bool(result.capped),
        # Filled in by the widening-ladder wrapper for the ACCEPTED
        # attempt (0 = the initial, un-widened width succeeded).
        "widened": 0,
        "forced_included": int(_forced_included),
        # C1 rehome parity (see comment above): mean duration-rank
        # penalty applied to this segment's corridor members
        # (diagnostics only -- the beam is the sole enforcer).
        "mean_duration_penalty": _mean_duration_penalty,
    }
    return seg_diag


def build_corridor_segment_pool(
    ctx: BuildContext,
    pier_a_idx: int,
    pier_b_idx: int,
    seg_idx: int,
    segment_pool_max: int,
    width_percentile_override: Optional[float] = None,
) -> Tuple[List[int], Dict[int, str], Dict[int, str], Dict[str, Any]]:
    """Corridor-mode segment pool.

    Returns the candidates, their artist keys, an (always empty) title-key map
    kept for the call sites' shape, and the segment's corridor diagnostics.

    Structural filtering order mirrors legacy exactly (review fix,
    2026-07-17): segment_pool_builder.SegmentCandidatePoolBuilder.build
    runs ALL structural filters -- used_track_ids, allowed_set,
    disallow_seed_artist_in_interiors, disallow_pier_artists_in_interiors,
    track-key collision -- on the FULL universe BEFORE scoring/capping.
    This function does the same: every exclusion (index-set AND
    identity-key-based) folds into ONE boolean mask applied to the
    eligible universe BEFORE build_corridor runs, so its internal
    segment_pool_max cap only ever truncates the ALREADY-CLEAN candidate
    set -- exactly like legacy. A prior version ran the
    identity-key filters (artist/track-key) AFTER build_corridor's cap to
    avoid recomputing identity_keys_for_index per segment; that was a
    real correctness bug, not just a perf tradeoff -- a segment whose
    corridor top-K was dominated by used_track_keys collisions could
    starve even though clean, lower-ranked candidates existed just below
    the cap (legacy structurally can't hit this). The fix: identity keys
    are precomputed ONCE PER GENERATION (``TrackUniverse.artist_keys`` /
    ``track_keys``, aligned to ``corridor.indices``, built
    right after the corridor universe itself), so this function's per-segment
    cost is array/list indexing + set membership checks, never a second
    identity_keys_for_index pass over the universe.

    NOT replicated (see .superpowers/sdd/p1-task-3-report.md "concerns for
    Task 4/5"): internal connectors, the disallow_seed_artist_in_interiors
    relaxation retry, and dj_union debug-compare-baseline -- legacy-only
    reseat/DJ-bridging features out of this task's scope. On-tag
    guarantees WERE reseated as of Task 5 (see the force_include wiring
    below) -- this docstring previously named them as not-replicated;
    that was true only through Task 4.

    ``width_percentile_override`` (Task 4): when given, overrides
    ``cfg.corridor_width_percentile`` for this one call -- the widening
    ladder's mechanism for retrying a segment at a wider (lower-
    percentile) corridor without mutating ``cfg`` itself. None (default)
    preserves the original single-width Task 3 behavior byte-for-byte.

    Health-line logging / ``corridor_segments_diag`` are NOT emitted here
    (Task 3 did this inline, gated to fire once per segment). Task 4
    moved that to the widening-ladder wrapper (``run_corridor_widening_
    ladder``); Task 9 moved it once more, out of that wrapper and into
    ``build_segment`` in ``segment_length.py`` (after the interior length is chosen), because
    the wrapper itself can be invoked more than once per seg_idx under
    variable_bridge_length (once per candidate length) -- see the
    wrapper's own docstring/comments and the "Health line (Task 9 fix)"
    comment in ``build_segment``. The ONE health line + ONE diagnostics
    entry per segment now reflect the ACCEPTED length's ACCEPTED
    (widening-ladder) attempt's stats -- never a provisional, un-chosen
    attempt at a different length or width. This function still always
    returns its per-call stats as the 4th tuple element.
    """
    cfg = ctx.cfg
    bundle = ctx.request.bundle
    corridor_universe = ctx.tracks.corridor
    corridor_artist_keys = ctx.tracks.artist_keys
    corridor_genre_dense_universe = ctx.tracks.genre_dense
    on_tag_guarantee_indices = ctx.tracks.on_tag_guarantee_indices
    X_full_norm = ctx.spaces.X_full_norm

    assert corridor_universe is not None
    idx_arr = corridor_universe.indices

    pier_a_ak: Optional[str] = None
    pier_b_ak: Optional[str] = None
    try:
        pier_a_ak = identity_keys_for_index(bundle, int(pier_a_idx)).artist_key
        pier_b_ak = identity_keys_for_index(bundle, int(pier_b_idx)).artist_key
    except Exception:
        pass
    mask = _available_mask(ctx, idx_arr, pier_a_ak, pier_b_ak)

    avail_idx = idx_arr[mask]
    avail_X = corridor_universe.X_norm[mask]
    avail_artist_keys = [ak for ak, keep in zip(corridor_artist_keys, mask.tolist()) if keep]
    avail_genre = (
        corridor_genre_dense_universe[mask]
        if corridor_genre_dense_universe is not None
        else None
    )

    genre_blend_weight = max(0.0, min(1.0, float(getattr(cfg, "segment_pool_genre_weight", 0.0))))
    genre_vec_a = genre_vec_b = None
    X_genre_dense_bundle = getattr(bundle, "X_genre_dense", None)
    if genre_blend_weight > 0.0 and X_genre_dense_bundle is not None:
        genre_vec_a = X_genre_dense_bundle[int(pier_a_idx)]
        genre_vec_b = X_genre_dense_bundle[int(pier_b_idx)]

    _width_percentile = (
        float(width_percentile_override)
        if width_percentile_override is not None
        else float(cfg.corridor_width_percentile)
    )
    # Tag-steering pool guarantee (Task 5 reseat, design spec §3:
    # "force-include on-tag tracks into relevant corridors"). Pass EVERY
    # on-tag guarantee index to EVERY segment's build_corridor call --
    # build_corridor's own force_include lookup is scoped to
    # `universe_indices=avail_idx` (this segment's structurally-eligible,
    # not-yet-used candidates, i.e. the mask above already
    # applied), so an id not eligible HERE (used elsewhere, blocked by
    # disallow_seed/pier_artist_in_interiors, or a track-key collision)
    # is silently skipped -- that scoping IS the "relevant corridors"
    # semantics, no extra per-segment filtering needed. Unlike the legacy
    # dj_union pool's on_tag_guarantee_max / on_tag_guarantee_per_artist
    # caps, the corridor path applies no separate cap on the guarantee
    # itself (corridor.py's forced-first semantics, reviewed in Task 1,
    # never truncate the forced set -- only the ranked/non-forced portion
    # is capped by segment_pool_max). This also resolves the legacy
    # segment-relaxed-max vs beam-strict-min bridge-floor contradiction
    # (#32/#36, design spec §2) for the corridor path: there is no
    # relaxed-max special case here at all -- beam strict-min
    # (transition_floor) is the only floor check corridor segments ever
    # go through (the widening ladder is the sole recovery mechanism).
    _force_include_arr = (
        np.array(sorted(int(i) for i in on_tag_guarantee_indices), dtype=np.int64)
        if on_tag_guarantee_indices else None
    )
    result = build_corridor(
        vec_a=X_full_norm[int(pier_a_idx)],
        vec_b=X_full_norm[int(pier_b_idx)],
        X_norm=avail_X,
        universe_indices=avail_idx,
        width_percentile=_width_percentile,
        segment_pool_max=int(segment_pool_max),
        genre_blend_weight=genre_blend_weight,
        X_genre_dense=(avail_genre if genre_blend_weight > 0.0 else None),
        force_include=_force_include_arr,
        genre_vec_a=genre_vec_a,
        genre_vec_b=genre_vec_b,
    )

    _mean_duration_penalty = _mean_corridor_duration_penalty(ctx, result)

    _artist_key_by_avail_idx = dict(zip(avail_idx.tolist(), avail_artist_keys))
    final_candidates: List[int] = [int(i) for i in result.indices.tolist()]
    cand_artist_keys: Dict[int, str] = {
        i: _artist_key_by_avail_idx.get(i, "") for i in final_candidates
    }
    if pier_a_ak is not None:
        cand_artist_keys[int(pier_a_idx)] = pier_a_ak
    if pier_b_ak is not None:
        cand_artist_keys[int(pier_b_idx)] = pier_b_ak

    seg_diag = _pool_diagnostics(ctx, result, final_candidates, seg_idx, _mean_duration_penalty)

    return final_candidates, cand_artist_keys, {}, seg_diag
