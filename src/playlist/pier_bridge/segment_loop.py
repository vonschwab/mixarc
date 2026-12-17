"""The segment loop of a pier-bridge build: its starting state, its time budget and each segment's start.

``start_run_state`` creates the accumulators the loop fills (used tracks and track
keys, segments, diagnostics, penalty totals, corridor diagnostics) and reads the
clock that anchors the relaxation budget.  It needs the request, the seeds and the
seed plan, and shares the run's ``warnings`` list with the earlier stages.
``start_segment`` reads the generation deadline, names the segment's piers and decides
from the pier pair whether the segment may take dj-bridging detours.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import (
    BuildContext,
    BuildRequest,
    ResolvedSeeds,
    RunState,
    SeedPlan,
    SegmentSpec,
    logger,
)
from src.playlist.pier_bridge.seeds import _segment_far_stats

# Hard wall-clock ceiling for the per-segment floor-relaxation tiers (transition
# floor + genre-arc floor). On a starved/infeasible pool these tiers sweep a large
# transition x genre-arc cross-product that can run for minutes (observed 274s on
# a narrow+narrow Charli XCX run) and blow the 90s generation budget. Once the
# segment-build phase has spent this long cumulatively, stop entering/continuing
# relaxation tiers and fall through to the guaranteed-fill fallback placement,
# which still produces a valid playlist. Set generously above healthy build times
# (good MERT runs complete segment-build well under this) so only pathological
# grinds are cut. Kept well below the 90s hard ceiling to leave room for the
# pre-loop overhead (Last.fm recency, candidate pool, seed-order permutations)
# that this anchor does not count. TODO: promote to a config knob
# (playlists.pier_bridge.*).
_SEGMENT_RELAXATION_BUDGET_S = 40.0


def start_run_state(
    request: BuildRequest,
    seeds: ResolvedSeeds,
    plan: SeedPlan,
    warnings: List[Dict[str, Any]],
) -> RunState:
    """The empty accumulators of the segment loop, with the piers already counted as used."""
    bundle = request.bundle
    seed_indices = seeds.indices
    ordered_seeds = plan.ordered_seeds

    global_used: Set[int] = set(ordered_seeds)  # Seeds are already "used"
    # Track-key dedupe across the full run: prevent "same song twice" even if track_id differs.
    seed_track_keys: Set[Tuple[str, str]] = set()
    for sidx in set(int(i) for i in seed_indices):
        try:
            seed_track_keys.add(identity_keys_for_index(bundle, int(sidx)).track_key)
        except Exception:
            continue
    used_track_keys: Set[Tuple[str, str]] = set(seed_track_keys)

    state = RunState(
        used_tracks=global_used,
        used_track_keys=used_track_keys,
        recent_boundary_artists=[],
        warnings=warnings,
        segments=[],
        beam_components=[],  # flat per-edge component dicts for audit
        diagnostics=[],
        soft_genre_penalty_hits_total=0,
        soft_genre_penalty_edges_scored_total=0,
        local_sonic_penalty_hits_total=0,
        local_sonic_edges_scored_total=0,
        local_sonic_gate_rejected_total=0,
        local_sonic_penalty_total=0.0,
        bridge_floors_used=[],
        backoff_attempts_used=[],
        corridor_diags=[],
        corridor_logged_segments=set(),
        corridor_members_union=set(),
        tail_dp_attempted_segments=0,
        tail_dp_applied_segments=0,
        flexed_segments=0,
        # Wall-clock anchor for the relaxation-tier budget (see
        # _SEGMENT_RELAXATION_BUDGET_S). Cumulative across all segments so the total
        # build cannot blow the generation budget on a pathological relaxation grind.
        build_start=time.monotonic(),
        # When the caller disables the generation deadline (deadline=None,
        # generation_budget_s<=0), the per-build relaxation cap is disabled too — "no
        # time limit" must mean BOTH wall-clock cutoffs are off, or relaxation grinds
        # would still bail at 40s. A finite deadline keeps the legacy 40s cap.
        relaxation_budget_s=(
            float("inf") if request.deadline is None else _SEGMENT_RELAXATION_BUDGET_S
        ),
    )
    return state


def start_segment(ctx: BuildContext, seg_idx: int) -> SegmentSpec:
    """Read the deadline, name the segment's piers and settle its length-independent settings."""
    cfg = ctx.cfg
    bundle = ctx.request.bundle
    deadline = ctx.request.deadline
    ordered_seeds = ctx.plan.ordered_seeds
    segment_lengths = ctx.plan.segment_lengths
    universe = ctx.tracks.universe
    global_used = ctx.state.used_tracks
    X_full_norm = ctx.spaces.X_full_norm
    X_genre_norm = ctx.spaces.X_genre_norm

    # Shared generation deadline: if the caller passed a deadline (computed
    # once before all One-Each retries in core.py), mark this segment as
    # over-budget so all relaxation tiers are skipped and the segment goes
    # straight to guaranteed-fill fallback. Without this the segment loop
    # can grind past the deadline on starved pools.
    _deadline_exceeded_at_segment_start = (
        deadline is not None and time.monotonic() > deadline
    )
    if _deadline_exceeded_at_segment_start:
        logger.warning(
            "Generation deadline exceeded at segment %d start — "
            "forcing remaining segments to fallback placement",
            seg_idx,
        )
    pier_a = ordered_seeds[seg_idx]
    pier_b = ordered_seeds[seg_idx + 1]
    interior_len = segment_lengths[seg_idx]

    pier_a_id = str(bundle.track_ids[pier_a])
    pier_b_id = str(bundle.track_ids[pier_b])

    logger.info("Building segment %d: %s -> %s (interior=%d)",
               seg_idx, pier_a_id, pier_b_id, interior_len)

    # ── Length-INDEPENDENT per-segment setup (does NOT depend on interior_len) ──
    # Far-stats (pier-pair only) and the relaxation-attempt plan depend on the
    # piers + cfg, not on the interior length, so compute them ONCE per segment.
    # Every length build of the segment reads them.
    segment_far_stats: Optional[dict[str, Optional[float]]] = None
    segment_is_far = False
    if bool(cfg.dj_bridging_enabled) and X_genre_norm is not None:
        segment_far_stats = _segment_far_stats(
            pier_a=pier_a,
            pier_b=pier_b,
            X_full_norm=X_full_norm,
            X_genre_norm=X_genre_norm,
            universe=universe,
            used_track_ids=global_used,
            bridge_floor=float(cfg.bridge_floor),
        )
        if segment_far_stats:
            sonic_sim = segment_far_stats.get("sonic_sim")
            genre_sim = segment_far_stats.get("genre_sim")
            scarcity = segment_far_stats.get("connector_scarcity")
            if sonic_sim is not None and (1.0 - float(sonic_sim)) > float(cfg.dj_far_threshold_sonic):
                segment_is_far = True
            if genre_sim is not None and (1.0 - float(genre_sim)) > float(cfg.dj_far_threshold_genre):
                segment_is_far = True
            if scarcity is not None and float(scarcity) < float(cfg.dj_far_threshold_connector_scarcity):
                segment_is_far = True

    _steering_source = str(getattr(cfg, "genre_steering_source", "taxonomy"))
    segment_allow_detours = bool(cfg.dj_allow_detours_when_far) and segment_is_far
    relaxation_enabled = (
        bool(cfg.dj_bridging_enabled)
        and bool(cfg.dj_relaxation_enabled)
        and str(cfg.dj_route_shape or "linear").strip().lower() == "ladder"
    )

    return SegmentSpec(
        index=seg_idx,
        pier_a=pier_a,
        pier_b=pier_b,
        pier_a_id=pier_a_id,
        pier_b_id=pier_b_id,
        nominal_length=interior_len,
        deadline_passed=_deadline_exceeded_at_segment_start,
        allow_detours=segment_allow_detours,
        relaxation_enabled=relaxation_enabled,
        steering_source=_steering_source,
    )
