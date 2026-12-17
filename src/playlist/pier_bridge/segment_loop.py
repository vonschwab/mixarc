"""The segment loop of a pier-bridge build: its starting state and its time budget.

``start_run_state`` creates the accumulators the loop fills (used tracks and track
keys, segments, diagnostics, penalty totals, corridor diagnostics) and reads the
clock that anchors the relaxation budget.  It needs the request, the seeds and the
seed plan, and shares the run's ``warnings`` list with the earlier stages.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Set, Tuple

from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import (
    BuildRequest,
    ResolvedSeeds,
    RunState,
    SeedPlan,
)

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
