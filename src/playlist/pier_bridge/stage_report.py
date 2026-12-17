"""The result report of a pier-bridge build: edge scores, seed positions, counts, locks and stats.

``build_result`` takes the repaired ``FinalPlaylist`` and turns it into the ``PierBridgeResult``:
the track ids, the per-edge transition scores, the realized seed positions, the artist counts,
the BPM summary, the seed-lock check and the stats dictionary (with an echo of the config).
It logs the length note, the seed-count check and the completion line, and appends a lock
notice to the plan's list when a lock was not honored.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import BuildContext, FinalPlaylist, logger
from src.playlist.pier_bridge.config import PierBridgeConfig, PierBridgeResult
from src.playlist.pier_bridge.seed_locks import violated_locks
from src.playlist.pier_bridge.stage_seed_plan import seed_label
from src.playlist.run_audit import InfeasibleHandlingConfig
from src.playlist.transition_metrics import score_transition_edge


def _length_note(ctx: BuildContext, final_track_ids: List[str]) -> None:
    """Note a playlist whose length is not the requested one (a warning unless variable bridges are on)."""
    cfg = ctx.cfg
    total_tracks = ctx.request.total_tracks

    # Soft length check: variable-bridge mode intentionally produces totals in a band
    # [N-m, N+m], so an exact-N guarantee is no longer enforced here.  A mismatch on
    # the default (feature-off) path is unexpected and worth a warning, but generation
    # proceeds with whatever length was produced.
    if len(final_track_ids) != total_tracks:
        log_length = logger.info if cfg.variable_bridge_length else logger.warning
        log_length(
            "Pier-bridge length mismatch: generated %d tracks but expected %d "
            "(variable_bridge_length=%s). Proceeding with actual length.",
            len(final_track_ids),
            total_tracks,
            getattr(cfg, "variable_bridge_length", False),
        )


def _edge_scores(ctx: BuildContext, final_indices: List[int]) -> Tuple[List[dict[str, Any]], List[float]]:
    """The per-edge transition scores of the playlist, and the bare T values."""
    bundle = ctx.request.bundle
    perceptual_bpm = ctx.request.perceptual_bpm
    cfg = ctx.cfg
    transition_metric_context = ctx.spaces.metric_context

    # Compute per-edge transition scores for reporting (matches builder scoring)
    edge_scores: list[dict[str, Any]] = []
    transition_vals: list[float] = []
    for i in range(1, len(final_indices)):
        prev_idx = final_indices[i - 1]
        cur_idx = final_indices[i]
        edge = score_transition_edge(transition_metric_context, prev_idx, cur_idx)
        edge["floor"] = float(cfg.transition_floor)
        t_val = float(edge.get("T"))
        transition_vals.append(float(t_val))
        # BPM columns (diagnostic only)
        bpm_a: Optional[float] = None
        bpm_b: Optional[float] = None
        bpm_log_dist: Optional[float] = None
        if perceptual_bpm is not None:
            _ba = perceptual_bpm[prev_idx]
            _bb = perceptual_bpm[cur_idx]
            if not np.isnan(_ba):
                bpm_a = float(_ba)
            if not np.isnan(_bb):
                bpm_b = float(_bb)
            if bpm_a is not None and bpm_b is not None:
                from src.playlist.bpm_axis import bpm_log_distance
                bpm_log_dist = float(bpm_log_distance(bpm_a, bpm_b))
        edge_scores.append(
            {
                "prev_id": str(bundle.track_ids[prev_idx]),
                "cur_id": str(bundle.track_ids[cur_idx]),
                "prev_idx": int(prev_idx),
                "cur_idx": int(cur_idx),
                **edge,
                "bpm_a": bpm_a,
                "bpm_b": bpm_b,
                "bpm_log_dist": bpm_log_dist,
            }
        )
    return edge_scores, transition_vals


def _realized_seed_positions(ctx: BuildContext, final_track_ids: List[str]) -> List[int]:
    """The positions of the seeds in the final playlist; warns when their number is not the expected one."""
    seed_id_set = ctx.seeds.id_set
    _expected_seed_pier_count = ctx.plan.expected_seed_pier_count

    # Recompute seed positions from final track IDs for diagnostic accuracy.
    # Expected count is _expected_seed_pier_count (artist piers + placed
    # anchors, excluding anchors gap-insertion legitimately dropped), not the
    # pre-drop seed_id_set/seed_indices -- see the review-fix comment at its
    # assignment in stage_seed_plan.
    seed_positions = [idx for idx, tid in enumerate(final_track_ids) if tid in seed_id_set]
    if len(seed_positions) != _expected_seed_pier_count:
        logger.warning(
            "Pier+Bridge: seed count mismatch in final result (expected %d, found %d)",
            _expected_seed_pier_count,
            len(seed_positions),
        )
    return seed_positions


def _artist_counts(ctx: BuildContext, final_indices: List[int]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Tracks per artist identity over the playlist, and the same without the seed tracks."""
    bundle = ctx.request.bundle
    seed_indices = ctx.seeds.indices

    seed_index_set = set(int(i) for i in seed_indices)
    artist_counts: Dict[str, int] = {}
    non_seed_artist_counts: Dict[str, int] = {}
    for idx in final_indices:
        artist_key = ""
        try:
            artist_key = identity_keys_for_index(bundle, int(idx)).artist_key
        except Exception:
            artist_key = ""
        if not artist_key:
            continue
        artist_counts[artist_key] = artist_counts.get(artist_key, 0) + 1
        if int(idx) not in seed_index_set:
            non_seed_artist_counts[artist_key] = non_seed_artist_counts.get(artist_key, 0) + 1
    return artist_counts, non_seed_artist_counts


def _summarize_bpm(ctx: BuildContext, final_indices: List[int]) -> Optional[dict]:
    """The perceptual-BPM summary of the playlist (logged), or None without BPM data."""
    perceptual_bpm = ctx.request.perceptual_bpm

    # BPM per-playlist summary (diagnostic)
    _bpm_summary: Optional[dict] = None
    if perceptual_bpm is not None:
        _bpms = [float(perceptual_bpm[i]) for i in final_indices if not np.isnan(perceptual_bpm[i])]
        if _bpms:
            _bpm_summary = {
                "min": float(min(_bpms)),
                "mean": float(sum(_bpms) / len(_bpms)),
                "max": float(max(_bpms)),
                "std": float(np.std(_bpms)),
                "n": len(_bpms),
                "total": len(final_indices),
            }
            logger.info(
                "BPM (perceptual): min=%.0f mean=%.0f max=%.0f std=%.0f (%d/%d tracks have data)",
                _bpm_summary["min"],
                _bpm_summary["mean"],
                _bpm_summary["max"],
                _bpm_summary["std"],
                _bpm_summary["n"],
                _bpm_summary["total"],
            )
    return _bpm_summary


def _check_seed_locks(ctx: BuildContext, final_indices: List[int]) -> None:
    """Append a listener notice (and log an error) for every seed lock the final playlist does not honor."""
    bundle = ctx.request.bundle
    _lock_slot_by_id = ctx.plan.lock_slot_by_id
    _to_order = ctx.plan.seeds_to_order
    _seed_lock_notices = ctx.plan.lock_notices

    if _lock_slot_by_id:
        # Every lock must survive tag-anchor insertion, mini-pier waypoints, the
        # variable bridge, edge repair and edge delete. A breach is a bug, not
        # user input: say so loudly rather than return a playlist that quietly
        # ignores a lock.
        _seed_ids_in_play = {str(bundle.track_ids[j]) for j in _to_order}
        _realized_seed_ids = [
            str(bundle.track_ids[i]) for i in final_indices
            if str(bundle.track_ids[i]) in _seed_ids_in_play
        ]
        _broken = violated_locks(_realized_seed_ids, _lock_slot_by_id)
        for _sid in _broken:
            _msg = (
                f"Seed lock not honored: {seed_label(bundle, _sid)} is not at its locked "
                "position in the final playlist."
            )
            logger.error("Seed locks: %s", _msg)
            _seed_lock_notices.append(_msg)


def _config_echo(cfg: PierBridgeConfig, infeasible_handling: InfeasibleHandlingConfig) -> Dict[str, Any]:
    """The configuration values echoed into the stats."""
    return {
        "transition_floor": cfg.transition_floor,
        "edge_repair_enabled": bool(cfg.edge_repair_enabled),
        "edge_repair_centered_cos_floor": float(cfg.edge_repair_centered_cos_floor),
        "edge_repair_margin": float(cfg.edge_repair_margin),
        "edge_repair_variety_guard_enabled": bool(cfg.edge_repair_variety_guard_enabled),
        "edge_repair_variety_guard_threshold": float(cfg.edge_repair_variety_guard_threshold),
        "initial_neighbors_m": cfg.initial_neighbors_m,
        "initial_beam_width": cfg.initial_beam_width,
        "eta_destination_pull": cfg.eta_destination_pull,
        "genre_tiebreak_weight": float(cfg.genre_tiebreak_weight),
        "genre_penalty_threshold": float(cfg.genre_penalty_threshold),
        "genre_penalty_strength": float(cfg.genre_penalty_strength),
        "genre_tie_break_band": (
            float(cfg.genre_tie_break_band) if cfg.genre_tie_break_band is not None else None
        ),
        "local_sonic_edge_penalty_enabled": bool(cfg.local_sonic_edge_penalty_enabled),
        "local_sonic_edge_penalty_threshold": float(cfg.local_sonic_edge_penalty_threshold),
        "local_sonic_edge_penalty_strength": float(cfg.local_sonic_edge_penalty_strength),
        "local_sonic_edge_floor": (
            float(cfg.local_sonic_edge_floor)
            if cfg.local_sonic_edge_floor is not None
            else None
        ),
        "bridge_floor": float(cfg.bridge_floor),
        "max_non_seed_tracks_per_artist": cfg.max_non_seed_tracks_per_artist,
        "infeasible_handling_enabled": bool(infeasible_handling and infeasible_handling.enabled),
        "experiment_bridge_scoring": {
            "enabled": bool(cfg.experiment_bridge_scoring_enabled),
            "min_weight": float(cfg.experiment_bridge_min_weight),
            "balance_weight": float(cfg.experiment_bridge_balance_weight),
        },
        "dj_bridging": {
            "enabled": bool(cfg.dj_bridging_enabled),
            "seed_ordering": str(cfg.dj_seed_ordering),
            "anchors_must_include_all": bool(cfg.dj_anchors_must_include_all),
            "route_shape": str(cfg.dj_route_shape),
            "waypoint_weight": float(cfg.dj_waypoint_weight),
            "waypoint_floor": float(cfg.dj_waypoint_floor),
            "waypoint_penalty": float(cfg.dj_waypoint_penalty),
            "waypoint_tie_break_band": (
                float(cfg.dj_waypoint_tie_break_band) if cfg.dj_waypoint_tie_break_band is not None else None
            ),
            "waypoint_cap": float(cfg.dj_waypoint_cap),
            "seed_ordering_weights": {
                "sonic": float(cfg.dj_seed_ordering_weight_sonic),
                "genre": float(cfg.dj_seed_ordering_weight_genre),
                "bridge": float(cfg.dj_seed_ordering_weight_bridge),
            },
            "pooling_strategy": str(cfg.dj_pooling_strategy),
            "pooling_k_local": int(cfg.dj_pooling_k_local),
            "pooling_k_toward": int(cfg.dj_pooling_k_toward),
            "pooling_k_genre": int(cfg.dj_pooling_k_genre),
            "pooling_k_union_max": int(cfg.dj_pooling_k_union_max),
            "pooling_step_stride": int(cfg.dj_pooling_step_stride),
            "pooling_cache_enabled": bool(cfg.dj_pooling_cache_enabled),
            "pooling_debug_compare_baseline": bool(
                cfg.dj_pooling_debug_compare_baseline
            ),
            "allow_detours_when_far": bool(cfg.dj_allow_detours_when_far),
            "far_thresholds": {
                "sonic": float(cfg.dj_far_threshold_sonic),
                "genre": float(cfg.dj_far_threshold_genre),
                "connector_scarcity": float(cfg.dj_far_threshold_connector_scarcity),
            },
            "connector_bias": {
                "enabled": bool(cfg.dj_connector_bias_enabled),
                "max_per_segment_linear": int(cfg.dj_connector_max_per_segment_linear),
                "max_per_segment_adventurous": int(cfg.dj_connector_max_per_segment_adventurous),
            },
            "ladder": {
                "top_labels": int(cfg.dj_ladder_top_labels),
                "min_label_weight": float(cfg.dj_ladder_min_label_weight),
                "min_similarity": float(cfg.dj_ladder_min_similarity),
                "max_steps": int(cfg.dj_ladder_max_steps),
                "use_smoothed_waypoint_vectors": bool(
                    cfg.dj_ladder_use_smoothed_waypoint_vectors
                ),
                "smooth_top_k": int(cfg.dj_ladder_smooth_top_k),
                "smooth_min_sim": float(cfg.dj_ladder_smooth_min_sim),
            },
            "waypoint_fallback_k": int(cfg.dj_waypoint_fallback_k),
            "micro_piers": {
                "enabled": bool(cfg.dj_micro_piers_enabled),
                "max": int(cfg.dj_micro_piers_max),
                "topk": int(cfg.dj_micro_piers_topk),
                "candidate_source": str(cfg.dj_micro_piers_candidate_source),
                "selection_metric": str(cfg.dj_micro_piers_selection_metric),
            },
            "relaxation": {
                "enabled": bool(cfg.dj_relaxation_enabled),
                "max_attempts": int(cfg.dj_relaxation_max_attempts),
                "emit_warnings": bool(cfg.dj_relaxation_emit_warnings),
                "allow_floor_relaxation": bool(cfg.dj_relaxation_allow_floor_relaxation),
            },
        },
        "progress_arc": {
            "enabled": bool(cfg.progress_arc_enabled),
            "weight": float(cfg.progress_arc_weight),
            "shape": str(cfg.progress_arc_shape),
            "tolerance": float(cfg.progress_arc_tolerance),
            "loss": str(cfg.progress_arc_loss),
            "huber_delta": float(cfg.progress_arc_huber_delta),
            "max_step": (float(cfg.progress_arc_max_step) if cfg.progress_arc_max_step is not None else None),
            "max_step_mode": str(cfg.progress_arc_max_step_mode),
            "max_step_penalty": float(cfg.progress_arc_max_step_penalty),
            "autoscale": {
                "enabled": bool(cfg.progress_arc_autoscale_enabled),
                "min_distance": float(cfg.progress_arc_autoscale_min_distance),
                "distance_scale": float(cfg.progress_arc_autoscale_distance_scale),
                "per_step_scale": bool(cfg.progress_arc_autoscale_per_step_scale),
            },
        },
    }


def _stats(
    ctx: BuildContext,
    final: FinalPlaylist,
    edge_scores: List[dict[str, Any]],
    transition_vals: List[float],
    artist_counts: Dict[str, int],
    non_seed_artist_counts: Dict[str, int],
    _bpm_summary: Optional[dict],
) -> Dict[str, Any]:
    """The stats dictionary of the result."""
    cfg = ctx.cfg
    state = ctx.state
    total_tracks = ctx.request.total_tracks
    infeasible_handling = ctx.request.infeasible_handling
    is_single_seed_arc = ctx.plan.is_single_seed_arc
    _seed_lock_notices = ctx.plan.lock_notices
    universe = ctx.tracks.universe
    corridor_universe = ctx.tracks.corridor
    pooling_mode = ctx.tracks.pooling_mode
    warnings = state.warnings
    final_indices = final.indices
    edge_repair_swap_log = final.repair_log
    edge_delete_log = final.delete_log
    corridor_segments_diag = state.corridor_diags
    all_segments = state.segments
    diagnostics = state.diagnostics
    segment_bridge_floors_used = state.bridge_floors_used
    segment_backoff_attempts_used = state.backoff_attempts_used
    actual_num_seeds = ctx.plan.expected_seed_pier_count

    stats = {
        "num_seeds": actual_num_seeds,
        "single_seed_arc": is_single_seed_arc,
        "target_tracks": total_tracks,
        "actual_tracks": len(final_indices),
        "artist_counts": artist_counts,
        "non_seed_artist_counts": non_seed_artist_counts,
        "max_non_seed_tracks_per_artist": cfg.max_non_seed_tracks_per_artist,
        "universe_size": len(universe),
        # Phase 1 Task 3 corridor pooling diagnostics (empty/None on the legacy
        # path -- see PierBridgeConfig.pooling). Summary stats ONLY, never
        # member-index lists (worker NDJSON line-size trap).
        "pooling_strategy": pooling_mode,
        "corridor_segments": list(corridor_segments_diag),
        "corridor_universe_size": (
            int(len(corridor_universe.indices)) if corridor_universe is not None else None
        ),
        "segments_built": len(all_segments),
        "segments_successful": sum(1 for d in diagnostics if d.success),
        "total_expansions": sum(d.expansions for d in diagnostics),
        "edge_scores": edge_scores,
        "bpm_summary": _bpm_summary,
        "min_transition": float(np.min(transition_vals)) if transition_vals else None,
        "mean_transition": float(np.mean(transition_vals)) if transition_vals else None,
        "transition_centered": bool(cfg.center_transitions),
        "soft_genre_penalty_hits": int(state.soft_genre_penalty_hits_total),
        "soft_genre_penalty_edges_scored": int(state.soft_genre_penalty_edges_scored_total),
        "local_sonic_penalty_hits": int(state.local_sonic_penalty_hits_total),
        "local_sonic_edges_scored": int(state.local_sonic_edges_scored_total),
        "local_sonic_gate_rejected": int(state.local_sonic_gate_rejected_total),
        "local_sonic_penalty_total": float(state.local_sonic_penalty_total),
        "segment_bridge_floors_used": [float(x) for x in segment_bridge_floors_used],
        "segment_backoff_attempts_used": [int(x) for x in segment_backoff_attempts_used],
        "beam_edge_components": list(final.beam_components),
        "edge_repair_enabled": bool(getattr(cfg, "edge_repair_enabled", False)),
        "edge_repair_applied": bool(
            any(isinstance(entry, dict) and "new_idx" in entry for entry in edge_repair_swap_log)
        ),
        "edge_repair_swap_log": edge_repair_swap_log,
        "edge_delete_enabled": bool(getattr(cfg, "edge_delete_enabled", True)),
        "edge_delete_applied": bool(edge_delete_log),
        "edge_delete_log": edge_delete_log,
        "warnings": warnings,
        "seed_lock_notices": list(_seed_lock_notices),
        "config": _config_echo(cfg, infeasible_handling),
    }
    return stats


def build_result(ctx: BuildContext, final: FinalPlaylist) -> PierBridgeResult:
    """Turn the repaired playlist into the result: ids, edge scores, seed positions, counts, locks and stats."""
    bundle = ctx.request.bundle
    state = ctx.state
    final_indices = final.indices
    all_segments = state.segments
    diagnostics = state.diagnostics

    # Convert to track IDs
    # Cross-segment min_gap is enforced DURING generation (boundary-aware beam search),
    # not as a post-order filter.
    final_track_ids = [str(bundle.track_ids[i]) for i in final_indices]
    _length_note(ctx, final_track_ids)

    edge_scores, transition_vals = _edge_scores(ctx, final_indices)
    seed_positions = _realized_seed_positions(ctx, final_track_ids)
    artist_counts, non_seed_artist_counts = _artist_counts(ctx, final_indices)
    bpm_summary = _summarize_bpm(ctx, final_indices)
    _check_seed_locks(ctx, final_indices)
    stats = _stats(
        ctx, final, edge_scores, transition_vals, artist_counts, non_seed_artist_counts, bpm_summary
    )

    logger.info("Pier+Bridge complete: %d tracks, %d segments, %d successful",
               len(final_indices), len(all_segments),
               sum(1 for d in diagnostics if d.success))

    return PierBridgeResult(
        track_ids=final_track_ids,
        track_indices=final_indices,
        seed_positions=seed_positions,
        segment_diagnostics=diagnostics,
        stats=stats,
    )
