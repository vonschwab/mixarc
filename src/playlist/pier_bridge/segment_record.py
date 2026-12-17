"""The recording and the commit of a finished pier-bridge segment.

``add_penalty_totals`` adds the accepted attempt's soft-penalty counters to the run totals.
``record_segment`` scores the finished segment, appends its diagnostics entry and logs how the
attempt got there (waypoint influence, edge provenance, ladder route, top candidates); it hands
the assembled ``[pier_a, interior..., pier_b]`` list on in ``build.full_segment``.
``commit_segment`` marks the segment's tracks as used, appends the segment to the run's segments
and works out the artists the next segment must keep its distance from.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from src.playlist.artist_identity_resolver import resolve_canonical_artist_keys
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import (
    BuildContext,
    SegmentBuild,
    SegmentSpec,
    logger,
)
from src.playlist.pier_bridge.config import PierBridgeConfig, SegmentDiagnostics, _compute_transition_score
from src.playlist.pier_bridge.segment_tail import _compute_edge_scores
from src.string_utils import sanitize_for_logging


def add_penalty_totals(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Add the segment's soft-penalty counters to the run totals and log them at DEBUG."""
    cfg = ctx.cfg
    state = ctx.state
    seg_idx = segment.index
    soft_genre_penalty_hits_segment = build.soft_genre_penalty_hits
    soft_genre_penalty_edges_scored_segment = build.soft_genre_penalty_edges_scored
    local_sonic_stats_segment = build.local_sonic_stats

    state.soft_genre_penalty_hits_total += int(soft_genre_penalty_hits_segment)
    state.soft_genre_penalty_edges_scored_total += int(soft_genre_penalty_edges_scored_segment)
    state.local_sonic_penalty_hits_total += int(local_sonic_stats_segment.get("local_sonic_penalty_hits", 0))
    state.local_sonic_edges_scored_total += int(local_sonic_stats_segment.get("local_sonic_edges_scored", 0))
    state.local_sonic_gate_rejected_total += int(local_sonic_stats_segment.get("local_sonic_gate_rejected", 0))
    state.local_sonic_penalty_total += float(local_sonic_stats_segment.get("local_sonic_penalty_total", 0.0))
    if cfg.genre_penalty_strength > 0 and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Segment %d: soft_genre_penalty_hits=%d edges_scored=%d threshold=%.2f strength=%.2f",
            seg_idx,
            int(soft_genre_penalty_hits_segment),
            int(soft_genre_penalty_edges_scored_segment),
            float(cfg.genre_penalty_threshold),
            float(cfg.genre_penalty_strength),
        )
    if (
        (cfg.local_sonic_edge_penalty_enabled and cfg.local_sonic_edge_penalty_strength > 0)
        or cfg.local_sonic_edge_floor is not None
    ) and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Segment %d: local_sonic_penalty_hits=%d edges_scored=%d gate_rejected=%d threshold=%.2f strength=%.2f floor=%s",
            seg_idx,
            int(local_sonic_stats_segment.get("local_sonic_penalty_hits", 0)),
            int(local_sonic_stats_segment.get("local_sonic_edges_scored", 0)),
            int(local_sonic_stats_segment.get("local_sonic_gate_rejected", 0)),
            float(cfg.local_sonic_edge_penalty_threshold),
            float(cfg.local_sonic_edge_penalty_strength),
            (
                f"{float(cfg.local_sonic_edge_floor):.2f}"
                if cfg.local_sonic_edge_floor is not None
                else "None"
            ),
        )


def _log_waypoint_stats(cfg: PierBridgeConfig, interior_len: int, last_waypoint_stats: Dict[str, Any]) -> None:
    """Log the waypoint influence of the accepted attempt (with the opt-in rank-impact diagnostics)."""
    # Log waypoint influence stats (Phase 2 diagnostics)
    if last_waypoint_stats.get("waypoint_enabled"):
        logger.info(
            "  Waypoint stats: enabled=True mean_sim=%.3f p50=%.3f p90=%.3f delta_applied=%d/%d mean_delta=%.4f",
            float(last_waypoint_stats.get("mean_waypoint_sim", 0.0)),
            float(last_waypoint_stats.get("p50_waypoint_sim", 0.0)),
            float(last_waypoint_stats.get("p90_waypoint_sim", 0.0)),
            int(last_waypoint_stats.get("waypoint_delta_applied_count", 0)),
            interior_len,
            float(last_waypoint_stats.get("mean_waypoint_delta", 0.0)),
        )

        # Log rank impact metrics (TASK B: opt-in diagnostic)
        rank_impact_results = last_waypoint_stats.get("rank_impact_results", [])
        if rank_impact_results:
            sampled_steps_count = len(rank_impact_results)
            winner_changed_count = sum(1 for r in rank_impact_results if r.get("winner_changed"))
            mean_reordered = float(np.mean([r.get("topK_reordered_count", 0) for r in rank_impact_results]))
            mean_topK = float(np.mean([r.get("topK", 10) for r in rank_impact_results]))
            mean_rank_delta = float(np.mean([r.get("mean_abs_rank_delta", 0.0) for r in rank_impact_results]))

            logger.info(
                "  Waypoint rank impact: sampled_steps=%d winner_changed=%d/%d topK_reordered=%.1f/%.0f mean_rank_delta=%.1f",
                sampled_steps_count,
                winner_changed_count,
                sampled_steps_count,
                mean_reordered,
                mean_topK,
                mean_rank_delta,
            )

            # Task E: Saturation diagnostics
            mean_sim0 = float(np.mean([r.get("waypoint_sim0", 0.0) for r in rank_impact_results]))
            mean_delta_mean = float(np.mean([r.get("waypoint_delta_mean", 0.0) for r in rank_impact_results]))
            mean_delta_p50 = float(np.mean([r.get("waypoint_delta_p50", 0.0) for r in rank_impact_results]))
            mean_delta_p90 = float(np.mean([r.get("waypoint_delta_p90", 0.0) for r in rank_impact_results]))
            mean_frac_near_cap = float(np.mean([r.get("waypoint_frac_near_cap", 0.0) for r in rank_impact_results]))
            mean_frac_at_cap = float(np.mean([r.get("waypoint_frac_at_cap", 0.0) for r in rank_impact_results]))

            logger.info(
                "  Waypoint saturation: sim0=%.3f delta(mean=%.4f p50=%.4f p90=%.4f) near_cap=%.1f%% at_cap=%.1f%%",
                mean_sim0,
                mean_delta_mean,
                mean_delta_p50,
                mean_delta_p90,
                100.0 * mean_frac_near_cap,
                100.0 * mean_frac_at_cap,
            )

            # Phase 2: Coverage bonus impact (compare base+waypoint vs full)
            if bool(cfg.dj_genre_use_coverage):
                coverage_winner_changed_count = 0
                coverage_mean_bonus = []
                for r in rank_impact_results:
                    top10_table = r.get("top10_table", [])
                    if top10_table:
                        # Find winner by base+waypoint score (before coverage)
                        base_waypoint_scores = [(entry["cand_idx"], entry["base_score"] + entry["waypoint_delta"])
                                                 for entry in top10_table]
                        base_waypoint_winner = max(base_waypoint_scores, key=lambda x: x[1])[0]
                        # Find winner by full score (after coverage)
                        full_winner = top10_table[0]["cand_idx"]  # Already sorted by base_rank
                        # Actually need to re-sort by full_score to get true full_winner
                        full_scores = [(entry["cand_idx"], entry["full_score"]) for entry in top10_table]
                        full_winner = max(full_scores, key=lambda x: x[1])[0]

                        if base_waypoint_winner != full_winner:
                            coverage_winner_changed_count += 1

                        # Collect mean coverage bonus for this step
                        coverage_bonuses = [entry["coverage_bonus"] for entry in top10_table]
                        coverage_mean_bonus.append(float(np.mean(coverage_bonuses)))

                if coverage_mean_bonus:
                    logger.info(
                        "  Coverage bonus impact: winner_changed=%d/%d mean_bonus=%.4f",
                        coverage_winner_changed_count,
                        sampled_steps_count,
                        float(np.mean(coverage_mean_bonus)),
                    )


def _log_edge_provenance(last_pool_diag: Dict[str, Any]) -> None:
    """Log which pool sources the chosen edges came from."""
    # Log chosen edge provenance (dj_union) - TASK A: renamed from "Pool sources"
    if last_pool_diag:
        if "chosen_from_local_count" in last_pool_diag or "dj_pool_strategy" in last_pool_diag:
            # Legacy exclusive counts (priority-based)
            logger.info(
                "  Chosen edge provenance (exclusive): strategy=%s local=%d toward=%d genre=%d baseline_only=%d",
                str(last_pool_diag.get("dj_pool_strategy", last_pool_diag.get("pool_strategy", "unknown"))),
                int(last_pool_diag.get("chosen_from_local_count", 0)),
                int(last_pool_diag.get("chosen_from_toward_count", 0)),
                int(last_pool_diag.get("chosen_from_genre_count", 0)),
                int(last_pool_diag.get("chosen_from_baseline_only_count", 0)),
            )
            # Phase 3: Membership-based counts (all overlaps)
            if "local_only" in last_pool_diag:
                logger.info(
                    "  Provenance memberships (Phase3): local_only=%d toward_only=%d genre_only=%d " +
                    "local+toward=%d local+genre=%d toward+genre=%d local+toward+genre=%d baseline_only=%d",
                    int(last_pool_diag.get("local_only", 0)),
                    int(last_pool_diag.get("toward_only", 0)),
                    int(last_pool_diag.get("genre_only", 0)),
                    int(last_pool_diag.get("local+toward", 0)),
                    int(last_pool_diag.get("local+genre", 0)),
                    int(last_pool_diag.get("toward+genre", 0)),
                    int(last_pool_diag.get("local+toward+genre", 0)),
                    int(last_pool_diag.get("baseline_only", 0)),
                )


def _check_provenance_invariants(
    last_pool_diag: Dict[str, Any], pool_size_initial: int, pool_size_final: int, interior_len: int
) -> None:
    """Warn when the pool sizes or the provenance counts of the attempt do not add up."""
    # TASK A: Invariant checks (log WARNINGs for inconsistencies)
    if pool_size_final > 0 and pool_size_initial == 0:
        logger.warning(
            "  WARNING: pool_before_gating=0 but pool_after_gating=%d (possible missing instrumentation)",
            pool_size_final
        )

    if last_pool_diag and "chosen_from_local_count" in last_pool_diag:
        chosen_sum = (
            int(last_pool_diag.get("chosen_from_local_count", 0)) +
            int(last_pool_diag.get("chosen_from_toward_count", 0)) +
            int(last_pool_diag.get("chosen_from_genre_count", 0)) +
            int(last_pool_diag.get("chosen_from_baseline_only_count", 0))
        )
        if chosen_sum != interior_len:
            logger.warning(
                "  WARNING: chosen_from_* sum (%d) != interior_length (%d) (possible provenance tracking gap)",
                chosen_sum,
                interior_len
            )


def _log_ladder_route(segment_ladder_diag: Dict[str, Any]) -> None:
    """Log the ladder waypoint labels of the route plan."""
    # Log ladder waypoint labels (route planning)
    if segment_ladder_diag and segment_ladder_diag.get("ladder_waypoint_count", 0) > 0:
        labels = segment_ladder_diag.get("ladder_waypoint_labels", [])
        mode = segment_ladder_diag.get("ladder_waypoint_vector_mode", "onehot")
        logger.info(
            "  Ladder route: shape=%s mode=%s waypoints=%d labels=%s",
            str(segment_ladder_diag.get("route_shape", "linear")),
            mode,
            int(segment_ladder_diag.get("ladder_waypoint_count", 0)),
            ", ".join(labels[:6]) if labels else "none",
        )


def _log_top_candidates(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Log the ten best-scored candidates of the segment's pool (DEBUG only)."""
    request = ctx.request
    bundle = request.bundle
    internal_connector_indices = request.internal_connector_indices
    cfg = ctx.cfg
    X_full_norm = ctx.spaces.X_full_norm
    X_full_tr_norm = ctx.spaces.X_full_tr_norm
    X_start_tr_norm = ctx.spaces.X_start_tr_norm
    X_mid_tr_norm = ctx.spaces.X_mid_tr_norm
    X_end_tr_norm = ctx.spaces.X_end_tr_norm
    seg_idx = segment.index
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    last_segment_candidates = build.candidates

    # DEBUG top candidates for this segment
    if logger.isEnabledFor(logging.DEBUG):
        scores_dbg = []
        sim_to_a = np.dot(X_full_norm, X_full_norm[pier_a])
        sim_to_b = np.dot(X_full_norm, X_full_norm[pier_b])
        for cand in last_segment_candidates[: min(200, len(last_segment_candidates))]:
            sim_a = float(sim_to_a[cand])
            sim_b = float(sim_to_b[cand])
            denom = sim_a + sim_b
            hmean = 0.0 if denom <= 1e-9 else (2 * sim_a * sim_b) / denom
            trans = _compute_transition_score(
                cand,
                pier_b,
                X_full_tr_norm,
                X_start_tr_norm,
                X_mid_tr_norm,
                X_end_tr_norm,
                cfg,
            )
            final_score = cfg.weight_bridge * hmean + cfg.weight_transition * trans
            scores_dbg.append((final_score, sim_a, sim_b, hmean, trans, cand))
        scores_dbg = sorted(scores_dbg, key=lambda t: t[0], reverse=True)[:10]
        dbg_rows = []
        for final_score, sim_a, sim_b, hmean, trans, cand in scores_dbg:
            keys = identity_keys_for_index(bundle, int(cand))
            artist = (
                str(bundle.track_artists[cand])
                if bundle.track_artists is not None
                else (str(bundle.artist_keys[cand]) if bundle.artist_keys is not None else "")
            )
            title = str(bundle.track_titles[cand]) if bundle.track_titles is not None else ""
            dbg_rows.append({
                "track_id": str(bundle.track_ids[cand]),
                "artist": sanitize_for_logging(artist),
                "title": sanitize_for_logging(title),
                "artist_key": keys.artist_key,
                "title_key": keys.title_key,
                "simA": round(sim_a, 3),
                "simB": round(sim_b, 3),
                "hmean": round(hmean, 3),
                "transition": round(trans, 3),
                "final": round(final_score, 3),
                "internal": bool(internal_connector_indices and cand in internal_connector_indices),
            })
        logger.debug("Segment %d top candidates: %s", seg_idx, dbg_rows)


def record_segment(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Score the finished segment, append its diagnostics entry and log how the attempt got there."""
    request = ctx.request
    bundle = request.bundle
    cfg = ctx.cfg
    state = ctx.state
    diagnostics = state.diagnostics
    segment_bridge_floors_used = state.bridge_floors_used
    segment_backoff_attempts_used = state.backoff_attempts_used
    X_full_tr_norm = ctx.spaces.X_full_tr_norm
    X_start_tr_norm = ctx.spaces.X_start_tr_norm
    X_mid_tr_norm = ctx.spaces.X_mid_tr_norm
    X_end_tr_norm = ctx.spaces.X_end_tr_norm
    transition_metric_context = ctx.spaces.metric_context
    seg_idx = segment.index
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    pier_a_id = segment.pier_a_id
    pier_b_id = segment.pier_b_id
    interior_len = build.interior_len
    segment_path = build.path
    chosen_bridge_floor = build.bridge_floor
    backoff_used_count = build.backoff_used_count
    widened_search_used = build.widened_search_used
    expansions = build.expansions
    pool_size_initial = build.pool_size_initial
    pool_size_final = build.pool_size_final
    beam_width_used = build.beam_width_used
    last_waypoint_stats = build.waypoint_stats
    last_pool_diag = build.pool_diag
    segment_ladder_diag = build.ladder_diag
    segment_relaxation_attempts = build.relaxation_attempts
    relaxation_success_attempt = build.relaxation_success_attempt
    micro_pier_diag = build.micro_pier_diag

    # Compute edge scores for diagnostics
    full_segment = [pier_a] + segment_path + [pier_b]
    build.full_segment = full_segment
    worst_edge, mean_edge = _compute_edge_scores(
        full_segment,
        X_full_tr_norm,
        X_start_tr_norm,
        X_mid_tr_norm,
        X_end_tr_norm,
        cfg,
        metric_context=transition_metric_context,
    )
    micro_pier_used = "micro_pier_index" in micro_pier_diag
    micro_pier_track_id = None
    if micro_pier_used:
        try:
            micro_pier_track_id = str(
                bundle.track_ids[int(micro_pier_diag["micro_pier_index"])]
            )
        except Exception:
            micro_pier_track_id = str(micro_pier_diag.get("micro_pier_index"))

    # Record diagnostics
    diagnostics.append(SegmentDiagnostics(
        pier_a_id=pier_a_id,
        pier_b_id=pier_b_id,
        target_length=interior_len,
        actual_length=len(segment_path),
        pool_size_initial=pool_size_initial,
        pool_size_final=pool_size_final,
        expansions=expansions,
        beam_width_used=beam_width_used,
        worst_edge_score=worst_edge,
        mean_edge_score=mean_edge,
        success=segment_path is not None and len(segment_path) == interior_len,
        bridge_floor_used=float(chosen_bridge_floor),
        backoff_attempts_used=int(backoff_used_count),
        widened_search=bool(widened_search_used),
        route_shape=str(segment_ladder_diag.get("route_shape", str(cfg.dj_route_shape or "linear"))),
        ladder_waypoint_labels=list(segment_ladder_diag.get("ladder_waypoint_labels", [])),
        ladder_waypoint_count=int(segment_ladder_diag.get("ladder_waypoint_count", 0)),
        ladder_waypoint_vector_mode=str(segment_ladder_diag.get("ladder_waypoint_vector_mode", "onehot")),
        ladder_waypoint_vector_stats=list(segment_ladder_diag.get("ladder_waypoint_vector_stats", [])),
        relaxation_attempts=list(segment_relaxation_attempts),
        relaxation_success_attempt=relaxation_success_attempt,
        micro_pier_used=bool(micro_pier_used),
        micro_pier_track_id=micro_pier_track_id,
        micro_pier_metric_value=(
            float(micro_pier_diag.get("micro_pier_metric_value"))
            if micro_pier_diag.get("micro_pier_metric_value") is not None
            else None
        ),
        micro_pier_left_success=micro_pier_diag.get("left_success"),
        micro_pier_right_success=micro_pier_diag.get("right_success"),
        waypoint_enabled=bool(last_waypoint_stats.get("waypoint_enabled", False)),
        mean_waypoint_sim=last_waypoint_stats.get("mean_waypoint_sim"),
        p50_waypoint_sim=last_waypoint_stats.get("p50_waypoint_sim"),
        p90_waypoint_sim=last_waypoint_stats.get("p90_waypoint_sim"),
        min_waypoint_sim=last_waypoint_stats.get("min_waypoint_sim"),
        max_waypoint_sim=last_waypoint_stats.get("max_waypoint_sim"),
        waypoint_delta_applied_count=int(last_waypoint_stats.get("waypoint_delta_applied_count", 0)),
        mean_waypoint_delta=last_waypoint_stats.get("mean_waypoint_delta"),
    ))
    segment_bridge_floors_used.append(float(chosen_bridge_floor))
    segment_backoff_attempts_used.append(int(backoff_used_count))
    logger.info(
        "Segment %d: %s -> %s bridge_floor=%.2f pool_before=%d pool_after=%d",
        seg_idx, pier_a_id, pier_b_id, float(chosen_bridge_floor), pool_size_initial, pool_size_final,
    )
    _log_waypoint_stats(cfg, interior_len, last_waypoint_stats)
    _log_edge_provenance(last_pool_diag)
    _check_provenance_invariants(last_pool_diag, pool_size_initial, pool_size_final, interior_len)
    _log_ladder_route(segment_ladder_diag)
    _log_top_candidates(ctx, segment, build)


def commit_segment(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Mark the segment's tracks as used, keep the segment, and set the next segment's boundary artists."""
    request = ctx.request
    bundle = request.bundle
    artist_identity_cfg = request.artist_identity_cfg
    state = ctx.state
    artists = ctx.artists
    global_used = state.used_tracks
    used_track_keys = state.used_track_keys
    all_segments = state.segments
    segment_path = build.path
    full_segment = build.full_segment
    segment_edge_components = build.edge_components

    # Commit segment path to used set
    for idx in segment_path:
        global_used.add(idx)
        try:
            used_track_keys.add(identity_keys_for_index(bundle, int(idx)).track_key)
        except Exception:
            pass
        artists.ledger.add(artists.identity_keys(int(idx)))

    all_segments.append(full_segment)
    state.beam_components.extend(segment_edge_components)

    # Update boundary context for next segment (cross-segment min_gap enforcement)
    # Build the concatenated result so far to extract recent artists
    current_concat: List[int] = []
    for concat_seg_idx, concat_seg in enumerate(all_segments):
        if concat_seg_idx == 0:
            current_concat.extend(concat_seg)
        else:
            current_concat.extend(concat_seg[1:])  # Drop duplicate pier

    # Extract artist keys from the last min_gap_window positions
    # If artist_identity_cfg is enabled, resolve to identity keys (collapsing ensemble variants)
    state.recent_boundary_artists = []
    start_pos = max(0, len(current_concat) - artists.min_gap_window)
    use_identity = artist_identity_cfg is not None and artist_identity_cfg.enabled

    for pos in range(start_pos, len(current_concat)):
        try:
            if use_identity:
                # Identity mode: use raw artist string to preserve collaborations
                artist_str = ""
                if bundle is not None and bundle.track_artists is not None:
                    try:
                        artist_str = str(bundle.track_artists[int(current_concat[pos])] or "")
                    except Exception:
                        pass
                if artist_str:
                    identity_keys_set = resolve_canonical_artist_keys(artist_str, artist_identity_cfg)
                    # Add ALL identity keys to boundary tracking
                    for identity_key in identity_keys_set:
                        state.recent_boundary_artists.append(identity_key)
            else:
                # Legacy mode: single artist_key
                artist_key = identity_keys_for_index(bundle, int(current_concat[pos])).artist_key
                if artist_key:
                    state.recent_boundary_artists.append(str(artist_key))
        except Exception:
            continue
