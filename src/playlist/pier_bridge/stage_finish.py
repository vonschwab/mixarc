"""The assembly of the finished segments into one playlist, and its two repair passes.

``assemble_and_repair`` concatenates the committed segments (dropping each later segment's
duplicated pier), then lets the edge repair swap weak edges for better connectors from the
union of the segment corridors, and finally lets the edge delete remove an interior track
whose removal strictly improves a still-broken edge.  The pier positions found while
concatenating are what both passes protect.  It hands on the indices, the pier positions,
the beam components that survive the passes and the two passes' logs.
"""

from __future__ import annotations

import time
from typing import Any, List, Tuple

from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import BuildContext, FinalPlaylist, logger
from src.playlist.pier_bridge.repair_triggers import compute_relative_trigger_floor
from src.playlist.pier_bridge.segment_tail import _compute_edge_scores
from src.playlist.spacing import make_spacing_key_getter
from src.playlist.transition_metrics import score_transition_edge


def _concatenate_segments(ctx: BuildContext) -> Tuple[List[int], List[int]]:
    """Join the committed segments: the playlist's indices and the positions of its piers."""
    is_single_seed_arc = ctx.plan.is_single_seed_arc
    ordered_seeds = ctx.plan.ordered_seeds
    all_segments = ctx.state.segments

    # Concatenate segments
    # First segment: keep full [A, ..., B]
    # Subsequent segments: drop first element (the pier) to avoid duplication
    # Single-seed arc: drop last element (the duplicated seed) to avoid repetition
    final_indices: List[int] = []
    seed_positions: List[int] = []

    if is_single_seed_arc:
        # Single-seed arc: segment is [seed, interior..., seed]
        # Output only [seed, interior...] to avoid duplicate seed at end
        segment = all_segments[0] if all_segments else [ordered_seeds[0]]
        final_indices = segment[:-1]  # Drop the trailing duplicate seed
        seed_positions = [0]  # Seed is at position 0
        logger.info("Pier+Bridge: single-seed arc output: %d tracks (seed at start, arc returns to seed-similar)", len(final_indices))
    else:
        for seg_idx, segment in enumerate(all_segments):
            if seg_idx == 0:
                final_indices.extend(segment)
                seed_positions.append(0)  # First pier
                seed_positions.append(len(final_indices) - 1)  # Second pier
            else:
                # Drop first element (the pier, already included)
                final_indices.extend(segment[1:])
                seed_positions.append(len(final_indices) - 1)  # New pier
    return final_indices, seed_positions


def _repair_edges(
    ctx: BuildContext, final_indices: List[int], seed_positions: List[int], beam_components: List[dict]
) -> Tuple[List[int], List[dict[str, Any]], List[dict]]:
    """Edge repair: the indices after it, its swap log and the beam components that survive it."""
    request = ctx.request
    bundle = request.bundle
    artist_identity_cfg = request.artist_identity_cfg
    min_gap = request.min_gap
    cfg = ctx.cfg
    seed_indices = ctx.seeds.indices
    corridor_segment_members_union = ctx.state.corridor_members_union
    replacement_penalty = ctx.tracks.replacement_penalty
    replacement_weight = ctx.tracks.replacement_weight
    X_full_tr_norm = ctx.spaces.X_full_tr_norm
    X_start_tr_norm = ctx.spaces.X_start_tr_norm
    X_mid_tr_norm = ctx.spaces.X_mid_tr_norm
    X_end_tr_norm = ctx.spaces.X_end_tr_norm
    transition_metric_context = ctx.spaces.metric_context
    allowed_set_indices = ctx.spaces.allowed_set_indices

    edge_repair_swap_log: list[dict[str, Any]] = []
    if bool(getattr(cfg, "edge_repair_enabled", False)):
        from src.playlist.repair.edge_repair import repair_playlist_edges

        disallowed_repair_artist_keys: set[str] = set()
        if bool(cfg.disallow_seed_artist_in_interiors) or bool(cfg.disallow_pier_artists_in_interiors):
            for sidx in seed_indices:
                try:
                    disallowed_repair_artist_keys.add(
                        identity_keys_for_index(bundle, int(sidx)).artist_key
                    )
                except Exception:
                    continue
        # Edge repair (Task 5 reseat, design spec §3: "candidate universe
        # becomes the segment's corridor, including widened material"):
        # repair_playlist_edges takes ONE candidate_indices for the entire
        # pass (no per-edge scoping in repair/edge_repair.py, confirmed by
        # reading its signature -- read-only, not modified by this task), so
        # the spec-sanctioned substitute for "the corridor of the segment
        # containing each repaired edge" is the UNION of every segment's
        # final corridor members (see RunState.corridor_members_union's own
        # comment).
        _repair_candidate_indices = sorted(corridor_segment_members_union)

        # Relative trigger (Phase 2 Task 2): the effective floor is
        # max(edge_repair_t_floor, playlist_mean_T - edge_repair_relative_epsilon),
        # computed ONCE over the pre-repair playlist so an edge that clears the
        # absolute floor but sits well below the playlist's own achievable
        # level is still repair-worthy (docs/corridor_baseline/
        # phase2_mechanism_probes.md -- SADE/home's 0.454 first-edge cleared
        # edge_repair_t_floor=0.3 with an unused 0.697-class connector already
        # admitted). playlist_mean_T reads the same "T" currency _needs_repair
        # compares against, via the same score_transition_edge path.
        # Intentionally non-progressive: computed once over the pre-repair
        # playlist, not recomputed after each swap inside the pass below --
        # a moving target would risk the trigger floor drifting mid-pass
        # (non-determinism) and could churn indefinitely as swaps keep
        # nudging the mean (no guaranteed termination).
        _, _er_playlist_mean_T = _compute_edge_scores(
            list(final_indices), X_full_tr_norm, X_start_tr_norm, X_mid_tr_norm,
            X_end_tr_norm, cfg, metric_context=transition_metric_context,
        )
        er_trigger = compute_relative_trigger_floor(
            base_floor=float(getattr(cfg, "edge_repair_t_floor", 0.30)),
            reference_mean=float(_er_playlist_mean_T),
            relative_epsilon=float(getattr(cfg, "edge_repair_relative_epsilon", 0.25)),
        )
        logger.debug(
            "Edge repair: trigger floor=%.3f (source=%s, base=%.2f, "
            "relative_threshold=%.3f, playlist_mean_T=%.3f)",
            er_trigger.effective_floor, er_trigger.source,
            float(getattr(cfg, "edge_repair_t_floor", 0.30)), er_trigger.relative_threshold,
            float(_er_playlist_mean_T),
        )

        repair_started_at = time.perf_counter()
        repair_result = repair_playlist_edges(
            final_indices=final_indices,
            candidate_indices=_repair_candidate_indices,
            metric_context=transition_metric_context,
            bundle=bundle,
            seed_indices=seed_indices,
            pier_positions=seed_positions,
            transition_floor=float(cfg.transition_floor),
            centered_cos_floor=float(getattr(cfg, "edge_repair_centered_cos_floor", -0.5)),
            margin=float(getattr(cfg, "edge_repair_margin", 0.05)),
            allowed_indices=allowed_set_indices,
            disallowed_artist_keys=disallowed_repair_artist_keys,
            variety_guard_enabled=bool(getattr(cfg, "edge_repair_variety_guard_enabled", False)),
            variety_guard_threshold=float(getattr(cfg, "edge_repair_variety_guard_threshold", 0.85)),
            max_non_seed_tracks_per_artist=getattr(cfg, "max_non_seed_tracks_per_artist", None),
            artist_identity_cfg=artist_identity_cfg,
            t_floor=float(er_trigger.effective_floor),
            min_gap=int(min_gap),
            trigger_floor_source=er_trigger.source,
            relative_threshold=float(er_trigger.relative_threshold),
            replacement_penalty=replacement_penalty,
            replacement_weight=replacement_weight,
        )
        logger.info("Playlist edge repair completed in %.3fs", time.perf_counter() - repair_started_at)
        edge_repair_swap_log = list(repair_result.swap_log)
        if list(repair_result.indices) != list(final_indices):
            final_indices = list(repair_result.indices)
            from src.playlist.reporter import surviving_edge_components

            beam_components = surviving_edge_components(beam_components, final_indices)
    return final_indices, edge_repair_swap_log, beam_components


def _delete_broken_edges(
    ctx: BuildContext, final_indices: List[int], seed_positions: List[int], beam_components: List[dict]
) -> Tuple[List[int], List[dict[str, Any]], List[dict]]:
    """Edge delete: the indices after it, its delete log and the beam components that survive it."""
    request = ctx.request
    bundle = request.bundle
    artist_identity_cfg = request.artist_identity_cfg
    min_gap = request.min_gap
    cfg = ctx.cfg
    seed_indices = ctx.seeds.indices
    transition_metric_context = ctx.spaces.metric_context

    # Remove-only last resort (repair-by-deletion): runs AFTER break-glass
    # repair, since repair is strictly non-destructive to length and should
    # get first shot at a broken edge. Only removes an interior track that is
    # NOT a pier/seed, and only when the deletion strictly improves on the
    # still-broken edge (never-worse). See
    # docs/superpowers/plans/2026-07-02-weak-edge-cascade-reorder.md.
    edge_delete_log: list[dict[str, Any]] = []
    if bool(getattr(cfg, "edge_delete_enabled", True)) and len(final_indices) >= 3:
        from src.playlist.repair.edge_delete import delete_broken_edges

        _edge_delete_protected = {int(final_indices[p]) for p in seed_positions}

        def _edge_delete_score(a: int, b: int) -> float:
            _edge = score_transition_edge(transition_metric_context, int(a), int(b))
            _t = _edge.get("T")
            return float(_t) if isinstance(_t, (int, float)) else 0.0

        delete_result = delete_broken_edges(
            final_indices,
            edge_score=_edge_delete_score,
            floor=float(getattr(cfg, "edge_delete_floor", 0.30)),
            protected_indices=_edge_delete_protected,
            max_deletions=int(getattr(cfg, "edge_delete_max_deletions", 4)),
            artist_keys_of=make_spacing_key_getter(bundle, artist_identity_cfg),
            gap_exempt_indices={int(s) for s in seed_indices},
            min_gap=int(min_gap),
        )
        edge_delete_log = list(delete_result.delete_log)
        if list(delete_result.indices) != list(final_indices):
            final_indices = list(delete_result.indices)
            from src.playlist.reporter import surviving_edge_components

            beam_components = surviving_edge_components(beam_components, final_indices)
    return final_indices, edge_delete_log, beam_components


def assemble_and_repair(ctx: BuildContext) -> FinalPlaylist:
    """Concatenate the segments, then run edge repair and edge delete on the result."""
    cfg = ctx.cfg
    state = ctx.state

    if bool(getattr(cfg, "tail_dp_enabled", False)):
        logger.info(
            "Tail-DP summary: applied=%d/%d segments",
            int(state.tail_dp_applied_segments),
            int(state.tail_dp_attempted_segments),
        )

    final_indices, seed_positions = _concatenate_segments(ctx)
    beam_components = state.beam_components
    final_indices, edge_repair_swap_log, beam_components = _repair_edges(
        ctx, final_indices, seed_positions, beam_components
    )
    final_indices, edge_delete_log, beam_components = _delete_broken_edges(
        ctx, final_indices, seed_positions, beam_components
    )
    return FinalPlaylist(
        indices=final_indices,
        seed_positions=seed_positions,
        beam_components=beam_components,
        repair_log=edge_repair_swap_log,
        delete_log=edge_delete_log,
    )
