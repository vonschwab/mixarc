"""
Pier + Bridge Playlist Builder
==============================

A new playlist ordering strategy where:
- Each seed track is a fixed "pier"
- Bridge segments connect consecutive piers
- No repair pass after ordering

Key features:
- Candidate pool deduped BEFORE ordering (no duplicate songs by normalized artist+title)
- Genre gating stays enabled with hard floors (no relaxation)
- Global used_track_ids prevents duplicates across segments
- One track per artist per segment enforced during beam search
- Cross-segment min_gap enforced during generation via boundary-aware constraints
- No post-order filtering or dropping (guarantees exact length)
- Single seed mode: seed acts as both start AND end pier, creating an arc structure
- Seed artist is allowed in bridges with same constraints as other artists
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
from src.features.artifacts import ArtifactBundle
from src.cancellation import raise_if_cancelled
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.spacing import make_spacing_key_getter
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.run_audit import InfeasibleHandlingConfig, RunAuditConfig, RunAuditEvent

# Tier-3.1 PR-1: 14 pure genre helpers extracted to pier_bridge/genre.py.
# Re-exported here for backward compatibility (callers + tests still import
# these names from src.playlist.pier_bridge_builder).
from src.playlist.pier_bridge.genre import (  # noqa: F401  (re-exported for tests/back-compat)
    _apply_idf_weighting,
    _compute_coverage,
    _compute_coverage_bonus,
    _compute_genre_idf as _compute_genre_idf_impl,
    _ensure_genre_similarity_overrides_loaded,
    _extract_top_genres,
    _genre_similarity_score,
    _genre_vocab_map,
    _label_to_genre_vector,
    _label_to_smoothed_vector,
    _load_genre_similarity_graph,
    _normalize_vec,
    _select_top_genre_labels,
    _shortest_genre_path,
)


# Tier-3.1 PR-2: vector math + transition scoring.
from src.playlist.pier_bridge.vec import (  # noqa: F401
    _cosine_sim,
    _l2_normalize_rows,
    _compute_transition_score as _compute_transition_score_impl,
    _compute_transition_score_raw_and_transformed as _compute_transition_score_raw_and_transformed_impl,
)

# Tier-3.1 PR-2: progress + diagnostic metrics.
from src.playlist.pier_bridge.metrics import (  # noqa: F401
    _compute_chosen_source_counts,
    _compute_pool_overlap_metrics,
    _compute_progress_tracking_metrics,
    _dist,
    _progress_arc_loss_value,
    _progress_target_curve,
    _step_fraction,
)

# Tier-3.1 PR-3: config dataclasses + resolver + back-compat wrappers.
from src.playlist.pier_bridge.config import (  # noqa: F401  (re-exported for callers + tests)
    PierBridgeConfig,
    PierBridgeResult,
    SegmentDiagnostics,
    resolve_pier_bridge_tuning,
    resolve_transition_scoring,
    _compute_genre_idf,
    _compute_transition_score,
    _compute_transition_score_raw_and_transformed,
)

# Tier-3.1 PR-4: audit summary + bridgeability scoring.
from src.playlist.pier_bridge.audit_summary import (  # noqa: F401
    _compute_bridgeability_score,
    _summarize_candidates_for_audit,
)

# Tier-3.1 PR-5: micro-pier + relaxation subsystem.
from src.playlist.pier_bridge.micro_pier import (  # noqa: F401
    _attempt_micro_pier_split,
    _build_dj_relaxation_attempts,
    _micro_pier_candidate_pool,
    _score_micro_pier_candidates,
    _select_micro_pier_candidates,
    _should_attempt_micro_pier,
)

from src.playlist.pier_bridge.seed_locks import (
    violated_locks,
)

# Tier-3.1 PR-6: seed ordering + pool prep helpers.
from src.playlist.pier_bridge.seeds import (  # noqa: F401
    _dedupe_candidate_pool,
    _order_seeds_by_bridgeability,
    _segment_far_stats,
    _select_connector_candidates,
)

# Tier-3.1 PR-7: bridge-score kernel. (_build_segment_candidate_pool_legacy
# and _build_segment_candidate_pool_scored deleted -- Phase 1 Task 8.)
from src.playlist.pier_bridge.pool import (  # noqa: F401  (re-exported for tests/back-compat)
    _compute_bridge_score,
)

# Tier-3.1 PR-8: genre waypoint target builder.
from src.playlist.pier_bridge.genre_targets import (  # noqa: F401  (re-exported for tests/back-compat)
    _build_genre_targets,
    _fallback_genre_vector,
    build_dense_genre_targets,
)

# Tier-3.1 PR-8: beam search engine + duration penalty.
from src.playlist.pier_bridge.beam import (  # noqa: F401  (re-exported for tests/back-compat)
    BeamState,
    _beam_search_segment,
)
from src.playlist.transition_metrics import score_transition_edge
from src.playlist.replacement_memory import (
    ReplacementLean,
)
from src.playlist.pier_bridge.repair_triggers import compute_relative_trigger_floor

# Phase 1 Task 3: corridor segment pooling (dev flag, default off -- see
# PierBridgeConfig.pooling). build_corridor / build_eligible_universe are pure.
from src.playlist.pier_bridge.artist_rules import (
    ArtistRules,
    _derive_seed_artist_keys,  # noqa: F401  (re-exported for tests/back-compat)
    _forward_pier_gap_block_indices,  # noqa: F401  (re-exported for tests/back-compat)
    _pier_nominal_positions,  # noqa: F401  (re-exported for tests/back-compat)
)
from src.playlist.pier_bridge.build_context import BuildContext, BuildRequest
from src.playlist.pier_bridge.segment_fallback import (
    _greedy_terminal_path,  # noqa: F401  (re-exported for tests/back-compat)
    _order_avoiding_adjacent_artist,  # noqa: F401  (re-exported for tests/back-compat)
    infeasible_result,
    note_relaxation_limits,
    place_fallback_path,
)
from src.playlist.pier_bridge.segment_length import build_segment
from src.playlist.pier_bridge.segment_loop import (
    _SEGMENT_RELAXATION_BUDGET_S,  # noqa: F401  (re-exported for tests/back-compat)
    start_run_state,
    start_segment,
)
from src.playlist.pier_bridge.segment_record import (
    add_penalty_totals,
    commit_segment,
    record_segment,
)
from src.playlist.pier_bridge.segment_tail import (
    _compute_edge_scores,  # noqa: F401  (re-exported for tests/back-compat)
    improve_segment_tail,
)
from src.playlist.pier_bridge.stage_seed_plan import plan_seeds, seed_label
from src.playlist.pier_bridge.stage_spaces import (
    _require_usable_genre_steering,  # noqa: F401  (re-exported for tests/back-compat)
    apply_pace_gate,
    build_scoring_spaces,
)
from src.playlist.pier_bridge.stage_universe import (
    _corridor_genre_relevance_floor,  # noqa: F401  (re-exported for tests/back-compat)
    build_track_universe,
    resolve_build_config,
    resolve_seeds,
)


logger = logging.getLogger(__name__)


def build_pier_bridge_playlist(
    *,
    seed_track_ids: List[str],
    total_tracks: int,
    bundle: ArtifactBundle,
    candidate_pool_indices: List[int],
    cfg: Optional[PierBridgeConfig] = None,
    X_genre_smoothed: Optional[np.ndarray] = None,
    genre_method: str = "ensemble",
    internal_connector_indices: Optional[Set[int]] = None,
    internal_connector_max_per_segment: int = 0,
    internal_connector_priority: bool = True,
    allowed_track_ids_set: Optional[set[str]] = None,
    infeasible_handling: Optional[InfeasibleHandlingConfig] = None,
    audit_config: Optional[RunAuditConfig] = None,
    audit_events: Optional[list[RunAuditEvent]] = None,
    artist_identity_cfg: Optional[ArtistIdentityConfig] = None,
    perceptual_bpm: Optional[np.ndarray] = None,
    tempo_stability_arr: Optional[np.ndarray] = None,
    onset_rate: Optional[np.ndarray] = None,
    energy_matrix: Optional[np.ndarray] = None,
    voice_prob: Optional[np.ndarray] = None,
    # Replacement memory (spec 2026-12-16, Part C): the soft lean away from tracks the
    # listener replaced by hand. Inert when None / not active.
    replacement_lean: Optional[ReplacementLean] = None,
    popularity_values: Optional[np.ndarray] = None,
    albums_by_index: Optional[Dict[int, str]] = None,
    min_gap: int = 1,
    deadline: Optional[float] = None,
    sonic_tag_affinity: Optional[np.ndarray] = None,
    sonic_tag_beam_weight: float = 0.0,
    tag_steering_worst_edge_band: float = 0.0,
    tag_steering_relax_bridge_admission: bool = False,
    on_tag_guarantee_ids: Optional[set[str]] = None,
    on_tag_segment_guarantee_max: int = 0,
    on_tag_segment_guarantee_per_artist: int = 0,
    genre_mode: Optional[str] = None,
    sonic_mode: Optional[str] = None,
    popularity_ranks: Optional[np.ndarray] = None,
    popularity_rank_cutoff: Optional[int] = None,
    # Tag-steering ANCHOR placement (spec 2026-07-27). The bundle track_ids of the
    # on-tag anchors playlist_generator injected into the pier list. EXPLICIT --
    # never derived from "artist != seed artist", because this builder is shared
    # with genre mode, whose piers are cross-artist by design. Empty/None => the
    # pier set and its ordering are byte-identical to the pre-2026-07-27 path.
    tag_anchor_track_ids: Optional[set[str]] = None,
    # Rollback lever (config: playlists.ds_pipeline.pier_bridge.
    # tag_steering_anchor_gap_insertion). False = legacy append + global re-order.
    tag_anchor_gap_insertion: bool = True,
    # Floor a placed anchor's weaker flanking edge must clear; mirrors the
    # selection-time tag_steering_anchor_min_bridge.
    tag_anchor_min_bridge: float = 0.35,
    # Tag steering: generated waypoints (mini-piers) lean toward the steered
    # tags (ranked by sonic_tag_affinity), under the unchanged waypoint
    # smoothness floor. Bridges follow the genre arc between their piers, so
    # this is the lever that nudges the bridges when the piers themselves are
    # fixed (Seed mode). A ranking, never a gate: the waypoint is picked from
    # the most tag-like FRACTION of the smooth candidates (config: playlists.
    # ds_pipeline.pier_bridge.tag_steering_waypoint_top_fraction; 1.0 = tag-blind
    # waypoints, the rollback). Inert without sonic_tag_affinity, i.e. never on
    # for an unsteered run.
    tag_steering_waypoint_top_fraction: float = 0.25,
    # Multi-artist blend (Task 9): explicit override for the interior-block
    # artist set. None (default) preserves the single-artist derivation
    # (exactly seed_indices[0]'s artist key) byte-for-byte.
    seed_artist_keys_override: Optional[Sequence[str]] = None,
    # Seed locks (seeds mode): {seed track_id: position in the final seed order},
    # 0 first / -1 last. Validated here against the resolved seeds; see
    # src/playlist/pier_bridge/seed_locks.py. None/empty => all seeds float.
    seed_locks: Optional[Mapping[str, int]] = None,
) -> PierBridgeResult:
    """
    Build playlist using pier + bridge strategy.

    Args:
        seed_track_ids: List of seed track IDs (will become piers)
        total_tracks: Target total playlist length
        bundle: Artifact bundle with sonic features
        candidate_pool_indices: Pre-filtered candidate pool indices
        cfg: Configuration (uses defaults if None)
        X_genre_smoothed: Genre vectors for gating
        genre_method: Genre similarity method
        genre_mode: The run's genre_mode axis ("off"/"strict"/"narrow"/"dynamic"/
            "discover"), CORRIDOR-POOLING ONLY (Phase 1 Task 4): keys the
            relevance-mask floor fed to build_eligible_universe (see
            ``_corridor_genre_relevance_floor`` below). Not consumed anywhere
            else in this function. Phase 1 Task 5 closed the production gap
            noted here through Task 4: ``pipeline.core.generate_playlist_ds``'s
            ``_run_pier_bridge`` closure now threads the raw genre_mode string
            (resolved via ``genre_ds_params.resolve_genre_ds_params``, which
            reads ``playlists_cfg.get("genre_mode")`` -- the same raw value
            ``mode_presets.apply_mode_presets`` consumes but never deletes)
            all the way from ``playlist_generator.py`` through
            ``ds_pipeline_runner.generate_playlist_ds`` to here. Corridor-mode
            generations now get the real slider value.
        sonic_mode: The run's sonic_mode axis ("off"/"strict"/"narrow"/
            "dynamic"/"discover"), CORRIDOR-POOLING ONLY (per-mode corridor
            width, spec section 4, pulled forward from Phase 2 by Dylan's
            2026-07-18 decision): resolves the per-segment corridor width
            percentile via ``resolve_corridor_width_percentile`` (see
            ``pier_bridge.corridor``), same seam pattern as ``genre_mode``
            above -- threaded from ``playlist_generator.py`` through
            ``genre_ds_params.resolve_genre_ds_params`` (which reads
            ``playlists_cfg.get("sonic_mode")``) and
            ``ds_pipeline_runner.generate_playlist_ds`` to here. Resolved
            ONCE, near the top of this function, into a concrete
            ``cfg.corridor_width_percentile`` float (via ``replace(cfg,
            ...)``) that every downstream corridor call site in this function
            already reads unchanged -- so this is the ONLY place sonic_mode
            is consumed. Before this task, sonic_mode was a near-dead axis
            for corridor generation (it only ever reached the largely-
            vestigial legacy candidate pool, which the corridor path ignores
            except through the disabled-by-default dj_bridging path and the
            last-resort terminal-greedy fallback).
        popularity_ranks: Optional (N,) array of per-bundle-row 0-based
            Last.fm popularity ranks, CORRIDOR-POOLING ONLY (Phase 1 Task 5
            reseat): when given together with ``popularity_rank_cutoff``,
            gates the corridor eligible universe to bangers once at universe
            build (mirrors ``candidate_pool.py``'s ``_apply_popularity_gate``,
            imported not copied). Same array core.py's ``_banger_gate_inputs``
            already resolves for the legacy pool (aligned to the full bundle,
            not just ``candidate_pool_indices``). None = gate inactive.
        popularity_rank_cutoff: 0-based rank cutoff paired with
            ``popularity_ranks`` (keep rank in ``[0, cutoff)``). None = gate
            inactive. No relax-to-fill cascade under corridor pooling -- the
            widening ladder is the sole relaxation mechanism for this path.

    Returns:
        PierBridgeResult with ordered track IDs and diagnostics
    """
    cfg = resolve_build_config(cfg, bundle, sonic_mode)
    if infeasible_handling is None:
        infeasible_handling = InfeasibleHandlingConfig()
    if audit_config is None:
        audit_config = RunAuditConfig()
    audit_enabled = bool(audit_config.enabled) and audit_events is not None
    top_k = int(audit_config.include_top_k) if audit_enabled else 0

    request = BuildRequest(
        seed_track_ids=seed_track_ids, total_tracks=total_tracks,
        seed_locks=seed_locks, seed_artist_keys_override=seed_artist_keys_override,
        bundle=bundle, candidate_pool_indices=candidate_pool_indices,
        allowed_track_ids_set=allowed_track_ids_set,
        internal_connector_indices=internal_connector_indices,
        internal_connector_max_per_segment=internal_connector_max_per_segment,
        internal_connector_priority=internal_connector_priority,
        albums_by_index=albums_by_index,
        X_genre_smoothed=X_genre_smoothed, genre_method=genre_method,
        genre_mode=genre_mode, sonic_mode=sonic_mode,
        perceptual_bpm=perceptual_bpm, tempo_stability_arr=tempo_stability_arr,
        onset_rate=onset_rate, energy_matrix=energy_matrix, voice_prob=voice_prob,
        popularity_values=popularity_values, popularity_ranks=popularity_ranks,
        popularity_rank_cutoff=popularity_rank_cutoff, replacement_lean=replacement_lean,
        sonic_tag_affinity=sonic_tag_affinity, sonic_tag_beam_weight=sonic_tag_beam_weight,
        tag_steering_worst_edge_band=tag_steering_worst_edge_band,
        tag_steering_relax_bridge_admission=tag_steering_relax_bridge_admission,
        on_tag_guarantee_ids=on_tag_guarantee_ids,
        on_tag_segment_guarantee_max=on_tag_segment_guarantee_max,
        on_tag_segment_guarantee_per_artist=on_tag_segment_guarantee_per_artist,
        tag_anchor_track_ids=tag_anchor_track_ids,
        tag_anchor_gap_insertion=tag_anchor_gap_insertion,
        tag_anchor_min_bridge=tag_anchor_min_bridge,
        tag_steering_waypoint_top_fraction=tag_steering_waypoint_top_fraction,
        min_gap=min_gap, deadline=deadline, artist_identity_cfg=artist_identity_cfg,
        infeasible_handling=infeasible_handling,
        audit_config=audit_config, audit_events=audit_events,
        audit_enabled=audit_enabled, top_k=top_k,
    )
    seeds = resolve_seeds(request)
    tracks = build_track_universe(request, cfg, seeds)
    cfg = apply_pace_gate(cfg, perceptual_bpm)
    warnings: list[dict[str, Any]] = []
    spaces = build_scoring_spaces(request, cfg, seeds, warnings)
    plan = plan_seeds(request, cfg, seeds, tracks, spaces, warnings)

    # Unpacked for the code below that has not moved yet.
    seed_indices = seeds.indices
    seed_id_set = seeds.id_set
    universe = tracks.universe
    corridor_universe = tracks.corridor
    pooling_mode = tracks.pooling_mode
    replacement_penalty = tracks.replacement_penalty
    replacement_weight = tracks.replacement_weight
    X_full_tr_norm = spaces.X_full_tr_norm
    X_start_tr_norm = spaces.X_start_tr_norm
    X_mid_tr_norm = spaces.X_mid_tr_norm
    X_end_tr_norm = spaces.X_end_tr_norm
    transition_metric_context = spaces.metric_context
    allowed_set_indices = spaces.allowed_set_indices
    ordered_seeds = plan.ordered_seeds
    num_segments = plan.num_segments
    is_single_seed_arc = plan.is_single_seed_arc
    _expected_seed_pier_count = plan.expected_seed_pier_count
    _to_order = plan.seeds_to_order
    _lock_slot_by_id = plan.lock_slot_by_id
    _seed_lock_notices = plan.lock_notices

    artists = ArtistRules(request, cfg, seeds, plan)
    state = start_run_state(request, seeds, plan, warnings)
    ctx = BuildContext(
        request=request, cfg=cfg, seeds=seeds, tracks=tracks, spaces=spaces,
        plan=plan, artists=artists, state=state,
    )

    # Aliases of run-state containers that are never reassigned, for the code below
    # that has not moved yet. Counters and reassigned names are read through `state`.
    corridor_segments_diag = state.corridor_diags
    corridor_segment_members_union = state.corridor_members_union
    all_segments = state.segments
    diagnostics = state.diagnostics
    segment_bridge_floors_used = state.bridge_floors_used
    segment_backoff_attempts_used = state.backoff_attempts_used

    for seg_idx in range(num_segments):
        raise_if_cancelled()  # cooperative cancellation at each segment boundary
        segment = start_segment(ctx, seg_idx)
        build = build_segment(ctx, segment)

        note_relaxation_limits(ctx, segment, build)
        if build.path is None:
            place_fallback_path(ctx, segment, build)
        if build.path is None:
            return infeasible_result(ctx, segment, build)

        add_penalty_totals(ctx, segment, build)
        improve_segment_tail(ctx, segment, build)
        record_segment(ctx, segment, build)
        commit_segment(ctx, segment, build)

    if bool(getattr(cfg, "tail_dp_enabled", False)):
        logger.info(
            "Tail-DP summary: applied=%d/%d segments",
            int(state.tail_dp_applied_segments),
            int(state.tail_dp_attempted_segments),
        )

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
        # final corridor members (see corridor_segment_members_union's own
        # comment above).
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

            state.beam_components = surviving_edge_components(state.beam_components, final_indices)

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

            state.beam_components = surviving_edge_components(state.beam_components, final_indices)

    # Convert to track IDs
    # Cross-segment min_gap is enforced DURING generation (boundary-aware beam search),
    # not as a post-order filter.
    final_track_ids = [str(bundle.track_ids[i]) for i in final_indices]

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

    # Recompute seed positions from final track IDs for diagnostic accuracy.
    # Expected count is _expected_seed_pier_count (artist piers + placed
    # anchors, excluding anchors gap-insertion legitimately dropped), not the
    # pre-drop seed_id_set/seed_indices -- see the review-fix comment at its
    # assignment above.
    seed_positions = [idx for idx, tid in enumerate(final_track_ids) if tid in seed_id_set]
    if len(seed_positions) != _expected_seed_pier_count:
        logger.warning(
            "Pier+Bridge: seed count mismatch in final result (expected %d, found %d)",
            _expected_seed_pier_count,
            len(seed_positions),
        )

    # Compute overall stats
    actual_num_seeds = _expected_seed_pier_count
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
        "beam_edge_components": list(state.beam_components),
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
        "config": {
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
        },
    }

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

