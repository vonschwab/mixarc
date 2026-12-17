"""
Pier + Bridge Playlist Builder
==============================

A playlist ordering strategy where:
- Each seed track is a fixed "pier"
- Bridge segments connect consecutive piers
- Weak edges are repaired after ordering: edge repair, then edge delete (both on in
  config.example.yaml)

``build_pier_bridge_playlist`` runs the stages in ``src/playlist/pier_bridge/`` in
order; each stage module's docstring says what it decides. This file keeps the
signature, the logger name and the re-exports that tests and callers import.

Key features:
- Candidate pool deduped BEFORE ordering (no duplicate songs by normalized artist+title)
- Corridor pooling is the only segment-pool strategy; a genre relevance floor keyed by
  genre_mode applies to the corridor universe (none when genre_mode is off)
- A segment with no beam path is widened, split by a micro pier or filled greedily
- The run's used-track set prevents duplicates across segments
- One track per artist per segment enforced during beam search
- Cross-segment min_gap enforced during generation via boundary-aware constraints
- Recency is applied before ordering, never after. Length is a target, not exact:
  variable_bridge_length may lengthen a segment and edge delete may drop an interior track
- Single seed mode: seed acts as both start AND end pier, creating an arc structure
- The artists of a segment's two piers are kept out of its interior
  (disallow_pier_artists_in_interiors); the seed artist is otherwise allowed unless
  disallow_seed_artist_in_interiors is set
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
from src.features.artifacts import ArtifactBundle
from src.cancellation import raise_if_cancelled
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
from src.playlist.replacement_memory import (
    ReplacementLean,
)

# The stage modules, in run order: stage_universe, stage_spaces, stage_seed_plan,
# artist_rules, segment_loop, segment_length (with segment_pool/segment_search under
# it), segment_fallback, segment_tail, segment_record, stage_finish, stage_report.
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
from src.playlist.pier_bridge.stage_finish import assemble_and_repair
from src.playlist.pier_bridge.stage_report import build_result
from src.playlist.pier_bridge.stage_seed_plan import plan_seeds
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
            ``_corridor_genre_relevance_floor`` in
            ``pier_bridge.stage_universe``). Not consumed anywhere
            else in the build. Phase 1 Task 5 closed the production gap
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
            ONCE, by ``resolve_build_config`` (``pier_bridge.stage_universe``) at the start of the build, into a concrete
            ``cfg.corridor_width_percentile`` float (via ``replace(cfg,
            ...)``) that every downstream corridor call site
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

    artists = ArtistRules(request, cfg, seeds, plan)
    state = start_run_state(request, seeds, plan, warnings)
    ctx = BuildContext(
        request=request, cfg=cfg, seeds=seeds, tracks=tracks, spaces=spaces,
        plan=plan, artists=artists, state=state,
    )

    for seg_idx in range(plan.num_segments):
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

    final = assemble_and_repair(ctx)
    return build_result(ctx, final)
