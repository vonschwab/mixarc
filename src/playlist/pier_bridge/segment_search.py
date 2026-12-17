"""The search of one pier-bridge segment: the corridor widening ladder and the attempts under it.

``run_corridor_widening_ladder`` builds the segment at the configured corridor width and
widens the corridor until the worst edge clears the transition floor or the attempts run
out, keeping the best attempt.  Each attempt builds the segment's candidate pool, applies
the artist gates and runs the beam.  It reads the config, the scoring spaces and the used
sets from the build context at call time and hands back the accepted attempt as a dict.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.cancellation import raise_if_cancelled
from src.playlist.pier_bridge.audit_summary import _summarize_candidates_for_audit
from src.playlist.pier_bridge.beam import _beam_search_segment
from src.playlist.pier_bridge.build_context import BuildContext, logger
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge.corridor import CorridorWidenDecision, corridor_widen_decision
from src.playlist.pier_bridge.metrics import _compute_chosen_source_counts
from src.playlist.pier_bridge.roam import (
    energy_band_deviation as _energy_band_deviation,
    segment_sonic_detour as _segment_sonic_detour,
)
from src.playlist.pier_bridge.segment_pool import build_corridor_segment_pool
from src.playlist.pier_bridge.seeds import _select_connector_candidates
from src.playlist.run_audit import RunAuditEvent, now_utc_iso


def _bridge_floor_attempts(initial_floor: float) -> list[float]:
    # Phase 1 Task 8: the legacy infeasible_handling bridge_floor backoff
    # cascade was deleted -- the corridor widening ladder
    # (run_corridor_widening_ladder) is THE sole segment-level recovery
    # mechanism now (this was already true behind the flag: this function
    # forced single-attempt whenever pooling_mode == "corridor", which is
    # now unconditional). Retired config family:
    # playlists.ds_pipeline.pier_bridge.infeasible_handling.{enabled,
    # strategy,min_bridge_floor,backoff_steps,max_attempts_per_segment,
    # widen_search_on_backoff,extra_neighbors_m,extra_bridge_helpers,
    # extra_beam_width,extra_expansion_attempts,
    # transition_floor_relaxation_enabled,min_transition_floor,
    # genre_arc_relaxation_enabled,min_genre_arc_percentile} -- warned via
    # src.playlist_gui.worker._warn_retired_keys. `.guarantee_feasible`
    # and `.greedy_genre_weight` remain live (terminal fallback
    # placement, see the guarantee_feasible check later in this
    # function) and are NOT retired.
    return [float(initial_floor)]


def _select_dj_connectors(
    ctx: BuildContext,
    cfg: PierBridgeConfig,
    pier_a: int,
    pier_b: int,
    segment_allow_detours: bool,
    pool_diag: Dict[str, Any],
    segment_pool_cache: Optional[Dict[str, Any]],
) -> Tuple[Optional[Set[int]], int]:
    """The dj-bridging connectors for a segment that may take detours: (connector set, connector cap)."""
    request = ctx.request
    bundle = request.bundle
    internal_connector_indices = request.internal_connector_indices
    internal_connector_max_per_segment = request.internal_connector_max_per_segment
    universe = ctx.tracks.universe
    global_used = ctx.state.used_tracks
    allowed_set_indices = ctx.spaces.allowed_set_indices
    X_full_norm = ctx.spaces.X_full_norm

    segment_internal_connectors = internal_connector_indices
    segment_connector_cap = int(internal_connector_max_per_segment)
    if bool(cfg.dj_bridging_enabled) and bool(cfg.dj_connector_bias_enabled) and segment_allow_detours:
        adventurous = str(cfg.dj_route_shape or "linear").strip().lower() in {"arc", "ladder"}
        dj_connector_cap = (
            int(cfg.dj_connector_max_per_segment_adventurous)
            if adventurous
            else int(cfg.dj_connector_max_per_segment_linear)
        )
        dj_connector_cap = max(0, dj_connector_cap)
        if dj_connector_cap > 0:
            available = [int(i) for i in universe if int(i) not in global_used]
            if allowed_set_indices is not None:
                allowed = set(int(i) for i in allowed_set_indices)
                available = [int(i) for i in available if int(i) in allowed]
            if available:
                dj_connectors = _select_connector_candidates(
                    available,
                    X_full_norm,
                    pier_a,
                    pier_b,
                    dj_connector_cap,
                )
            else:
                dj_connectors = []
            pool_diag["dj_connectors_selected"] = int(len(dj_connectors))
            pool_diag["dj_connectors_injected_count"] = int(len(dj_connectors))
            if dj_connectors:
                try:
                    pool_diag["dj_connectors_preview"] = [
                        str(bundle.track_ids[int(i)])
                        for i in dj_connectors[:5]
                    ]
                except Exception:
                    pool_diag["dj_connectors_preview"] = [
                        str(int(i)) for i in dj_connectors[:5]
                    ]
                if segment_pool_cache is not None:
                    segment_pool_cache["dj_connectors"] = set(
                        int(i) for i in dj_connectors
                    )
            if dj_connectors:
                if segment_internal_connectors:
                    segment_internal_connectors = set(segment_internal_connectors) | set(dj_connectors)
                else:
                    segment_internal_connectors = set(dj_connectors)
                segment_connector_cap = max(segment_connector_cap, dj_connector_cap)
    return segment_internal_connectors, segment_connector_cap


def _build_attempt_pool(
    ctx: BuildContext,
    pier_a: int,
    pier_b: int,
    seg_idx: int,
    segment_pool_max: int,
    corridor_width_override: Optional[float],
    recent_boundary_artists: Optional[List[str]],
    pool_diag: Dict[str, Any],
) -> Tuple[List[int], Dict[int, str], Dict[str, Any]]:
    """One attempt's candidate pool after the two artist gates: (candidates, artist keys, corridor diagnostics)."""
    artists = ctx.artists

    # Phase 1 Task 8: corridor pooling is the sole segment-pool
    # strategy -- the legacy KNN-union (_build_segment_candidate_pool_legacy)
    # and segment-scored (_build_segment_candidate_pool_scored,
    # incl. its disallow_seed_artist_in_interiors relaxed retry
    # and its dj_union debug_compare_baseline comparison) builders
    # were deleted along with the elif/else selector that chose
    # between them and this corridor branch.
    pool_diag["pool_strategy"] = "corridor"
    pool_started_at = time.perf_counter()
    segment_candidates, cand_artist_keys, _cand_title_keys, _corridor_pool_diag = build_corridor_segment_pool(
        ctx,
        pier_a,
        pier_b,
        seg_idx,
        int(segment_pool_max),
        width_percentile_override=corridor_width_override,
    )
    logger.debug("Segment %d corridor pool completed in %.3fs", seg_idx, time.perf_counter() - pool_started_at)
    last_corridor_pool_diag = dict(_corridor_pool_diag)

    if segment_candidates and recent_boundary_artists:
        blocked_artist_keys = set(str(k) for k in recent_boundary_artists if k)
        if blocked_artist_keys:
            before_artist_gate = len(segment_candidates)
            segment_candidates = [
                int(i)
                for i in segment_candidates
                if not (artists.keys_for_cap(int(i)) & blocked_artist_keys)
            ]
            removed_by_artist_gate = before_artist_gate - len(segment_candidates)
            if removed_by_artist_gate > 0:
                pool_diag["removed_by_global_artist_gate"] = int(
                    removed_by_artist_gate
                )

    # Playlist-wide artist cap (One Each): an artist that has spent
    # its allowance -- seed/pier artists included -- is not a
    # candidate for ANY segment. Applied to the pool, so the beam,
    # every corridor-widening rung and every variable-bridge-length
    # probe (all of which build their pool here) inherit it.
    if segment_candidates and artists.ledger.active:
        before_cap_gate = len(segment_candidates)
        segment_candidates = artists.drop_cap_blocked(segment_candidates)
        removed_by_cap_gate = before_cap_gate - len(segment_candidates)
        if removed_by_cap_gate > 0:
            pool_diag["removed_by_artist_cap"] = int(removed_by_cap_gate)
    return segment_candidates, cand_artist_keys, last_corridor_pool_diag


def _run_beam(
    ctx: BuildContext,
    *,
    cfg_attempt: PierBridgeConfig,
    pier_a: int,
    pier_b: int,
    interior_len: int,
    segment_candidates: List[int],
    beam_width: int,
    cand_artist_keys: Dict[int, str],
    recent_boundary_artists: Optional[List[str]],
    seg_idx: int,
    segment_g_targets: Optional[List[np.ndarray]],
    segment_g_targets_dense: Optional[List[np.ndarray]],
    arc_stats_segment: Dict[str, Any],
    genre_cache_stats_segment: Dict[str, int],
    waypoint_stats_segment: Dict[str, Any],
    local_sonic_stats_segment: Dict[str, Any],
    _edge_components_buf: Dict[str, Any],
) -> Tuple[Optional[List[int]], int, int, Optional[str], Optional[np.ndarray]]:
    """The beam over one pool: (path, soft-genre hits, edges scored, failure reason, roam detours)."""
    request = ctx.request
    spaces = ctx.spaces
    bundle = request.bundle
    X_full_norm = spaces.X_full_norm
    X_full_tr_norm = spaces.X_full_tr_norm
    X_start_tr_norm = spaces.X_start_tr_norm
    X_mid_tr_norm = spaces.X_mid_tr_norm
    X_end_tr_norm = spaces.X_end_tr_norm
    X_genre_norm = spaces.X_genre_norm
    X_genre_norm_idf = spaces.X_genre_norm_idf
    X_genre_raw = spaces.X_genre_raw
    X_genre_smoothed = spaces.X_genre_smoothed
    X_genre_dense = spaces.X_genre_dense
    genre_idf = spaces.genre_idf
    genre_vocab = spaces.genre_vocab  # the ladder's vocabulary, NOT bundle.genre_vocab
    seed_artist_keys = ctx.artists.seed_artist_keys
    artist_identity_cfg = request.artist_identity_cfg
    transition_metric_context = spaces.metric_context
    pair_sim_provider = spaces.pair_sim_provider
    replacement_penalty = ctx.tracks.replacement_penalty
    corridor_duration_penalty_values = ctx.tracks.duration_penalty_values
    perceptual_bpm = request.perceptual_bpm
    tempo_stability_arr = request.tempo_stability_arr
    onset_rate = request.onset_rate
    energy_matrix = request.energy_matrix
    voice_prob = request.voice_prob
    popularity_values = request.popularity_values
    sonic_tag_affinity = request.sonic_tag_affinity
    sonic_tag_beam_weight = request.sonic_tag_beam_weight
    tag_steering_worst_edge_band = request.tag_steering_worst_edge_band

    # ── Roam corridors: per-segment on-manifold deviations (flag-gated). ──
    _roam_detour_sonic = None
    _roam_dev_energy = None
    if cfg_attempt.roam_corridors_enabled:
        _roam_detour_sonic = _segment_sonic_detour(
            pier_a, pier_b, segment_candidates, X_full_norm,
            k=int(cfg_attempt.roam_knn_k),
            mutual_proximity=bool(cfg_attempt.roam_mutual_proximity),
        )
        _roam_dev_energy = _energy_band_deviation(energy_matrix, [pier_a, pier_b])
    beam_started_at = time.perf_counter()
    segment_path, soft_genre_penalty_hits_segment, soft_genre_penalty_edges_scored_segment, beam_failure_reason = _beam_search_segment(
        pier_a,
        pier_b,
        interior_len,
        segment_candidates,
        X_full_tr_norm,
        X_full_norm,
        X_start_tr_norm,
        X_mid_tr_norm,
        X_end_tr_norm,
        X_genre_norm,
        cfg_attempt,
        beam_width,
        X_genre_norm_idf=X_genre_norm_idf,
        X_genre_raw=X_genre_raw,
        X_genre_smoothed=X_genre_smoothed,
        X_genre_dense=X_genre_dense,
        genre_idf=genre_idf,
        genre_vocab=genre_vocab,
        artist_key_by_idx=(cand_artist_keys if cand_artist_keys else None),
        seed_artist_keys=seed_artist_keys,
        recent_global_artists=recent_boundary_artists if seg_idx > 0 else None,
        durations_ms=bundle.durations_ms,
        artist_identity_cfg=artist_identity_cfg,
        bundle=bundle,
        arc_stats=arc_stats_segment,
        genre_cache_stats=genre_cache_stats_segment,
        # Beam arc vote uses the 64-dim dense targets when steering is on;
        # falls back to the 893-dim dj-bridging targets otherwise. Keeping
        # these separate from the pooling's genre_targets prevents a
        # 893-vs-64 dimension crash when both systems are enabled.
        g_targets_override=(
            segment_g_targets_dense
            if segment_g_targets_dense is not None
            else segment_g_targets
        ),
        waypoint_stats=waypoint_stats_segment,
        local_sonic_stats=local_sonic_stats_segment,
        edge_components_out=_edge_components_buf,
        transition_metric_context=transition_metric_context,
        perceptual_bpm=perceptual_bpm,
        tempo_stability=tempo_stability_arr,
        onset_rate=onset_rate,
        pair_sim_provider=pair_sim_provider,
        energy_matrix=energy_matrix,
        voice_prob=voice_prob,
        replacement_penalty=replacement_penalty,
        duration_penalty_values=corridor_duration_penalty_values,
        roam_detour_sonic=_roam_detour_sonic,
        roam_dev_energy=_roam_dev_energy,
        popularity_values=popularity_values,
        sonic_tag_affinity=sonic_tag_affinity,
        sonic_tag_beam_weight=sonic_tag_beam_weight,
        tag_steering_worst_edge_band=tag_steering_worst_edge_band,
    )
    logger.debug("Segment %d beam attempt completed in %.3fs", seg_idx, time.perf_counter() - beam_started_at)
    return segment_path, soft_genre_penalty_hits_segment, soft_genre_penalty_edges_scored_segment, beam_failure_reason, _roam_detour_sonic


def _log_roam(
    seg_idx: int,
    cfg_attempt: PierBridgeConfig,
    segment_path: Optional[List[int]],
    _roam_detour_sonic: Optional[np.ndarray],
) -> None:
    """INFO: the sonic detour the chosen interior realized, when roam corridors are on."""
    # ── Roam corridors: log realized sonic roam of the chosen interior. ──
    if (
        cfg_attempt.roam_corridors_enabled
        and segment_path is not None
        and _roam_detour_sonic is not None
    ):
        _dets = [
            float(_roam_detour_sonic[int(t)])
            for t in segment_path
            if math.isfinite(float(_roam_detour_sonic[int(t)]))
        ]
        if _dets:
            logger.info(
                "Roam[seg %d]: sonic detour mean=%.3f max=%.3f "
                "(width_sonic=%.3f width_energy=%.3f k=%d)",
                seg_idx, float(np.mean(_dets)), float(np.max(_dets)),
                float(cfg_attempt.roam_width_sonic),
                float(cfg_attempt.roam_width_energy),
                int(cfg_attempt.roam_knn_k),
            )


def _record_chosen_sources(
    ctx: BuildContext,
    cfg: PierBridgeConfig,
    segment_path: List[int],
    segment_candidates: List[int],
    segment_pool_cache: Optional[Dict[str, Any]],
    pool_strategy: str,
    last_pool_diag: Dict[str, Any],
) -> None:
    """Add to the pool diagnostics where the chosen tracks came from (and which were dj connectors)."""
    bundle = ctx.request.bundle

    baseline_pool = None
    if (
        segment_pool_cache is not None
        and "dj_baseline_pool" in segment_pool_cache
    ):
        baseline_pool = segment_pool_cache.get(
            "dj_baseline_pool"
        )
    elif pool_strategy != "dj_union":
        baseline_pool = set(int(i) for i in segment_candidates)
    sources = None
    if segment_pool_cache is not None:
        sources = segment_pool_cache.get("dj_pool_sources")
    last_pool_diag.update(
        _compute_chosen_source_counts(
            segment_path,
            sources=sources,
            baseline_pool=baseline_pool,
            log_per_track=bool(cfg.dj_diagnostics_pool_verbose),  # Task C
        )
    )
    if segment_pool_cache is not None and "dj_connectors" in segment_pool_cache:
        connector_set = segment_pool_cache.get("dj_connectors", set())
        chosen_connectors = [
            int(i) for i in segment_path if int(i) in connector_set
        ]
        last_pool_diag["dj_connectors_chosen_count"] = int(
            len(chosen_connectors)
        )
        if chosen_connectors:
            try:
                last_pool_diag["dj_connectors_chosen_preview"] = [
                    str(bundle.track_ids[int(i)])
                    for i in chosen_connectors[:5]
                ]
            except Exception:
                last_pool_diag["dj_connectors_chosen_preview"] = [
                    str(int(i)) for i in chosen_connectors[:5]
                ]


def _append_attempt_audit_event(
    ctx: BuildContext,
    *,
    cfg_attempt: PierBridgeConfig,
    seg_idx: int,
    pier_a: int,
    pier_b: int,
    pier_a_id: str,
    pier_b_id: str,
    interior_len: int,
    floor_attempt_idx: int,
    bridge_floor: float,
    widened: bool,
    expansion_attempts_used: int,
    last_segment_candidates: List[int],
    last_pool_diag: Dict[str, Any],
    last_segment_pool_max: int,
    last_beam_width: int,
    pool_size_initial: int,
    pool_size_final: int,
    soft_genre_penalty_hits_segment: int,
    soft_genre_penalty_edges_scored_segment: int,
    local_sonic_stats_segment: Dict[str, Any],
    last_genre_cache_stats: Dict[str, int],
    last_arc_stats: Dict[str, Any],
) -> None:
    """Record one floor attempt of a segment as a ``segment_attempt`` audit event."""
    request = ctx.request
    spaces = ctx.spaces
    bundle = request.bundle
    audit_events = request.audit_events
    top_k = request.top_k
    internal_connector_indices = request.internal_connector_indices
    X_full_norm = spaces.X_full_norm
    X_full_tr_norm = spaces.X_full_tr_norm
    X_start_tr_norm = spaces.X_start_tr_norm
    X_mid_tr_norm = spaces.X_mid_tr_norm
    X_end_tr_norm = spaces.X_end_tr_norm
    X_genre_norm = spaces.X_genre_norm

    top_rows, dists = _summarize_candidates_for_audit(
        candidates=last_segment_candidates,
        pier_a=pier_a,
        pier_b=pier_b,
        X_full_norm=X_full_norm,
        X_full_tr_norm=X_full_tr_norm,
        X_start_tr_norm=X_start_tr_norm,
        X_mid_tr_norm=X_mid_tr_norm,
        X_end_tr_norm=X_end_tr_norm,
        X_genre_norm=X_genre_norm,
        cfg=cfg_attempt,
        bundle=bundle,
        internal_connector_indices=internal_connector_indices,
        top_k=top_k,
    )
    audit_events.append(
        RunAuditEvent(
            kind="segment_attempt",
            ts_utc=now_utc_iso(),
            payload={
                "segment_index": int(seg_idx),
                "segment_header": f"{pier_a_id} -> {pier_b_id} (interior={interior_len})",
                "attempt_number": int(floor_attempt_idx + 1),
                "expansion_attempts": int(expansion_attempts_used),
                "bridge_floor": float(bridge_floor),
                "widened": bool(widened),
                "segment_pool_strategy": str(
                    last_pool_diag.get("pool_strategy", "corridor")
                ),
                "segment_pool_max": int(last_segment_pool_max),
                "beam_width": int(last_beam_width),
                "pool_counts": dict(last_pool_diag),
                "pool_size_initial": int(pool_size_initial),
                "pool_size_final": int(pool_size_final),
                "distributions": dists,
                "soft_genre_penalty": {
                    "edges_scored": int(soft_genre_penalty_edges_scored_segment),
                    "hits": int(soft_genre_penalty_hits_segment),
                    "threshold": float(cfg_attempt.genre_penalty_threshold),
                    "strength": float(cfg_attempt.genre_penalty_strength),
                },
                "local_sonic_edge_penalty": dict(local_sonic_stats_segment),
                "genre_cache": dict(last_genre_cache_stats),
                "progress_arc": dict(last_arc_stats),
            },
        )
    )


def _run_segment_attempts(
    ctx: BuildContext,
    *,
    cfg_attempt_base: PierBridgeConfig,
    segment_allow_detours: bool,
    segment_g_targets: Optional[list[np.ndarray]],
    segment_g_targets_dense: Optional[list[np.ndarray]] = None,
    pier_a: int,
    pier_b: int,
    interior_len: int,
    pier_a_id: str,
    pier_b_id: str,
    seg_idx: int,
    recent_boundary_artists: Optional[List[str]],
    transition_floor_override: Optional[float] = None,
    genre_arc_floor_percentile_override: Optional[float] = None,
    corridor_width_override: Optional[float] = None,
) -> dict[str, Any]:
    """The floor attempts of one corridor width: the pool, the artist gates and the beam, with expansions."""
    deadline = ctx.request.deadline
    infeasible_handling = ctx.request.infeasible_handling
    audit_enabled = ctx.request.audit_enabled

    cfg = cfg_attempt_base
    if transition_floor_override is not None:
        cfg = replace(cfg, transition_floor=float(transition_floor_override))
    if genre_arc_floor_percentile_override is not None:
        cfg = replace(cfg, genre_arc_floor_percentile=float(genre_arc_floor_percentile_override))
    segment_path: Optional[List[int]] = None
    chosen_bridge_floor = float(cfg.bridge_floor)
    backoff_attempts = _bridge_floor_attempts(float(cfg.bridge_floor))
    backoff_used_count = 0
    widened_search_used = False
    last_failure_reason: Optional[str] = None

    expansions = 0
    pool_size_initial = 0
    pool_size_final = 0
    beam_width_used = cfg.initial_beam_width
    soft_genre_penalty_hits_segment = 0
    soft_genre_penalty_edges_scored_segment = 0
    local_sonic_stats_segment: Dict[str, Any] = {}
    last_segment_candidates: List[int] = []
    last_candidate_artist_keys: Dict[int, str] = {}
    last_segment_pool_cache: Optional[Dict[str, Any]] = None
    last_waypoint_stats: Dict[str, Any] = {}
    last_edge_components: List[dict] = []
    # Initialized pre-loop so an entry-time deadline break (below) still
    # returns a bound value — the return dict references it unconditionally.
    # Without this, a generation that crosses the deadline on the FIRST
    # floor attempt (before the in-loop assignment) crashes with
    # UnboundLocalError (observed: Khruangbin, 2026-06-27).
    last_pool_diag: Dict[str, Any] = {}
    # Corridor-mode per-call pool stats (Task 4): the 4th return value of
    # build_corridor_segment_pool, captured here so the widening ladder
    # can pick the ACCEPTED attempt's stats for the once-per-segment
    # health line + diagnostics entry. Empty/unused on the legacy path.
    last_corridor_pool_diag: Dict[str, Any] = {}

    for floor_attempt_idx, bridge_floor in enumerate(backoff_attempts):
        # Shared generation deadline: if a deadline was passed from core.py,
        # stop further relaxation attempts and bail to fallback placement.
        if deadline is not None and time.monotonic() > deadline:
            logger.warning(
                "Generation deadline exceeded in bridge-floor backoff "
                "(floor_attempt=%d) — bailing to fallback placement",
                floor_attempt_idx,
            )
            break
        backoff_used_count = floor_attempt_idx + 1
        # `widened` (infeasible_handling.widen_search_on_backoff) could only
        # ever fire on floor_attempt_idx > 0, but `_bridge_floor_attempts`
        # always returns a single-element list (Phase 1 Task 8 retired the
        # bridge_floor backoff cascade -- the corridor widening ladder is
        # the sole segment-level recovery mechanism now), so
        # floor_attempt_idx is always 0 and the resource-expansion branch
        # that used to key off `widened` (extra pool/beam-width/expansion
        # budget) was unreachable dead code, deleted (final-review minor,
        # corridor-phase1-pooling, 2026-07-18). `widened` itself stays as
        # an always-False constant -- it's still read below for
        # per-attempt logging/audit-event diagnostics.
        widened = False
        widened_search_used = widened_search_used or widened

        cfg_attempt = replace(cfg, bridge_floor=float(bridge_floor))

        segment_pool_max = int(cfg.segment_pool_max)
        beam_width = cfg.initial_beam_width
        max_expansion_attempts = cfg.max_expansion_attempts

        expansions = 0
        pool_size_initial = 0
        pool_size_final = 0
        soft_genre_penalty_hits_segment = 0
        soft_genre_penalty_edges_scored_segment = 0
        local_sonic_stats_segment = {}
        last_failure_reason = None
        expansion_attempts_used = 0
        last_pool_diag: Dict[str, Any] = {}
        last_segment_candidates = []
        last_candidate_artist_keys = {}
        last_arc_stats: Dict[str, Any] = {}
        last_genre_cache_stats: Dict[str, int] = {}
        last_waypoint_stats = {}  # Reset for this backoff attempt
        segment_pool_cache: Optional[Dict[str, Any]] = (
            {} if bool(cfg.dj_pooling_cache_enabled) else None
        )
        last_segment_pool_max = int(segment_pool_max)
        last_beam_width = int(beam_width)

        for attempt in range(max_expansion_attempts):
            # Shared generation deadline: bail this expansion attempt loop if
            # the total generation budget has been exceeded.
            if deadline is not None and time.monotonic() > deadline:
                logger.warning(
                    "Generation deadline exceeded in expansion attempt %d "
                    "(bridge_floor=%.3f) — bailing to fallback placement",
                    attempt, float(bridge_floor),
                )
                break
            # Cooperative cancellation: poll between beam-run attempts so a
            # narrow-mode backoff/expansion cascade cannot grind on after the
            # user requests cancel. raise_if_cancelled() is a no-op unless a
            # hook is registered (worker generation path).
            raise_if_cancelled()
            pool_diag: Dict[str, Any] = {}
            cand_artist_keys: Dict[int, str] = {}
            arc_stats_segment: Dict[str, Any] = {}
            genre_cache_stats_segment: Dict[str, int] = {}
            waypoint_stats_segment: Dict[str, Any] = {}
            pool_strategy = "corridor"
            dj_pooling_strategy = str(cfg.dj_pooling_strategy or "baseline").strip().lower()
            if bool(cfg.dj_bridging_enabled) and dj_pooling_strategy == "dj_union":
                pool_strategy = "dj_union"

            segment_internal_connectors, segment_connector_cap = _select_dj_connectors(
                ctx, cfg, pier_a, pier_b, segment_allow_detours, pool_diag, segment_pool_cache,
            )

            segment_candidates, cand_artist_keys, last_corridor_pool_diag = _build_attempt_pool(
                ctx, pier_a, pier_b, seg_idx, segment_pool_max,
                corridor_width_override, recent_boundary_artists, pool_diag,
            )

            if segment_candidates:
                last_segment_candidates = list(segment_candidates)
                last_candidate_artist_keys = dict(cand_artist_keys or {})
            last_pool_diag.update(pool_diag)

            # TASK A: Track pool_before_gating (after merge, before gates)
            pool_size_initial = len(segment_candidates) if segment_candidates else 0

            if not segment_candidates or len(segment_candidates) < int(interior_len):
                last_failure_reason = f"pool_after_gate {len(segment_candidates)} < interior_len {interior_len}"
                pool_size_final = 0
            else:
                _edge_components_buf: Dict[str, Any] = {}
                segment_path, soft_genre_penalty_hits_segment, soft_genre_penalty_edges_scored_segment, beam_failure_reason, _roam_detour_sonic = _run_beam(
                    ctx,
                    cfg_attempt=cfg_attempt,
                    pier_a=pier_a,
                    pier_b=pier_b,
                    interior_len=interior_len,
                    segment_candidates=segment_candidates,
                    beam_width=beam_width,
                    cand_artist_keys=cand_artist_keys,
                    recent_boundary_artists=recent_boundary_artists,
                    seg_idx=seg_idx,
                    segment_g_targets=segment_g_targets,
                    segment_g_targets_dense=segment_g_targets_dense,
                    arc_stats_segment=arc_stats_segment,
                    genre_cache_stats_segment=genre_cache_stats_segment,
                    waypoint_stats_segment=waypoint_stats_segment,
                    local_sonic_stats_segment=local_sonic_stats_segment,
                    _edge_components_buf=_edge_components_buf,
                )
                last_failure_reason = beam_failure_reason
                _log_roam(seg_idx, cfg_attempt, segment_path, _roam_detour_sonic)
                if segment_path is not None:
                    last_edge_components = list(_edge_components_buf.get("components") or [])
                    # Capture waypoint stats for successful path
                    last_waypoint_stats = dict(waypoint_stats_segment)

                    # TASK A: Extract pool_after_gating count from waypoint_stats
                    pool_size_final = int(waypoint_stats_segment.get("pool_after_gating_count", 0))

                    _record_chosen_sources(
                        ctx, cfg, segment_path, segment_candidates, segment_pool_cache,
                        pool_strategy, last_pool_diag,
                    )

            if segment_path is not None:
                break

            expansions += 1
            # Phase 1 Task 8: corridor is the only pooling strategy, so this
            # doubling is now unconditional (was already unconditional for
            # corridor before the legacy elif/else pool builders were deleted).
            segment_pool_max = min(int(segment_pool_max) * 2, int(cfg.max_segment_pool_max))
            beam_width = min(int(beam_width) * 2, int(cfg.max_beam_width))

            if infeasible_handling and infeasible_handling.enabled:
                logger.debug(
                    "Segment %d: expanding search (expansion_attempt=%d segment_pool_max=%d beam=%d)",
                    seg_idx,
                    attempt + 1,
                    int(segment_pool_max),
                    beam_width,
                )

        if infeasible_handling and infeasible_handling.enabled:
            logger.info(
                "Segment %d attempt %d: bridge_floor=%.2f widened=%s pool_after_gate=%d",
                seg_idx,
                floor_attempt_idx + 1,
                float(bridge_floor),
                widened,
                int(len(last_segment_candidates)),
            )

        if audit_enabled:
            _append_attempt_audit_event(
                ctx,
                cfg_attempt=cfg_attempt,
                seg_idx=seg_idx,
                pier_a=pier_a,
                pier_b=pier_b,
                pier_a_id=pier_a_id,
                pier_b_id=pier_b_id,
                interior_len=interior_len,
                floor_attempt_idx=floor_attempt_idx,
                bridge_floor=bridge_floor,
                widened=widened,
                expansion_attempts_used=expansion_attempts_used,
                last_segment_candidates=last_segment_candidates,
                last_pool_diag=last_pool_diag,
                last_segment_pool_max=last_segment_pool_max,
                last_beam_width=last_beam_width,
                pool_size_initial=pool_size_initial,
                pool_size_final=pool_size_final,
                soft_genre_penalty_hits_segment=soft_genre_penalty_hits_segment,
                soft_genre_penalty_edges_scored_segment=soft_genre_penalty_edges_scored_segment,
                local_sonic_stats_segment=local_sonic_stats_segment,
                last_genre_cache_stats=last_genre_cache_stats,
                last_arc_stats=last_arc_stats,
            )

        if segment_path is not None:
            chosen_bridge_floor = float(bridge_floor)
            beam_width_used = int(last_beam_width)
            break

        last_segment_pool_cache = segment_pool_cache

    return {
        "segment_path": segment_path,
        "chosen_bridge_floor": float(chosen_bridge_floor),
        "backoff_attempts": [float(x) for x in backoff_attempts],
        "backoff_used_count": int(backoff_used_count),
        "widened_search_used": bool(widened_search_used),
        "expansions": int(expansions),
        "pool_size_initial": int(pool_size_initial),
        "pool_size_final": int(pool_size_final),
        "beam_width_used": int(beam_width_used),
        "soft_genre_penalty_hits_segment": int(soft_genre_penalty_hits_segment),
        "soft_genre_penalty_edges_scored_segment": int(soft_genre_penalty_edges_scored_segment),
        "local_sonic_stats_segment": dict(local_sonic_stats_segment),
        "last_failure_reason": (str(last_failure_reason) if last_failure_reason else None),
        "last_segment_candidates": list(last_segment_candidates),
        "last_candidate_artist_keys": dict(last_candidate_artist_keys),
        "segment_pool_cache": dict(last_segment_pool_cache or {}),
        "last_waypoint_stats": dict(last_waypoint_stats),
        "last_pool_diag": dict(last_pool_diag),
        "edge_components": list(last_edge_components),
        "corridor_pool_diag": dict(last_corridor_pool_diag),
    }


def _segment_min_edge_t(attempt_result: dict[str, Any]) -> Optional[float]:
    """Worst (minimum) per-edge transition T along a segment's chosen path.

    Source: the beam's own minimax path tracking -- ``edge_components``
    (populated by ``_beam_search_segment`` via its ``edge_components_out``
    param, one dict per chosen edge with a ``"T"`` key) is exactly the
    per-edge score list the beam itself used to pick the path, so this is
    a read of the beam's own bookkeeping, not a recomputation.

    Returns None when no path was found (nothing to score). Returns
    +inf for a path with zero scoreable edges (e.g. a 0-interior segment
    -- trivially satisfies any floor, nothing to violate).
    """
    if attempt_result.get("segment_path") is None:
        return None
    comps = attempt_result.get("edge_components") or []
    t_vals = [
        float(c["T"]) for c in comps
        if isinstance(c, dict) and c.get("T") is not None
    ]
    return min(t_vals) if t_vals else float("inf")


def run_corridor_widening_ladder(
    ctx: BuildContext,
    *,
    cfg_base: PierBridgeConfig,
    segment_allow_detours: bool,
    segment_g_targets: Optional[list[np.ndarray]],
    segment_g_targets_dense: Optional[list[np.ndarray]],
    pier_a: int,
    pier_b: int,
    interior_len: int,
    pier_a_id: str,
    pier_b_id: str,
    seg_idx: int,
    recent_boundary_artists: Optional[List[str]],
) -> dict[str, Any]:
    """Quality-triggered corridor width-widening ladder (Phase 1 Task 4,
    spec section 4). THE segment-level recovery mechanism for
    pooling=="corridor" -- replaces the legacy bridge_floor-backoff /
    transition-floor-relaxation / genre-arc-floor-relaxation tiers for
    corridor segments (those tiers are gated off for pooling=="corridor"
    at their own call sites below; see the double-ladder comments there
    and on ``_bridge_floor_attempts``).

    ::

        corridor = build(width)          # initial (un-widened) width
        path = beam(corridor)
        if path is None:
            widen unconditionally, to the full attempt budget   # hard
                                            # infeasibility -- never gated
        elif path.min_edge_T < transition_floor:
            widen attempt 1 unconditionally      # trigger firing is signal enough
            while attempts < corridor_widen_attempts:
                if this attempt's improvement over the prior best
                   > corridor_widen_improvement_epsilon:
                    width -= corridor_widen_step   # percentile down = wider
                    corridor = build(width)         # capped at 0.0 = whole universe
                    path = beam(corridor)
                else:
                    STOP widening               # empirically not paying for itself;
                                                 # accept best-seen path, hand to repair stack
        if still failing: accept best-min-edge path seen; log LOUDLY;
                          below_floor reporting + repair stack unchanged.

    Deterministic: the width sequence is a fixed arithmetic ladder from
    ``cfg_base.corridor_width_percentile`` (same inputs -> same widths,
    same attempts, same result). Each attempt still runs
    ``_run_segment_attempts`` (single bridge_floor attempt, see
    above) so beam invocation itself is completely untouched -- this
    function only decides which width to try next and which attempt to
    keep.

    Task 6 remediation, iteration 2 (empirical continue-gate; replaces
    iteration 1's predictive anchor-support gate, retired -- see
    ``corridor_widen_decision``'s docstring and
    .superpowers/sdd/p1-task6-remediation-report.md's "Iteration 2
    appendix" for why the prediction was falsified by real evidence,
    Alex G/home segment 1 specifically). The ladder always tries the
    first widen attempt unconditionally once the quality trigger fires;
    after that, each further widen is gated on whether the PREVIOUS
    attempt actually improved the best-seen min_edge_T by more than
    ``corridor_widen_improvement_epsilon`` (``corridor_widen_decision``
    in ``src.playlist.pier_bridge.corridor``). A non-improving attempt
    means widening further is empirically not paying off -- the ladder
    stops early, accepts the best-seen path, and tags
    ``widen_stopped_early: true`` in the segment's corridor diagnostics.
    Hard infeasibility (no path found) always widens to the full attempt
    budget regardless of this gate.
    """
    width = float(cfg_base.corridor_width_percentile)
    step = max(0.0, float(cfg_base.corridor_widen_step))
    max_widen_attempts = max(0, int(cfg_base.corridor_widen_attempts))
    floor = float(cfg_base.transition_floor)

    best_result: Optional[dict[str, Any]] = None
    best_comparable = float("-inf")
    best_widened = 0
    best_width = width

    epsilon = float(cfg_base.corridor_widen_improvement_epsilon)
    widen_stopped_early = False

    attempt = 0
    while True:
        # Snapshot the best-seen comparable value from strictly BEFORE
        # this attempt runs -- attempt 0's snapshot is the loop's -inf
        # init (unused: corridor_widen_decision ignores `improvement` at
        # attempt_index == 0). For attempt >= 1 this is the best value
        # after the PRIOR attempt's own update below, i.e. exactly what
        # "did the previous attempt improve on the best-seen-before-it"
        # needs.
        prior_best = best_comparable

        result = _run_segment_attempts(
            ctx,
            cfg_attempt_base=cfg_base,
            segment_allow_detours=segment_allow_detours,
            segment_g_targets=segment_g_targets,
            segment_g_targets_dense=segment_g_targets_dense,
            pier_a=pier_a,
            pier_b=pier_b,
            interior_len=interior_len,
            pier_a_id=pier_a_id,
            pier_b_id=pier_b_id,
            seg_idx=seg_idx,
            recent_boundary_artists=recent_boundary_artists,
            corridor_width_override=width,
        )
        min_edge_t = _segment_min_edge_t(result)
        quality_ok = min_edge_t is not None and min_edge_t >= floor
        comparable = min_edge_t if min_edge_t is not None else float("-inf")

        if best_result is None or comparable > best_comparable:
            best_result = result
            best_comparable = comparable
            best_widened = attempt
            best_width = width

        if quality_ok:
            if attempt > 0:
                logger.info(
                    "CorridorWiden[seg %d]: recovered at attempt %d (width=%.2f "
                    "min_edge_T=%.3f >= floor=%.3f)",
                    seg_idx, attempt, width, float(min_edge_t), floor,
                )
            break

        # Empirical continue-gate (Task 6 remediation, iteration 2):
        # attempt 0 always widens unconditionally (nothing to compare
        # yet); attempt >= 1 widens further only if THIS attempt just
        # improved on the best-seen value from before it ran by more
        # than epsilon -- see corridor_widen_decision's docstring. Hard
        # infeasibility (segment_path is None) always resolves to WIDEN
        # regardless of improvement, so the gate never blocks the
        # pre-existing no-path-found recovery behavior.
        # `comparable - prior_best` is well-defined even when prior_best
        # is -inf (a strictly-prior attempt found NO path at all): Python
        # float arithmetic gives +inf, which trivially clears epsilon --
        # correctly treating "went from infeasible to a real (if weak)
        # path" as unambiguous improvement, not a null "nothing to
        # compare" case. Only guard the genuinely undefined case (this
        # attempt itself found no path, so there is no min_edge_t to
        # subtract with) -- but that case is moot anyway, since
        # path_found=False resolves to WIDEN before `improvement` is
        # ever consulted.
        improvement = (
            (comparable - prior_best) if (attempt > 0 and min_edge_t is not None) else None
        )
        decision = corridor_widen_decision(
            path_found=result.get("segment_path") is not None,
            min_edge_t=min_edge_t,
            floor=floor,
            attempt_index=attempt,
            improvement=improvement,
            epsilon=epsilon,
        )
        if decision == CorridorWidenDecision.STOP:
            widen_stopped_early = True
            logger.info(
                "CorridorWiden[seg %d] STOPPED after attempt %d: improvement "
                "%.3f < epsilon %.3f — handing to repair stack (last_reason=%s)",
                seg_idx, attempt,
                (improvement if improvement is not None else float("-inf")),
                epsilon,
                (best_result or {}).get("last_failure_reason"),
            )
            break

        if attempt >= max_widen_attempts:
            _best_t_repr = "None" if best_comparable == float("-inf") else f"{best_comparable:.3f}"
            logger.warning(
                "CorridorWiden[seg %d] EXHAUSTED after %d widen attempt(s) "
                "(initial width=%.2f, final width=%.2f): best min_edge_T=%s "
                "vs floor=%.3f (last_reason=%s) — accepting best-effort path; "
                "below-floor reporting + repair stack proceed unchanged.",
                seg_idx, attempt, float(cfg_base.corridor_width_percentile),
                width, _best_t_repr, floor,
                (best_result or {}).get("last_failure_reason"),
            )
            break
        attempt += 1
        width = max(0.0, width - step)
        logger.info(
            "CorridorWiden[seg %d]: attempt %d — widening width -> %.2f "
            "(prior min_edge_T=%s, floor=%.3f)",
            seg_idx, attempt, width,
            ("None" if min_edge_t is None else f"{min_edge_t:.3f}"), floor,
        )

    assert best_result is not None  # attempt 0 always runs and is captured above

    # Health-line/diagnostics entry is NOT logged/recorded here anymore
    # (Task 9 fix). Under variable_bridge_length, choose_segment_length
    # re-invokes this wrapper multiple times for the SAME seg_idx -- once
    # per candidate interior length -- each running its OWN independent
    # widening ladder. Emitting here on first-invocation (the old
    # behavior) latched onto whichever length var-bridge happened to try
    # first (typically nominal), not necessarily the length it ultimately
    # accepts, so the recorded diagnostics/health line could describe a
    # different corridor than the one that actually supplied the
    # segment's emitted tracks. Instead, attach this attempt's stats onto
    # the returned result; the seg_idx loop emits the health line exactly
    # once, AFTER choose_segment_length has picked the accepted length,
    # using THAT accepted attempt's stats (see the "Health line (Task 9
    # fix)" comment in the main segment loop below). `corridor_pool_diag`
    # already carries the resolved `width` for this attempt; keep that
    # value if present, otherwise fall back to this attempt's own width.
    _diag = dict(best_result.get("corridor_pool_diag") or {})
    _diag.setdefault("seg", int(seg_idx))
    _diag.setdefault("width", best_width)
    _diag["widened"] = int(best_widened)
    _diag["widen_stopped_early"] = bool(widen_stopped_early)
    best_result["corridor_health_diag"] = _diag

    return best_result
