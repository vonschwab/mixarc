"""The length and the build of one pier-bridge segment.

``build_segment`` builds the segment's genre-arc targets, runs the corridor search at the
nominal interior length (or, with variable_bridge_length, at several lengths, keeping the
one with the best worst edge), writes the once-per-segment corridor health line and hands
on the accepted attempt as a ``SegmentBuild``.  It reads the used sets from the build
context and writes nothing to the run state until the length is chosen.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.playlist.pier_bridge.build_context import (
    BuildContext,
    SegmentBuild,
    SegmentSpec,
    logger,
)
from src.playlist.pier_bridge.genre import _select_top_genre_labels
from src.playlist.pier_bridge.genre_targets import _build_genre_targets, build_dense_genre_targets
from src.playlist.pier_bridge.segment_search import run_corridor_widening_ladder
from src.playlist.transition_metrics import score_transition_edge


def _genre_targets_for_length(
    ctx: BuildContext, segment: SegmentSpec, interior_len: int
) -> Tuple[Optional[list[np.ndarray]], Optional[list[np.ndarray]], dict[str, Any]]:
    """The genre-arc targets for one interior length: (dj targets, steering targets, ladder diagnostics)."""
    bundle = ctx.request.bundle
    cfg_base = ctx.cfg
    warnings = ctx.state.warnings
    X_full_norm = ctx.spaces.X_full_norm
    X_genre_norm = ctx.spaces.X_genre_norm
    X_genre_raw = ctx.spaces.X_genre_raw
    X_genre_smoothed = ctx.spaces.X_genre_smoothed
    genre_idf = ctx.spaces.genre_idf
    genre_graph = ctx.spaces.genre_graph
    genre_graph_arc = ctx.spaces.genre_graph_arc
    genre_track_counts = ctx.spaces.genre_track_counts
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    seg_idx = segment.index
    _steering_source = segment.steering_source

    _g_targets: Optional[list[np.ndarray]] = None
    _g_targets_dense: Optional[list[np.ndarray]] = None
    _ladder_diag: dict[str, Any] = {}
    if bool(cfg_base.dj_bridging_enabled) and X_genre_norm is not None:
        # Phase 3 fix: genre_vocab is optional for vector mode, always try to build targets
        genre_vocab = getattr(bundle, "genre_vocab", None)
        _g_targets = _build_genre_targets(
            pier_a=pier_a,
            pier_b=pier_b,
            interior_length=interior_len,
            X_full_norm=X_full_norm,
            X_genre_norm=X_genre_norm,
            genre_vocab=genre_vocab,  # Can be None for vector mode
            genre_graph=genre_graph,
            cfg=cfg_base,
            warnings=warnings,
            ladder_diag=_ladder_diag,
            X_genre_raw=X_genre_raw,
            X_genre_smoothed=X_genre_smoothed,
            genre_idf=genre_idf,
        )

    # Genre-arc steering: build per-step g_targets that feed the beam's first-class
    # arc vote (via g_targets_override). Two sources, selected by genre_steering_source:
    #   - "taxonomy": route the arc through the SP3a taxonomy graph (hub-damped);
    #     targets live in the genre-vocab space (beam scores against X_genre_norm).
    #   - "dense" (legacy): interpolate the 64-dim dense PMI-SVD vectors (beam scores
    #     against X_genre_dense). Kept SEPARATE from segment_g_targets (dj-bridging
    #     pooling) to avoid dimension clashes.
    if (
        bool(cfg_base.genre_steering_enabled)
        and _steering_source == "taxonomy"
        and getattr(bundle, "X_genre_raw", None) is not None
        and getattr(bundle, "genre_vocab", None) is not None
    ):
        from src.playlist.pier_bridge.taxonomy_steering import (
            build_taxonomy_genre_targets,
            get_taxonomy_steering,
        )
        _tax_diag: dict[str, Any] = {}
        _g_targets_dense = build_taxonomy_genre_targets(
            pier_a=pier_a,
            pier_b=pier_b,
            interior_length=interior_len,
            X_genre_raw=bundle.X_genre_raw,
            genre_vocab=bundle.genre_vocab,
            steering=get_taxonomy_steering(),
            top_labels=int(cfg_base.dj_ladder_top_labels),
            min_label_weight=float(cfg_base.dj_ladder_min_label_weight),
            smooth_top_k=int(cfg_base.dj_ladder_smooth_top_k),
            smooth_min_sim=float(cfg_base.dj_ladder_smooth_min_sim),
            max_steps=int(cfg_base.dj_ladder_max_steps),
            genre_track_counts=genre_track_counts,
            min_waypoint_mass=int(getattr(cfg_base, "taxonomy_waypoint_min_library_mass", 0)),
            ladder_diag=_tax_diag,
        )
        if _g_targets_dense is not None and _tax_diag.get("taxonomy_waypoint_labels"):
            _ladder_diag.update(_tax_diag)
            logger.info(
                "Genre steering [taxonomy]: %s -> %s via %s",
                bundle.track_ids[pier_a],
                bundle.track_ids[pier_b],
                _tax_diag.get("taxonomy_waypoint_labels"),
            )
        elif _g_targets_dense is None:
            logger.info(
                "Genre steering [taxonomy]: no taxonomy path for segment %s -> %s "
                "(uncovered genres); genre arc inactive this segment",
                bundle.track_ids[pier_a],
                bundle.track_ids[pier_b],
            )

    # Dense steering (legacy). Skipped entirely in taxonomy mode so the beam's
    # genre-vocab arc vote never receives 64-dim dense targets.
    if (
        _steering_source != "taxonomy"
        and bool(cfg_base.genre_steering_enabled)
        and getattr(bundle, "X_genre_dense", None) is not None
    ):
        labels_a = _select_top_genre_labels(
            bundle.X_genre_raw[pier_a], bundle.genre_vocab,
            top_n=int(cfg_base.dj_ladder_top_labels), min_weight=float(cfg_base.dj_ladder_min_label_weight),
        ) if getattr(bundle, "genre_vocab", None) is not None else None
        labels_b = _select_top_genre_labels(
            bundle.X_genre_raw[pier_b], bundle.genre_vocab,
            top_n=int(cfg_base.dj_ladder_top_labels), min_weight=float(cfg_base.dj_ladder_min_label_weight),
        ) if getattr(bundle, "genre_vocab", None) is not None else None
        _g_targets_dense = build_dense_genre_targets(
            bundle.X_genre_dense[pier_a], bundle.X_genre_dense[pier_b],
            interior_length=interior_len, route=str(cfg_base.dj_route_shape or "linear"),
            genre_emb=getattr(bundle, "genre_emb", None),
            genre_vocab=list(bundle.genre_vocab) if getattr(bundle, "genre_vocab", None) is not None else None,
            genre_graph=genre_graph_arc, labels_a=labels_a, labels_b=labels_b,
            max_steps=int(cfg_base.dj_ladder_max_steps),
        )

    # Log the "steering enabled but no usable targets" condition ONCE per
    # segment here. The per-beam-call site in beam.py is demoted to debug so
    # the relaxation cascade does not flood the log with identical warnings.
    if (
        bool(cfg_base.genre_steering_enabled)
        and _g_targets_dense is None
        and _g_targets is None
    ):
        logger.warning(
            "Segment %d: genre steering enabled (source=%s) but no usable genre "
            "targets — genre arc inactive this segment",
            seg_idx, _steering_source,
        )

    return _g_targets, _g_targets_dense, _ladder_diag


def _build_at_length(ctx: BuildContext, segment: SegmentSpec, interior_len: int) -> dict[str, Any]:
    """Build one bridge attempt at a specific interior length.

    Encapsulates the LENGTH-COUPLED work: the genre-arc target build (both
    the dj-bridging pooling targets and the steering targets) and the primary
    bridge-floor backoff / relaxation-attempt loop. Everything it consumes comes
    from the build context and the segment spec EXCEPT ``interior_len``, so the
    variable-length selector can re-run it at several lengths side-effect-free
    (it only READS the used set — the commit happens after the length is chosen).

    Returns a dict carrying the chosen ``segment_path`` plus every diagnostic
    and length-coupled local the loop body and fallback tiers need. When the
    variable-length feature is OFF this is called exactly once at the nominal
    length, so the off-path stays byte-identical to the even-split path.
    """
    cfg_base = ctx.cfg
    artists = ctx.artists
    state = ctx.state
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    pier_a_id = segment.pier_a_id
    pier_b_id = segment.pier_b_id
    seg_idx = segment.index
    segment_allow_detours_base = segment.allow_detours
    _deadline_exceeded_at_segment_start = segment.deadline_passed

    _g_targets, _g_targets_dense, _ladder_diag = _genre_targets_for_length(ctx, segment, interior_len)

    _seg_relax_attempts: list[dict[str, Any]] = []
    _relax_success: Optional[int] = None
    _cfg_used = cfg_base
    _attempt_result: Optional[dict[str, Any]] = None
    # Phase 1 Task 8: corridor pooling is the only path -- the widening
    # ladder IS the segment-level recovery mechanism now (it replaced
    # the legacy relaxation-attempts loop, which tried different
    # dj-bridging cfg variants, not corridor width; that loop and the
    # `relaxation_attempts` list it consumed were deleted). One call,
    # one baseline cfg; the ladder itself handles retrying at wider
    # corridor widths internally.
    if not _deadline_exceeded_at_segment_start:
        _attempt_result = run_corridor_widening_ladder(
            ctx,
            cfg_base=cfg_base,
            segment_allow_detours=segment_allow_detours_base,
            segment_g_targets=_g_targets,
            segment_g_targets_dense=_g_targets_dense,
            pier_a=pier_a,
            pier_b=pier_b,
            interior_len=interior_len,
            pier_a_id=pier_a_id,
            pier_b_id=pier_b_id,
            seg_idx=seg_idx,
            recent_boundary_artists=artists.recent_for_segment(seg_idx, state.recent_boundary_artists),
        )
        _attempt_path = _attempt_result["segment_path"]
        _seg_relax_attempts.append({
            "attempt_index": 0,
            "label": "corridor_widening_ladder",
            "changes": [],
            "failure_reason": (
                str(_attempt_result["last_failure_reason"])
                if _attempt_path is None else None
            ),
        })
        if _attempt_path is not None:
            _relax_success = 0

    return {
        "attempt_result": _attempt_result,
        "segment_g_targets": _g_targets,
        "segment_g_targets_dense": _g_targets_dense,
        "segment_ladder_diag": _ladder_diag,
        "segment_relaxation_attempts": _seg_relax_attempts,
        "relaxation_success_attempt": _relax_success,
        "cfg_used_for_segment": _cfg_used,
    }


def _choose_length(ctx: BuildContext, segment: SegmentSpec) -> Tuple[int, dict[str, Any]]:
    """Pick the interior length (the nominal one, or a flexed one) and build the segment at it."""
    cfg = ctx.cfg
    state = ctx.state
    transition_metric_context = ctx.spaces.metric_context
    seg_idx = segment.index
    pier_a = segment.pier_a
    pier_b = segment.pier_b

    # Variable bridge length (default OFF -> byte-identical to the even-split path).
    # When ON, each segment's interior length flexes within a band off the nominal
    # even-split length to maximize its worst edge (bottleneck), capped by a
    # deterministic segment count limit. See src/playlist/pier_bridge/var_bridge.py.
    _vbl = bool(getattr(cfg, "variable_bridge_length", False))
    if _vbl:
        from src.playlist.pier_bridge.var_bridge import (
            choose_segment_length,
            segment_bottleneck,
        )
        _vbl_k = int(getattr(cfg, "variable_bridge_flex", 2))
        _vbl_good = float(getattr(cfg, "variable_bridge_min_edge", 0.30))
        _vbl_eps = float(getattr(cfg, "variable_bridge_epsilon", 0.02))
        _vbl_max_flex = int(getattr(cfg, "variable_bridge_max_flex_segments", 3))

        def _edge_T(a: int, c: int) -> float:
            return float(
                score_transition_edge(transition_metric_context, int(a), int(c)).get("T", 0.0)
            )

    # Select the interior length and build the primary attempt. OFF -> one build
    # at the even-split nominal (byte-identical). ON -> greedy bottleneck-maximizing
    # flex within the running-total band, capped by a deterministic segment count.
    nominal = int(segment.nominal_length)
    if not _vbl:
        _seg_build = _build_at_length(ctx, segment, nominal)
        interior_len = nominal
    else:
        # ADD-only: never shorten a segment. lo == nominal; may lengthen up to
        # +variable_bridge_flex. No length budget (track count is not a target).
        lo = nominal
        hi = nominal + _vbl_k
        # Deterministic cap: once max-flex-segments have flexed, force nominal.
        if state.flexed_segments >= _vbl_max_flex:
            lo = hi = nominal

        _vbl_builds: list[tuple[int, bool]] = []   # (length, had_path) — logging only

        def _build_and_score(length: int) -> tuple[dict[str, Any], float]:
            r = _build_at_length(ctx, segment, length)
            ar = r["attempt_result"]
            p = ar["segment_path"] if ar is not None else None
            if p:
                nodes = [int(pier_a), *[int(x) for x in p], int(pier_b)]
                b = segment_bottleneck(nodes, _edge_T)[0]
            else:
                b = float("-inf")
            _vbl_builds.append((int(length), bool(p)))
            return (r, b)

        _vbl_stop = bool(getattr(cfg, "variable_bridge_stop_on_no_path", True))
        chosen_len, _seg_build, _vbl_seg_flexed = choose_segment_length(
            nominal, lo, hi, _build_and_score,
            good_enough=_vbl_good, eps=_vbl_eps,
            stop_on_no_path=_vbl_stop,
        )
        _vbl_candidates = hi - lo + 1
        _vbl_failed = [ln for ln, ok in _vbl_builds if not ok]
        if _vbl_stop and _vbl_failed and len(_vbl_builds) < _vbl_candidates:
            logger.info(
                "Var-bridge seg %d: no path at interior=%d — stopped probing "
                "(built %d of %d candidate lengths, skipped %d)",
                seg_idx, _vbl_failed[0],
                len(_vbl_builds), _vbl_candidates,
                _vbl_candidates - len(_vbl_builds),
            )
        if _vbl_seg_flexed:
            state.flexed_segments += 1
        interior_len = int(chosen_len)
        logger.info(
            "Var-bridge seg %d: nominal=%d chosen=%d flexed=%s (%d/%d) [add-only]",
            seg_idx, nominal, chosen_len,
            _vbl_seg_flexed, state.flexed_segments, _vbl_max_flex,
        )
    return interior_len, _seg_build


def build_segment(ctx: BuildContext, segment: SegmentSpec) -> SegmentBuild:
    """Build one segment: its genre targets, its length, and the accepted attempt's results."""
    cfg = ctx.cfg
    state = ctx.state
    seg_idx = segment.index
    corridor_logged_segments = state.corridor_logged_segments
    corridor_segments_diag = state.corridor_diags
    corridor_segment_members_union = state.corridor_members_union

    interior_len, _seg_build = _choose_length(ctx, segment)

    # Unpack the chosen-length build into the loop-body locals the downstream
    # fallback tiers + diagnostics consume (exactly as the inline relax loop did).
    segment_g_targets = _seg_build["segment_g_targets"]
    segment_g_targets_dense = _seg_build["segment_g_targets_dense"]
    segment_ladder_diag = _seg_build["segment_ladder_diag"]
    segment_relaxation_attempts = _seg_build["segment_relaxation_attempts"]
    relaxation_success_attempt = _seg_build["relaxation_success_attempt"]
    cfg_used_for_segment = _seg_build["cfg_used_for_segment"]
    attempt_result = _seg_build["attempt_result"]

    # Health line (Task 9 fix — once-per-segment health line + diagnostics
    # entry, Task 3's F7 contract): emitted HERE, after the interior
    # length has been chosen, not inside `run_corridor_widening_ladder`
    # itself. When variable_bridge_length is on, `choose_segment_length`
    # may have invoked that ladder several times for this same seg_idx —
    # once per candidate length, each with its own independently-run
    # widening ladder — before settling on `interior_len` above.
    # `attempt_result` here is the ACCEPTED length's own attempt, so
    # logging from its `corridor_health_diag` (set by the ladder wrapper)
    # guarantees the health line + `corridor_segments` diagnostics always
    # describe the corridor that actually supplied this segment's
    # emitted tracks, even under var-bridge re-entry. `corridor_logged_
    # segments` keeps the once-per-segment-index invariant explicit.
    if attempt_result is not None and seg_idx not in corridor_logged_segments:
        corridor_logged_segments.add(seg_idx)
        _health_diag = dict(attempt_result.get("corridor_health_diag") or {})
        _health_diag.setdefault("seg", int(seg_idx))
        logger.info(
            "Corridor[seg %d]: size=%d width=%.2f widened=%d support_a=%.2f "
            "support_b=%.2f threshold=%.3f capped=%s",
            int(seg_idx),
            int(_health_diag.get("size", 0)),
            float(_health_diag.get("width", 0.0)),
            int(_health_diag.get("widened", 0)),
            float(_health_diag.get("support_a", 0.0)),
            float(_health_diag.get("support_b", 0.0)),
            float(_health_diag.get("threshold", 0.0)),
            bool(_health_diag.get("capped", False)),
        )
        corridor_segments_diag.append(_health_diag)

    segment_path: Optional[List[int]] = None
    last_segment_candidates: List[int] = []
    last_candidate_artist_keys: Dict[int, str] = {}
    last_segment_pool_cache: Optional[Dict[str, Any]] = None
    last_failure_reason: Optional[str] = None
    chosen_bridge_floor = float(cfg.bridge_floor)
    backoff_attempts: list[float] = [float(cfg.bridge_floor)]
    backoff_used_count = 0
    widened_search_used = False
    expansions = 0
    pool_size_initial = 0
    pool_size_final = 0
    beam_width_used = cfg.initial_beam_width
    soft_genre_penalty_hits_segment = 0
    soft_genre_penalty_edges_scored_segment = 0
    local_sonic_stats_segment: Dict[str, Any] = {}
    # Pre-initialize variables that are set from attempt_result so that an early
    # break (e.g. deadline exceeded before any attempt ran) doesn't leave them
    # unbound for the downstream diagnostics code.
    last_waypoint_stats: Dict[str, Any] = {}
    last_pool_diag: Dict[str, Any] = {}
    segment_edge_components: List[dict] = []

    if attempt_result is not None:
        segment_path = attempt_result["segment_path"]
        chosen_bridge_floor = float(attempt_result["chosen_bridge_floor"])
        backoff_used_count = int(attempt_result["backoff_used_count"])
        backoff_attempts = list(attempt_result.get("backoff_attempts") or [])
        widened_search_used = bool(attempt_result["widened_search_used"])
        expansions = int(attempt_result["expansions"])
        pool_size_initial = int(attempt_result["pool_size_initial"])
        pool_size_final = int(attempt_result["pool_size_final"])
        beam_width_used = int(attempt_result["beam_width_used"])
        soft_genre_penalty_hits_segment = int(attempt_result["soft_genre_penalty_hits_segment"])
        soft_genre_penalty_edges_scored_segment = int(attempt_result["soft_genre_penalty_edges_scored_segment"])
        local_sonic_stats_segment = dict(attempt_result.get("local_sonic_stats_segment", {}))
        last_failure_reason = attempt_result["last_failure_reason"]
        last_segment_candidates = list(attempt_result["last_segment_candidates"])
        # Edge-repair reseat (Task 5): fold this segment's FINAL corridor
        # membership (post-widening-ladder -- see RunState.corridor_members_union)
        # into the whole-generation union edge repair will draw from.
        corridor_segment_members_union.update(int(i) for i in last_segment_candidates)
        last_candidate_artist_keys = dict(attempt_result["last_candidate_artist_keys"])
        pool_cache = attempt_result.get("segment_pool_cache")
        last_segment_pool_cache = dict(pool_cache) if pool_cache is not None else None
        last_waypoint_stats = dict(attempt_result.get("last_waypoint_stats", {}))
        last_pool_diag = dict(attempt_result.get("last_pool_diag", {}))
        segment_edge_components = list(attempt_result.get("edge_components") or [])

    return SegmentBuild(
        path=segment_path,
        interior_len=interior_len,
        candidates=last_segment_candidates,
        candidate_artist_keys=last_candidate_artist_keys,
        pool_cache=last_segment_pool_cache,
        failure_reason=last_failure_reason,
        bridge_floor=chosen_bridge_floor,
        backoff_attempts=backoff_attempts,
        backoff_used_count=backoff_used_count,
        widened_search_used=widened_search_used,
        expansions=expansions,
        pool_size_initial=pool_size_initial,
        pool_size_final=pool_size_final,
        beam_width_used=beam_width_used,
        soft_genre_penalty_hits=soft_genre_penalty_hits_segment,
        soft_genre_penalty_edges_scored=soft_genre_penalty_edges_scored_segment,
        local_sonic_stats=local_sonic_stats_segment,
        waypoint_stats=last_waypoint_stats,
        pool_diag=last_pool_diag,
        edge_components=segment_edge_components,
        ladder_diag=segment_ladder_diag,
        relaxation_attempts=segment_relaxation_attempts,
        relaxation_success_attempt=relaxation_success_attempt,
        cfg_used=cfg_used_for_segment,
    )
