"""The fallback placement of a pier-bridge segment whose search found no path.

``note_relaxation_limits`` runs for every segment: it logs a pool too small to fill the interior,
checks the wall-clock relaxation budget and records the dj relaxation attempts.
``place_fallback_path`` tries a micro-pier split and then the guaranteed terminal fill, both
honoring the artist rules; ``infeasible_result`` is what the build returns when the segment
still has no path.  They read the segment's ``SegmentBuild`` and fill its ``path``.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Set

import numpy as np

from src.playlist.pier_bridge.build_context import (
    BuildContext,
    SegmentBuild,
    SegmentSpec,
    logger,
)
from src.playlist.pier_bridge.config import PierBridgeResult
from src.playlist.pier_bridge.micro_pier import (
    _attempt_micro_pier_split,
    _micro_pier_candidate_pool,
    _should_attempt_micro_pier,
)
from src.playlist.pier_bridge.segment_loop import _SEGMENT_RELAXATION_BUDGET_S
from src.playlist.replacement_memory import drop_full_strength
from src.playlist.run_audit import RunAuditEvent, now_utc_iso


def _order_avoiding_adjacent_artist(
    entries: list[tuple[int, float, float]],
    artist_key_fn: "Callable[[int], Set[str]]",
    blocked_artist_keys: Optional[Set[str]],
) -> list[int]:
    """Greedily order (idx, score, sb) tuples (already in progress order) so that no
    two adjacent tracks share an artist identity key, including against the previous
    segment's boundary artists (``blocked_artist_keys`` seeds the "previous" slot).
    Best-effort and never-fail: if a same-artist pick is unavoidable it is placed
    anyway — a track is never dropped."""
    remaining = list(entries)
    result: list[int] = []
    prev_keys: Set[str] = set(blocked_artist_keys or ())
    while remaining:
        pick = 0
        for j, entry in enumerate(remaining):
            ks = artist_key_fn(entry[0]) or set()
            if not (ks & prev_keys):
                pick = j
                break
        chosen = remaining.pop(pick)
        result.append(chosen[0])
        prev_keys = artist_key_fn(chosen[0]) or set()
    return result


def _greedy_terminal_path(
    candidates: list[int], global_used: "Set[int]", pier_a: int, pier_b: int,
    interior_len: int, X_full_norm: np.ndarray,
    X_genre_norm: Optional[np.ndarray] = None, genre_weight: float = 0.0,
    artist_key_fn: "Optional[Callable[[int], Set[str]]]" = None,
    blocked_artist_keys: Optional[Set[str]] = None,
    artist_allowance_fn: "Optional[Callable[[str], int]]" = None,
    replacement_penalty: Optional[np.ndarray] = None,
    replacement_weight: float = 0.0,
) -> Optional[list[int]]:
    """Last-resort placement that cannot fail while >= interior_len usable tracks exist.

    ``artist_allowance_fn`` (the playlist-wide artist cap, "One Each"): when given,
    maps an artist identity key to how many MORE tracks that artist may still
    have. It is a hard limit -- a candidate whose artist has no allowance left is
    never picked, the in-segment escalation below never exceeds it, and if the
    interior cannot be filled within it this returns None (the caller reports the
    segment infeasible) instead of falling through to the undiversified pool.
    Requires ``artist_key_fn``.

    Picks the interior_len tracks with the best blended cosine to both piers, then
    orders them by increasing sonic similarity to pier_b so the segment progresses
    toward B. The selection score is
        (1 - genre_weight) * mean_sonic_cos(piers) + genre_weight * mean_genre_cos(piers)
    so an infeasible segment is no longer filled on sonic similarity alone (MERT cosine
    is perceptually unreliable across dissimilar anchors). With genre_weight <= 0 or no
    genre matrix this reduces to the legacy sonic-only behavior, preserving the
    never-fail guarantee (selection never drops candidates, only reweights them).
    Excludes already-used tracks, the piers, duplicates, out-of-range, and NaN/inf-scored
    candidates (zero-vector rows) so the sort can never raise.

    When ``artist_key_fn`` is given, selection enforces artist DIVERSITY — diversity is
    a hard constraint, so the terminal fallback must honor it too: a per-artist cap is
    applied (starting at 1) and escalated only as far as needed to fill interior_len,
    and the result is ordered to avoid adjacent same-artist tracks (and against the
    previous segment's ``blocked_artist_keys``). This is what stops the fallback from
    clustering e.g. three tracks by one artist back-to-back. With ``artist_key_fn=None``
    the legacy top-score ordering is preserved exactly.
    """
    if interior_len <= 0:
        return []
    # Replacement memory: a full-strength replaced track is not used while another
    # candidate exists (this fill cannot score, so it skips instead).
    candidates = drop_full_strength(candidates, replacement_penalty, weight=replacement_weight)
    n = int(X_full_norm.shape[0])
    a_vec = X_full_norm[pier_a]
    b_vec = X_full_norm[pier_b]
    w = float(min(max(genre_weight, 0.0), 1.0))
    use_genre = (
        w > 0.0
        and X_genre_norm is not None
        and int(X_genre_norm.shape[0]) == n
    )
    ga_vec = X_genre_norm[pier_a] if use_genre else None
    gb_vec = X_genre_norm[pier_b] if use_genre else None
    pool: list[tuple[int, float, float]] = []
    seen: set[int] = set()
    for raw in candidates:
        i = int(raw)
        if i in seen or i in global_used or i == pier_a or i == pier_b or not (0 <= i < n):
            continue
        sa = float(np.dot(X_full_norm[i], a_vec))
        sb = float(np.dot(X_full_norm[i], b_vec))
        if not (math.isfinite(sa) and math.isfinite(sb)):
            continue
        sonic_blend = 0.5 * sa + 0.5 * sb
        score = sonic_blend
        if use_genre:
            ga = float(np.dot(X_genre_norm[i], ga_vec))
            gb = float(np.dot(X_genre_norm[i], gb_vec))
            genre_blend = (0.5 * ga + 0.5 * gb) if (math.isfinite(ga) and math.isfinite(gb)) else 0.0
            score = (1.0 - w) * sonic_blend + w * genre_blend
        seen.add(i)
        pool.append((i, score, sb))
    if len(pool) < interior_len:
        return None
    pool.sort(key=lambda t: t[1], reverse=True)

    if artist_key_fn is None:
        # Legacy: top-interior_len by score, ordered by progress toward B.
        chosen = pool[:interior_len]
        chosen.sort(key=lambda t: t[2])  # ascending sonic sim-to-pier_b = progress toward B
        return [t[0] for t in chosen]

    # Artist-diverse selection: apply a per-artist cap (diversity is a hard
    # constraint), escalating it only as far as needed to fill interior_len so the
    # never-fail guarantee holds even when too few distinct artists exist.
    selected: list[tuple[int, float, float]] = []
    for cap in range(1, interior_len + 1):
        picked: list[tuple[int, float, float]] = []
        counts: Dict[str, int] = {}
        for entry in pool:
            ks = artist_key_fn(entry[0]) or set()
            if ks and any(counts.get(k, 0) >= cap for k in ks):
                continue
            if artist_allowance_fn is not None and any(
                counts.get(k, 0) >= int(artist_allowance_fn(k)) for k in ks
            ):
                continue
            picked.append(entry)
            for k in ks:
                counts[k] = counts.get(k, 0) + 1
            if len(picked) >= interior_len:
                break
        if len(picked) >= interior_len:
            selected = picked
            break
    if len(selected) < interior_len:
        if artist_allowance_fn is not None:
            return None  # the playlist-wide artist cap is hard; never-fail does not override it
        selected = pool[:interior_len]  # diversity unsatisfiable -> never-fail

    selected.sort(key=lambda t: t[2])  # progress toward B, then break same-artist adjacency
    return _order_avoiding_adjacent_artist(selected, artist_key_fn, blocked_artist_keys)


def note_relaxation_limits(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Log a pool too small to fill the interior, check the relaxation budget, record dj relaxation attempts."""
    cfg = ctx.cfg
    state = ctx.state
    warnings = state.warnings
    deadline = ctx.request.deadline
    seg_idx = segment.index
    relaxation_enabled = segment.relaxation_enabled
    _deadline_exceeded_at_segment_start = segment.deadline_passed
    segment_path = build.path
    interior_len = build.interior_len
    last_segment_candidates = build.candidates
    segment_relaxation_attempts = build.relaxation_attempts
    relaxation_success_attempt = build.relaxation_success_attempt

    # If the segment pool itself is too small to fill the interior, the
    # relaxation tiers below cannot help: they relax beam SCORING floors
    # (transition_floor / genre_arc_floor), not pool ADMISSION, so they would
    # re-run the beam across the whole transition x genre-arc cross-product
    # against the same too-small pool — the "endless cascade" symptom on a
    # starved pool. Skip them and fall straight to the guaranteed-fill
    # fallback placement (place_fallback_path).
    pool_too_small_for_segment = (
        segment_path is None
        and len(last_segment_candidates) < int(interior_len)
    )
    if pool_too_small_for_segment:
        logger.info(
            "Segment %d: pool too small (%d < interior_len %d) after bridge-floor "
            "backoff; floor-relaxation tiers cannot grow the pool — skipping to "
            "fallback placement",
            seg_idx, len(last_segment_candidates), int(interior_len),
        )

    # Wall-clock budget guard: an infeasible-but-nonempty pool makes the beam
    # fail without the floor-relaxation tiers being able to help, and the
    # transition x genre-arc cross-product below can then grind for minutes.
    # Once cumulative build time exceeds the budget, skip the relaxation tiers
    # for this and every later segment and use the fallback placement instead.
    # The shared generation deadline (passed from core.py) takes priority when
    # set; otherwise fall back to the legacy per-build anchor check.
    _now = time.monotonic()
    over_relaxation_budget = (
        _deadline_exceeded_at_segment_start
        or (deadline is not None and _now > deadline)
        or (_now - state.build_start) > state.relaxation_budget_s
    )
    if segment_path is None and over_relaxation_budget and not pool_too_small_for_segment:
        logger.warning(
            "Segment %d: floor-relaxation budget (%.0fs) exceeded — skipping "
            "relaxation tiers, using fallback placement to stay within the "
            "generation time budget",
            seg_idx, _SEGMENT_RELAXATION_BUDGET_S,
        )

    # Phase 1 Task 8: the legacy transition-floor and genre-arc-floor
    # relaxation tiers were deleted. Both were already gated
    # `pooling_mode != "corridor"` (never-fired under corridor by
    # construction, per the "double-ladder" rationale in
    # segment_search._bridge_floor_attempts) and are now provably unreachable
    # since pooling_mode is always "corridor". The corridor widening
    # ladder (run_corridor_widening_ladder) remains the sole
    # segment-level recovery mechanism.

    if relaxation_enabled and bool(cfg.dj_relaxation_emit_warnings):
        warnings.append({
            "type": "dj_relaxation_attempts",
            "scope": "segment",
            "segment_index": int(seg_idx),
            "message": "DJ relaxation attempts executed.",
            "attempts": list(segment_relaxation_attempts),
            "success_attempt": relaxation_success_attempt,
        })


def _micro_pier_path(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> Optional[List[int]]:
    """Split the segment at a micro-pier from its candidate pool; the split path, or None."""
    request = ctx.request
    spaces = ctx.spaces
    bundle = request.bundle
    cfg = ctx.cfg
    state = ctx.state
    artists = ctx.artists
    warnings = state.warnings
    seg_idx = segment.index
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    interior_len = build.interior_len
    last_segment_candidates = build.candidates
    last_segment_pool_cache = build.pool_cache
    last_candidate_artist_keys = build.candidate_artist_keys
    cfg_used_for_segment = build.cfg_used
    beam_width_used = build.beam_width_used
    micro_pier_diag = build.micro_pier_diag
    seed_artist_keys = artists.seed_artist_keys
    artist_identity_cfg = request.artist_identity_cfg
    popularity_values = request.popularity_values
    X_full_tr_norm = spaces.X_full_tr_norm
    X_full_norm = spaces.X_full_norm
    X_start_tr_norm = spaces.X_start_tr_norm
    X_mid_tr_norm = spaces.X_mid_tr_norm
    X_end_tr_norm = spaces.X_end_tr_norm
    X_genre_norm = spaces.X_genre_norm
    X_genre_norm_idf = spaces.X_genre_norm_idf
    X_genre_raw = spaces.X_genre_raw
    X_genre_smoothed = spaces.X_genre_smoothed
    genre_idf = spaces.genre_idf
    genre_graph = spaces.genre_graph
    transition_metric_context = spaces.metric_context
    replacement_penalty = ctx.tracks.replacement_penalty
    replacement_weight = ctx.tracks.replacement_weight

    candidates = artists.drop_cap_blocked(_micro_pier_candidate_pool(
        cfg.dj_micro_piers_candidate_source,
        last_segment_candidates,
        last_segment_pool_cache,
    ))
    micro_path = _attempt_micro_pier_split(
        pier_a=pier_a,
        pier_b=pier_b,
        interior_length=interior_len,
        candidates=candidates,
        X_full=X_full_tr_norm,
        X_full_norm=X_full_norm,
        X_start=X_start_tr_norm,
        X_mid=X_mid_tr_norm,
        X_end=X_end_tr_norm,
        X_genre_norm=X_genre_norm,
        cfg=cfg_used_for_segment,
        beam_width=int(beam_width_used),
        artist_key_by_idx=last_candidate_artist_keys,
        seed_artist_keys=seed_artist_keys,
        recent_global_artists=artists.recent_for_segment(seg_idx, state.recent_boundary_artists),
        durations_ms=bundle.durations_ms,
        artist_identity_cfg=artist_identity_cfg,
        bundle=bundle,
        warnings=warnings,
        X_genre_vocab=getattr(bundle, "genre_vocab", None),
        genre_graph=genre_graph,
        micro_diag=micro_pier_diag,
        X_genre_norm_idf=X_genre_norm_idf,
        X_genre_raw=X_genre_raw,
        X_genre_smoothed=X_genre_smoothed,
        genre_idf=genre_idf,
        transition_metric_context=transition_metric_context,
        popularity_values=popularity_values,
        replacement_penalty=replacement_penalty,
        replacement_weight=replacement_weight,
    )
    return micro_path


def place_fallback_path(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Fill ``build.path`` for a segment without one: micro-pier split first, then the terminal greedy fill.

    Called only when ``build.path`` is None; it stays None when neither can honor the artist rules."""
    cfg = ctx.cfg
    state = ctx.state
    warnings = state.warnings
    artists = ctx.artists
    global_used = state.used_tracks
    deadline = ctx.request.deadline
    infeasible_handling = ctx.request.infeasible_handling
    universe = ctx.tracks.universe
    replacement_penalty = ctx.tracks.replacement_penalty
    replacement_weight = ctx.tracks.replacement_weight
    X_full_norm = ctx.spaces.X_full_norm
    X_genre_norm = ctx.spaces.X_genre_norm
    seg_idx = segment.index
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    pier_a_id = segment.pier_a_id
    pier_b_id = segment.pier_b_id
    relaxation_enabled = segment.relaxation_enabled
    segment_allow_detours = segment.allow_detours
    interior_len = build.interior_len
    last_segment_candidates = build.candidates

    # Skip the micro-pier attempt if the shared generation deadline has passed —
    # go directly to the guaranteed-fill term-pool fallback below.
    _micro_deadline_ok = (deadline is None or time.monotonic() <= deadline)
    if _micro_deadline_ok and _should_attempt_micro_pier(relaxation_enabled=relaxation_enabled, segment_path=build.path):
        if bool(cfg.dj_micro_piers_enabled):
            micro_path = _micro_pier_path(ctx, segment, build)
            if micro_path is not None and len(micro_path) == interior_len:
                build.path = micro_path
                warnings.append({
                    "type": "micro_pier_fallback",
                    "scope": "segment",
                    "segment_index": int(seg_idx),
                    "message": "Inserted micro-pier due to infeasible bridge; consider lowering genre drift, increasing effort, or adding genre metadata.",
                })
    elif bool(cfg.dj_bridging_enabled) and bool(cfg.dj_micro_piers_enabled) and segment_allow_detours:
        micro_path = _micro_pier_path(ctx, segment, build)
        if micro_path is not None and len(micro_path) == interior_len:
            build.path = micro_path

    if build.path is None and infeasible_handling and infeasible_handling.guarantee_feasible:
        _term_pool = last_segment_candidates or list(universe)
        _greedy_genre_w = float(getattr(infeasible_handling, "greedy_genre_weight", 0.0))
        # Diversity is a hard constraint even in the last-resort fallback: pass
        # the identity-key resolver + the boundary artists so the terminal
        # placement cannot cluster same-artist tracks (e.g. 3 in a row).
        _greedy_blocked = set(artists.recent_for_segment(seg_idx, state.recent_boundary_artists) or [])
        # The playlist-wide artist cap stays hard here too: never-fail
        # relaxes the SOFT axes (sonic/genre/pace), not diversity. With
        # a cap active the fallback sees only artists with allowance
        # left, may not exceed that allowance inside the segment, and
        # returns None (-> the segment is reported infeasible) rather
        # than fill with a capped artist.
        _greedy_cap = artists.ledger.cap
        _greedy_counts = artists.ledger.counts
        _greedy_allowance = (
            (lambda key: int(_greedy_cap) - int(_greedy_counts.get(key, 0)))
            if _greedy_cap is not None
            else None
        )
        _greedy_key_fn = artists.identity_keys if _greedy_cap is not None else artists.keys_for_cap
        _greedy = _greedy_terminal_path(
            artists.drop_cap_blocked(_term_pool), global_used, int(pier_a), int(pier_b),
            int(interior_len), X_full_norm,
            X_genre_norm=X_genre_norm, genre_weight=_greedy_genre_w,
            artist_key_fn=_greedy_key_fn, blocked_artist_keys=_greedy_blocked,
            artist_allowance_fn=_greedy_allowance,
            replacement_penalty=replacement_penalty, replacement_weight=replacement_weight,
        )
        if _greedy is None:
            _greedy = _greedy_terminal_path(
                artists.drop_cap_blocked(universe), global_used, int(pier_a), int(pier_b),
                int(interior_len), X_full_norm,
                X_genre_norm=X_genre_norm, genre_weight=_greedy_genre_w,
                artist_key_fn=_greedy_key_fn, blocked_artist_keys=_greedy_blocked,
                artist_allowance_fn=_greedy_allowance,
                replacement_penalty=replacement_penalty, replacement_weight=replacement_weight,
            )
        if _greedy is not None:
            build.path = _greedy
            warnings.append({
                "type": "relaxation",
                "scope": "segment",
                "segment_index": int(seg_idx),
                "bridge": f"{pier_a_id} -> {pier_b_id}",
                "relaxed": ["all guideline gates (terminal greedy placement)"],
                "severity": "invariant",
            })


def infeasible_result(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> PierBridgeResult:
    """The failed build for a segment that has no path even after the fallback: audit event, error log, empty result."""
    cfg = ctx.cfg
    request = ctx.request
    audit_enabled = request.audit_enabled
    audit_events = request.audit_events
    infeasible_handling = request.infeasible_handling
    seg_idx = segment.index
    last_failure_reason = build.failure_reason
    backoff_attempts = build.backoff_attempts

    if audit_enabled:
        audit_events.append(
            RunAuditEvent(
                kind="segment_failure",
                ts_utc=now_utc_iso(),
                payload={
                    "segment_index": int(seg_idx),
                    "failure_reason": str(last_failure_reason or "segment infeasible"),
                    "attempted_bridge_floors": [float(x) for x in backoff_attempts],
                },
            )
        )
    if infeasible_handling and infeasible_handling.enabled:
        failure = f"Segment {seg_idx} infeasible under bridge_floor backoff (attempted={backoff_attempts}; last_reason={last_failure_reason})"
    else:
        failure = f"Segment {seg_idx} infeasible under bridge_floor={cfg.bridge_floor}"
    logger.error(failure)
    return PierBridgeResult(
        track_ids=[],
        track_indices=[],
        seed_positions=[],
        segment_diagnostics=[],
        stats={},
        success=False,
        failure_reason=failure,
    )
