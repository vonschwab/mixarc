"""The tail re-optimization of a finished pier-bridge segment, and the edge scores it shares with later stages.

``improve_segment_tail`` re-opens the last two slots of a segment's accepted path and picks the
pair that maximizes the window's weakest edge, from the segment's own candidate pool, honoring
the artist rules (cap ledger, min_gap window, upcoming piers).  It reads the segment's
``SegmentBuild`` and, when a better tail exists, changes ``build.path`` in place on a copy.
``_compute_edge_scores`` scores a path's worst and mean edge for the diagnostics and the repair.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Set, Tuple

import numpy as np

from src.playlist.pier_bridge.build_context import (
    BuildContext,
    SegmentBuild,
    SegmentSpec,
    logger,
)
from src.playlist.pier_bridge.artist_rules import ArtistRules
from src.playlist.pier_bridge.config import PierBridgeConfig, _compute_transition_score
from src.playlist.pier_bridge.repair_triggers import compute_relative_trigger_floor
from src.playlist.pier_bridge.tail_dp import optimize_segment_tail
from src.playlist.transition_metrics import TransitionMetricContext, score_transition_edge


def _compute_edge_scores(
    path: List[int],
    X_full: np.ndarray,
    X_start: Optional[np.ndarray],
    X_mid: Optional[np.ndarray],
    X_end: Optional[np.ndarray],
    cfg: PierBridgeConfig,
    metric_context: Optional[TransitionMetricContext] = None,
) -> Tuple[float, float]:
    """Compute worst and mean edge scores for a path."""
    if len(path) < 2:
        return (1.0, 1.0)

    scores = []
    for i in range(len(path) - 1):
        if metric_context is not None:
            score = float(score_transition_edge(metric_context, path[i], path[i + 1]).get("T"))
        else:
            score = _compute_transition_score(
                path[i], path[i + 1], X_full, X_start, X_mid, X_end, cfg
            )
        scores.append(score)

    return (min(scores), sum(scores) / len(scores))


def _tail_pair_check(
    artists: ArtistRules,
    td_window: int,
    td_prefix_cap_keys: List[Set[str]],
    td_recent_keys: Set[str],
    min_gap: int,
) -> Callable[[int, int], bool]:
    """The pair check handed to the tail search; it reads the cap ledger when it is called."""

    def _tail_dp_is_allowed_pair(x: int, y: int) -> bool:
        try:
            x = int(x)
            y = int(y)
            two_slot = td_window == 2
            if two_slot and x == y:
                return False
            # Cap first, and independent of min_gap: the new tail
            # plus the kept prefix must fit the playlist-wide cap.
            # (min_gap alone missed this whenever the kept prefix
            # was longer than the gap window.)
            if artists.ledger.active:
                td_new_cap_keys = [artists.identity_keys(x)]
                if two_slot:
                    td_new_cap_keys.append(artists.identity_keys(y))
                if artists.ledger.would_exceed(
                    *td_prefix_cap_keys, *td_new_cap_keys
                ):
                    return False
            x_keys = artists.keys_for_cap(x)
            y_keys = artists.keys_for_cap(y) if two_slot else set()
            if two_slot and int(min_gap) > 0 and (x_keys & y_keys):
                return False
            if int(min_gap) > 0:
                if x_keys & td_recent_keys:
                    return False
                if two_slot and (y_keys & td_recent_keys):
                    return False
            return True
        except Exception:
            return False

    return _tail_dp_is_allowed_pair


def _reopen_tail(
    ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild, segment_path: List[int]
) -> None:
    """Search for a better landing pair and, when one is found, swap it into a copy of the path."""
    request = ctx.request
    bundle = request.bundle
    min_gap = request.min_gap
    cfg = ctx.cfg
    state = ctx.state
    artists = ctx.artists
    seed_indices = ctx.seeds.indices
    global_used = state.used_tracks
    all_segments = state.segments
    replacement_penalty = ctx.tracks.replacement_penalty
    replacement_weight = ctx.tracks.replacement_weight
    X_full_tr_norm = ctx.spaces.X_full_tr_norm
    X_start_tr_norm = ctx.spaces.X_start_tr_norm
    X_mid_tr_norm = ctx.spaces.X_mid_tr_norm
    X_end_tr_norm = ctx.spaces.X_end_tr_norm
    transition_metric_context = ctx.spaces.metric_context
    seg_idx = segment.index
    pier_a = segment.pier_a
    pier_b = segment.pier_b
    last_segment_candidates = build.candidates

    segment_path = list(segment_path)
    build.path = segment_path  # the copy is what survives from here on, also when a later line raises
    td_window = min(2, len(segment_path))
    td_kept_prefix = list(segment_path[:-td_window]) if td_window else list(segment_path)

    # Interior-banned artist identities (seed/pier artists), reusing
    # the same construction the edge-repair pass uses below.
    td_banned_artist_keys: Set[str] = set()
    if bool(cfg.disallow_seed_artist_in_interiors) or bool(cfg.disallow_pier_artists_in_interiors):
        for td_sidx in seed_indices:
            td_banned_artist_keys |= artists.keys_for_cap(int(td_sidx))

    # Candidate prefilter: the segment's own pool, minus used tracks
    # (cross-segment), the current segment's kept-prefix tracks, the
    # piers, and interior-banned artists. The two tail tracks being
    # replaced are intentionally NOT excluded (a candidate equal to
    # the current occupant is a harmless no-op swap).
    td_exclude = set(int(i) for i in td_kept_prefix) | {int(pier_a), int(pier_b)}
    td_candidates = [
        int(c) for c in last_segment_candidates
        if int(c) not in global_used
        and int(c) not in td_exclude
        and not (artists.keys_for_cap(int(c)) & td_banned_artist_keys)
    ]
    # Playlist-wide artist cap: drop cap-spent artists (seed/pier
    # artists included), and remember what this segment's KEPT
    # prefix already spends -- those picks are not on the ledger
    # until the segment is committed, so the pair check below has
    # to count them itself.
    td_candidates = artists.drop_cap_blocked(td_candidates)
    td_prefix_cap_keys = [artists.identity_keys(int(i)) for i in td_kept_prefix]

    # "Assembled playlist so far" = all prior committed segments
    # (all_segments has not yet been appended-to for this segment)
    # + the kept prefix of this segment. Used for the trailing
    # min_gap recency window (a rolling window of the last
    # min_gap identity keys; same pattern the deleted
    # _enforce_min_gap_global backstop used).
    td_assembled_so_far: List[int] = []
    for td_ci, td_cseg in enumerate(all_segments):
        if td_ci == 0:
            td_assembled_so_far.extend(td_cseg)
        else:
            td_assembled_so_far.extend(td_cseg[1:])
    if not td_assembled_so_far or int(td_assembled_so_far[-1]) != int(pier_a):
        td_assembled_so_far.append(int(pier_a))

    td_recent_source = td_assembled_so_far + td_kept_prefix
    td_recent_keys: Set[str] = set()
    if int(min_gap) > 0:
        for td_ridx in td_recent_source[-int(min_gap):]:
            td_recent_keys |= artists.keys_for_cap(int(td_ridx))
    # Forward-pier gap enforcement (choke point, 91e7d91): every
    # other placement mechanism -- the corridor pool's artist
    # gate, the beam's recent_global_artists, micro-pier, and the
    # terminal-greedy fallback -- reads blocked artists through
    # artists.recent_for_segment, which folds in both
    # the backward boundary window AND upcoming (not-yet-reached)
    # pier/waypoint artists within min_gap. Tail-DP re-optimizes
    # AFTER those mechanisms run and built td_recent_keys from
    # only its own (more precise, since it includes this
    # segment's own kept prefix) backward window -- missing the
    # forward half entirely, so a swap could still land a
    # same-artist track within min_gap of an UPCOMING pier. Union
    # in the choke point's view rather than replace: it can only
    # ADD candidates to the blocked set, so is_allowed_pair can
    # only refuse a swap it previously would have allowed, never
    # force one that wasn't already going to be picked
    # (never-worse semantics are preserved -- optimize_segment_tail
    # falls back to the beam's own (already forward-safe) choice
    # whenever no allowed candidate beats it).
    td_recent_keys |= set(artists.recent_for_segment(seg_idx, state.recent_boundary_artists) or [])

    _tail_dp_is_allowed_pair = _tail_pair_check(
        artists, td_window, td_prefix_cap_keys, td_recent_keys, min_gap
    )

    # Relative trigger (Phase 2 Task 2): the effective floor is
    # max(tail_dp_floor, segment_mean_T - tail_dp_relative_epsilon),
    # so a landing that clears the absolute floor but sits well
    # below its OWN segment's realized level still re-opens the
    # search (docs/corridor_baseline/phase2_mechanism_probes.md --
    # PC seg 4's 0.394 cleared tail_dp_floor=0.3 with an unused
    # ~0.7-0.8-class connector in-pool). segment_mean_T reads the
    # SAME currency (score_transition_edge's "T") as old_min inside
    # optimize_segment_tail, computed over the pre-swap segment
    # path so the reference isn't polluted by the swap it may gate.
    _td_full_segment_pre = [int(pier_a)] + [int(i) for i in segment_path] + [int(pier_b)]
    _, td_segment_mean_T = _compute_edge_scores(
        _td_full_segment_pre, X_full_tr_norm, X_start_tr_norm, X_mid_tr_norm,
        X_end_tr_norm, cfg, metric_context=transition_metric_context,
    )
    td_trigger = compute_relative_trigger_floor(
        base_floor=float(getattr(cfg, "tail_dp_floor", 0.30)),
        reference_mean=float(td_segment_mean_T),
        relative_epsilon=float(getattr(cfg, "tail_dp_relative_epsilon", 0.25)),
    )
    logger.debug(
        "Tail-DP seg %d: trigger floor=%.3f (source=%s, base=%.2f, "
        "relative_threshold=%.3f, segment_mean_T=%.3f)",
        seg_idx, td_trigger.effective_floor, td_trigger.source,
        float(getattr(cfg, "tail_dp_floor", 0.30)), td_trigger.relative_threshold,
        float(td_segment_mean_T),
    )

    td_swap = optimize_segment_tail(
        transition_metric_context,
        segment_path=segment_path,
        pier_a=int(pier_a),
        pier_b=int(pier_b),
        candidates=td_candidates,
        epsilon=float(getattr(cfg, "tail_dp_epsilon", 0.02)),
        is_allowed_pair=_tail_dp_is_allowed_pair,
        floor=float(td_trigger.effective_floor),
        candidate_penalty=replacement_penalty,
        penalty_weight=replacement_weight,
    )
    if td_swap is not None:
        td_old_tail = tuple(int(i) for i in segment_path[-td_window:])
        segment_path[-td_window:] = list(td_swap.new_tail)
        state.tail_dp_applied_segments += 1
        try:
            td_old_ids = [str(bundle.track_ids[i]) for i in td_old_tail]
            td_new_ids = [str(bundle.track_ids[i]) for i in td_swap.new_tail]
        except Exception:
            td_old_ids = [str(i) for i in td_old_tail]
            td_new_ids = [str(i) for i in td_swap.new_tail]
        logger.info(
            "Tail-DP seg %d: window min %.3f -> %.3f (swapped [%s] -> [%s]) "
            "[trigger=%s floor=%.3f]",
            seg_idx,
            float(td_swap.old_min),
            float(td_swap.new_min),
            ", ".join(td_old_ids),
            ", ".join(td_new_ids),
            td_trigger.source,
            float(td_trigger.effective_floor),
        )


def improve_segment_tail(ctx: BuildContext, segment: SegmentSpec, build: SegmentBuild) -> None:
    """Re-open the last slots of the segment's path and keep the best allowed landing.

    Tail-DP endgame (spec 2026-07-02): re-open the last min(2, interior)
    slots of the just-finalized segment and exactly maximize the window
    min-edge (T) over the segment's own candidate pool. Runs AFTER
    var-bridge finalizes the path and BEFORE the segment is recorded and
    committed, so every downstream consumer (diagnostics, the used-track
    commit, audits) sees the re-optimized path. Never-worse
    by construction (tail_dp.optimize_segment_tail); never raises — any
    internal error here is caught and logged, leaving the path as-is.

    Corridor reseat (Task 5, design spec §3: "candidate universe becomes
    the segment's corridor, including widened material"): the candidates
    are filtered from ``build.candidates``, which for
    pooling_mode=="corridor" already IS this segment's FINAL (post-
    widening-ladder) corridor membership -- the ladder's accepted
    attempt sets it (see `attempt_result["last_segment_candidates"]`
    unpacked into ``SegmentBuild.candidates``, and `_run_segment_attempts`'s own
    `last_segment_candidates = list(segment_candidates)` assignment,
    where `segment_candidates` came straight from
    `_build_corridor_segment_pool`). No separate plumbing was needed:
    this reseat was already correct as of Task 3/4's existing
    `last_segment_candidates` chain -- pinned by a regression test
    (test_corridor_pooling.py) rather than new code.
    """
    cfg = ctx.cfg
    state = ctx.state
    seg_idx = segment.index
    segment_path = build.path

    if bool(getattr(cfg, "tail_dp_enabled", False)) and segment_path:
        state.tail_dp_attempted_segments += 1
        try:
            _reopen_tail(ctx, segment, build, segment_path)
        except Exception:
            logger.warning(
                "Tail-DP: internal error on segment %d; keeping original segment tail",
                seg_idx,
                exc_info=True,
            )
