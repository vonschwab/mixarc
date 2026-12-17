"""Pure corridor builder — spec section 1 of
docs/superpowers/specs/2026-07-12-corridor-first-pooling-design.md.

Membership: for a candidate x, corridor_score(x) = min(cos(A, x), cos(B, x)); a
candidate is a corridor member when corridor_score(x) >= quantile(min_sims,
width_percentile) — self-calibrating per anchor pair (no fixed global floor).

Ranking: harmonic mean of (sim_a, sim_b), optionally blended with a genre
harmonic mean. The hmean formula (and the blend combination) are copied
VERBATIM from src/playlist/segment_pool_builder.py so this module's scoring
semantics are byte-identical to the pre-existing segment-pool builder:

  - Base hmean: segment_pool_builder.py:334-337
    (SegmentPoolBuilder._compute_bridge_score, non-experimental branch)
        denom = sim_a + sim_b
        hmean = 0.0 if denom <= 1e-9 else (2.0 * sim_a * sim_b) / denom
  - Genre blend: segment_pool_builder.py:592-598
    (SegmentPoolBuilder._compute_bridge_scores, per-candidate loop)
        g_a_i = max(0.0, float(genre_to_a[i]))
        g_b_i = max(0.0, float(genre_to_b[i]))
        denom = g_a_i + g_b_i
        genre_hmean = 0.0 if denom <= 1e-9 else (2.0 * g_a_i * g_b_i) / denom
        score = (1.0 - genre_w) * score + genre_w * genre_hmean
  - Tie-break (score desc, then global index asc): segment_pool_builder.py:602-605
        passing_sorted = sorted(passing, key=lambda i: (-float(bridge_sim[i]), int(i)))
  - Guaranteed-first final selection (force_include never evicted by the cap):
    segment_pool_builder.py:1020-1116 (_select_final_candidates) — guaranteed
    candidates are inserted ahead of the segment_pool_max truncation of the
    ordinary ranked fill, so the cap only ever truncates the non-guaranteed
    portion.

This module is pure: numpy only, no config objects, no bundle, no logging (the
caller logs) and deterministic for fixed inputs.

Deviation from the Task 1 brief's literal signature (documented, not tested by
the 8 required unit tests, all of which pass genre_blend_weight=0.0): the
brief's interface block gives `X_genre_dense` as the only genre-blend input,
aligned with `X_norm` (the universe rows). The reference implementation this
module must byte-match also needs the *anchors'* genre vectors (it reads
`X_genre_dense[pier_a]` / `[pier_b]` from a library-wide dense genre matrix).
Since piers are not guaranteed to be part of the eligible universe passed as
`X_norm`/`X_genre_dense` here, this module accepts two additional *optional*
keyword-only parameters, `genre_vec_a`/`genre_vec_b` (the anchors' own dense
genre vectors), required only when `genre_blend_weight > 0`. This is additive
(default `None`, inert unless genre blending is requested) and does not change
any name or behavior the brief's 8 tests exercise. Flagged for the task-2+
author to confirm or correct against the real caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import numpy as np

from .percentiles import floor_at_percentile


@dataclass(frozen=True)
class CorridorResult:
    indices: np.ndarray          # eligible-universe indices, ranked (hmean desc)
    min_sims: np.ndarray         # min(sim_a, sim_b) per index, aligned
    rank_scores: np.ndarray      # hmean (+ optional genre blend), aligned
    threshold: float             # the min-sim cutoff actually applied
    width_percentile: float      # requested percentile
    capped: bool                 # segment_pool_max truncation applied to the ranked (non-forced) portion
    stats: dict[str, Any]        # size_before_cap, universe_size, anchor_support_a/b


def _hmean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise harmonic mean; 0.0 where a + b <= 1e-9 (never NaN).

    Verbatim (vectorized) from src/playlist/segment_pool_builder.py:334-337 --
    see module docstring for the scalar source and citation.
    """
    denom = a + b
    out = np.zeros_like(denom, dtype=np.float64)
    safe = denom > 1e-9
    out[safe] = (2.0 * a[safe] * b[safe]) / denom[safe]
    return out


def _empty_result(width_percentile: float) -> CorridorResult:
    return CorridorResult(
        indices=np.array([], dtype=np.int64),
        min_sims=np.array([], dtype=np.float64),
        rank_scores=np.array([], dtype=np.float64),
        threshold=0.0,
        width_percentile=float(width_percentile),
        capped=False,
        stats={
            "size_before_cap": 0,
            "universe_size": 0,
            "anchor_support_a": 0.0,
            "anchor_support_b": 0.0,
        },
    )


def build_corridor(
    *,
    vec_a: np.ndarray,           # L2-normalized anchor A (D,)
    vec_b: np.ndarray,           # L2-normalized anchor B (D,)
    X_norm: np.ndarray,          # (N, D) L2-normalized library slice = eligible universe rows
    universe_indices: np.ndarray,  # (N,) bundle indices aligned with X_norm rows
    width_percentile: float,     # e.g. 0.90 -> keep top 10% by min-sim
    segment_pool_max: int,
    genre_blend_weight: float = 0.0,
    X_genre_dense: np.ndarray | None = None,   # aligned with X_norm when blending
    force_include: np.ndarray | None = None,   # bundle indices force-admitted (tag guarantee)
    genre_vec_a: np.ndarray | None = None,     # anchor A's dense genre vector (see module docstring)
    genre_vec_b: np.ndarray | None = None,     # anchor B's dense genre vector (see module docstring)
) -> CorridorResult:
    n = int(X_norm.shape[0])
    if n == 0:
        return _empty_result(width_percentile)

    sim_a = X_norm @ vec_a
    sim_b = X_norm @ vec_b
    min_sims = np.minimum(sim_a, sim_b)
    threshold = floor_at_percentile(min_sims, width_percentile)

    rank_scores = _hmean(sim_a, sim_b)

    if genre_blend_weight > 0.0:
        if X_genre_dense is None or genre_vec_a is None or genre_vec_b is None:
            raise ValueError(
                "genre_blend_weight > 0 requires X_genre_dense, genre_vec_a, and "
                "genre_vec_b -- a configured blend that can't act is a bug, not a "
                "silent no-op."
            )
        genre_w = max(0.0, min(1.0, float(genre_blend_weight)))
        genre_a = np.maximum(0.0, X_genre_dense @ genre_vec_a)
        genre_b = np.maximum(0.0, X_genre_dense @ genre_vec_b)
        genre_hmean = _hmean(genre_a, genre_b)
        rank_scores = (1.0 - genre_w) * rank_scores + genre_w * genre_hmean

    # Anchor support: fraction of each anchor's own top-100 universe neighbors
    # (by raw similarity to that anchor) whose corridor min-sim clears the
    # threshold -- the validated Phase-0a coverage metric.
    k = min(100, n)
    top_a = np.argsort(sim_a)[::-1][:k]
    top_b = np.argsort(sim_b)[::-1][:k]
    anchor_support_a = float(np.mean(min_sims[top_a] >= threshold))
    anchor_support_b = float(np.mean(min_sims[top_b] >= threshold))

    member_local = np.nonzero(min_sims >= threshold)[0]
    # Explicit tie-break: rank score desc, then GLOBAL (universe) index asc --
    # matches segment_pool_builder.py:602-605 regardless of whether
    # universe_indices happens to be ascending. np.lexsort's last key is
    # primary, so (-score) sorts first and the global index breaks ties.
    member_scores = rank_scores[member_local]
    member_global = universe_indices[member_local]
    order = np.lexsort((member_global, -member_scores))
    ranked_local = member_local[order]

    # Resolve force_include to local positions FIRST, independent of the
    # threshold/ranked set, so a forced candidate that also happens to pass
    # the threshold but ranks below the segment_pool_max cutoff is never
    # silently dropped -- mirrors the reference's guaranteed-first final
    # selection (segment_pool_builder.py:1020-1116): the guaranteed set is
    # assembled before the ranked fill is truncated to the cap, so the cap
    # can only ever truncate the non-guaranteed portion.
    forced_local: np.ndarray = np.array([], dtype=np.int64)
    if force_include is not None and len(force_include) > 0:
        lookup = {int(g): i for i, g in enumerate(universe_indices)}
        seen: set[int] = set()
        forced_candidates = []
        for g in force_include:
            local = lookup.get(int(g))
            if local is None or local in seen:
                continue
            seen.add(local)
            forced_candidates.append(local)
        if forced_candidates:
            forced_arr = np.array(forced_candidates, dtype=np.int64)
            f_scores = rank_scores[forced_arr]
            f_global = universe_indices[forced_arr]
            f_order = np.lexsort((f_global, -f_scores))
            forced_local = forced_arr[f_order]

    if forced_local.size:
        ranked_excl_forced = ranked_local[~np.isin(ranked_local, forced_local)]
    else:
        ranked_excl_forced = ranked_local

    cap = int(segment_pool_max)
    ranked_truncated = ranked_excl_forced[: max(0, cap)]
    # capped reflects truncation of the ranked (non-forced) portion only --
    # force_include overflow beyond segment_pool_max never sets this, by
    # design, matching the reference's guaranteed-first selection.
    capped = len(ranked_excl_forced) > cap

    final_local = np.concatenate([ranked_truncated, forced_local]).astype(np.int64)
    size_before_cap = int(len(ranked_excl_forced) + len(forced_local))

    return CorridorResult(
        indices=universe_indices[final_local],
        min_sims=min_sims[final_local],
        rank_scores=rank_scores[final_local],
        threshold=threshold,
        width_percentile=float(width_percentile),
        capped=capped,
        stats={
            "size_before_cap": size_before_cap,
            "universe_size": n,
            "anchor_support_a": anchor_support_a,
            "anchor_support_b": anchor_support_b,
        },
    )


class CorridorWidenDecision(Enum):
    """Outcome of the widening-ladder continue-gate the ladder consults on
    each attempt (Task 6 remediation, iteration 2 -- see
    docs/superpowers/specs/2026-07-12-corridor-first-pooling-design.md and
    .superpowers/sdd/p1-task6-remediation-report.md's "Iteration 2 appendix").

    Iteration 1 gated widening on a PREDICTIVE signal (anchor-support
    coverage, computed before the beam ever ran) -- falsified by real
    evidence: Alex G/home's segment 1 had healthy support (~0.8, well above
    the 0.5 threshold) yet still gained +0.42 T from one widen attempt
    (0.189 -> 0.611), because a wider pool can unlock better BEAM-PATH
    (interior-to-interior) combinations that a single anchor-similarity
    metric can't see. Iteration 2 replaces prediction with an EMPIRICAL
    continue-gate: try the first widen unconditionally, then keep widening
    only for as long as each attempt demonstrably helps.

    ACCEPT -- quality is already fine (min_edge_T >= floor); the ladder loop
        stops on its own, this decision is not actually consulted.
    WIDEN  -- either no path was found (hard infeasibility -- always widen to
        the full attempt budget, never gated), or this is the FIRST
        evaluation for this segment (attempt_index == 0 -- always try
        widening once, unconditionally), or a prior widen attempt improved
        the best-seen min_edge_T by more than ``epsilon``.
    STOP   -- a prior widen attempt failed to improve the best-seen
        min_edge_T by more than ``epsilon`` -- further widening is
        empirically not helping this segment; accept the best-seen path and
        hand off to the repair stack.
    """

    ACCEPT = "accept"
    WIDEN = "widen"
    STOP = "stop"


def corridor_widen_decision(
    *,
    path_found: bool,
    min_edge_t: Optional[float],
    floor: float,
    attempt_index: int,
    improvement: Optional[float],
    epsilon: float,
) -> CorridorWidenDecision:
    """Pure continue-gate decision for one widening-ladder attempt.

    Hard infeasibility (no path) always widens -- absence of any path is
    inherently a pool problem, never something the repair stack can paper
    over -- regardless of ``attempt_index`` or ``improvement``.

    Otherwise: ``attempt_index == 0`` means this is the segment's initial
    (un-widened) attempt and the quality trigger has just fired for the
    first time -- always widen once, unconditionally (no prediction
    involved). For ``attempt_index >= 1`` (this attempt WAS itself a widen
    attempt), ``improvement`` is this attempt's min_edge_T minus the
    best-seen min_edge_T from strictly BEFORE this attempt ran: widen again
    only if that improvement exceeds ``epsilon``
    (``PierBridgeConfig.corridor_widen_improvement_epsilon``); a
    non-improving (or worsening) attempt means widening further is
    empirically not paying for itself -- STOP and accept the best-seen path.
    ``improvement=None`` at ``attempt_index >= 1`` (e.g. this attempt itself
    found no path) is treated as no-improvement -- STOP, not WIDEN, since a
    hard-infeasibility WIDEN is already resolved by the ``path_found`` check
    above; reaching here with ``improvement=None`` and ``path_found=True``
    only happens for a 0-interior segment producing +inf (never triggers the
    gate at all, quality_ok short-circuits first) or a defensive caller bug --
    never silently treated as "keep going".
    """
    if not path_found:
        return CorridorWidenDecision.WIDEN
    quality_ok = min_edge_t is not None and min_edge_t >= floor
    if quality_ok:
        return CorridorWidenDecision.ACCEPT
    if attempt_index == 0:
        return CorridorWidenDecision.WIDEN
    if improvement is not None and improvement > float(epsilon):
        return CorridorWidenDecision.WIDEN
    return CorridorWidenDecision.STOP


def resolve_corridor_width_percentile(
    sonic_mode: Optional[str],
    *,
    override: Optional[float],
    strict: float,
    narrow: float,
    dynamic: float,
    discover: float,
) -> float:
    """Pure ``sonic_mode`` -> corridor width percentile mapping.

    Design spec section 4 (docs/superpowers/specs/2026-07-12-corridor-first-
    pooling-design.md), pulled forward from Phase 2 to Phase 1 by Dylan's
    2026-07-18 decision. Before this, ``sonic_mode`` was a near-dead axis for
    pier-bridge/corridor generation (verified: it only ever reached the now-
    largely-vestigial legacy ``CandidatePoolConfig``/pool build, which the
    corridor path never reads except through the disabled-by-default
    ``dj_bridging`` path and the last-resort terminal-greedy fallback) — this
    function re-animates it as the spec intends.

    Priority (mirrors this codebase's other per-mode knobs, e.g.
    ``bridge_floor_<cohesion_mode>`` in config.yaml, plus the "tuning escape
    hatch" pattern used throughout):

      1. ``override`` (the plain ``corridor_width_percentile`` config field)
         wins UNCONDITIONALLY when not ``None`` — regardless of
         ``sonic_mode``. This is the documented tuning escape hatch: a
         Dylan-set number always beats the mode mapping.
      2. ``sonic_mode == "off"`` -> ``0.0`` (percentile 0 = the whole eligible
         universe qualifies as corridor member; no sonic narrowing at all).
         Hardcoded here, not a config field, per spec section 4 ("`off` =
         universe").
      3. ``"strict"``/``"narrow"``/``"discover"`` -> the correspondingly
         named field.
      4. ``"dynamic"``, ``None`` (unspecified), or any unrecognized string ->
         ``dynamic``. Mirrors this codebase's established sonic_mode
         fallback (src/playlist_gui/policy.py:316: ``ui.sonic_mode if
         ui.sonic_mode in VALID_MODES else "dynamic"``). Unlike the genre
         relevance mask (which can be legitimately absent when unspecified —
         see ``_corridor_genre_relevance_floor`` in pier_bridge/stage_universe.py),
         a corridor MUST always resolve to a concrete, usable float: there is
         no "off" fallback for an unspecified/unrecognized mode, only for the
         mode literally named "off".
    """
    if override is not None:
        return float(override)
    m = str(sonic_mode).strip().lower() if sonic_mode else ""
    if m == "off":
        return 0.0
    if m == "strict":
        return float(strict)
    if m == "narrow":
        return float(narrow)
    if m == "discover":
        return float(discover)
    return float(dynamic)  # "dynamic", unset, or unrecognized -> dynamic
