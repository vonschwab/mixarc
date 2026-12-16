# src/playlist/pier_bridge/mini_pier_select.py
"""SP3 mini-pier v2 selection (pure functions, unit-testable).

Pick a waypoint to pin inside a long bridge: relative smoothness floor (candidates
within `margin` of the best available min-sim to BOTH piers, so the pick is genuinely
between them and adapts to close vs cross-niche) -> anti-center within (the least
central relative to the local between-region, so it's on-character, not the wallpaper).
See docs/superpowers/specs/2026-06-30-sp3-mini-piers-design.md.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def select_waypoint(
    pier_a: int,
    pier_b: int,
    candidate_indices: Sequence[int],
    X_full_norm: np.ndarray,
    *,
    margin: float = 0.12,
    k_broad: int = 150,
    exclude: frozenset[int] = frozenset(),
    prefer_score: Optional[np.ndarray] = None,
    prefer_top_fraction: float = 0.25,
) -> Optional[int]:
    """``prefer_score`` (tag steering): a per-track affinity to the steered tags,
    indexed like ``X_full_norm``. When given, the usual anti-center pick is made
    among only the ``prefer_top_fraction`` most tag-like of the smooth candidates
    (those within ``margin`` of the best available min-sim to both piers).

    A nudge by construction: the smoothness floor is unchanged, so steering only
    changes WHICH smooth waypoint is chosen and never admits a rougher one; it
    ranks by affinity instead of testing tag membership, so a track that fits the
    tag's sound can win without carrying the tag; and it is relative to what sits
    between these two piers, so where nothing tag-like does, the pick barely
    moves. ``prefer_top_fraction`` 1.0 = unsteered, toward 0 = the single most
    tag-like smooth candidate."""
    piers = {int(pier_a), int(pier_b)}
    cand = np.array(
        [int(c) for c in candidate_indices if int(c) not in piers and int(c) not in exclude],
        dtype=int,
    )
    if cand.size == 0:
        return None
    simA = X_full_norm[cand] @ X_full_norm[int(pier_a)]
    simB = X_full_norm[cand] @ X_full_norm[int(pier_b)]
    minsim = np.minimum(simA, simB)
    # between-region = the k_broad most-between candidates (stable local center + floor)
    k = int(min(max(1, k_broad), cand.size))
    broad_local = np.argpartition(-minsim, k - 1)[:k]
    broad = cand[broad_local]
    best = float(minsim[broad_local].max())
    smooth_mask = minsim[broad_local] >= best - float(margin)
    smooth = broad[smooth_mask]
    if smooth.size == 0:
        return int(broad[int(np.argmax(minsim[broad_local]))])
    center = X_full_norm[smooth].mean(axis=0)
    norm = float(np.linalg.norm(center))
    if norm < 1e-12:
        return int(smooth[0])
    center = center / norm
    fraction = float(prefer_top_fraction)
    if prefer_score is not None and fraction < 1.0:
        # The center above stays that of the whole between-region; only the set
        # the anti-center pick is made from narrows. Stable sort, so the pick is
        # deterministic when affinities tie.
        keep = max(1, int(np.ceil(smooth.size * max(fraction, 0.0))))
        score = np.asarray(prefer_score, dtype=np.float64)[smooth]
        smooth = smooth[np.argsort(-score, kind="stable")[:keep]]
    cent = X_full_norm[smooth] @ center
    return int(smooth[int(np.argmin(cent))])


def _prefer_kwargs(prefer_score, prefer_top_fraction) -> dict:
    """Steering arguments for select_waypoint only when steering supplied a
    score, so an unsteered run makes the identical call it always did."""
    if prefer_score is None:
        return {}
    return {"prefer_score": prefer_score, "prefer_top_fraction": float(prefer_top_fraction)}


def _even_split_lengths(total_interior: int, num_segments: int) -> list[int]:
    base, rem = divmod(total_interior, num_segments)
    return [base + (1 if i < rem else 0) for i in range(num_segments)]


def _artist_cap_excluded(
    piers, candidate_indices, artist_keys_of, artist_cap, *, skip: Optional[int] = None,
) -> frozenset[int]:
    """Candidates that may NOT become a waypoint under the playlist-wide artist
    cap ("One Each"): those by an artist the current piers already use up.

    Every pier counts -- original seeds and waypoints placed so far -- except
    position ``skip`` (the waypoint being replaced). Empty when no cap is set.
    """
    if artist_keys_of is None or artist_cap is None or int(artist_cap) <= 0:
        return frozenset()
    counts: dict[str, int] = {}
    for j, pier in enumerate(piers):
        if skip is not None and j == skip:
            continue
        for key in artist_keys_of(int(pier)):
            counts[key] = counts.get(key, 0) + 1
    spent = {key for key, n in counts.items() if n >= int(artist_cap)}
    if not spent:
        return frozenset()
    return frozenset(
        int(c) for c in candidate_indices if spent & set(artist_keys_of(int(c)))
    )


def _repair_waypoint_spacing(
    piers, original_seeds, total_tracks, candidate_indices, X_full_norm,
    *, spacing_keys_of, min_gap, margin, k_broad, exclude_base,
    artist_keys_of=None, artist_cap=None, prefer_score=None, prefer_top_fraction=0.25,
):
    """Reseat generated anchors against the FINAL redistributed positions.

    A replacement cannot conflict with any other anchor. A removal decreases the
    number of generated anchors, so this loop terminates even on a thin library.
    User-supplied anchors are never moved or removed by this repair.
    """
    piers = list(piers)
    while len(piers) > len(original_seeds):
        lengths = _even_split_lengths(total_tracks - len(piers), len(piers) - 1)
        positions = [0]
        for length in lengths:
            positions.append(positions[-1] + length + 1)
        conflict = None
        for i, idx in enumerate(piers):
            if idx in original_seeds:
                continue
            if any(
                i != j and abs(positions[i] - positions[j]) < min_gap
                and spacing_keys_of(idx) & spacing_keys_of(other)
                for j, other in enumerate(piers)
            ):
                conflict = i
                break
        if conflict is None:
            break
        i = conflict
        blocked_keys = set().union(*(
            spacing_keys_of(other) for j, other in enumerate(piers)
            if i != j and abs(positions[i] - positions[j]) < min_gap
        ))
        eligible = [
            int(c) for c in candidate_indices
            if not (spacing_keys_of(int(c)) & blocked_keys)
        ]
        replacement = select_waypoint(
            piers[i - 1], piers[i + 1], eligible, X_full_norm,
            margin=margin, k_broad=k_broad,
            exclude=frozenset(piers) | exclude_base | _artist_cap_excluded(
                piers, candidate_indices, artist_keys_of, artist_cap, skip=i,
            ),
            **_prefer_kwargs(prefer_score, prefer_top_fraction),
        )
        if replacement is None:
            logger.warning("Mini-pier spacing: dropped idx=%d at position=%d; no legal replacement", piers[i], positions[i] + 1)
            piers.pop(i)
        else:
            logger.info("Mini-pier spacing: replaced idx=%d with idx=%d at position=%d", piers[i], replacement, positions[i] + 1)
            piers[i] = int(replacement)
    return piers


def plan_pier_sequence(
    ordered_seeds,
    total_tracks: int,
    candidate_indices,
    X_full_norm: np.ndarray,
    *,
    max_interior: int,
    margin: float,
    k_broad: int,
    exclude_base: frozenset[int] = frozenset(),
    max_waypoints: int = 8,
    balance_gaps: bool = False,
    spacing_keys_of: Optional[Callable[[int], frozenset[str]]] = None,
    min_gap: int = 0,
    artist_keys_of: Optional[Callable[[int], frozenset[str]]] = None,
    artist_cap: Optional[int] = None,
    prefer_score: Optional[np.ndarray] = None,
    prefer_top_fraction: float = 0.25,
) -> list[int]:
    """Greedily split the longest segment (by even-split interior) by inserting a
    waypoint between its two piers, until every segment's interior <= max_interior,
    no feasible waypoint remains, or max_waypoints is reached. Returns the augmented
    pier list; identical to ordered_seeds when nothing needs splitting.

    ``balance_gaps`` (option 2): once subdivision has begun, keep inserting until
    every ORIGINAL seed-gap holds the SAME number of waypoints, so the seed anchors
    stay evenly spaced.

    ``artist_keys_of`` + ``artist_cap`` (the playlist-wide artist cap, "One Each"):
    a waypoint is a generated track, so it counts toward the cap like any bridge
    pick. With both given, no waypoint is chosen from an artist the piers so far
    (seeds and earlier waypoints) already use up. ``min_gap`` alone only spaces
    same-artist waypoints; it does not stop two of them existing.

    ``prefer_score`` + ``prefer_top_fraction`` (tag steering): per-track affinity
    to the steered tags; waypoints lean toward it under the unchanged smoothness
    floor -- see ``select_waypoint``. Bridges follow the genre arc between their two piers,
    so a tag-leaning waypoint is what nudges the bridge tracks on both sides of
    it toward the tag.

    Without ``balance_gaps``, W waypoints over M gaps (W not a multiple of M)
    leaves the trailing gap(s) unsplit and the seed anchors bunch at the end -- e.g.
    4 piers / 30 tracks needs 2 waypoints to hit interior<=5, both land in the first
    two gaps, and the last two anchors sit ~5 apart while the rest are ~12 apart.
    Balancing tops that up to 3 waypoints (one per gap) so anchors land ~evenly."""
    piers = [int(s) for s in ordered_seeds]
    used = set(piers) | {int(e) for e in exclude_base}
    num_seed_gaps = len(piers) - 1
    if num_seed_gaps < 1:
        return piers
    wp_per_gap = [0] * num_seed_gaps      # waypoints inserted per ORIGINAL seed-gap
    seg_gap = list(range(num_seed_gaps))  # current-segment index -> its origin seed-gap
    for _ in range(int(max_waypoints)):
        num_seg = len(piers) - 1
        interior = int(total_tracks) - len(piers)
        if num_seg < 1 or interior < 1:
            break
        lengths = _even_split_lengths(interior, num_seg)
        satisfied = int(max(lengths)) <= int(max_interior)
        # With balancing on, "done" also requires every seed-gap to hold an equal
        # waypoint count -- otherwise the trailing gap stays a single long segment
        # and the anchors bunch. With it off, behaviour is unchanged (byte-identical).
        balanced = (not balance_gaps) or (min(wp_per_gap) == max(wp_per_gap))
        if satisfied and balanced:
            break
        # Round-robin across ORIGIN seed-gaps: split the gap with the fewest waypoints
        # so far (ties -> leftmost). Even-split makes every sub-segment ~equal length
        # regardless of which gap we split, so the split-choice only controls seed
        # spacing -- distribute it, don't (as the old argmax did) hammer segment 0.
        # NB: do NOT pre-filter to `lengths[i] > max_interior`. `_even_split_lengths`
        # piles the remainder onto the EARLIEST segments, so at the tail only gap-0
        # segments look "over-long" and waypoints re-concentrate there (the bug found
        # in review). `max(lengths)` above is the stop condition; selection ranges over
        # ALL segments.
        # When the interior target is already met and we're only balancing, restrict
        # the split to the under-served gaps so we top them up to the max count
        # without over-inserting into gaps that are already deep enough.
        if balance_gaps and satisfied:
            target = max(wp_per_gap)
            eligible = {g for g in range(num_seed_gaps) if wp_per_gap[g] < target}
        else:
            eligible = set(range(num_seed_gaps))
        order = sorted(
            (i for i in range(num_seg) if seg_gap[i] in eligible),
            key=lambda i: (wp_per_gap[seg_gap[i]], i),
        )
        seg = wp = None
        cap_excluded = _artist_cap_excluded(
            piers, candidate_indices, artist_keys_of, artist_cap,
        )
        for i in order:
            cand = select_waypoint(
                piers[i], piers[i + 1], candidate_indices, X_full_norm,
                margin=margin, k_broad=k_broad, exclude=frozenset(used) | cap_excluded,
                **_prefer_kwargs(prefer_score, prefer_top_fraction),
            )
            if cand is not None:
                seg, wp = i, int(cand)
                break
        if seg is None or wp is None:
            break
        g = seg_gap[seg]
        piers.insert(seg + 1, wp)
        seg_gap.insert(seg + 1, g)
        wp_per_gap[g] += 1
        used.add(wp)
    if spacing_keys_of is not None and min_gap > 0:
        piers = _repair_waypoint_spacing(
            piers, set(int(s) for s in ordered_seeds), int(total_tracks),
            candidate_indices, X_full_norm, spacing_keys_of=spacing_keys_of,
            min_gap=int(min_gap), margin=margin, k_broad=k_broad,
            exclude_base=exclude_base,
            artist_keys_of=artist_keys_of, artist_cap=artist_cap, prefer_score=prefer_score,
            prefer_top_fraction=prefer_top_fraction,
        )
    return piers
