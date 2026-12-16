"""Seed ordering + pool prep helpers (Tier-3.1 PR-6).

Four helpers extracted from pier_bridge_builder.py. All operate on candidate
indices + sonic/genre matrices; none touch beam state or PierBridgeConfig
directly (one takes scalar config values).

  * _segment_far_stats — per-segment distance + connector scarcity stats
  * _select_connector_candidates — top-K min-pier-similarity candidates
  * _order_seeds_by_bridgeability — order seeds to maximize pair bridgeability
    (exhaustive for n<=6, greedy for larger)
  * _dedupe_candidate_pool — (artist, title) dedupe with version preference
"""
from __future__ import annotations

import itertools
import logging
import math
from typing import Dict, List, Mapping, Optional, Set, Tuple

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.live_albums import LiveAlbumRegistry
from src.playlist.pier_bridge.audit_summary import _compute_bridgeability_score

logger = logging.getLogger(__name__)

# With seed locks the free seeds are ordered exactly (dynamic programming over
# subsets) up to this many; above it a greedy fill that still honors every lock.
_MAX_EXACT_FREE_SEEDS_WITH_LOCKS = 10


def _segment_far_stats(
    *,
    pier_a: int,
    pier_b: int,
    X_full_norm: np.ndarray,
    X_genre_norm: Optional[np.ndarray],
    universe: list[int],
    used_track_ids: Set[int],
    bridge_floor: float,
) -> dict[str, Optional[float]]:
    sim_sonic = float(np.dot(X_full_norm[pier_a], X_full_norm[pier_b]))
    sim_genre = None
    if X_genre_norm is not None:
        sim_genre = float(np.dot(X_genre_norm[pier_a], X_genre_norm[pier_b]))
    available = [int(i) for i in universe if int(i) not in used_track_ids]
    scarcity = None
    if available:
        vec_a = X_full_norm[pier_a]
        vec_b = X_full_norm[pier_b]
        sims_a = np.dot(X_full_norm[available], vec_a)
        sims_b = np.dot(X_full_norm[available], vec_b)
        gate = np.minimum(sims_a, sims_b) >= float(bridge_floor)
        scarcity = float(np.mean(gate)) if gate.size > 0 else None
    return {
        "sonic_sim": sim_sonic,
        "genre_sim": sim_genre,
        "connector_scarcity": scarcity,
    }


def _select_connector_candidates(
    available: List[int],
    X_full_norm: np.ndarray,
    pier_a: int,
    pier_b: int,
    cap: int,
) -> List[int]:
    if cap <= 0 or not available:
        return []
    vec_a = X_full_norm[pier_a]
    vec_b = X_full_norm[pier_b]
    sims_a = np.dot(X_full_norm[available], vec_a)
    sims_b = np.dot(X_full_norm[available], vec_b)
    scores = np.minimum(sims_a, sims_b)
    order = np.argsort(-scores)
    return [int(available[int(i)]) for i in order[:cap]]


def _order_seeds_by_bridgeability(
    seed_indices: List[int],
    X_full_norm: np.ndarray,
    X_genre_norm: Optional[np.ndarray] = None,
    *,
    weight_sonic: float = 0.0,
    weight_genre: float = 0.0,
    weight_bridge: float = 1.0,
    min_bottleneck: bool = False,
    locked_slots: Optional[Mapping[int, int]] = None,
) -> List[int]:
    """
    Order seed indices to maximize bridgeability.
    For <=6 seeds, evaluates all permutations.
    For >6 seeds, uses greedy nearest-neighbor heuristic.

    objective: when ``min_bottleneck`` is False (default, legacy) a permutation is
    scored by the SUM of consecutive pair scores. When True (roam corridors) it is
    scored by the MIN consecutive pair score (the weakest link) — the smoothest
    sequence, so one bad seam can't be averaged away. The greedy path (n>6) is
    nearest-neighbour either way (per-step max approximates both objectives).

    ``locked_slots`` ({seed index: absolute slot}, already validated) pins those
    seeds to their slot; the rest are arranged for the best score under the same
    objective. Without locks the paths below are untouched.
    """
    n = len(seed_indices)
    if n <= 1:
        return seed_indices

    weight_sonic = float(weight_sonic) if math.isfinite(float(weight_sonic)) else 0.0
    weight_genre = float(weight_genre) if math.isfinite(float(weight_genre)) else 0.0
    weight_bridge = float(weight_bridge) if math.isfinite(float(weight_bridge)) else 0.0
    weight_sonic = max(0.0, weight_sonic)
    weight_genre = max(0.0, weight_genre)
    weight_bridge = max(0.0, weight_bridge)
    total_weight = weight_sonic + weight_genre + weight_bridge
    if total_weight <= 1e-9:
        weight_bridge = 1.0
        total_weight = 1.0
    weight_sonic /= total_weight
    weight_genre /= total_weight
    weight_bridge /= total_weight

    def _pair_score(a: int, b: int) -> float:
        score = 0.0
        if weight_bridge > 0:
            score += weight_bridge * _compute_bridgeability_score(a, b, X_full_norm)
        if weight_sonic > 0:
            score += weight_sonic * float(np.dot(X_full_norm[a], X_full_norm[b]))
        if weight_genre > 0 and X_genre_norm is not None:
            score += weight_genre * float(np.dot(X_genre_norm[a], X_genre_norm[b]))
        return score

    if locked_slots:
        return _order_with_locks(
            seed_indices, locked_slots, _pair_score, min_bottleneck=min_bottleneck
        )

    if n <= 6:
        # Exhaustive search for small seed counts
        best_order = None
        best_score = -float('inf')

        for perm in itertools.permutations(seed_indices):
            pair_scores = [_pair_score(perm[i], perm[i + 1]) for i in range(len(perm) - 1)]
            total_score = min(pair_scores) if min_bottleneck else sum(pair_scores)
            if total_score > best_score:
                best_score = total_score
                best_order = list(perm)

        logger.info("Seed ordering: evaluated %d permutations, best_score=%.4f",
                   math.factorial(n), best_score)
        return best_order or seed_indices
    else:
        # Greedy nearest-neighbor for larger seed counts.
        # min_bottleneck has no separate path here: per-step max-pair locally
        # approximates both the sum and the min-bottleneck objective.
        remaining = set(seed_indices)
        # Start with the first seed
        ordered = [seed_indices[0]]
        remaining.remove(seed_indices[0])

        while remaining:
            current = ordered[-1]
            best_next = None
            best_score = -float('inf')

            for candidate in remaining:
                score = _pair_score(current, candidate)
                if score > best_score:
                    best_score = score
                    best_next = candidate

            if best_next is not None:
                ordered.append(best_next)
                remaining.remove(best_next)

        logger.info("Seed ordering: greedy heuristic for %d seeds", n)
        return ordered


def _order_with_locks(
    seed_indices: List[int],
    locked_slots: Mapping[int, int],
    pair_score,
    *,
    min_bottleneck: bool,
) -> List[int]:
    """Order ``seed_indices`` with some seeds pinned to slots.

    Exact (DP over subsets of the free seeds, slot by slot) up to
    ``_MAX_EXACT_FREE_SEEDS_WITH_LOCKS`` free seeds; above that a greedy fill that
    looks one step ahead to a locked neighbour. Objective: sum of consecutive pair
    scores, or their minimum when ``min_bottleneck``.
    """
    n = len(seed_indices)
    fixed: Dict[int, int] = {int(slot): int(idx) for idx, slot in locked_slots.items()}
    free = [int(i) for i in seed_indices if int(i) not in locked_slots]
    m = len(free)
    if m == 0:
        return [fixed[t] for t in range(n)]

    cache: Dict[Tuple[int, int], float] = {}

    def _s(a: int, b: int) -> float:
        key = (a, b)
        if key not in cache:
            cache[key] = float(pair_score(a, b))
        return cache[key]

    if m > _MAX_EXACT_FREE_SEEDS_WITH_LOCKS:
        order: List[Optional[int]] = [None] * n
        used: Set[int] = set()
        for t in range(n):
            if t in fixed:
                order[t] = fixed[t]
                continue
            prev = order[t - 1] if t > 0 else None
            nxt = fixed.get(t + 1)
            best_c, best_sc = None, -float("inf")
            for cand in free:
                if cand in used:
                    continue
                sc = 0.0
                if prev is not None:
                    sc += _s(int(prev), cand)
                if nxt is not None:
                    sc += _s(cand, nxt)
                if sc > best_sc:
                    best_c, best_sc = cand, sc
            order[t] = best_c
            used.add(int(best_c))  # type: ignore[arg-type]
        logger.info("Seed ordering: greedy fill for %d seeds (%d locked)", n, n - m)
        return [int(i) for i in order]  # type: ignore[arg-type]

    def _combine(value: float, score: float) -> float:
        return min(value, score) if min_bottleneck else value + score

    start_value = float("inf") if min_bottleneck else 0.0
    # layers[t]: {(mask, last): (value, previous_key)}
    layers: List[Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]]] = []
    if 0 in fixed:
        layers.append({(0, fixed[0]): (start_value, None)})
    else:
        layers.append({(1 << j, free[j]): (start_value, None) for j in range(m)})
    for t in range(1, n):
        nxt_layer: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]] = {}
        for (mask, last), (value, _prev) in layers[-1].items():
            if t in fixed:
                key = (mask, fixed[t])
                cand_value = _combine(value, _s(last, fixed[t]))
                if key not in nxt_layer or cand_value > nxt_layer[key][0]:
                    nxt_layer[key] = (cand_value, (mask, last))
                continue
            for j in range(m):
                if mask & (1 << j):
                    continue
                key = (mask | (1 << j), free[j])
                cand_value = _combine(value, _s(last, free[j]))
                if key not in nxt_layer or cand_value > nxt_layer[key][0]:
                    nxt_layer[key] = (cand_value, (mask, last))
        layers.append(nxt_layer)

    best_key = None
    best_value = -float("inf")
    for key, (value, _prev) in layers[-1].items():
        if value > best_value:
            best_key, best_value = key, value
    order_rev: List[int] = []
    key = best_key
    for t in range(n - 1, -1, -1):
        order_rev.append(int(key[1]))  # type: ignore[index]
        key = layers[t][key][1]  # type: ignore[index]
    logger.info(
        "Seed ordering: exact over %d free seed(s), %d locked, best_score=%.4f",
        m, n - m, best_value,
    )
    return order_rev[::-1]


def _dedupe_candidate_pool(
    pool_indices: List[int],
    bundle: ArtifactBundle,
    albums_by_index: Optional[Dict[int, str]] = None,
    live_registry: Optional[LiveAlbumRegistry] = None,
) -> Tuple[List[int], Dict[str, int]]:
    """
    Deduplicate candidate pool by normalized artist+title.
    Returns deduplicated indices and mapping of norm_key -> chosen index.

    Prefers canonical versions based on version preference scoring. This pool is
    multi-artist, so `live_registry` (rather than one flat key set) is narrowed
    PER ROW via that row's own artist_key -- a mark on one seed artist's album
    must never penalize another artist's same-named album.
    """
    from src.title_dedupe import calculate_version_preference_score

    seen: Dict[str, Tuple[int, int]] = {}  # norm_key -> (index, preference_score)

    for idx in pool_indices:
        keys = identity_keys_for_index(bundle, int(idx))
        key = f"{keys.artist_key}|||{keys.title_key}"

        # Compute preference score (higher = more canonical)
        title = str(bundle.track_titles[idx]) if bundle.track_titles is not None else ""
        album = (albums_by_index or {}).get(int(idx), "")
        live_keys = live_registry.album_keys_for(keys.artist_key) if live_registry else None
        pref_score = calculate_version_preference_score(
            title, album, live_album_keys=live_keys
        )

        if key not in seen or pref_score > seen[key][1]:
            seen[key] = (idx, pref_score)

    deduped = [idx for idx, _ in seen.values()]
    norm_to_idx = {key: idx for key, (idx, _) in seen.items()}

    logger.debug("Deduped candidate pool: %d -> %d tracks", len(pool_indices), len(deduped))
    return deduped, norm_to_idx
