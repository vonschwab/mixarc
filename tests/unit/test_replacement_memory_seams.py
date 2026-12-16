"""Replacement memory at every place a track can enter a playlist.

The penalty array is bundle-aligned like ``voice_prob``. It acts in the candidate pool
ranking and in the beam; the passes that cannot score a candidate (tail-DP, edge repair)
must not bring a full-strength replaced track back while another valid candidate exists.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.features.artifacts import ArtifactBundle
from src.playlist.candidate_pool import build_candidate_pool
from src.playlist.config import CandidatePoolConfig
from src.playlist.pier_bridge.beam import _beam_search_segment
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge.tail_dp import optimize_segment_tail
from src.playlist.repair.edge_repair import repair_playlist_edges
from src.playlist.transition_metrics import build_transition_metric_context

# --- beam ----------------------------------------------------------------------------


def _flat_space(n: int) -> np.ndarray:
    X = np.ones((n, 3), dtype=float)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _beam(candidates, penalty):
    X = _flat_space(4)
    cfg = PierBridgeConfig(bridge_floor=-1.0, transition_floor=-1.0, progress_enabled=False)
    return _beam_search_segment(
        0, 3, 1, candidates, X, X, None, None, None, None, cfg, 5, replacement_penalty=penalty,
    )


def test_beam_prefers_the_candidate_that_was_not_replaced():
    path, _h, _e, err = _beam([1, 2], np.array([0.0, 0.3, 0.0, 0.0]))
    assert err is None and path == [2]


def test_beam_still_uses_a_replaced_track_when_it_is_the_only_candidate():
    path, _h, _e, err = _beam([1], np.array([0.0, 0.3, 0.0, 0.0]))
    assert err is None and path == [1]


def test_beam_without_a_penalty_array_is_unchanged():
    base, *_ = _beam([1, 2], None)
    zero, *_ = _beam([1, 2], np.zeros(4))
    assert base == zero


def test_partial_penalty_is_weaker_than_full():
    # candidate 1 is slightly better on genre-free tie-break only by order; a tiny penalty on
    # 2 must not flip a pick that a big penalty on 1 flips.
    small, *_ = _beam([1, 2], np.array([0.0, 0.0, 0.01, 0.0]))
    big, *_ = _beam([1, 2], np.array([0.0, 0.5, 0.0, 0.0]))
    assert big == [2]
    assert small == [1]


# --- candidate pool ------------------------------------------------------------------


def _pool_cfg(**overrides):
    base = dict(
        similarity_floor=-1.0, min_sonic_similarity=None, max_pool_size=20, target_artists=4,
        candidates_per_artist=20, seed_artist_bonus=0, max_artist_fraction_final=1.0,
        duration_penalty_enabled=False, genre_compatibility_enabled=False,
        title_hard_exclude_flags=frozenset(), genre_idf_enabled=False, pace_admission_floor=0.0,
    )
    base.update(overrides)
    return CandidatePoolConfig(**base)


def _pool(penalty):
    N = 4
    return build_candidate_pool(
        seed_idx=0, embedding=np.ones((N, 4)), artist_keys=np.array([f"a{i}" for i in range(N)]),
        cfg=_pool_cfg(), random_seed=0, replacement_penalty=penalty,
    )


def test_pool_ranking_demotes_a_replaced_track_but_keeps_it():
    result = _pool(np.array([0.0, 0.3, 0.0, 0.0]))
    sim = dict(zip(result.pool_indices.tolist(), result.seed_sim.tolist()))
    assert sim[1] == pytest.approx(1.0 - 0.3)
    assert sim[2] == pytest.approx(1.0)
    assert 1 in result.pool_indices
    assert result.stats.get("replacement_penalty_applied") == 1


def test_pool_never_penalizes_the_seed_row():
    result = _pool(np.array([0.9, 0.0, 0.0, 0.0]))
    assert 0 not in result.pool_indices.tolist()   # seeds are not pool members at all
    assert "replacement_penalty_applied" not in result.stats


def test_pool_without_a_penalty_array_is_unchanged():
    assert np.allclose(_pool(None).seed_sim, 1.0)


# --- tail-DP and edge repair: a replaced track is not re-inserted ----------------------


def _bundle(X):
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"), track_ids=ids,
        artist_keys=np.array([f"artist-{i}" for i in range(n)], dtype=object),
        track_artists=np.array([f"Artist {i}" for i in range(n)], dtype=object),
        track_titles=np.array([f"Track {i}" for i in range(n)], dtype=object),
        X_sonic=X, X_sonic_start=X, X_sonic_mid=X, X_sonic_end=X,
        X_genre_raw=np.eye(n), X_genre_smoothed=np.eye(n),
        genre_vocab=np.array([f"g{i}" for i in range(n)], dtype=object),
        track_id_to_index={str(t): i for i, t in enumerate(ids)},
    )


def _ctx(bundle):
    return build_transition_metric_context(
        X_sonic=bundle.X_sonic, X_start=bundle.X_sonic_start, X_mid=bundle.X_sonic_mid,
        X_end=bundle.X_sonic_end, X_genre=bundle.X_genre_smoothed, center_transitions=False,
    )


# 0 pier, 1 weak interior, 2 pier; 3 and 4 are equally good repairs (identical to the piers)
_REPAIR_X = [[1, 0], [-1, 0], [1, 0], [1, 0], [1, 0]]


def _repair(penalty):
    bundle = _bundle(_REPAIR_X)
    return repair_playlist_edges(
        final_indices=[0, 1, 2], candidate_indices=[3, 4], metric_context=_ctx(bundle),
        bundle=bundle, seed_indices={0, 2}, pier_positions={0, 2}, transition_floor=0.2,
        centered_cos_floor=-0.5, margin=0.05, replacement_penalty=penalty,
        replacement_weight=0.3,
    ).indices


def test_edge_repair_prefers_the_candidate_that_was_not_replaced():
    assert _repair(np.array([0, 0, 0, 0.3, 0.0])) == [0, 4, 2]
    assert _repair(np.array([0, 0, 0, 0.0, 0.3])) == [0, 3, 2]


def test_edge_repair_uses_a_replaced_track_when_nothing_else_can_fix_the_edge():
    bundle = _bundle([[1, 0], [-1, 0], [1, 0], [1, 0]])
    out = repair_playlist_edges(
        final_indices=[0, 1, 2], candidate_indices=[3], metric_context=_ctx(bundle), bundle=bundle,
        seed_indices={0, 2}, pier_positions={0, 2}, transition_floor=0.2, centered_cos_floor=-0.5,
        margin=0.05, replacement_penalty=np.array([0, 0, 0, 0.3]), replacement_weight=0.3,
    )
    assert out.indices == [0, 3, 2]


def test_edge_repair_without_a_penalty_array_is_unchanged():
    assert _repair(None) == _repair(np.zeros(5))


def test_tail_dp_does_not_pick_a_full_strength_replaced_track_while_another_exists():
    bundle = _bundle([[1, 0], [0, 1], [1, 0], [1, 0], [1, 0]])
    ctx = _ctx(bundle)
    kwargs = dict(
        segment_path=[1], pier_a=0, pier_b=2, epsilon=0.0, is_allowed_pair=lambda x, y: True,
    )
    penalty = np.array([0, 0, 0, 0.3, 0.0])
    swap = optimize_segment_tail(
        ctx, candidates=[3, 4], candidate_penalty=penalty, penalty_weight=0.3, **kwargs,
    )
    assert swap is not None and swap.new_tail == (4,)
    # nothing else to choose: the replaced track may still be used
    swap = optimize_segment_tail(
        ctx, candidates=[3], candidate_penalty=penalty, penalty_weight=0.3, **kwargs,
    )
    assert swap is not None and swap.new_tail == (3,)
