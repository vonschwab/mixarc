"""Seed ordering and tag-anchor placement use WHOLE-TRACK similarity only.

Piers are never adjacent in the playlist (bridge tracks always sit between them),
so one pier's outro against the next pier's intro is not a signal about anything
the listener hears. The pair score must ignore the intro/outro matrices entirely.
"""
import itertools
from pathlib import Path

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge.audit_summary import _compute_bridgeability_score
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge.seeds import _order_seeds_by_bridgeability
from src.playlist.pier_bridge_builder import build_pier_bridge_playlist


def _unit(theta: float) -> list[float]:
    return [float(np.cos(theta)), float(np.sin(theta))]


def test_bridgeability_score_is_whole_track_cosine():
    X = np.array([_unit(0.0), _unit(0.5), _unit(2.0)])
    assert abs(_compute_bridgeability_score(0, 1, X) - float(X[0] @ X[1])) < 1e-12
    assert abs(_compute_bridgeability_score(0, 2, X) - float(X[0] @ X[2])) < 1e-12


# Seeds s0..s2 lie along an arc in WHOLE-track space, so the best order is s0,s1,s2
# (or its reverse). Their intro/outro vectors are arranged so that, under the old
# 0.6*cos(end_a, start_b) + 0.4*cos(full) formula, s0 -> s2 -> s1 would win instead.
_IDS = ["s0", "s1", "s2", "f0", "f1", "f2", "f3", "f4"]
_FULL = np.array(
    [_unit(t) for t in (0.00, 0.30, 0.60, 0.10, 0.20, 0.40, 0.50, 0.25)], dtype=float
)
_START = _FULL.copy()
_END = _FULL.copy()
# end(s0) ~ start(s2) and end(s2) ~ start(s1): the old score loves s0 -> s2 -> s1.
_START[2] = _unit(2.0)
_END[0] = _unit(2.0)
_START[1] = _unit(-2.0)
_END[2] = _unit(-2.0)
# ...and the natural s1 -> s0 / s0 -> s1 handoffs have clashing intro/outro vectors.
_START[0] = _unit(3.0)
_END[1] = _unit(0.0)


def _old_score(a: int, b: int) -> float:
    return 0.6 * float(_END[a] @ _START[b]) + 0.4 * float(_FULL[a] @ _FULL[b])


def test_fixture_old_formula_would_pick_a_different_order():
    best_old = max(
        itertools.permutations([0, 1, 2]),
        key=lambda p: sum(_old_score(p[i], p[i + 1]) for i in range(2)),
    )
    best_new = max(
        itertools.permutations([0, 1, 2]),
        key=lambda p: sum(float(_FULL[p[i]] @ _FULL[p[i + 1]]) for i in range(2)),
    )
    assert best_old not in {(0, 1, 2), (2, 1, 0)}
    assert best_new in {(0, 1, 2), (2, 1, 0)}


def test_ordering_ignores_intro_outro_matrices():
    order = _order_seeds_by_bridgeability([0, 1, 2], _FULL)
    assert order in ([0, 1, 2], [2, 1, 0])


def test_builder_orders_piers_by_whole_track_not_endpoints():
    ids = np.array(_IDS, dtype=object)
    artists = np.array(["A", "B", "C", "F0", "F1", "F2", "F3", "F4"], dtype=object)
    bundle = ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=ids,
        artist_keys=np.array([str(a).lower() for a in artists], dtype=object),
        track_artists=artists,
        track_titles=np.array([f"Title {i}" for i in range(len(ids))], dtype=object),
        X_sonic=_FULL,
        X_sonic_start=_START,
        X_sonic_mid=_FULL.copy(),
        X_sonic_end=_END,
        X_genre_raw=None,
        X_genre_smoothed=None,
        genre_vocab=None,
        track_id_to_index={str(t): i for i, t in enumerate(ids)},
    )
    cfg = PierBridgeConfig(
        transition_floor=-1.0,
        bridge_floor=-1.0,
        progress_enabled=False,
        center_transitions=False,
        collapse_segment_pool_by_artist=False,
        mini_pier_enabled=False,
        corridor_width_percentile=0.0,
    )
    res = build_pier_bridge_playlist(
        seed_track_ids=["s0", "s1", "s2"],
        total_tracks=8,
        bundle=bundle,
        candidate_pool_indices=[3, 4, 5, 6, 7],
        cfg=cfg,
    )
    assert res.success, res.failure_reason
    order = [t for t in res.track_ids if t in {"s0", "s1", "s2"}]
    assert order in (["s0", "s1", "s2"], ["s2", "s1", "s0"]), order
