"""Replacement memory through the live pier-bridge builder (tiny unit-circle bundle).

The builder owns every pass that can put a track into the playlist: the beam, the micro-pier
and terminal-greedy fallbacks, mini-pier waypoints, tail-DP and edge repair. Each case below
has a replaced track that is the single best fit for its slot, so it is chosen unless the
lean acts, plus a control with no lean that proves the track really is the natural pick.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge_builder import (
    _attempt_micro_pier_split,
    _greedy_terminal_path,
    build_pier_bridge_playlist,
)
from src.playlist.replacement_memory import ReplacementLean

_IDENTITY = ArtistIdentityConfig(enabled=True)
WEIGHT = 0.3


def _vec(deg: float) -> list[float]:
    rad = np.deg2rad(deg)
    return [float(np.cos(rad)), float(np.sin(rad)), 0.0]


def _bundle(angles: Sequence[float], titles: Sequence[str] | None = None) -> ArtifactBundle:
    n = len(angles)
    X = np.array([_vec(a) for a in angles], dtype=float)
    ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"), track_ids=ids,
        artist_keys=np.array([f"artist{i}" for i in range(n)], dtype=object),
        track_artists=np.array([f"Artist {i}" for i in range(n)], dtype=object),
        track_titles=np.array(list(titles) if titles else [f"Song {i}" for i in range(n)], dtype=object),
        X_sonic=X, X_sonic_start=None, X_sonic_mid=None, X_sonic_end=None,
        X_genre_raw=np.ones((n, 1)), X_genre_smoothed=np.ones((n, 1)),
        genre_vocab=np.array(["rock"], dtype=object),
        track_id_to_index={str(t): i for i, t in enumerate(ids)},
    )


def _cfg(**overrides) -> PierBridgeConfig:
    base = dict(
        transition_floor=-1.0, bridge_floor=-1.0, progress_enabled=False, center_transitions=False,
        corridor_width_percentile=0.0, genre_steering_enabled=False, mini_pier_enabled=False,
        tail_dp_enabled=False, edge_repair_enabled=False, edge_delete_enabled=False,
        variable_bridge_length=False, disallow_pier_artists_in_interiors=True,
    )
    base.update(overrides)
    return PierBridgeConfig(**base)


def _lean(n: int, penalties: dict[int, float]) -> ReplacementLean:
    arr = np.zeros(n)
    for i, p in penalties.items():
        arr[i] = p
    return ReplacementLean(arr, WEIGHT, store_exists=True, rows_read=1, leaned=dict(penalties))


def _build(bundle, seeds, total, cfg, lean=None):
    seed_idx = {int(s[1:]) for s in seeds}
    return build_pier_bridge_playlist(
        seed_track_ids=list(seeds), total_tracks=total, bundle=bundle,
        candidate_pool_indices=[i for i in range(len(bundle.track_ids)) if i not in seed_idx],
        cfg=cfg, X_genre_smoothed=bundle.X_genre_smoothed, artist_identity_cfg=_IDENTITY,
        min_gap=1, replacement_lean=lean,
    )


# seeds at 0 and 60 degrees; t2 (30) is the perfect middle, t3 (40) a decent alternative.
# The beam's own pick is t3 (its destination pull favors the track nearer the far pier),
# while tail-DP / edge repair, which maximize the weakest edge, would pick t2.
_ROWS = [0.0, 60.0, 30.0, 40.0, 200.0, 220.0, 240.0]


def test_builder_beam_avoids_the_replaced_track_when_an_alternative_exists():
    bundle = _bundle(_ROWS)
    control = _build(bundle, ["t0", "t1"], 3, _cfg())
    assert control.success and 3 in control.track_indices          # the beam's natural pick
    leaned = _build(bundle, ["t0", "t1"], 3, _cfg(), _lean(len(_ROWS), {3: WEIGHT}))
    assert leaned.success and 3 not in leaned.track_indices and 2 in leaned.track_indices


def test_builder_still_uses_the_replaced_track_when_it_is_all_there_is():
    bundle = _bundle([0.0, 60.0, 30.0])
    result = _build(bundle, ["t0", "t1"], 3, _cfg(), _lean(3, {2: WEIGHT}))
    assert result.success and list(result.track_indices) == [0, 2, 1]


def test_builder_never_penalizes_a_seed_or_pier():
    bundle = _bundle(_ROWS)
    result = _build(bundle, ["t0", "t1"], 3, _cfg(), _lean(len(_ROWS), {0: WEIGHT, 1: WEIGHT}))
    assert result.success and result.track_indices[0] == 0 and result.track_indices[-1] == 1


def test_builder_tail_dp_does_not_bring_the_replaced_track_back():
    # tail-DP is forced to re-open the landing (floor 0.99); without the filter it re-fills the
    # slot with the replaced best-fit track (T 0.87 vs 0.77) even though the beam avoided it.
    bundle = _bundle(_ROWS)
    cfg = _cfg(tail_dp_enabled=True, tail_dp_floor=0.99, tail_dp_relative_epsilon=0.0, tail_dp_epsilon=0.01)
    control = _build(bundle, ["t0", "t1"], 3, cfg)
    assert 2 in control.track_indices
    leaned = _build(bundle, ["t0", "t1"], 3, cfg, _lean(len(_ROWS), {2: WEIGHT}))
    assert 2 not in leaned.track_indices


def test_builder_edge_repair_does_not_bring_the_replaced_track_back():
    bundle = _bundle(_ROWS)
    cfg = _cfg(edge_repair_enabled=True, edge_repair_t_floor=0.99, edge_repair_relative_epsilon=0.0,
               edge_repair_margin=0.01)
    control = _build(bundle, ["t0", "t1"], 3, cfg)
    assert 2 in control.track_indices
    leaned = _build(bundle, ["t0", "t1"], 3, cfg, _lean(len(_ROWS), {2: WEIGHT}))
    assert 2 not in leaned.track_indices


def test_builder_mini_pier_waypoint_is_never_a_full_strength_replaced_track(monkeypatch):
    # A generated waypoint becomes a pier, which no later pass scores, so the builder must hand
    # the planner the full-strength replaced tracks as excluded.
    import src.playlist.pier_bridge.mini_pier_select as mps

    seen: list[frozenset] = []
    real = mps.plan_pier_sequence

    def spy(*args, **kwargs):
        seen.append(frozenset(kwargs.get("exclude_base", frozenset())))
        return real(*args, **kwargs)

    monkeypatch.setattr(mps, "plan_pier_sequence", spy)
    angles = [0.0, 120.0, 60.0, 64.0, 56.0, 300.0, 320.0, 340.0, 20.0, 100.0]
    bundle = _bundle(angles)
    cfg = _cfg(mini_pier_enabled=True, mini_pier_max_interior=3)
    _build(bundle, ["t0", "t1"], 7, cfg)
    _build(bundle, ["t0", "t1"], 7, cfg, _lean(len(angles), {2: WEIGHT, 3: WEIGHT / 2}))
    control, leaned = seen
    assert 2 not in control
    assert 2 in leaned          # full strength: kept out of the waypoint seat
    assert 3 not in leaned      # partial lean: the beam scores it, nothing is excluded


def test_terminal_greedy_fill_skips_full_strength_replaced_tracks():
    X = np.array([_vec(a) for a in [0.0, 60.0, 30.0, 40.0, 200.0]])
    penalty = np.array([0, 0, WEIGHT, 0, 0])
    plain = _greedy_terminal_path([2, 3, 4], set(), 0, 1, 1, X)
    assert plain == [2]
    lean = _greedy_terminal_path([2, 3, 4], set(), 0, 1, 1, X, replacement_penalty=penalty, replacement_weight=WEIGHT)
    assert lean == [3]
    # nothing else to pick: the replaced track is still usable
    only = _greedy_terminal_path([2], set(), 0, 1, 1, X, replacement_penalty=penalty, replacement_weight=WEIGHT)
    assert only == [2]


def test_micro_pier_split_skips_full_strength_replaced_tracks():
    angles = [0.0, 90.0, 45.0, 44.0, 46.0, 30.0, 60.0]
    bundle = _bundle(angles)
    X = np.array([_vec(a) for a in angles])
    penalty = np.zeros(len(angles))
    penalty[2] = WEIGHT
    cfg = _cfg(dj_micro_piers_max=1, dj_micro_piers_topk=2)
    kwargs = dict(
        pier_a=0, pier_b=1, interior_length=3, candidates=[2, 3, 4, 5, 6], X_full=X, X_full_norm=X,
        X_start=None, X_mid=None, X_end=None, X_genre_norm=None, cfg=cfg, beam_width=5,
        artist_key_by_idx={i: f"a{i}" for i in range(len(angles))}, seed_artist_keys=frozenset(),
        recent_global_artists=None, durations_ms=None, artist_identity_cfg=None, bundle=bundle,
        warnings=[], X_genre_vocab=None, genre_graph=None,
    )
    plain = _attempt_micro_pier_split(**kwargs)
    leaned = _attempt_micro_pier_split(**kwargs, replacement_penalty=penalty, replacement_weight=WEIGHT)
    assert plain is not None and 2 in plain
    assert leaned is not None and 2 not in leaned
