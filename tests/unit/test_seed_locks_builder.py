"""Seed locks through the live builder: ordering, waypoints, repair and notices."""
import logging
from pathlib import Path

import numpy as np
import pytest

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge_builder import build_pier_bridge_playlist

SEEDS = ["s0", "s1", "s2", "s3"]
_SEED_ANGLES = [0.0, 0.5, 1.0, 1.5]


def _unit(theta):
    return [float(np.cos(theta)), float(np.sin(theta))]


def _bundle():
    filler = [f"f{i}" for i in range(24)]
    ids = SEEDS + filler
    angles = _SEED_ANGLES + [0.06 * (i + 1) for i in range(24)]
    artists = [f"Seed{i}" for i in range(4)] + [f"F{i}" for i in range(24)]
    return ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=np.array(ids, dtype=object),
        artist_keys=np.array([a.lower() for a in artists], dtype=object),
        track_artists=np.array(artists, dtype=object),
        track_titles=np.array([f"Title {i}" for i in range(len(ids))], dtype=object),
        X_sonic=np.array([_unit(t) for t in angles], dtype=float),
        X_sonic_start=None, X_sonic_mid=None, X_sonic_end=None,
        X_genre_raw=None, X_genre_smoothed=None, genre_vocab=None,
        track_id_to_index={t: i for i, t in enumerate(ids)},
    )


def _cfg(**kw):
    base = dict(
        transition_floor=-1.0, bridge_floor=-1.0, progress_enabled=False,
        center_transitions=False, collapse_segment_pool_by_artist=False,
        mini_pier_enabled=False, corridor_width_percentile=0.0,
    )
    base.update(kw)
    return PierBridgeConfig(**base)


def _build(seed_locks, seeds=SEEDS, total=22, **cfg_kw):
    bundle = _bundle()
    return build_pier_bridge_playlist(
        seed_track_ids=list(seeds),
        total_tracks=total,
        bundle=bundle,
        candidate_pool_indices=list(range(4, len(bundle.track_ids))),
        cfg=_cfg(**cfg_kw),
        min_gap=1,
        seed_locks=seed_locks,
    )


def _seed_order(res):
    return [t for t in res.track_ids if t in SEEDS]


def test_without_locks_order_is_unchanged_by_the_field():
    assert list(_build(None).track_ids) == list(_build({}).track_ids)


@pytest.mark.parametrize(
    "locks, first, last",
    [
        ({"s2": 0}, "s2", None),
        ({"s1": -1}, None, "s1"),
        ({"s3": 0, "s0": -1}, "s3", "s0"),
    ],
)
@pytest.mark.parametrize("mini", [False, True])
def test_first_and_last_locks_are_the_playlist_ends(locks, first, last, mini):
    res = _build(locks, mini_pier_enabled=mini)
    assert res.success, res.failure_reason
    ids = list(res.track_ids)
    if first:
        assert ids[0] == first
    if last:
        assert ids[-1] == last
    assert sorted(_seed_order(res)) == sorted(SEEDS)
    assert res.stats["seed_lock_notices"] == []


def test_middle_slot_lock_holds():
    res = _build({"s0": 2})
    assert res.success, res.failure_reason
    assert _seed_order(res)[2] == "s0"


def test_locks_hold_with_edge_repair_and_variable_bridge():
    res = _build(
        {"s3": 0, "s1": -1},
        mini_pier_enabled=True, edge_repair_enabled=True, variable_bridge_length=True,
    )
    assert res.success, res.failure_reason
    ids = list(res.track_ids)
    assert ids[0] == "s3" and ids[-1] == "s1"


def test_bad_input_is_honored_where_possible_and_reported(caplog):
    caplog.set_level(logging.WARNING)
    res = _build({"s2": 0, "s3": 0, "ghost": 1, "s1": 9})
    assert res.success, res.failure_reason
    assert list(res.track_ids)[0] == "s2"
    notices = res.stats["seed_lock_notices"]
    assert len(notices) == 3
    assert any("same slot" in n for n in notices)
    assert any("not one of the seeds" in n for n in notices)
    assert any("outside" in n for n in notices)
    assert sum("Seed locks:" in r.message for r in caplog.records) == 3


def test_single_seed_ignores_locks_quietly(caplog):
    caplog.set_level(logging.WARNING)
    res = _build({"s0": 0}, seeds=["s0"], total=10)
    assert res.success, res.failure_reason
    assert res.stats["seed_lock_notices"] == []
    assert not [r for r in caplog.records if "Seed locks" in r.message]


def test_locks_are_logged_beside_the_final_seed_order(caplog):
    caplog.set_level(logging.INFO)
    _build({"s3": 0})
    assert any("seed order" in r.message and "locked" in r.message for r in caplog.records)


def test_locks_hold_through_tag_anchor_insertion():
    bundle = _bundle()
    res = build_pier_bridge_playlist(
        seed_track_ids=SEEDS + ["f10"],
        total_tracks=24,
        bundle=bundle,
        candidate_pool_indices=[i for i in range(4, len(bundle.track_ids)) if i != 14],
        cfg=_cfg(),
        min_gap=1,
        tag_anchor_track_ids={"f10"},
        seed_locks={"s1": 0, "s2": -1, "f10": 1},
    )
    assert res.success, res.failure_reason
    ids = list(res.track_ids)
    assert "f10" in ids  # the anchor was placed
    assert ids[0] == "s1" and ids[-1] == "s2"
    # An anchor is not a seed: locking it is reported, not honored.
    assert any("not one of the seeds" in n for n in res.stats["seed_lock_notices"])
