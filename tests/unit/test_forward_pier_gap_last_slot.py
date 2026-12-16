"""Forward same-artist gap is measured from the segment's LAST interior slot.

The interior track closest to an upcoming pier sits in the segment's last slot, so
that slot's distance to the pier is what min_gap has to cover -- not the distance
from the segment's start pier.
"""
from pathlib import Path

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge_builder import (
    _forward_pier_gap_block_indices,
    _pier_nominal_positions,
)
from src.playlist.pier_bridge_builder import build_pier_bridge_playlist


def test_pier_two_ahead_is_blocked_with_short_segments():
    # Segments of 3 interior tracks: piers at 0, 4, 8, 12. Segment 0's last
    # interior slot is 3; pier 2 sits at 8, five slots later -- inside min_gap=6.
    positions = _pier_nominal_positions([3, 3, 3])
    assert positions == [0, 4, 8, 12]
    assert _forward_pier_gap_block_indices(positions, seg_idx=0, min_gap=6) == [2]


def test_distance_equal_to_min_gap_is_clear():
    positions = _pier_nominal_positions([3, 3, 3])
    # Last interior slot of segment 0 (3) to pier 2 (8) is 5 slots: min_gap=5 allows it.
    assert _forward_pier_gap_block_indices(positions, seg_idx=0, min_gap=5) == []
    assert _forward_pier_gap_block_indices(positions, seg_idx=0, min_gap=6) == [2]


def test_blocks_every_pier_inside_the_window_and_stops():
    positions = _pier_nominal_positions([3, 3, 3, 3, 3, 2, 2, 2])
    assert positions == [0, 4, 8, 12, 16, 20, 23, 26, 29]
    # Segment 3 ends at slot 15: piers at 20 (5) and 23 (8) are inside min_gap=9,
    # 26 (11) is not.
    assert _forward_pier_gap_block_indices(positions, seg_idx=3, min_gap=9) == [5, 6]


# --- end to end on a synthetic bundle ------------------------------------

def _unit(theta):
    return [float(np.cos(theta)), float(np.sin(theta))]


_PIER_ANGLES = {"p0": 0.0, "p1": 0.6, "p2": 1.2, "p3": 1.8}
# "decoy" shares p2's artist and is the best possible last-slot bridge for segment 0.
_FILLER = {f"f{i}": 0.1 * i for i in range(1, 19)}


def _bundle():
    ids = list(_PIER_ANGLES) + ["decoy"] + list(_FILLER)
    angles = list(_PIER_ANGLES.values()) + [0.5] + list(_FILLER.values())
    artists = ["A0", "A1", "A2", "A3", "A2"] + [f"F{i}" for i in range(len(_FILLER))]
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


def test_same_artist_as_a_pier_two_ahead_is_not_placed_within_min_gap():
    bundle = _bundle()
    cfg = PierBridgeConfig(
        transition_floor=-1.0, bridge_floor=-1.0, progress_enabled=False,
        center_transitions=False, collapse_segment_pool_by_artist=False,
        mini_pier_enabled=False, corridor_width_percentile=0.0,
        variable_bridge_length=False,
    )
    res = build_pier_bridge_playlist(
        seed_track_ids=list(_PIER_ANGLES),
        total_tracks=13,
        bundle=bundle,
        candidate_pool_indices=list(range(len(_PIER_ANGLES), len(bundle.track_ids))),
        cfg=cfg,
        min_gap=6,
    )
    assert res.success, res.failure_reason
    ids = list(res.track_ids)
    artists = [str(bundle.track_artists[bundle.track_id_to_index[t]]) for t in ids]
    pier_pos = ids.index("p2")
    for pos, artist in enumerate(artists):
        if artist == "A2" and pos != pier_pos:
            assert abs(pos - pier_pos) >= 6, (ids, pos, pier_pos)
