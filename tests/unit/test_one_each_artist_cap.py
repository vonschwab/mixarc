"""One Each (`max_non_seed_tracks_per_artist=1`) is a PLAYLIST-WIDE artist cap.

Regression for the Bummer Camp run 284c768a (2026-12-14): five distinct seed
artists, One Each on, and the beam still placed a second Early Day Miners track
(track 20) 13 slots after the Early Day Miners seed (track 7).

Root cause: the cap's usage counter only ever counted BRIDGE picks. A pier/seed
artist was excluded from its own two adjacent segments
(`disallow_pier_artists_in_interiors`) and within `min_gap` either side, but in
any segment further away it was a "fresh" artist with a count of zero.

These tests drive the live builder with a tiny synthetic bundle laid out on a
unit circle, so each segment's sonically ideal candidate is known in advance.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_aliases import set_artist_link_map_for_testing
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge_builder import build_pier_bridge_playlist

_IDENTITY = ArtistIdentityConfig(enabled=True)


def _vec(deg: float) -> list[float]:
    rad = np.deg2rad(deg)
    return [float(np.cos(rad)), float(np.sin(rad)), 0.0]


def _bundle(rows: Sequence[tuple[str, float]]) -> ArtifactBundle:
    """rows = [(artist display name, angle in degrees), ...]; track i -> id ``t{i}``."""
    n = len(rows)
    X = np.array([_vec(deg) for _artist, deg in rows], dtype=float)
    G = np.ones((n, 1), dtype=float)
    track_ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    artists = np.array([artist for artist, _deg in rows], dtype=object)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=track_ids,
        artist_keys=np.array([a.lower() for a in artists], dtype=object),
        track_artists=artists,
        track_titles=np.array([f"Song {i}" for i in range(n)], dtype=object),
        X_sonic=X,
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        X_genre_raw=G,
        X_genre_smoothed=G,
        genre_vocab=np.array(["rock"], dtype=object),
        track_id_to_index={str(tid): i for i, tid in enumerate(track_ids)},
    )


def _cfg(**overrides) -> PierBridgeConfig:
    base = dict(
        transition_floor=-1.0,
        bridge_floor=-1.0,
        progress_enabled=False,
        center_transitions=False,
        corridor_width_percentile=0.0,   # admit the whole (tiny) universe
        genre_steering_enabled=False,
        mini_pier_enabled=False,
        tail_dp_enabled=False,
        edge_repair_enabled=False,
        edge_delete_enabled=False,
        variable_bridge_length=False,
        disallow_pier_artists_in_interiors=True,
        max_non_seed_tracks_per_artist=1,
    )
    base.update(overrides)
    return PierBridgeConfig(**base)


def _build(bundle, seeds, total, cfg, *, min_gap=1):
    seed_idx = {int(s[1:]) for s in seeds}
    return build_pier_bridge_playlist(
        seed_track_ids=list(seeds),
        total_tracks=total,
        bundle=bundle,
        candidate_pool_indices=[i for i in range(len(bundle.track_ids)) if i not in seed_idx],
        cfg=cfg,
        X_genre_smoothed=bundle.X_genre_smoothed,
        artist_identity_cfg=_IDENTITY,
        min_gap=min_gap,
    )


def _artists(bundle, result) -> list[str]:
    return [str(bundle.track_artists[i]) for i in result.track_indices]


# Three seeds 60 degrees apart. Track 3 is a SECOND track by seed A's artist,
# parked at 90 degrees -- dead centre of the B->C segment, two full segments
# away from A's own pier. min_gap=1 keeps spacing out of the picture, so only
# the artist cap can stop it.
_DISTINCT_SEED_ROWS = [
    ("Seed A", 0.0),      # t0  seed
    ("Seed B", 60.0),     # t1  seed
    ("Seed C", 120.0),    # t2  seed
    ("Seed A", 90.0),     # t3  the tempting duplicate: dead centre of B->C
    ("Filler 1", 30.0),   # t4  centre of A->B
    ("Filler 2", 200.0),  # t5  everything else is far off the B->C arc
    ("Filler 3", 220.0),  # t6
    ("Filler 4", 240.0),  # t7
    ("Filler 5", 260.0),  # t8
    ("Filler 6", 280.0),  # t9
]


_REPEATED_SEED_ROWS = [
    ("Seed A", 0.0),      # t0  seed
    ("Seed B", 60.0),     # t1  seed
    ("Seed A", 120.0),    # t2  seed (same artist as t0, deliberately)
    ("Seed A", 30.0),     # t3  tempting extra: centre of A->B
    ("Seed A", 90.0),     # t4  tempting extra: centre of B->A
    ("Filler 1", 200.0),
    ("Filler 2", 220.0),
    ("Filler 3", 240.0),
    ("Filler 4", 260.0),
    ("Filler 5", 280.0),
]

# Four seeds; the same BRIDGE artist is the ideal pick for the first bridge
# (30 deg) and again for the third (150 deg).
_CROSS_BRIDGE_ROWS = [
    ("Seed A", 0.0),       # t0
    ("Seed B", 60.0),      # t1
    ("Seed C", 120.0),     # t2
    ("Seed D", 180.0),     # t3
    ("Roamer", 30.0),      # t4  ideal for A->B
    ("Roamer", 150.0),     # t5  ideal for C->D, two bridges later
    ("Filler 1", 90.0),    # t6  centre of B->C
    ("Filler 2", 220.0),
    ("Filler 3", 240.0),
    ("Filler 4", 260.0),
    ("Filler 5", 280.0),
]


def _with_artists(rows, replacements):
    out = list(rows)
    for idx, artist in replacements.items():
        out[idx] = (artist, out[idx][1])
    return out


# ── Controls: the fixtures have teeth ────────────────────────────────────────

def test_weighted_mode_still_allows_a_pier_artist_in_a_distant_segment():
    """Baseline / other-modes guard. Without the cap, the duplicate is the best
    B->C candidate and wins: `disallow_pier_artists_in_interiors` only ever
    covered a pier's OWN two segments. One Each must not change that."""
    bundle = _bundle(_DISTINCT_SEED_ROWS)
    result = _build(bundle, ["t0", "t1", "t2"], 5, _cfg(max_non_seed_tracks_per_artist=None))
    assert result.success
    assert "t3" in result.track_ids, _artists(bundle, result)
    assert _artists(bundle, result).count("Seed A") == 2


def test_weighted_mode_still_allows_a_bridge_artist_to_recur():
    bundle = _bundle(_CROSS_BRIDGE_ROWS)
    result = _build(
        bundle, ["t0", "t1", "t2", "t3"], 7, _cfg(max_non_seed_tracks_per_artist=None)
    )
    assert result.success
    assert {"t4", "t5"} <= set(result.track_ids), _artists(bundle, result)


# ── One Each ─────────────────────────────────────────────────────────────────

def test_one_each_blocks_a_seed_artist_from_every_bridge():
    bundle = _bundle(_DISTINCT_SEED_ROWS)
    result = _build(bundle, ["t0", "t1", "t2"], 5, _cfg())
    assert result.success
    artists = _artists(bundle, result)
    assert "t3" not in result.track_ids, artists
    assert artists.count("Seed A") == 1, artists
    assert len(set(artists)) == len(artists), artists


def test_one_each_survives_disallow_pier_artists_being_relaxed():
    """Seeds mode's insufficient-pool fallback turns
    `disallow_pier_artists_in_interiors` OFF. One Each must not ride on that
    flag: the cap alone keeps every seed artist out of the bridges."""
    bundle = _bundle(_REPEATED_SEED_ROWS[:2] + [("Seed C", 120.0)] + _REPEATED_SEED_ROWS[3:])
    result = _build(
        bundle, ["t0", "t1", "t2"], 5, _cfg(disallow_pier_artists_in_interiors=False)
    )
    assert result.success
    artists = _artists(bundle, result)
    assert artists.count("Seed A") == 1, artists
    assert not {"t3", "t4"} & set(result.track_ids), artists


def test_one_each_preserves_repeated_explicit_seeds_and_adds_no_more():
    """Two seeds by the same artist are the user's call and both stay. The
    generator may not pick a THIRD track by that artist on its own."""
    bundle = _bundle(_REPEATED_SEED_ROWS)
    for disallow_pier in (True, False):
        result = _build(
            bundle, ["t0", "t1", "t2"], 5,
            _cfg(disallow_pier_artists_in_interiors=disallow_pier),
        )
        assert result.success
        assert {"t0", "t2"} <= set(result.track_ids)
        assert _artists(bundle, result).count("Seed A") == 2
        assert not {"t3", "t4"} & set(result.track_ids)


def test_one_each_is_global_across_bridges_for_bridge_artists():
    """A bridge artist used in the first bridge is spent for every later one."""
    bundle = _bundle(_CROSS_BRIDGE_ROWS)
    result = _build(bundle, ["t0", "t1", "t2", "t3"], 7, _cfg())
    assert result.success
    artists = _artists(bundle, result)
    assert artists.count("Roamer") == 1, artists
    assert len(set(artists)) == len(artists), artists


def test_one_each_respects_alias_groups_for_seed_artists():
    """`(Sandy) Alex G` is `Alex G`. A seed by one blocks bridge picks by the other."""
    set_artist_link_map_for_testing([{"type": "alias", "members": ["Alex G", "(Sandy) Alex G"]}])
    bundle = _bundle(_with_artists(_DISTINCT_SEED_ROWS, {0: "Alex G", 3: "(Sandy) Alex G"}))
    result = _build(bundle, ["t0", "t1", "t2"], 5, _cfg())
    assert result.success
    assert "t3" not in result.track_ids, _artists(bundle, result)


def test_one_each_respects_alias_groups_between_bridges():
    set_artist_link_map_for_testing(
        [{"type": "alias", "members": ["Oh Sees", "Thee Oh Sees", "OCS"]}]
    )
    bundle = _bundle(_with_artists(_CROSS_BRIDGE_ROWS, {4: "OCS", 5: "Thee Oh Sees"}))
    result = _build(bundle, ["t0", "t1", "t2", "t3"], 7, _cfg())
    assert result.success
    assert not {"t4", "t5"} <= set(result.track_ids), _artists(bundle, result)


def test_alias_fixture_recurs_without_the_cap():
    """Control for the alias tests: weighted mode keeps both alias members."""
    set_artist_link_map_for_testing(
        [{"type": "alias", "members": ["Oh Sees", "Thee Oh Sees", "OCS"]}]
    )
    bundle = _bundle(_with_artists(_CROSS_BRIDGE_ROWS, {4: "OCS", 5: "Thee Oh Sees"}))
    result = _build(
        bundle, ["t0", "t1", "t2", "t3"], 7, _cfg(max_non_seed_tracks_per_artist=None)
    )
    assert result.success
    assert {"t4", "t5"} <= set(result.track_ids), _artists(bundle, result)


def test_one_each_counts_collaboration_participants():
    """A collaboration spends every participant: `Seed A & Guest` is Seed A."""
    bundle = _bundle(_with_artists(_DISTINCT_SEED_ROWS, {3: "Seed A & Guest"}))
    result = _build(bundle, ["t0", "t1", "t2"], 5, _cfg())
    assert result.success
    assert "t3" not in result.track_ids, _artists(bundle, result)


@pytest.mark.parametrize(
    "extra",
    [
        {"variable_bridge_length": True, "variable_bridge_flex": 2},
        {"tail_dp_enabled": True},
        {"edge_repair_enabled": True},
        {"variable_bridge_length": True, "tail_dp_enabled": True, "edge_repair_enabled": True},
    ],
    ids=["variable_bridge", "tail_dp", "edge_repair", "all_recovery_paths"],
)
def test_one_each_holds_through_every_recovery_path(extra):
    """Variable bridge length, tail-DP and edge repair each re-open the choice
    of bridge tracks. None may reintroduce a seed artist."""
    bundle = _bundle(_DISTINCT_SEED_ROWS)
    result = _build(bundle, ["t0", "t1", "t2"], 5, _cfg(**extra))
    assert result.success
    artists = _artists(bundle, result)
    assert artists.count("Seed A") == 1, artists
    assert len(set(artists)) == len(artists), artists


# ── Tail-DP seam ─────────────────────────────────────────────────────────────
# Tail-DP re-opens the last two slots of a segment AFTER the beam. Its own
# artist check was a `min_gap` recency window, so with a kept prefix longer
# than the gap it could swap in a second track by an artist the prefix already
# used. Capture the legality predicate the builder hands to tail-DP and ask it
# directly -- deterministic, no dependence on the swap actually triggering.

# Six bridge artists with TWO tracks each. The beam never uses one artist twice
# inside a segment, so whichever four it picks, each has an unused twin -- the
# fixture does not depend on which way round the circle the beam goes.
_TAIL_ROWS = [("Seed A", 0.0), ("Seed B", 150.0)] + [
    (f"Pair {k}", angle)
    for k, angles in enumerate(
        [(25.0, 205.0), (50.0, 230.0), (75.0, 255.0), (100.0, 280.0), (125.0, 305.0), (140.0, 330.0)],
        start=1,
    )
    for angle in angles
]


def _probe_tail_dp(monkeypatch, cfg) -> dict:
    """Run a one-segment build and interrogate the legality predicate the
    builder hands to tail-DP.

    The predicate is asked INSIDE the tail-DP call, exactly when tail-DP itself
    would ask: it reads the live cap ledger, which the builder updates as soon
    as the segment is committed (asking afterwards would double-count the
    segment's own picks).
    """
    import src.playlist.pier_bridge.segment_tail as segment_tail

    bundle = _bundle(_TAIL_ROWS)
    artist = lambda i: str(bundle.track_artists[int(i)])  # noqa: E731
    answers: dict = {}

    def _spy(_ctx, *, segment_path, candidates, is_allowed_pair, **_kwargs):
        path = [int(i) for i in segment_path]
        assert len(path) == 4, path
        used_artists = {artist(i) for i in path}
        # path[0] sits two slots behind the tail: outside the min_gap=1 recency
        # window, so only the cap can refuse a second track by its artist.
        twin = next(
            i for i in range(2, len(_TAIL_ROWS)) if artist(i) == artist(path[0]) and i != path[0]
        )
        fresh = [i for i in range(2, len(_TAIL_ROWS)) if artist(i) not in used_artists]
        fresh_other = next(i for i in fresh if artist(i) != artist(fresh[0]))
        fresh_twin = next(i for i in fresh[1:] if artist(i) == artist(fresh[0]))
        answers.update(
            twin_in_first_slot=is_allowed_pair(twin, path[-1]),
            twin_in_last_slot=is_allowed_pair(path[-2], twin),
            two_fresh_artists=is_allowed_pair(fresh[0], fresh_other),
            beam_own_tail=is_allowed_pair(path[-2], path[-1]),
            one_fresh_artist_twice=is_allowed_pair(fresh[0], fresh_twin),
        )
        return None  # never swap; we only want the predicate

    monkeypatch.setattr(segment_tail, "optimize_segment_tail", _spy)
    result = _build(bundle, ["t0", "t1"], 6, cfg, min_gap=1)
    assert result.success
    assert answers, "tail-DP was not invoked"
    return answers


def test_tail_dp_may_repeat_a_prefix_artist_without_the_cap(monkeypatch):
    answers = _probe_tail_dp(
        monkeypatch, _cfg(tail_dp_enabled=True, max_non_seed_tracks_per_artist=None)
    )
    assert answers["twin_in_first_slot"] is True
    assert answers["two_fresh_artists"] is True
    assert answers["beam_own_tail"] is True


def test_tail_dp_cannot_repeat_a_prefix_artist_under_one_each(monkeypatch):
    answers = _probe_tail_dp(monkeypatch, _cfg(tail_dp_enabled=True))
    assert answers["twin_in_first_slot"] is False   # artist already in the kept prefix
    assert answers["twin_in_last_slot"] is False    # ... in either tail slot
    assert answers["one_fresh_artist_twice"] is False
    assert answers["two_fresh_artists"] is True     # the cap does not freeze tail-DP
    assert answers["beam_own_tail"] is True


def test_tail_dp_never_sees_a_seed_artist_under_one_each(monkeypatch):
    import src.playlist.pier_bridge.segment_tail as segment_tail

    captured: dict = {}

    def _spy(_ctx, *, segment_path, candidates, is_allowed_pair, **_kwargs):
        captured.setdefault("candidates", []).append([int(i) for i in candidates])
        tail = int(list(segment_path)[-1])
        captured.setdefault("seed_dup_allowed", []).append(is_allowed_pair(3, tail))
        return None

    monkeypatch.setattr(segment_tail, "optimize_segment_tail", _spy)
    bundle = _bundle(_DISTINCT_SEED_ROWS)
    result = _build(bundle, ["t0", "t1", "t2"], 5, _cfg(tail_dp_enabled=True))
    assert result.success
    assert captured["candidates"], "tail-DP was not invoked"
    assert all(3 not in cands for cands in captured["candidates"])
    assert captured["seed_dup_allowed"] and not any(captured["seed_dup_allowed"])


# ── Last-resort greedy placement ─────────────────────────────────────────────

def test_greedy_terminal_path_treats_the_artist_cap_as_hard():
    """The never-fail fallback relaxes the soft axes, not diversity: with the
    cap it only uses artists that still have allowance, and gives up (None)
    rather than fill a slot with a capped artist."""
    from src.playlist.pier_bridge_builder import _greedy_terminal_path

    bundle = _bundle(_DISTINCT_SEED_ROWS)
    X = bundle.X_sonic
    keys = lambda i: {str(bundle.track_artists[int(i)]).lower()}  # noqa: E731
    spent = {"seed a": 1}
    allowance = lambda key: 1 - spent.get(key, 0)  # noqa: E731

    # Unrestricted: the duplicate (t3) is the best B->C filler and is taken.
    legacy = _greedy_terminal_path([3, 4, 5], set(), 1, 2, 1, X, artist_key_fn=keys)
    assert legacy == [3]

    capped = _greedy_terminal_path(
        [3, 4, 5], set(), 1, 2, 1, X, artist_key_fn=keys, artist_allowance_fn=allowance
    )
    assert capped is not None and 3 not in capped

    # Only capped-artist material left: refuse instead of violating the cap.
    assert _greedy_terminal_path(
        [3], set(), 1, 2, 1, X, artist_key_fn=keys, artist_allowance_fn=allowance
    ) is None
    # Two slots, one artist with a single allowance: no in-segment escalation.
    twin_bundle = _bundle([("Seed A", 0.0), ("Seed B", 60.0), ("Twin", 20.0), ("Twin", 40.0)])
    twin_keys = lambda i: {str(twin_bundle.track_artists[int(i)]).lower()}  # noqa: E731
    assert _greedy_terminal_path(
        [2, 3], set(), 0, 1, 2, twin_bundle.X_sonic,
        artist_key_fn=twin_keys, artist_allowance_fn=lambda _k: 1,
    ) is None
    assert _greedy_terminal_path(
        [2, 3], set(), 0, 1, 2, twin_bundle.X_sonic, artist_key_fn=twin_keys,
    ) is not None
