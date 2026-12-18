"""Final validation of the playlist-wide artist cap ("One Each").

The validator is the last line of defence: whatever the beam, widening ladder,
tail-DP or edge repair did, a duplicate the user did not ask for is reported
before the playlist is emitted (Bummer Camp run 284c768a, 2026-12-14, passed
validation with a duplicated seed artist and an empty warning list).

Explicit seeds are never a violation -- two seeds by one artist are the user's
choice. What is a violation is a track the GENERATOR added on top.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_aliases import set_artist_link_map_for_testing
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.pipeline.post_validation import (
    find_artist_diversity_violations,
    run_post_order_validation,
    summarize_artist_identities,
)

_IDENTITY = ArtistIdentityConfig(enabled=True)


def _s(*names):
    return set(names)


# ── pure helpers ─────────────────────────────────────────────────────────────

def test_generated_duplicate_of_a_seed_artist_is_a_violation():
    tracks = [_s("a"), _s("x"), _s("b"), _s("a"), _s("c")]
    v = find_artist_diversity_violations(tracks, 1, seed_positions=[0, 2, 4])
    assert v == [{
        "artist": "a", "count": 2, "positions": [1, 4],
        "seed_positions": [1], "generated_positions": [4], "allowed_generated": 0,
    }]


def test_repeated_explicit_seeds_are_not_a_violation():
    tracks = [_s("a"), _s("x"), _s("a"), _s("y"), _s("c")]
    assert find_artist_diversity_violations(tracks, 1, seed_positions=[0, 2, 4]) == []


def test_repeated_explicit_seeds_plus_a_generated_track_is_a_violation():
    tracks = [_s("a"), _s("a"), _s("a"), _s("y"), _s("c")]
    v = find_artist_diversity_violations(tracks, 1, seed_positions=[0, 2, 4])
    assert [(d["artist"], d["generated_positions"]) for d in v] == [("a", [2])]


def test_two_generated_tracks_by_one_artist_is_a_violation():
    tracks = [_s("a"), _s("x"), _s("b"), _s("x"), _s("c")]
    v = find_artist_diversity_violations(tracks, 1, seed_positions=[0, 2, 4])
    assert [(d["artist"], d["generated_positions"], d["allowed_generated"]) for d in v] == [
        ("x", [2, 4], 1)
    ]


def test_collaboration_spends_every_participant():
    tracks = [_s("a"), _s("a", "guest"), _s("b")]
    v = find_artist_diversity_violations(tracks, 1, seed_positions=[0, 2])
    assert [d["artist"] for d in v] == ["a"]


def test_no_cap_disables_the_check():
    tracks = [_s("a"), _s("a"), _s("a")]
    assert find_artist_diversity_violations(tracks, None, seed_positions=[0]) == []
    assert find_artist_diversity_violations(tracks, 0, seed_positions=[0]) == []


def test_a_cap_of_two_allows_one_generated_track_beside_a_seed():
    tracks = [_s("a"), _s("a"), _s("b")]
    assert find_artist_diversity_violations(tracks, 2, seed_positions=[0, 2]) == []
    tracks = [_s("a"), _s("a"), _s("a"), _s("b")]
    assert len(find_artist_diversity_violations(tracks, 2, seed_positions=[0, 3])) == 1


def test_summary_reports_duplicates_and_whether_seeds_asked_for_them():
    tracks = [_s("a"), _s("x"), _s("a"), _s("x"), _s("c")]
    report = summarize_artist_identities(tracks, seed_positions=[0, 2, 4])
    assert report["total_tracks"] == 5
    assert report["distinct_artist_identities"] == 3
    by_artist = {d["artist"]: d for d in report["duplicates"]}
    assert by_artist["a"]["positions"] == [1, 3]
    assert by_artist["a"]["requested_by_seeds"] is True
    assert by_artist["x"]["positions"] == [2, 4]
    assert by_artist["x"]["requested_by_seeds"] is False


# ── run_post_order_validation wiring ─────────────────────────────────────────

def _bundle(artists):
    n = len(artists)
    track_ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    X = np.eye(n, dtype=float)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=track_ids,
        artist_keys=np.array([a.lower() for a in artists], dtype=object),
        track_artists=np.array(artists, dtype=object),
        track_titles=np.array([f"Song {i}" for i in range(n)], dtype=object),
        X_sonic=X, X_sonic_start=None, X_sonic_mid=None, X_sonic_end=None,
        X_genre_raw=X, X_genre_smoothed=X,
        genre_vocab=np.array([f"g{i}" for i in range(n)], dtype=object),
        track_id_to_index={str(t): i for i, t in enumerate(track_ids)},
    )


def _validate(artists, seeds, *, cap=1):
    bundle = _bundle(artists)
    return run_post_order_validation(
        bundle=bundle,
        ordered_track_ids=[f"t{i}" for i in range(len(artists))],
        expected_length=len(artists),
        excluded_track_ids=None,
        seed_track_ids_for_pier=list(seeds),
        artist_identity_cfg=_IDENTITY,
        playlist_artist_cap=cap,
    )


def test_bummer_camp_shape_is_reported():
    """Five distinct seed artists; the generator repeated one of them."""
    artists = ["Halo", "f1", "Early Day Miners", "f2", "At", "f3", "Fog Lake",
               "Early Day Miners", "Shy Boys"]
    v = _validate(artists, ["t0", "t2", "t4", "t6", "t8"])
    hits = [w for w in v.warnings if w.startswith("artist_diversity_violation")]
    assert len(hits) == 1
    assert "early day miners" in hits[0] and "generated_positions=[8]" in hits[0]
    assert v.summary["artist_diversity_violations"] == 1
    assert v.summary["duplicate_artist_identities"] == 1
    assert v.summary["distinct_artist_identities"] == 8
    assert v.artist_report["duplicates"][0]["requested_by_seeds"] is False


def test_clean_one_each_playlist_has_no_warnings():
    v = _validate(["A", "f1", "B", "f2", "C"], ["t0", "t2", "t4"])
    assert v.warnings == []
    assert v.summary["artist_diversity_violations"] == 0
    assert v.summary["duplicate_artist_identities"] == 0
    assert v.summary["distinct_artist_identities"] == 5


def test_repeated_explicit_seeds_are_reported_but_not_flagged():
    v = _validate(["A", "f1", "A", "f2", "C"], ["t0", "t2", "t4"])
    assert not [w for w in v.warnings if w.startswith("artist_diversity_violation")]
    assert v.summary["duplicate_artist_identities"] == 1
    assert v.summary["duplicates_requested_by_seeds"] == 1
    assert v.artist_report["duplicates"][0]["requested_by_seeds"] is True


def test_alias_linked_artists_are_one_identity_to_the_validator():
    set_artist_link_map_for_testing([{"type": "alias", "members": ["Alex G", "(Sandy) Alex G"]}])
    v = _validate(["Alex G", "f1", "B", "(Sandy) Alex G", "C"], ["t0", "t2", "t4"])
    assert v.summary["artist_diversity_violations"] == 1


def test_weighted_mode_reports_duplicates_without_flagging_them():
    """No cap configured: the duplicate is still visible in the report, but it
    is not a violation of anything."""
    v = _validate(["A", "f1", "B", "A", "C"], ["t0", "t2", "t4"], cap=None)
    assert v.warnings == []
    assert v.summary["duplicate_artist_identities"] == 1
    assert v.summary["artist_diversity_violations"] == 0


def test_identity_count_log_says_it_counts_every_credited_artist(caplog):
    with caplog.at_level("INFO"):
        v = _validate(["A feat. B", "f1", "C"], ["t0", "t2"])
    assert v.summary["distinct_artist_identities"] > 3  # collaborators count, so it can exceed the track count
    line = next(r.getMessage() for r in caplog.records if "distinct_artist_identities=" in r.getMessage())
    assert "collaborators included" in line and "primary credits only" in line


# ── Siblings directly next to each other ─────────────────────────────────────
# (2026-12-17, Bummer Camp run 3720dc.) Christopher Owens landed right after the
# Girls seed and the validator, which only knew artist keys, reported nothing.

from src.playlist.pipeline.post_validation import find_sibling_adjacent_violations  # noqa: E402

_GIRLS_OWENS = [{"type": "sibling", "members": ["Christopher Owens", "Girls"]}]


def _sib(*groups):
    return [frozenset(f"sibling:{g}" for g in gs) for gs in groups]


def test_adjacent_sibling_pair_is_a_violation():
    """Fails if find_sibling_adjacent_violations does not compare neighbours."""
    tokens = _sib({"g"}, {"g"}, set())
    assert find_sibling_adjacent_violations(tokens, pier_positions=[]) == [(1, 2, "sibling:g")]


def test_sibling_two_slots_apart_is_fine():
    """Fails if the check looks beyond the next slot."""
    assert find_sibling_adjacent_violations(_sib({"g"}, set(), {"g"}), pier_positions=[]) == []


def test_two_adjacent_seeds_are_the_users_choice():
    """Fails if a pier-vs-pier pair is not exempt (same exemption as the artist-gap check)."""
    tokens = _sib({"g"}, {"g"})
    assert find_sibling_adjacent_violations(tokens, pier_positions=[0, 1]) == []
    assert find_sibling_adjacent_violations(tokens, pier_positions=[0]) == [(1, 2, "sibling:g")]


def test_validation_flags_a_generated_sibling_next_to_a_seed():
    """Fails if run_post_order_validation does not call the check or record it in warnings and summary."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    v = _validate(["Girls", "Christopher Owens", "Filler", "B", "C"], ["t0", "t3", "t4"], cap=None)
    hits = [w for w in v.warnings if w.startswith("sibling_adjacent_violation")]
    assert len(hits) == 1 and "positions=[1, 2]" in hits[0]
    assert v.summary["sibling_adjacent_violations"] == 1


def test_validation_accepts_siblings_that_are_not_adjacent_or_have_no_links():
    """Fails if siblings are flagged merely for sharing a playlist, or when no links exist."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    v = _validate(["Girls", "Filler", "Christopher Owens", "B", "C"], ["t0", "t3", "t4"], cap=None)
    assert not [w for w in v.warnings if w.startswith("sibling_adjacent_violation")]
    assert v.summary["sibling_adjacent_violations"] == 0
    set_artist_link_map_for_testing([])
    v = _validate(["Girls", "Christopher Owens", "Filler", "B", "C"], ["t0", "t3", "t4"], cap=None)
    assert v.summary["sibling_adjacent_violations"] == 0


def test_validation_exempts_two_adjacent_seed_siblings():
    """Fails if the seed exemption is not applied by run_post_order_validation."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    v = _validate(["Girls", "Christopher Owens", "Filler", "B", "C"], ["t0", "t1", "t4"], cap=None)
    assert v.summary["sibling_adjacent_violations"] == 0
