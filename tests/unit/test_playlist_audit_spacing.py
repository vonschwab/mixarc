from types import SimpleNamespace

import numpy as np
import pytest

from src.playlist.artist_aliases import set_artist_link_map_for_testing
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.pier_bridge import mini_pier_select
from src.playlist.repair.edge_delete import delete_broken_edges
from src.playlist.spacing import make_spacing_key_getter


def _bundle(artists):
    return SimpleNamespace(
        track_artists=artists, artist_keys=artists,
        track_ids=[f"t{i}" for i in range(len(artists))],
        track_titles=[f"song{i}" for i in range(len(artists))],
    )


def _positions(piers, length):
    base, rem = divmod(length - len(piers), len(piers) - 1)
    positions = [0]
    for i in range(len(piers) - 1):
        positions.append(positions[-1] + base + (i < rem) + 1)
    return positions


@pytest.mark.parametrize("thin", [False, True])
def test_final_mini_pier_positions_respect_artist_spacing(monkeypatch, thin):
    artists = ["Kiwi jr."] * 10 + ["EZTV"] * 2 + [f"artist{i}" for i in range(30)]
    if thin:
        artists[10:] = ["EZTV"] * (len(artists) - 10)
    bundle = _bundle(artists)
    keys = make_spacing_key_getter(bundle, ArtistIdentityConfig(enabled=True))
    monkeypatch.setattr(mini_pier_select, "select_waypoint", lambda a, b, cand, X, **kw:
                        next((c for c in cand if c not in kw["exclude"]), None))
    piers = mini_pier_select.plan_pier_sequence(
        list(range(10)), 60, list(range(10, len(artists))), np.zeros((len(artists), 2)),
        max_interior=5, margin=.12, k_broad=150, max_waypoints=15,
        balance_gaps=True, spacing_keys_of=keys, min_gap=9,
    )
    assert [p for p in piers if p < 10] == list(range(10))
    positions = _positions(piers, 60)
    for i, p in enumerate(piers):
        for j in range(i + 1, len(piers)):
            if p < 10 and piers[j] < 10:
                continue  # original seed anchors retain their exemption
            if keys(p) & keys(piers[j]):
                assert positions[j] - positions[i] >= 9


def test_spacing_keys_resolve_ensembles_collaborators_aliases_and_siblings():
    set_artist_link_map_for_testing([
        {"type": "alias", "members": ["Alex G", "(Sandy) Alex G"]},
        {"type": "sibling", "members": ["Smog", "Bill Callahan"]},
    ])
    artists = ["Bill Evans", "Bill Evans Trio", "Bob Brookmeyer & Bill Evans",
               "Alex G", "(Sandy) Alex G", "Smog", "Bill Callahan", "Unrelated"]
    keys = make_spacing_key_getter(_bundle(artists), ArtistIdentityConfig(enabled=True))
    assert keys(0) & keys(1) & keys(2)
    assert keys(3) & keys(4)
    assert keys(5) & keys(6)
    assert not keys(0) & keys(7)


@pytest.mark.parametrize("right, expected_deletion", [(5, False), (6, True)])
def test_deletion_uses_resolved_participants_and_exact_gap_boundary(right, expected_deletion):
    artists = [f"unique{i}" for i in range(9)]
    artists[2], artists[right] = "Bill Evans", "Bob Brookmeyer & Bill Evans"
    keys = make_spacing_key_getter(_bundle(artists), ArtistIdentityConfig(enabled=True))
    result = delete_broken_edges(
        list(range(9)), edge_score=lambda a, b: .05 if (a, b) == (3, 4) else .9,
        floor=.3, protected_indices={0, 8}, max_deletions=1,
        artist_keys_of=keys, min_gap=3,
    )
    assert bool(result.delete_log) is expected_deletion


def test_deletion_does_not_worsen_an_existing_identity_gap_breach():
    artists = [f"unique{i}" for i in range(9)]
    artists[2], artists[5] = "Bill Evans", "Bill Evans Trio"
    result = delete_broken_edges(
        list(range(9)), edge_score=lambda a, b: .05 if (a, b) == (3, 4) else .9,
        floor=.3, protected_indices={0, 8}, max_deletions=1,
        artist_keys_of=make_spacing_key_getter(_bundle(artists), ArtistIdentityConfig(enabled=True)), min_gap=4,
    )
    assert not result.delete_log
