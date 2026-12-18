from pathlib import Path

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.config import default_ds_config
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pipeline.pier_bridge_overrides import apply_pier_bridge_overrides
from src.playlist.repair.edge_repair import repair_playlist_edges
from src.playlist.transition_metrics import build_transition_metric_context, score_transition_edge


def _repair_bundle(
    *,
    titles: list[str] | None = None,
    artists: list[str] | None = None,
    X: list[list[float]] | None = None,
) -> ArtifactBundle:
    X_arr = np.array(
        X
        if X is not None
        else [
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    n = int(X_arr.shape[0])
    track_ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=track_ids,
        artist_keys=np.array(artists or [f"artist-{i}" for i in range(n)], dtype=object),
        track_artists=np.array(artists or [f"Artist {i}" for i in range(n)], dtype=object),
        track_titles=np.array(titles or [f"Track {i}" for i in range(n)], dtype=object),
        X_sonic=X_arr,
        X_sonic_start=X_arr,
        X_sonic_mid=X_arr,
        X_sonic_end=X_arr,
        X_genre_raw=np.eye(n, dtype=float),
        X_genre_smoothed=np.eye(n, dtype=float),
        genre_vocab=np.array([f"g{i}" for i in range(n)], dtype=object),
        track_id_to_index={str(tid): i for i, tid in enumerate(track_ids)},
    )


def _context(bundle: ArtifactBundle):
    return build_transition_metric_context(
        X_sonic=bundle.X_sonic,
        X_start=bundle.X_sonic_start,
        X_mid=bundle.X_sonic_mid,
        X_end=bundle.X_sonic_end,
        X_genre=bundle.X_genre_smoothed,
        center_transitions=False,
    )


def test_edge_repair_noops_when_edges_are_clean():
    bundle = _repair_bundle()
    ctx = _context(bundle)

    result = repair_playlist_edges(
        final_indices=[0, 3, 2],
        candidate_indices=[1, 4],
        metric_context=ctx,
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 2},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
    )

    assert result.indices == [0, 3, 2]
    assert result.swap_log == []


def test_edge_repair_replaces_destination_interior_track():
    bundle = _repair_bundle()
    ctx = _context(bundle)

    result = repair_playlist_edges(
        final_indices=[0, 1, 2],
        candidate_indices=[3],
        metric_context=ctx,
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 2},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
    )

    assert result.indices == [0, 3, 2]
    assert result.swap_log[0]["position"] == 1
    assert result.swap_log[0]["old_idx"] == 1
    assert result.swap_log[0]["new_idx"] == 3
    assert min(
        score_transition_edge(ctx, result.indices[i - 1], result.indices[i])["T"]
        for i in range(1, len(result.indices))
    ) >= 0.2


def test_edge_repair_for_bad_edge_into_pier_replaces_source_not_pier():
    bundle = _repair_bundle()
    ctx = _context(bundle)

    result = repair_playlist_edges(
        final_indices=[0, 1, 2],
        candidate_indices=[3],
        metric_context=ctx,
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 2},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
        repair_edge_position=2,
    )

    assert result.indices == [0, 3, 2]
    assert result.swap_log[0]["position"] == 1
    assert result.swap_log[0]["reason"] == "source_before_pier"


def test_edge_repair_refuses_seed_duplicate_artist_allowed_title_and_pier_violations():
    bundle = _repair_bundle(
        titles=[
            "Seed A",
            "Broken",
            "Seed B",
            "Seed A",
            "Candidate (Live)",
        ],
        artists=["Pier A", "Broken Artist", "Pier B", "Pier A", "Other Artist"],
    )
    ctx = _context(bundle)

    result = repair_playlist_edges(
        final_indices=[0, 1, 2],
        candidate_indices=[0, 2, 3, 4],
        metric_context=ctx,
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 2},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
        allowed_indices={0, 1, 2, 3, 4},
        disallowed_artist_keys={"pier a"},
    )

    assert result.indices == [0, 1, 2]
    refusal_reasons = {entry["reason"] for entry in result.swap_log}
    assert {
        "candidate_is_seed",
        "candidate_is_pier",
        "duplicate_track_key",
        "disallowed_artist",
        "title_artifact",
    } <= refusal_reasons


def test_edge_repair_refuses_candidate_that_exceeds_non_seed_artist_cap():
    bundle = _repair_bundle(
        X=[
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        artists=["Pier A", "Broken Artist", "Pier B", "Duplicate Artist", "Duplicate Artist"],
    )
    ctx = _context(bundle)

    result = repair_playlist_edges(
        final_indices=[0, 1, 3, 2],
        candidate_indices=[4],
        metric_context=ctx,
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 3},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
        max_non_seed_tracks_per_artist=1,
    )

    assert result.indices == [0, 1, 3, 2]
    assert "max_non_seed_artist_cap" in {entry["reason"] for entry in result.swap_log}


def test_edge_repair_refuses_collaboration_secondary_artist_that_exceeds_non_seed_artist_cap():
    bundle = _repair_bundle(
        X=[
            [1.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        artists=["Pier A", "Broken Artist", "Pier B", "Guest Artist", "Main Artist & Guest Artist"],
    )
    ctx = _context(bundle)

    result = repair_playlist_edges(
        final_indices=[0, 1, 3, 2],
        candidate_indices=[4],
        metric_context=ctx,
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 3},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
        max_non_seed_tracks_per_artist=1,
        artist_identity_cfg=ArtistIdentityConfig(enabled=True),
    )

    assert result.indices == [0, 1, 3, 2]
    assert "max_non_seed_artist_cap" in {entry["reason"] for entry in result.swap_log}


def test_edge_repair_nested_config_overrides_are_parsed():
    pb_cfg, _tuning, _sources = apply_pier_bridge_overrides(
        pier_bridge_config=PierBridgeConfig(),
        cfg=default_ds_config("dynamic", playlist_len=3),
        overrides={},
        pb_overrides={
            "edge_repair": {
                "enabled": True,
                "centered_cos_floor": -0.6,
                "margin": 0.08,
                "variety_guard": {
                    "enabled": True,
                    "threshold": 0.9,
                },
            }
        },
        artist_playlist=False,
        dry_run=True,
        audit_cfg=None,
    )

    assert pb_cfg.edge_repair_enabled is True
    assert pb_cfg.edge_repair_centered_cos_floor == -0.6
    assert pb_cfg.edge_repair_margin == 0.08
    assert pb_cfg.edge_repair_variety_guard_enabled is True
    assert pb_cfg.edge_repair_variety_guard_threshold == 0.9


# ── One Each: the artist cap is playlist-wide and counts seeds ──────────────
# (2026-12-14, Bummer Camp run 284c768a.) The repair pass used to skip seed
# positions when counting, so a replacement by a seed's artist read as that
# artist's FIRST track.

_CAP_REPAIR_X = [
    [1.0, 0.0],
    [-1.0, 0.0],
    [1.0, 0.0],
    [1.0, 0.0],
    [1.0, 0.0],
]


def _cap_repair(artists, *, cap=1, identity=True):
    bundle = _repair_bundle(X=_CAP_REPAIR_X, artists=artists)
    return repair_playlist_edges(
        final_indices=[0, 1, 3, 2],
        candidate_indices=[4],
        metric_context=_context(bundle),
        bundle=bundle,
        seed_indices={0, 2},
        pier_positions={0, 3},
        transition_floor=0.2,
        centered_cos_floor=-0.5,
        margin=0.05,
        max_non_seed_tracks_per_artist=cap,
        artist_identity_cfg=ArtistIdentityConfig(enabled=True) if identity else None,
    )


def test_edge_repair_fixture_swaps_when_no_cap_is_set():
    """Control: the same replacement IS taken without the cap."""
    result = _cap_repair(["Pier A", "Broken Artist", "Pier B", "Other", "Pier A"], cap=None)
    assert result.indices == [0, 4, 3, 2]


def test_edge_repair_refuses_a_seed_artist_under_the_artist_cap():
    result = _cap_repair(["Pier A", "Broken Artist", "Pier B", "Other", "Pier A"])
    assert result.indices == [0, 1, 3, 2]
    assert "max_non_seed_artist_cap" in {entry["reason"] for entry in result.swap_log}


def test_edge_repair_artist_cap_follows_alias_links():
    from src.playlist.artist_aliases import set_artist_link_map_for_testing

    set_artist_link_map_for_testing([{"type": "alias", "members": ["Alex G", "(Sandy) Alex G"]}])
    result = _cap_repair(["Alex G", "Broken Artist", "Pier B", "Other", "(Sandy) Alex G"])
    assert result.indices == [0, 1, 3, 2]
    assert "max_non_seed_artist_cap" in {entry["reason"] for entry in result.swap_log}


def test_edge_repair_still_works_when_explicit_seeds_repeat_an_artist():
    """Two seeds by one artist already exceed a cap of 1. That is the user's
    choice and must not freeze the repair pass: an unrelated replacement is
    still accepted, only a THIRD track by that artist is refused."""
    result = _cap_repair(["Twin", "Broken Artist", "Twin", "Other", "Fresh Artist"])
    assert result.indices == [0, 4, 3, 2]

    refused = _cap_repair(["Twin", "Broken Artist", "Twin", "Other", "Twin"])
    assert refused.indices == [0, 1, 3, 2]
    assert "max_non_seed_artist_cap" in {entry["reason"] for entry in refused.swap_log}


# ── Siblings may share a playlist but never sit directly next to each other ──
# (2026-12-17, Bummer Camp run 3720dc.) The repair pass swapped Christopher Owens
# in right after the Girls seed: sibling links are deliberately not folded into
# the artist keys the min_gap check reads, so only the beam knew about them.

import pytest  # noqa: E402

from src.playlist.artist_aliases import set_artist_link_map_for_testing  # noqa: E402
from src.playlist.repair.edge_repair import (  # noqa: E402
    _candidate_refusal_reasons,
    replacement_rule_checker,
)

_GIRLS_OWENS = [{"type": "sibling", "members": ["Christopher Owens", "Girls"]}]


def _sibling_reasons(artists, current, position, candidate, *, min_gap=0, seeds=(), piers=(),
                     identity=False):
    bundle = _repair_bundle(artists=artists)
    return _candidate_refusal_reasons(
        candidate=candidate, current_indices=current, replace_position=position, bundle=bundle,
        seed_indices=set(seeds), pier_indices=set(piers), allowed_indices=None,
        disallowed_artist_keys=set(), metric_context=_context(bundle),
        variety_guard_enabled=False, variety_guard_threshold=1.0,
        max_non_seed_tracks_per_artist=None,
        artist_identity_cfg=ArtistIdentityConfig(enabled=True) if identity else None,
        min_gap=min_gap,
    )


_SIB_ARTISTS = ["Girls", "Filler One", "Filler Two", "Christopher Owens", "Filler Three"]


@pytest.mark.parametrize("min_gap", [0, 1, 9])
def test_sibling_of_the_previous_track_is_refused(min_gap):
    """Fails if the new reason is missing, or if it only fires when min_gap > 0."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    reasons = _sibling_reasons(_SIB_ARTISTS, [0, 1, 2], 1, 3, min_gap=min_gap)
    assert "sibling_adjacent" in reasons


@pytest.mark.parametrize("min_gap", [0, 9])
def test_sibling_of_the_next_track_is_refused(min_gap):
    """Fails if only position-1 is looked at."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    reasons = _sibling_reasons(_SIB_ARTISTS, [1, 2, 0], 1, 3, min_gap=min_gap)
    assert "sibling_adjacent" in reasons


def test_sibling_two_slots_away_is_not_refused_for_this_reason():
    """Fails if the rule is widened to the whole min_gap window."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    before = _sibling_reasons(_SIB_ARTISTS, [0, 1, 2], 2, 3, min_gap=9)
    after = _sibling_reasons(_SIB_ARTISTS, [2, 1, 0], 0, 3, min_gap=9)
    assert "sibling_adjacent" not in before
    assert "sibling_adjacent" not in after


def test_a_seed_or_pier_neighbour_does_not_exempt_the_sibling_rule():
    """Fails if neighbours in seed_indices / pier_indices are skipped."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    reasons = _sibling_reasons(_SIB_ARTISTS, [0, 1, 2], 1, 3, seeds={0}, piers={0})
    assert "sibling_adjacent" in reasons


def test_unlinked_artists_are_unaffected_by_the_sibling_rule():
    """Fails if the check refuses on anything but a shared sibling group."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    assert _sibling_reasons(_SIB_ARTISTS, [0, 1, 2], 1, 4) == []


def test_no_links_configured_leaves_the_reasons_unchanged():
    """Fails if the rule fires without any sibling link (Girls next to Owens is legal then)."""
    set_artist_link_map_for_testing([])
    assert _sibling_reasons(_SIB_ARTISTS, [0, 1, 2], 1, 3, min_gap=9) == []
    assert _sibling_reasons(_SIB_ARTISTS, [1, 2, 0], 1, 3, min_gap=0) == []


def test_a_collaboration_credit_that_includes_a_sibling_is_refused():
    """Fails if collaborations are not split into participants (spacing.py does that)."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    artists = ["Girls", "Filler One", "Filler Two", "Christopher Owens & Some Guest"]
    reasons = _sibling_reasons(artists, [0, 1, 2], 1, 3, identity=True)
    assert "sibling_adjacent" in reasons
    reasons = _sibling_reasons(["Girls feat. Some Guest", "Filler One", "Filler Two", "Christopher Owens"],
                               [0, 1, 2], 1, 3, identity=True)
    assert "sibling_adjacent" in reasons


def test_replacement_rule_checker_rejects_an_adjacent_sibling_and_allows_one_two_slots_away():
    """Fails if "sibling_adjacent" is missing from the checker's hard set."""
    set_artist_link_map_for_testing(_GIRLS_OWENS)
    bundle = _repair_bundle(artists=_SIB_ARTISTS)
    check = replacement_rule_checker(
        bundle=bundle, playlist_indices=[0, 1, 2], position=1, metric_context=_context(bundle),
        artist_cap=None, min_gap=0, artist_identity_cfg=None,
    )
    assert check(3) is False  # Owens between Girls and a filler
    assert check(4) is True
    far = replacement_rule_checker(
        bundle=bundle, playlist_indices=[0, 1, 2], position=2, metric_context=_context(bundle),
        artist_cap=None, min_gap=0, artist_identity_cfg=None,
    )
    assert far(3) is True  # Girls is two slots away


def test_repair_pass_skips_an_adjacent_sibling_for_the_next_best_candidate_and_tallies_it():
    """Fails if repair_playlist_edges ignores the reason: it would take candidate 3."""
    X = [[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.9, 0.436]]
    artists = ["Girls", "Broken Artist", "Pier B", "Christopher Owens", "Other"]

    def run():
        bundle = _repair_bundle(X=X, artists=artists)
        return repair_playlist_edges(
            final_indices=[0, 1, 2], candidate_indices=[3, 4], metric_context=_context(bundle),
            bundle=bundle, seed_indices={0, 2}, pier_positions={0, 2},
            transition_floor=0.2, centered_cos_floor=-0.5, margin=0.05,
        )

    set_artist_link_map_for_testing([])
    assert run().indices == [0, 3, 2]  # control: Owens is the best candidate without the link

    set_artist_link_map_for_testing(_GIRLS_OWENS)
    result = run()
    assert result.indices == [0, 4, 2]
    refused = [e for e in result.swap_log if e.get("reason") == "sibling_adjacent"]
    assert [e["candidate_idx"] for e in refused] == [3]
