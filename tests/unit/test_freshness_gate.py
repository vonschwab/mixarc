"""Freshness (personal Last.fm recency) must be OFF when it is switched off.

Regression for the Bummer Camp run 284c768a (2026-12-14). The log showed

    Last.fm recency exclusions: before=44955 after=43543 excluded=1412 lookback_days=60

Root cause: `PlaylistGenerator._compute_excluded_from_scrobbles` never looked at
`recently_played_filter.enabled`. Its only guard was `lookback_days <= 0`, and
the GUI always submits the saved window (60 days here) whether or not the
Freshness box is ticked -- so in Seeds mode (and four other call sites) a
disabled Freshness setting still removed every track scrobbled in the window.
The same function also ignored the "plays >=" threshold entirely.

Radio-channel history is a different mechanism (`radio_excluded_track_ids`) and
must keep working whatever Freshness is set to.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from src.playlist import filtering
from src.playlist_generator import PlaylistGenerator
from src.playlist_gui.policy import derive_runtime_config
from src.playlist_gui.ui_state import UIStateModel
from tests.conftest_playlist_generator import make_synthetic_generator


def _now_ts(days_ago: float = 0.0) -> int:
    return int((datetime.now() - timedelta(days=days_ago)).timestamp())


def _scrobble(artist: str, title: str, days_ago: float = 1.0) -> dict:
    return {"artist": artist, "title": title, "timestamp": _now_ts(days_ago)}


LIBRARY = [
    {"rating_key": "seed", "artist": "Seed Artist", "title": "Seed Song", "duration": 180000},
    {"rating_key": "heard", "artist": "Heard Artist", "title": "Heard Song", "duration": 180000},
    {"rating_key": "twice", "artist": "Twice Artist", "title": "Twice Song", "duration": 180000},
    {"rating_key": "fresh", "artist": "Fresh Artist", "title": "Fresh Song", "duration": 180000},
]

# "heard" once, "twice" two times, the seed itself once -- all inside 60 days.
SCROBBLES = [
    _scrobble("Heard Artist", "Heard Song", 3),
    _scrobble("Twice Artist", "Twice Song", 5),
    _scrobble("Twice Artist", "Twice Song", 9),
    _scrobble("Seed Artist", "Seed Song", 2),
]


class _Library:
    similarity_calc = object()

    def __init__(self, tracks):
        self._tracks = [dict(t) for t in tracks]

    def get_all_tracks(self, library_id=None):
        return [dict(t) for t in self._tracks]

    def get_track_by_key(self, key):
        return next((dict(t) for t in self._tracks if t["rating_key"] == key), None)


class _LastFM:
    def __init__(self, scrobbles):
        self._scrobbles = list(scrobbles)
        self.fetches = 0

    def get_recent_tracks(self, days=90, use_cache=True):
        self.fetches += 1
        return list(self._scrobbles)


def _config(*, enabled: bool, lookback_days: int = 60, min_playcount: int = 1):
    class _Config:
        recently_played_filter_enabled = enabled
        recently_played_lookback_days = lookback_days
        recently_played_min_playcount = min_playcount
        lastfm_history_days = 90
        min_track_duration_seconds = 47
        max_track_duration_seconds = 720
        config = {"playlists": {"ds_pipeline": {"random_seed": 0}}}

        def get(self, section, key=None, default=None):
            if key is None:
                return self.config.get(section, default)
            return self.config.get(section, {}).get(key, default)

    return _Config()


def _generator(*, enabled: bool, lookback_days: int = 60, min_playcount: int = 1):
    lastfm = _LastFM(SCROBBLES)
    gen = PlaylistGenerator(
        _Library(LIBRARY),
        _config(enabled=enabled, lookback_days=lookback_days, min_playcount=min_playcount),
        lastfm_client=lastfm,
    )
    return gen, lastfm


def _run_seeds_mode(gen, monkeypatch):
    """Drive the real Seeds-mode orchestrator; capture what it hands to DS."""
    captured: dict = {}

    def _stub_ds(*_args, **kwargs):
        captured.update(kwargs)
        gen._last_ds_report = {
            "metrics": {"strategy": "pier_bridge"},
            "playlist_stats": {"playlist": {}},
        }
        return [dict(LIBRARY[0]), dict(LIBRARY[3])]

    monkeypatch.setattr(gen, "_maybe_generate_ds_playlist", _stub_ds)
    monkeypatch.setattr(gen, "_print_playlist_report", lambda *a, **k: None)
    monkeypatch.setattr(gen, "_compute_edge_scores_from_artifact", lambda *a, **k: [])
    result = gen.create_playlist_from_seed_tracks(
        ["Seed Song - Seed Artist"], track_count=2, seed_track_ids=["seed"]
    )
    assert result is not None
    return captured


# ── filter_by_scrobbles: the play-count threshold ───────────────────────────

def _ids(result) -> set:
    return {t["rating_key"] for t in result.filtered_tracks}


def test_scrobble_filter_default_threshold_excludes_a_single_play():
    result = filtering.filter_by_scrobbles(
        tracks=LIBRARY, scrobbles=SCROBBLES, lookback_days=60, stage="candidate_pool"
    )
    assert _ids(result) == {"fresh"}


def test_scrobble_filter_respects_the_play_count_threshold():
    result = filtering.filter_by_scrobbles(
        tracks=LIBRARY, scrobbles=SCROBBLES, lookback_days=60, min_playcount=2,
        stage="candidate_pool",
    )
    # one play is under a "plays >= 2" threshold; two plays meets it
    assert _ids(result) == {"seed", "heard", "fresh"}


def test_scrobble_filter_only_counts_plays_inside_the_window():
    scrobbles = [
        _scrobble("Twice Artist", "Twice Song", 5),
        _scrobble("Twice Artist", "Twice Song", 90),   # outside a 60-day window
    ]
    result = filtering.filter_by_scrobbles(
        tracks=LIBRARY, scrobbles=scrobbles, lookback_days=60, min_playcount=2,
        stage="candidate_pool",
    )
    assert "twice" in _ids(result)
    result = filtering.filter_by_scrobbles(
        tracks=LIBRARY, scrobbles=scrobbles, lookback_days=120, min_playcount=2,
        stage="candidate_pool",
    )
    assert "twice" not in _ids(result)


@pytest.mark.parametrize("threshold", [0, 1])
def test_scrobble_filter_threshold_of_zero_or_one_means_any_play(threshold):
    result = filtering.filter_by_scrobbles(
        tracks=LIBRARY, scrobbles=SCROBBLES, lookback_days=60, min_playcount=threshold,
        stage="candidate_pool",
    )
    assert _ids(result) == {"fresh"}


# ── the generator's exclusion chokepoint ────────────────────────────────────

def test_disabled_freshness_excludes_nothing_even_with_a_saved_window():
    gen, _lastfm = _generator(enabled=False, lookback_days=60)
    excluded = gen._compute_excluded_from_scrobbles(
        LIBRARY, SCROBBLES, lookback_days=60, seed_id="seed"
    )
    assert excluded == set()


def test_enabled_freshness_applies_lookback_and_exempts_the_seed():
    gen, _lastfm = _generator(enabled=True, lookback_days=60, min_playcount=1)
    excluded = gen._compute_excluded_from_scrobbles(
        LIBRARY, SCROBBLES, lookback_days=60, seed_id="seed"
    )
    assert excluded == {"heard", "twice"}


def test_enabled_freshness_applies_the_play_count_threshold():
    gen, _lastfm = _generator(enabled=True, lookback_days=60, min_playcount=2)
    excluded = gen._compute_excluded_from_scrobbles(
        LIBRARY, SCROBBLES, lookback_days=60, seed_id="seed"
    )
    assert excluded == {"twice"}


def test_enabled_freshness_respects_a_shorter_lookback_window():
    gen, _lastfm = _generator(enabled=True, lookback_days=4, min_playcount=1)
    excluded = gen._compute_excluded_from_scrobbles(
        LIBRARY, SCROBBLES, lookback_days=4, seed_id="seed"
    )
    assert excluded == {"heard"}      # "twice" was last played 5 days ago


# ── Seeds mode end to end (the Bummer Camp path) ────────────────────────────

def test_seeds_mode_with_freshness_disabled_sends_no_personal_exclusions(monkeypatch, caplog):
    gen, lastfm = _generator(enabled=False, lookback_days=60)
    caplog.set_level(logging.INFO)
    captured = _run_seeds_mode(gen, monkeypatch)

    assert not captured["excluded_track_ids"]
    assert lastfm.fetches == 0, "Last.fm must not be queried for a disabled filter"
    messages = [rec.getMessage() for rec in caplog.records]
    assert not any("Last.fm recency exclusions" in m for m in messages)
    assert any("Freshness" in m and "disabled" in m for m in messages)


def test_seeds_mode_with_freshness_enabled_excludes_recent_plays(monkeypatch):
    gen, lastfm = _generator(enabled=True, lookback_days=60, min_playcount=1)
    captured = _run_seeds_mode(gen, monkeypatch)

    assert set(captured["excluded_track_ids"]) == {"heard", "twice"}
    assert lastfm.fetches == 1


def test_seeds_mode_with_freshness_enabled_respects_the_play_count_threshold(monkeypatch):
    gen, _lastfm = _generator(enabled=True, lookback_days=60, min_playcount=2)
    captured = _run_seeds_mode(gen, monkeypatch)

    assert set(captured["excluded_track_ids"]) == {"twice"}


def test_toggling_freshness_off_and_on_keeps_the_thresholds(monkeypatch):
    """Off -> no exclusions; back On -> the SAME stored window and threshold."""
    gen, _lastfm = _generator(enabled=True, lookback_days=60, min_playcount=2)
    assert set(_run_seeds_mode(gen, monkeypatch)["excluded_track_ids"]) == {"twice"}

    gen.config.recently_played_filter_enabled = False
    assert not _run_seeds_mode(gen, monkeypatch)["excluded_track_ids"]
    assert gen.config.recently_played_lookback_days == 60
    assert gen.config.recently_played_min_playcount == 2

    gen.config.recently_played_filter_enabled = True
    assert set(_run_seeds_mode(gen, monkeypatch)["excluded_track_ids"]) == {"twice"}


def test_seeds_mode_post_order_validation_uses_the_same_exclusions(monkeypatch):
    """Validation after ordering must judge against what admission actually
    excluded: with Freshness off, a recently played track in the final playlist
    is NOT a violation."""
    gen, _lastfm = _generator(enabled=False, lookback_days=60)
    seen: dict = {}
    original = gen._post_order_validate_ds_output

    def _spy(**kwargs):
        seen.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(gen, "_post_order_validate_ds_output", _spy)
    monkeypatch.setattr(
        gen, "_maybe_generate_ds_playlist",
        lambda *a, **k: (
            setattr(gen, "_last_ds_report",
                    {"metrics": {"strategy": "pier_bridge"}, "playlist_stats": {"playlist": {}}})
            or [dict(LIBRARY[0]), dict(LIBRARY[1])]      # includes the "heard" track
        ),
    )
    monkeypatch.setattr(gen, "_print_playlist_report", lambda *a, **k: None)
    monkeypatch.setattr(gen, "_compute_edge_scores_from_artifact", lambda *a, **k: [])

    result = gen.create_playlist_from_seed_tracks(
        ["Seed Song - Seed Artist"], track_count=2, seed_track_ids=["seed"]
    )
    assert result is not None
    assert seen["excluded_track_ids"] == set()


# ── the GUI policy layer ────────────────────────────────────────────────────

def _recency_overrides(**ui_kwargs) -> dict:
    policy = derive_runtime_config(UIStateModel(**ui_kwargs))
    return policy.overrides["playlists"]["recently_played_filter"]


def test_policy_disabling_freshness_keeps_the_saved_thresholds():
    off = _recency_overrides(recency_enabled=False, recency_days=60, recency_plays_threshold=2)
    assert off == {"enabled": False, "lookback_days": 60, "min_playcount_threshold": 2}

    on = _recency_overrides(recency_enabled=True, recency_days=60, recency_plays_threshold=2)
    assert on == {"enabled": True, "lookback_days": 60, "min_playcount_threshold": 2}


def test_policy_skip_recent_seeds_does_not_switch_freshness_on():
    """Skip Recent Seeds is a sub-option of Freshness; it never enables it."""
    off = _recency_overrides(
        recency_enabled=False, recency_days=60, exclude_seed_tracks_from_recency=True
    )
    assert off["enabled"] is False


# ── Skip Recent Seeds (artist mode) ─────────────────────────────────────────

_ARTIST_LIBRARY = [
    {"rating_key": f"s{i}", "artist": "The Strokes", "artist_key": "the strokes",
     "title": title, "duration": 180000}
    for i, title in enumerate(
        ["Hard to Explain", "The Modern Age", "Barely Legal", "Someday", "Alone, Together"]
    )
]


def _run_artist_mode(monkeypatch, *, enabled: bool, skip_recent_seeds: bool):
    lastfm = _LastFM([_scrobble("The Strokes", "Hard to Explain", 1)])
    gen = PlaylistGenerator(
        _Library(_ARTIST_LIBRARY), _config(enabled=enabled, lookback_days=14),
        lastfm_client=lastfm,
    )
    captured: dict = {}

    def _stub_ds(*_args, **kwargs):
        captured.update(kwargs)
        gen._last_ds_report = {
            "metrics": {"strategy": "pier_bridge"},
            "playlist_stats": {"playlist": {}},
        }
        return [
            {"rating_key": "p0", "artist": "The Strokes", "title": "Pier 0", "duration": 180000},
            {"rating_key": "x1", "artist": "Other", "title": "Bridge 1", "duration": 180000},
            {"rating_key": "p2", "artist": "The Strokes", "title": "Pier 2", "duration": 180000},
        ]

    monkeypatch.setattr(gen, "_maybe_generate_ds_playlist", _stub_ds)
    monkeypatch.setattr(gen, "_print_playlist_report", lambda *a, **k: None)
    monkeypatch.setattr(gen, "_compute_edge_scores_from_artifact", lambda *a, **k: [])
    result = gen.create_playlist_for_artist(
        "The Strokes", track_count=3, exclude_seed_tracks_from_recency=skip_recent_seeds
    )
    assert result is not None
    seed_titles = [t.get("title") for t in captured["anchor_seed_tracks"]]
    return captured, seed_titles


def test_skip_recent_seeds_off_keeps_recent_tracks_eligible_as_seeds(monkeypatch):
    """Freshness on, Skip Recent Seeds off: the recently played track is still
    excluded from the BRIDGES, but stays eligible as a seed."""
    captured, _seed_titles = _run_artist_mode(monkeypatch, enabled=True, skip_recent_seeds=False)
    assert "s0" in set(captured["excluded_track_ids"] or ())
    # 5 candidate tracks, 4+ needed as piers: the recent one may be used as a seed.
    # (The complementary case -- it is NOT used -- is pinned by
    # test_candidate_filters.py::test_playlist_generator_can_exclude_recent_automatic_artist_seeds.)


def test_skip_recent_seeds_is_inert_while_freshness_is_disabled(monkeypatch):
    captured, seed_titles = _run_artist_mode(monkeypatch, enabled=False, skip_recent_seeds=True)
    assert not captured["excluded_track_ids"]
    assert len(seed_titles) >= 1


# ── Radio-channel history is independent of Freshness ───────────────────────

def _radio_generator(monkeypatch, *, freshness_enabled: bool):
    gen = make_synthetic_generator()
    gen.radio_excluded_track_ids = frozenset({"t1"})
    gen.config.recently_played_filter_enabled = freshness_enabled
    gen.config.recently_played_lookback_days = 60
    gen.config.recently_played_min_playcount = 1
    gen.config.lastfm_history_days = 90
    gen.config.get.side_effect = lambda *keys, default=None: (
        {"artifact_path": "fake.npz", "candidate_pool": {"exclude_live_albums": False}}
        if keys == ("playlists", "ds_pipeline") else default
    )
    # Track 2 was scrobbled yesterday (personal history); track 1 aired on the channel.
    gen.lastfm = _LastFM([_scrobble("Artist 0", "Track 2", 1)])
    monkeypatch.setattr("src.playlist_generator.resolve_database_path", lambda _: "unused.db")
    monkeypatch.setattr("src.playlist_generator.load_artifact_bundle", lambda _: SimpleNamespace(
        track_id_to_index={f"t{i}": i for i in range(15)}, track_artists=None, track_titles=None,
    ))
    monkeypatch.setattr(gen, "_get_blacklisted_track_ids", lambda: set())
    monkeypatch.setattr(gen, "_build_duration_exclusions_for_ds", lambda **_: set())
    captured: list = []

    def _order(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(track_ids=["t0", "t3", "t5"], playlist_stats={}, metrics={})

    monkeypatch.setattr("src.playlist_generator.run_ds_pipeline", _order)
    return gen, captured


def _personal_exclusions(gen) -> set:
    scrobbles = gen._get_lastfm_scrobbles_raw(use_cache=True)
    return gen._compute_excluded_from_scrobbles(
        gen.library.get_all_tracks(), scrobbles,
        lookback_days=gen.config.recently_played_lookback_days, seed_id="t0",
    )


def test_radio_history_still_excludes_when_freshness_is_disabled(monkeypatch):
    gen, captured = _radio_generator(monkeypatch, freshness_enabled=False)
    personal = _personal_exclusions(gen)
    assert personal == set()

    gen._maybe_generate_ds_playlist("t0", 3, excluded_track_ids=personal or None)
    assert captured[0]["excluded_track_ids"] == {"t1"}        # radio only

    with pytest.raises(ValueError, match="already aired"):
        gen._maybe_generate_ds_playlist("t1", 3)


def test_radio_history_and_freshness_combine_when_both_are_on(monkeypatch):
    gen, captured = _radio_generator(monkeypatch, freshness_enabled=True)
    personal = _personal_exclusions(gen)
    assert personal == {"t2"}

    gen._maybe_generate_ds_playlist("t0", 3, excluded_track_ids=personal or None)
    assert captured[0]["excluded_track_ids"] == {"t1", "t2"}  # radio + personal
