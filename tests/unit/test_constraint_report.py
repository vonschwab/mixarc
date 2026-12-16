"""The start-of-run constraint report says what is configured AND what is active."""
from __future__ import annotations

from src.playlist.constraint_report import describe_effective_constraints
from src.playlist_gui.policy import derive_runtime_config
from src.playlist_gui.ui_state import UIStateModel


def _report(config, **kwargs) -> dict:
    kwargs.setdefault("mode", "seeds")
    kwargs.setdefault("lastfm_available", True)
    lines = describe_effective_constraints(config, **kwargs)
    return {line.split(":", 1)[0]: line for line in lines}


def _config(*, cap=None, min_gap=9, enabled=True, days=60, plays=1) -> dict:
    return {
        "playlists": {
            "recently_played_filter": {
                "enabled": enabled, "lookback_days": days, "min_playcount_threshold": plays,
            },
            "ds_pipeline": {
                "constraints": {"min_gap": min_gap},
                "pier_bridge": {"max_non_seed_tracks_per_artist": cap},
            },
        }
    }


def test_one_each_reports_that_seed_artists_count():
    line = _report(_config(cap=1))["artist diversity"]
    assert "One Each" in line
    assert "explicit seed artists COUNT toward the limit: yes" in line
    assert "playlist-wide" in line


def test_weighted_mode_reports_no_cap():
    line = _report(_config(cap=None))["artist diversity"]
    assert "weighted" in line and "no per-artist cap" in line


def test_artist_gap_is_reported():
    assert "min_gap=9" in _report(_config(min_gap=9))["artist gap"]


def test_disabled_freshness_shows_stored_thresholds_as_inactive():
    line = _report(_config(enabled=False, days=60, plays=2))["freshness"]
    assert line.startswith("freshness: DISABLED")
    assert "stored, inactive: window=60d plays>=2" in line
    assert "no personal listening-history exclusions" in line


def test_enabled_freshness_shows_active_thresholds():
    line = _report(_config(enabled=True, days=60, plays=2))["freshness"]
    assert line.startswith("freshness: ENABLED |")
    assert ">= 2 Last.fm play(s) in the last 60 days" in line


def test_enabled_freshness_without_lastfm_is_flagged_inactive():
    line = _report(_config(enabled=True), lastfm_available=False)["freshness"]
    assert "ENABLED but INACTIVE" in line


def test_enabled_freshness_with_a_zero_window_is_flagged_inactive():
    line = _report(_config(enabled=True, days=0))["freshness"]
    assert "ENABLED but INACTIVE" in line


def test_skip_recent_seeds_states():
    assert _report(_config())["skip recent seeds"] == "skip recent seeds: off"
    off = _report(_config(enabled=False), skip_recent_seeds=True, mode="artist")
    assert "active: no" in off["skip recent seeds"] and "disabled" in off["skip recent seeds"]
    seeds = _report(_config(), skip_recent_seeds=True, mode="seeds")
    assert "active: no" in seeds["skip recent seeds"]
    artist = _report(_config(), skip_recent_seeds=True, mode="artist")
    assert "not chosen as automatic seeds" in artist["skip recent seeds"]


def test_radio_history_is_reported_independently_of_freshness():
    line = _report(
        _config(enabled=False), radio_channel_name="Bummer Camp", radio_excluded_count=42
    )["radio history"]
    assert "channel=Bummer Camp" in line and "42 library track(s) excluded" in line
    assert "independent of Freshness" in line
    assert "no channel selected" in _report(_config())["radio history"]


def test_radio_channel_rules_are_reported_one_per_line():
    report = _report(
        _config(enabled=False), radio_channel_name="Bummer Camp", radio_excluded_count=42,
        radio_programming_lines=[
            "radio channel: Bummer Camp — Episode 002",
            "artist rotation: ENABLED — previous 1 episode",
            "track cooldown: DISABLED (configured: 90 days; inactive)",
        ],
    )
    assert report["radio channel"].endswith("Episode 002")
    assert "ENABLED" in report["artist rotation"] and "DISABLED" in report["track cooldown"]
    # Freshness is still its own line, with its own state.
    assert "DISABLED" in report["freshness"]


def test_report_reads_the_real_gui_policy_output():
    """The Bummer Camp settings, through the real policy layer."""
    policy = derive_runtime_config(UIStateModel(
        artist_diversity_mode="one_per_artist", artist_spacing="strong",
        recency_enabled=False, recency_days=60, recency_plays_threshold=1,
    ))
    report = _report(policy.overrides, radio_channel_name="Bummer Camp", radio_excluded_count=0)
    assert "One Each" in report["artist diversity"]
    assert "min_gap=9" in report["artist gap"]
    assert report["freshness"].startswith("freshness: DISABLED")
