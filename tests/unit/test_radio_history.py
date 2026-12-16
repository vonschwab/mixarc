from datetime import date
from types import SimpleNamespace

import pytest

from src.radio_history import ArchiveTrack, ChannelRules, RadioArchive, parse_tracklist
from tests.conftest_playlist_generator import make_synthetic_generator


def test_history_is_scoped_to_channel_and_a_track_returns_on_its_anniversary(tmp_path):
    path = tmp_path / "radio_history.db"
    archive = RadioArchive(path)
    night = archive.add_channel("Night Radio")["id"]
    morning = archive.add_channel("Morning Radio")["id"]
    # The track cooldown is a per-channel rule (default 90 days since 2026-12-14);
    # a 365-day cooldown is the original one-year behaviour this test pins.
    archive.set_rules(night, ChannelRules(track_cooldown_days=365))
    archive.import_episode(night, "Night 1", date(2025, 12, 14), [ArchiveTrack("Acetone", "Sundown", "original")])
    archive.import_episode(night, "Night 2", date(2025, 12, 15), [ArchiveTrack("Acetone", "Vibrato")])
    reopened = RadioArchive(path)
    archive_before = reopened.recent(night, date(2026, 12, 13))
    assert archive_before.match(ArchiveTrack("Acetone", "Sundown (Remastered)", "reissue")).episode == "Night 1"
    assert archive_before.match(ArchiveTrack("Corrected credit", "Corrected title", "original")).episode == "Night 1"
    archive_at = reopened.recent(night, date(2026, 12, 14))
    assert archive_at.match(ArchiveTrack("Acetone", "Sundown")) is None
    assert archive_at.match(ArchiveTrack("Acetone", "Vibrato")).episode == "Night 2"
    assert reopened.recent(morning, date(2026, 12, 14)).match(ArchiveTrack("Acetone", "Vibrato")) is None


def test_upload_reservation_holds_the_tracks_until_the_outcome_is_known(tmp_path):
    archive = RadioArchive(tmp_path / "radio_history.db")
    channel = archive.add_channel("Night Radio")["id"]
    tracklist = parse_tracklist("Acetone - Sundown - 00:00:00\nGalaxie 500\tFourth of July")
    assert archive.record(channel, "first", "Night 1", tracklist, pending=True) == []
    assert "unconfirmed upload" in archive.record(channel, "second", "Night 2", tracklist, pending=True)[0]
    assert archive.resolve(channel, "first", aired=False)
    assert archive.record(channel, "second", "Night 2", tracklist, pending=True) == []
    assert archive.resolve(channel, "second", aired=True)
    assert "aired in “Night 2”" in archive.recent(channel).issues(tracklist)[0]


def test_radio_exclusions_reach_the_candidate_pool_before_ordering(monkeypatch):
    gen = make_synthetic_generator()
    gen.radio_excluded_track_ids = frozenset({"t1"})
    gen.config.get.side_effect = lambda *keys, default=None: (
        {"artifact_path": "fake.npz", "candidate_pool": {"exclude_live_albums": False}}
        if keys == ("playlists", "ds_pipeline") else default
    )
    monkeypatch.setattr("src.playlist_generator.resolve_database_path", lambda _: "unused.db")
    monkeypatch.setattr("src.playlist_generator.load_artifact_bundle", lambda _: SimpleNamespace(
        track_id_to_index={"t0": 0, "t1": 1, "t2": 2}, track_artists=None, track_titles=None,
    ))
    monkeypatch.setattr(gen, "_get_blacklisted_track_ids", lambda: set())
    monkeypatch.setattr(gen, "_build_duration_exclusions_for_ds", lambda **_: set())
    captured = []

    def order(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(track_ids=["t0", "t2"], playlist_stats={}, metrics={})

    monkeypatch.setattr("src.playlist_generator.run_ds_pipeline", order)
    with pytest.raises(ValueError, match="already aired"):
        gen._maybe_generate_ds_playlist("t1", 2)
    assert not captured
    gen._maybe_generate_ds_playlist("t0", 2, allowed_track_ids=["t0", "t1", "t2"], excluded_track_ids={"t3"})
    assert captured[0]["allowed_track_ids"] == ["t0", "t2"]
    assert captured[0]["excluded_track_ids"] == {"t1", "t3"}
