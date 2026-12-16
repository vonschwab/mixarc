"""The generation worker applies a Radio channel's programming rules.

Drives the real ``handle_generate_playlist`` with a channel selected and stubs
only the heavy collaborators it constructs (same approach as
``test_worker_artist_dispatch.py``). What is pinned here is the hop that a unit
test of ``build_programming`` cannot see: the rules reach the generator before
ordering, the result carries the report, a candidate commits no history, and a
dead end names the rules instead of relaxing them.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from typing import Any

import pytest

from src.playlist_gui import worker as worker_module
from src.radio_history import ArchiveTrack, ChannelRules, RadioArchive

LIBRARY = [
    ("edm-1", "Early Day Miners", "Comfort/Guilt"),
    ("edm-2", "Early Day Miners", "Into Pines"),
    ("fog-1", "Fog Lake", "monster"),
    ("fog-2", "Fog Lake", "kerosene"),
    ("cc-1", "C-Clamp", "Meridian"),
    ("duster-1", "Duster", "Gold Dust"),
]
ROWS = {key: {"rating_key": key, "artist": artist, "title": title, "album": "Album", "duration": 200_000}
        for key, artist, title in LIBRARY}


class _Stub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class _FakeGenerator:
    """Records what the worker handed it, then returns a scripted playlist."""

    seen: list[dict[str, Any]] = []
    playlist: list[str] | Exception = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.radio_excluded_track_ids: frozenset[str] = frozenset()

    def _run(self, **kwargs: Any):
        _FakeGenerator.seen.append({"excluded": self.radio_excluded_track_ids, **kwargs})
        if isinstance(_FakeGenerator.playlist, Exception):
            raise _FakeGenerator.playlist
        return {"title": "Candidate", "tracks": [dict(ROWS[key]) for key in _FakeGenerator.playlist]}

    def create_playlist_from_seed_tracks(self, seed_tracks, **kwargs: Any):
        return self._run(seed_tracks=seed_tracks, **kwargs)

    def create_playlist_for_artist(self, artist, track_count, **kwargs: Any):
        return self._run(artist=artist, **kwargs)


@pytest.fixture
def radio(tmp_path, monkeypatch, capsys):
    library_db = tmp_path / "metadata.db"
    with closing(sqlite3.connect(library_db)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT)")
        db.executemany("INSERT INTO tracks VALUES (?, ?, ?)", [(key, title, artist) for key, artist, title in LIBRARY])

    class _Library(_Stub):
        db_path = str(library_db)

    monkeypatch.setattr("src.local_library_client.LocalLibraryClient", _Library)
    monkeypatch.setattr("src.track_matcher.TrackMatcher", _Stub)
    monkeypatch.setattr("src.metadata_client.MetadataClient", _Stub)
    monkeypatch.setattr("src.playlist_generator.PlaylistGenerator", _FakeGenerator)
    monkeypatch.setattr(worker_module, "_resolve_display_genres", lambda *a, **k: [])
    monkeypatch.setattr(worker_module, "_build_seed_similarity_components", lambda **k: {})
    monkeypatch.setattr(worker_module, "_populate_last_generation_cache", lambda **k: None)
    _FakeGenerator.seen, _FakeGenerator.playlist = [], []

    config = tmp_path / "config.yaml"
    config.write_text(
        f"library:\n  database_path: {library_db.as_posix()}\n"
        "playlists:\n  recently_played_filter:\n    enabled: false\n    lookback_days: 60\n"
        "logging:\n  playlist_logs:\n    enabled: false\n", encoding="utf-8")
    archive = RadioArchive(tmp_path / "radio_history.db")
    channel = archive.add_channel("Bummer Camp")
    archive.import_episode(channel["id"], "Episode 001", date.today() - timedelta(days=7), [
        ArchiveTrack("Early Day Miners", "Comfort/Guilt", "edm-1"), ArchiveTrack("Fog Lake", "monster", "fog-1"),
    ])

    def run(args: dict[str, Any], *, with_channel: bool = True, **extra: Any) -> dict[str, Any]:
        capsys.readouterr()
        command: dict[str, Any] = {"base_config_path": str(config), "overrides": {}, "args": args, **extra}
        if with_channel:
            command |= {"radio_channel": channel, "radio_history_path": str(archive.path)}
        worker_module.handle_generate_playlist(command)
        events = []
        for line in capsys.readouterr().out.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        result = next((e for e in events if e.get("type") == "result"), {})
        return {
            "events": events,
            "playlist": (result.get("playlist") or result.get("data", {}).get("playlist") or {}),
            "done": next(e for e in events if e.get("type") == "done"),
            "logs": "\n".join(str(e.get("msg", "")) for e in events if e.get("type") == "log"),
        }

    run.archive, run.channel = archive, channel["id"]  # type: ignore[attr-defined]
    return run


SEEDS = {"mode": "seeds", "seed_tracks": ["C-Clamp - Meridian"], "seed_track_ids": ["cc-1"], "tracks": 3}


def test_channel_rules_reach_the_generator_and_the_result_reports_them(radio, caplog):
    _FakeGenerator.playlist = ["cc-1", "duster-1"]
    with caplog.at_level(logging.INFO):
        out = radio(SEEDS)
    assert out["done"]["ok"]
    # Every track by the previous episode's artists was out of the universe
    # before the generator ran -- with Freshness disabled in this config.
    assert _FakeGenerator.seen[0]["excluded"] == {"edm-1", "edm-2", "fog-1", "fog-2"}
    report = out["playlist"]["radio_programming"]
    assert (report["episode_number"], report["artists_excluded"], report["tracks_excluded"]) == (2, 2, 4)
    assert report["rotation_episodes"][0]["title"] == "Episode 001"
    assert report["review"] == {"artist_overlap": 0, "track_overlap": 0, "overrides": [], "violations": []}
    assert not out["playlist"]["degraded"]
    logs = out["logs"] + caplog.text
    assert "radio channel: Bummer Camp — Episode 002" in logs
    assert "artist rotation: ENABLED" in logs and "track cooldown: ENABLED" in logs
    assert "freshness: DISABLED" in logs
    assert "unexpected_violations=0" in caplog.text


def test_generating_candidates_never_commits_history(radio):
    _FakeGenerator.playlist = ["cc-1", "duster-1"]
    before = radio.archive.path.read_bytes()
    for _ in range(3):
        assert radio(SEEDS)["playlist"]["radio_programming"]["episode_number"] == 2
    assert radio.archive.path.read_bytes() == before
    assert len(radio.archive.finalized(radio.channel)) == 1


def test_seed_override_is_reported_and_distinguished_from_a_violation(radio):
    _FakeGenerator.playlist = ["edm-2", "cc-1", "fog-2"]  # fog-2 could only be a bug
    out = radio({**SEEDS, "seed_track_ids": ["edm-2"], "seed_tracks": ["Early Day Miners - Into Pines"]})
    # The override frees that one seed, not the artist.
    assert _FakeGenerator.seen[0]["excluded"] == {"edm-1", "fog-1", "fog-2"}
    report = out["playlist"]["radio_programming"]
    assert [c["track_id"] for c in report["seed_conflicts"]] == ["edm-2"] and report["seed_conflicts"][0]["overridden"]
    assert [o["track_id"] for o in report["review"]["overrides"]] == ["edm-2"]
    assert [v["track_id"] for v in report["review"]["violations"]] == ["fog-2"]
    assert out["playlist"]["degraded"]
    assert any(w.startswith("radio_artist_rotation_violation") for w in out["playlist"]["warnings"])
    assert not any("Into Pines" in w for w in out["playlist"]["warnings"])


def test_conflicting_seed_is_refused_by_name_when_the_channel_forbids_overrides(radio):
    radio.archive.set_rules(radio.channel, ChannelRules(allow_seed_overrides=False))
    out = radio({**SEEDS, "seed_track_ids": ["edm-2"]})
    assert not out["done"]["ok"] and _FakeGenerator.seen == []
    assert "Early Day Miners" in out["done"]["detail"] and "Episode 001" in out["done"]["detail"]


def test_artist_mode_seed_artist_conflict_is_an_override(radio):
    _FakeGenerator.playlist = ["edm-2", "cc-1"]
    out = radio({"mode": "artist", "artist": "Early Day Miners", "tracks": 3})
    assert _FakeGenerator.seen[0]["excluded"] == {"edm-1", "fog-1", "fog-2"}  # edm-1: track cooldown
    report = out["playlist"]["radio_programming"]
    assert report["seed_conflicts"][0]["track_id"] is None and report["review"]["violations"] == []


def test_a_dead_end_names_the_rules_and_does_not_relax_them(radio):
    _FakeGenerator.playlist = RuntimeError("Segment 2 infeasible")
    out = radio(SEEDS)
    detail = out["done"]["detail"]
    assert not out["done"]["ok"] and "Segment 2 infeasible" in detail
    assert "Bummer Camp" in detail and "not relaxed" in detail and "artist rotation" in detail
    assert len(_FakeGenerator.seen) == 1  # no retry with looser radio rules


def test_generation_without_a_channel_is_untouched_by_radio_history(radio):
    _FakeGenerator.playlist = ["edm-1", "fog-1"]
    out = radio(SEEDS, with_channel=False)
    assert _FakeGenerator.seen[0]["excluded"] == frozenset()
    assert "radio_programming" not in out["playlist"] and not out["playlist"]["degraded"]
    assert "no channel selected" in out["logs"]


def test_disabling_rotation_leaves_freshness_and_cooldown_alone(radio):
    radio.archive.set_rules(radio.channel, ChannelRules(artist_rotation_enabled=False))
    _FakeGenerator.playlist = ["cc-1", "edm-2"]
    out = radio(SEEDS)
    assert _FakeGenerator.seen[0]["excluded"] == {"edm-1", "fog-1"}
    assert "artist rotation: DISABLED" in out["logs"] and "freshness: DISABLED" in out["logs"]
    assert out["playlist"]["radio_programming"]["review"]["violations"] == []


def test_a_finished_generation_hands_its_job_to_the_replacement_store(radio, monkeypatch):
    """Replace-after-restart starts here: the worker persists the cache it just built."""
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(worker_module, "_persist_replacement_context", persisted.append)
    _FakeGenerator.playlist = ["cc-1", "duster-1"]
    command = {"job_id": "job-1", "replacement_context_path": "somewhere/replacement_context.db"}
    out = radio(SEEDS, with_channel=False, **command)
    assert out["done"]["ok"]
    assert persisted and persisted[0]["job_id"] == "job-1"
    assert persisted[0]["replacement_context_path"] == command["replacement_context_path"]
