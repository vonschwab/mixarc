"""Radio channel rules, episode history management and finalization, through the web API.

Uses the real app factory with a temp library, a temp ``radio_history.db`` and a
stubbed audio render (no FFmpeg). The library DB is asserted byte-identical at
teardown: nothing here may write to it.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.playlist_web import radio_routes
from src.playlist_web.app import create_app
from src.playlist_web.radio_audio import RadioMaster, RadioSection
from src.radio_history import RadioArchive

ORIGIN = "http://127.0.0.1:8770"
PREFIX = radio_routes.PREFIX
# track id -> artist. Artist 0 has two songs (ids 0 and 2).
ARTISTS = {"0": "Artist 0", "1": "Artist 1", "2": "Artist 0", "3": "Artist 2", "4": "Artist 3", "5": "Artist 4"}


@pytest.fixture
def radio_app(tmp_path, monkeypatch):
    db_path = tmp_path / "metadata.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT, album TEXT, album_id TEXT,"
                   " file_path TEXT, duration_ms)")
        for key, artist in ARTISTS.items():
            path = tmp_path / f"{key}.flac"
            path.write_bytes(b"local library audio")
            db.execute("INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?, ?)", (
                key, f"Song {key}", artist, f"Release {key}", f"album-{key}", str(path), 480_000,
            ))
    snapshot = db_path.read_bytes()
    config = tmp_path / "config.yaml"
    config.write_text(f'library:\n  music_directory: "{tmp_path.as_posix()}"\n'
                      f'  database_path: "{db_path.as_posix()}"\n', encoding="utf-8")
    monkeypatch.setattr(radio_routes.shutil, "which", lambda command: str(command))

    def render(tracks, directory, audio_format, title, description, progress):
        directory.mkdir(parents=True)
        path = directory / f"show.{audio_format}"
        path.write_bytes(b"controlled master")
        sections = tuple(RadioSection(t.artist, t.title, i * 480, 480_000) for i, t in enumerate(tracks))
        master = RadioMaster(path, 480_000 * len(tracks), sections)
        (directory / "tracklist.txt").write_text(master.tracklist, encoding="utf-8")
        return master

    monkeypatch.setattr(radio_routes, "render_radio", render)
    app = create_app(config_path=str(config))
    client = TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 12345))
    client.tmp = tmp_path  # type: ignore[attr-defined]
    client.config = str(config)  # type: ignore[attr-defined]
    yield client
    assert db_path.read_bytes() == snapshot


def _channel(app, name="Bummer Camp") -> str:
    return app.post(f"{PREFIX}/channels", json={"name": name}).json()["id"]


def _export(app, channel, title, ids, **extra) -> str:
    started = app.post(f"{PREFIX}/jobs", json={"title": title, "track_ids": ids, "radio_channel_id": channel, **extra})
    assert started.status_code == 202, started.text
    return started.json()["id"]


def _finalize(app, job_id, days_ago=3):
    day = (date.today() - timedelta(days=days_ago)).isoformat()
    return app.post(f"{PREFIX}/jobs/{job_id}/archive", json={"aired_on": day})


def _programming(app, channel, **body):
    response = app.post(f"{PREFIX}/channels/{channel}/programming", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _episodes(app, channel):
    return app.get(f"{PREFIX}/channels/{channel}/archive").json()["episodes"]


# --------------------------------------------------------------------------- rules


def test_channel_rules_have_defaults_can_be_changed_and_survive_a_restart(radio_app):
    channel = _channel(radio_app)
    defaults = {"artist_rotation_enabled": True, "artist_cooldown_episodes": 1, "track_cooldown_enabled": True,
                "track_cooldown_days": 90, "allow_seed_overrides": True}
    [listed] = radio_app.get(f"{PREFIX}/channels").json()["channels"]
    assert listed["rules"] == defaults
    changed = {**defaults, "artist_cooldown_episodes": 3, "track_cooldown_days": 180, "allow_seed_overrides": False}
    saved = radio_app.put(f"{PREFIX}/channels/{channel}/rules", json=changed)
    assert saved.status_code == 200 and saved.json() == changed
    for bad in ({**defaults, "artist_cooldown_episodes": 0}, {**defaults, "track_cooldown_days": 100_000},
                {**defaults, "artist_cooldown_episodes": "many"}):
        assert radio_app.put(f"{PREFIX}/channels/{channel}/rules", json=bad).status_code == 422
    assert radio_app.put(f"{PREFIX}/channels/{'a' * 32}/rules", json=defaults).status_code == 404
    restarted = TestClient(create_app(config_path=radio_app.config), base_url=ORIGIN, client=("127.0.0.1", 12345))
    assert restarted.get(f"{PREFIX}/channels").json()["channels"][0]["rules"] == changed


# --------------------------------------------------------------------------- lifecycle


def test_candidates_commit_nothing_and_only_a_finalized_episode_rotates(radio_app, monkeypatch):
    channel = _channel(radio_app)
    monkeypatch.setattr(radio_app.app.state.bridge, "submit", AsyncMock())
    for _ in range(3):  # three candidate generations
        assert radio_app.post("/api/generate", json={"artist": "Artist 1", "radio_channel_id": channel}).status_code == 200
    assert _episodes(radio_app, channel) == []
    assert _programming(radio_app, channel)["episode_number"] == 1

    job = _export(radio_app, channel, "Episode 001", ["0", "1"])
    # Rendered, reviewed, but not finalized: a draft is not history.
    assert [row["status"] for row in _episodes(radio_app, channel)] == ["draft"]
    plan = _programming(radio_app, channel)
    assert (plan["episode_number"], plan["artists_excluded"], plan["tracks_excluded"]) == (1, 0, 0)

    assert _finalize(radio_app, job).json()["archived"]
    plan = _programming(radio_app, channel, seed_track_ids=["2", "3"])
    assert (plan["episode_number"], plan["artists_excluded"]) == (2, 2)
    assert plan["rotation_tracks_excluded"] == 3  # ids 0, 1 and Artist 0's other song (2)
    assert plan["cooldown_tracks_excluded"] == 2
    assert plan["rotation_episodes"][0]["title"] == "Episode 001" and plan["rotation_episodes"][0]["number"] == 1
    [conflict] = plan["seed_conflicts"]
    assert (conflict["track_id"], conflict["kind"], conflict["overridden"]) == ("2", "artist_rotation", True)
    assert "Episode 001" in conflict["message"]
    # Another channel has its own history.
    assert _programming(radio_app, _channel(radio_app, "Morning Radio"))["tracks_excluded"] == 0


def test_history_is_the_edited_tracklist_and_finalizing_twice_keeps_one_record(radio_app):
    channel = _channel(radio_app)
    # The listener substituted and reordered before exporting: 3, 1, 0 is what airs.
    job = _export(radio_app, channel, "Episode 001", ["3", "1", "0"], seed_track_ids=["1"])
    twin = _export(radio_app, channel, "Episode 001 (again)", ["3", "1", "0"])
    for _ in range(2):
        assert _finalize(radio_app, job).status_code == 200
    rows = [row for row in _episodes(radio_app, channel) if row["status"] == "aired"]
    assert [(row["number"], row["title"], row["track_count"]) for row in rows] == [(1, "Episode 001", 3)]
    assert rows[0]["duration_ms"] == 1_440_000 and rows[0]["finalized_at"]

    detail = radio_app.get(f"{PREFIX}/channels/{channel}/archive/{job}").json()
    assert [t["track_id"] for t in detail["tracks"]] == ["3", "1", "0"]
    assert [t["seed"] for t in detail["tracks"]] == [False, True, False]
    first = detail["tracks"][0]
    assert (first["artist"], first["title"], first["album"], first["album_id"], first["duration_ms"]) == (
        "Artist 2", "Song 3", "Release 3", "album-3", 480_000)
    assert first["artist_keys"] == ["artist 2"]
    assert detail["number"] == 1 and Path(detail["location"]).name.endswith(job)

    # The same tracklist exported a second time cannot become a second episode.
    duplicate = _finalize(radio_app, twin)
    assert duplicate.status_code == 409 and "Episode 001" in duplicate.json()["detail"]
    assert len(RadioArchive(radio_app.tmp / "data" / "radio_history.db").finalized(channel)) == 1


def test_an_episode_can_be_corrected_or_removed_and_rotation_follows(radio_app):
    channel = _channel(radio_app)
    job = _export(radio_app, channel, "Episode 001", ["0", "1"])
    _finalize(radio_app, job, days_ago=3)
    path = f"{PREFIX}/channels/{channel}/archive/{job}"
    corrected = (date.today() - timedelta(days=10)).isoformat()
    assert radio_app.patch(path, json={"aired_on": corrected}).status_code == 200
    assert _episodes(radio_app, channel)[0]["aired_on"] == corrected
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    assert radio_app.patch(path, json={"aired_on": tomorrow}).status_code == 422

    assert _programming(radio_app, channel)["tracks_excluded"] == 3
    assert radio_app.delete(path).status_code == 200
    # Finalized by accident: back to a draft, with its rendered files kept.
    [row] = _episodes(radio_app, channel)
    assert row["status"] == "draft" and row["has_playlist"] and row["number"] is None
    plan = _programming(radio_app, channel)
    assert (plan["episode_number"], plan["tracks_excluded"]) == (1, 0)
    assert radio_app.delete(path).status_code == 404
    assert radio_app.get(f"{PREFIX}/jobs/{job}").json()["archived"] is False

    # A pasted (imported) episode has no audio to keep: removing it deletes the record.
    radio_app.post(f"{PREFIX}/channels/{channel}/archive", json={
        "title": "Old show", "aired_on": corrected, "tracklist": "Artist 4 - Song 5 - 00:00:00"})
    [imported] = [row for row in _episodes(radio_app, channel) if row["status"] == "aired"]
    assert _programming(radio_app, channel)["artists_excluded"] == 1
    assert radio_app.delete(f"{PREFIX}/channels/{channel}/archive/{imported['id']}").status_code == 200
    assert [row["status"] for row in _episodes(radio_app, channel)] == ["draft"]
    assert _programming(radio_app, channel)["artists_excluded"] == 0


# --------------------------------------------------------------------------- final validation at export


def test_export_check_names_rotation_conflicts_and_records_explicit_overrides(radio_app):
    channel = _channel(radio_app)
    _finalize(radio_app, _export(radio_app, channel, "Episode 001", ["0", "1"]))
    body = {"title": "Episode 002", "track_ids": ["2", "3", "4"], "radio_channel_id": channel}

    preview = radio_app.post(f"{PREFIX}/preview", json=body).json()
    [issue] = preview["issues"]
    assert "Track 1" in issue and "Artist 0" in issue and "Episode 001" in issue and "rotation" in issue
    [conflict] = preview["conflicts"]
    assert (conflict["track_id"], conflict["kind"], conflict["position"], conflict["overridden"]) == (
        "2", "artist_rotation", 1, False)
    assert preview["can_override"] and preview["notices"] == []
    assert radio_app.post(f"{PREFIX}/jobs", json=body).status_code == 422

    kept = {**body, "override_track_ids": ["2"], "seed_track_ids": ["2"]}
    allowed = radio_app.post(f"{PREFIX}/preview", json=kept).json()
    assert allowed["issues"] == [] and len(allowed["notices"]) == 1 and allowed["conflicts"][0]["overridden"]
    job = _export(radio_app, channel, "Episode 002", ["2", "3", "4"], override_track_ids=["2"], seed_track_ids=["2"])
    [folder] = [p for p in (radio_app.tmp / "exports" / "radio").glob("*/*") if p.name.endswith(job)]
    manifest = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    assert [(t["track_id"], t["seed"], t["overrides"]) for t in manifest["tracks"]] == [
        ("2", True, ["artist_rotation"]), ("3", False, []), ("4", False, [])]
    _finalize(radio_app, job, days_ago=1)
    detail = radio_app.get(f"{PREFIX}/channels/{channel}/archive/{job}").json()
    assert detail["tracks"][0]["overrides"] == ["artist_rotation"] and detail["number"] == 2

    # Song 0 aired in episode 1 (track cooldown) and Artist 0 played episode 2 (rotation):
    # two separate rules, two separate conflicts on the same track.
    replay = {"title": "Episode 003", "track_ids": ["0", "5"], "radio_channel_id": channel}
    kinds = sorted(c["kind"] for c in radio_app.post(f"{PREFIX}/preview", json=replay).json()["conflicts"])
    assert kinds == ["artist_rotation", "track_cooldown"]
    radio_app.put(f"{PREFIX}/channels/{channel}/rules", json={
        "artist_rotation_enabled": True, "artist_cooldown_episodes": 1, "track_cooldown_enabled": True,
        "track_cooldown_days": 90, "allow_seed_overrides": False})
    locked = radio_app.post(f"{PREFIX}/preview", json={**replay, "override_track_ids": ["0"]}).json()
    assert locked["issues"] and not locked["can_override"] and locked["notices"] == []


# --------------------------------------------------------------------------- saved drafts at upload


@pytest.fixture
def uploads(monkeypatch):
    """Connect a fake Mixcloud account; returns the titles that were sent to it."""
    sent: list[str] = []

    def upload(master, body, *_):
        sent.append(body.title)
        return "https://www.mixcloud.com/test/show/"

    monkeypatch.setenv(radio_routes.TOKEN_ENV, "test-radio-token")
    monkeypatch.setattr(radio_routes, "upload_show", upload)
    return sent


def _upload(app, job_id):
    started = app.post(f"{PREFIX}/jobs/{job_id}/upload")
    assert started.status_code == 202, started.text
    return app.get(f"{PREFIX}/jobs/{job_id}").json()


def test_uploading_a_saved_draft_rechecks_artist_rotation(radio_app, uploads):
    channel = _channel(radio_app)
    draft = _export(radio_app, channel, "Saved draft", ["2", "3"])
    # Artist 0 was free when the draft was rendered; another episode features them since.
    _finalize(radio_app, _export(radio_app, channel, "Episode 001", ["0", "1"]), days_ago=1)

    blocked = _upload(radio_app, draft)
    assert uploads == [] and blocked["status"] == "ready"
    assert "Track 1" in blocked["error"] and "Artist 0" in blocked["error"] and "Episode 001" in blocked["error"]
    assert blocked["error"].endswith("Choose New export to change or keep these tracks.")
    assert {row["title"]: row["status"] for row in _episodes(radio_app, channel)} == {
        "Saved draft": "draft", "Episode 001": "aired"}

    # The channel's current rules decide, not the ones in force when it was rendered.
    radio_app.put(f"{PREFIX}/channels/{channel}/rules", json={
        "artist_rotation_enabled": False, "artist_cooldown_episodes": 1, "track_cooldown_enabled": True,
        "track_cooldown_days": 90, "allow_seed_overrides": True})
    assert _upload(radio_app, draft)["status"] == "uploaded" and uploads == ["Saved draft"]


def test_uploading_a_saved_draft_honors_the_tracks_kept_at_export(radio_app, uploads):
    channel = _channel(radio_app)
    _finalize(radio_app, _export(radio_app, channel, "Episode 001", ["0", "1"]))
    draft = _export(radio_app, channel, "Episode 002", ["2", "3"], override_track_ids=["2"])
    assert _upload(radio_app, draft)["status"] == "uploaded" and uploads == ["Episode 002"]
