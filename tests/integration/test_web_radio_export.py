"""Exercise a confirmed Radio upload and the real local renderer with generated audio."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from src.playlist_web import radio_audio, radio_playlist, radio_routes
from src.playlist_web.app import create_app
from src.playlist_web.radio_audio import RadioMaster, RadioSection
from src.playlist_web.radio_playlist import RadioTrack, rule_issues
from src.radio_history import RadioArchive

ORIGIN = "http://127.0.0.1:8770"
PREFIX = radio_routes.PREFIX


def test_rules_use_credited_collaborators_and_release_gap():
    artists = ["Bill Evans Trio", "B", "Bill Evans", "Bill Evans feat. C", "Bill Evans Quartet"]
    tracks = [
        RadioTrack(str(i), f"Song {i}", artist, "Collection", Path(f"{i}.flac"), 0,
                   ("compilation",) if i in (0, 2, 3) else (f"release:{i}",))
        for i, artist in enumerate(artists)
    ]
    durations = [300_000, 29_999, 300_000, 300_000, 300_000]
    issues = rule_issues(tracks, durations, "MixArc Radio", "")
    assert any("Tracks 1, 3, 4, 5 share a recording artist" in issue for issue in issues)
    assert any("Tracks 1, 3, 4 share" in issue and "30-second" in issue for issue in issues)
    durations[1] = 30_000
    assert not any("30-second" in issue for issue in rule_issues(tracks, durations, "MixArc Radio", ""))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is optional")
@pytest.mark.parametrize(("audio_format", "header"), [("flac", b"fLaC"), ("mp3", b"ID3")])
def test_renderer_reads_gain_and_uses_decoded_time(tmp_path, monkeypatch, audio_format, header):
    monkeypatch.setattr(radio_audio, "MIN_SHOW_MS", 1000)
    monkeypatch.setattr(radio_playlist, "MIN_SHOW_MS", 1000)
    tracks = []
    for index, (seconds, rate) in enumerate(((2.2, 44100), (1.4, 48000))):
        path = tmp_path / f"{index}.flac"
        metadata = ["-metadata", "REPLAYGAIN_TRACK_GAIN=+6 dB", "-metadata", "REPLAYGAIN_TRACK_PEAK=0.125"]
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=r={rate}:d={seconds}",
             *(metadata if index == 0 else []), str(path)],
            check=True, timeout=30,
        )
        tracks.append(RadioTrack(str(index), f"Song {index}", f"Artist {index}", f"Album {index}", path, 1000))
    originals = [hashlib.sha256(track.path.read_bytes()).digest() for track in tracks]
    assert radio_audio._tag_gain(tracks[0].path)[0] == 6
    assert radio_audio._tag_gain(tracks[1].path) is None
    progress = []
    master = radio_audio.render_radio(tracks, tmp_path / "export", audio_format, "MixArc Radio", "", progress.append)
    assert master.duration_ms == 3600
    assert [section.start_second for section in master.sections] == [0, 2]
    assert master.tracklist.endswith("Artist 1 - Song 1 - 00:00:02\n")
    assert master.path.read_bytes().startswith(header)
    level = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(master.path), "-t", "1", "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True, check=True, timeout=30)
    mean = re.search(r"mean_volume: ([+-]?[\d.]+) dB", level.stderr)
    assert mean and float(mean[1]) == pytest.approx(-18.1, abs=0.5)
    assert progress == [1, 2]
    assert [hashlib.sha256(track.path.read_bytes()).digest() for track in tracks] == originals


@pytest.fixture
def radio_app(tmp_path, monkeypatch):
    db_path = tmp_path / "metadata.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT, album TEXT, file_path TEXT, duration_ms)")
        for index in range(2):
            path = tmp_path / f"{index}.flac"
            path.write_bytes(b"local library audio")
            db.execute("INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?)", (
                str(index), f"Song {index}", f"Artist {index}", f"Release {index}", str(path), 480_000,
            ))
    snapshot = db_path.read_bytes()
    config = tmp_path / "config.yaml"
    config.write_text(f'library:\n  music_directory: "{tmp_path.as_posix()}"\n'
                      f'  database_path: "{db_path.as_posix()}"\n', encoding="utf-8")
    monkeypatch.setattr(radio_routes.shutil, "which", lambda command: str(command))
    monkeypatch.setenv(radio_routes.TOKEN_ENV, "test-radio-token")

    def render(tracks, directory, audio_format, title, description, progress):
        directory.mkdir(parents=True)
        path = directory / f"show.{audio_format}"
        path.write_bytes(b"controlled master")
        sections = tuple(RadioSection(t.artist, t.title, i * 480) for i, t in enumerate(tracks))
        master = RadioMaster(path, 960_000, sections)
        (directory / "tracklist.txt").write_text(master.tracklist, encoding="utf-8")
        return master

    monkeypatch.setattr(radio_routes, "render_radio", render)
    app = create_app(config_path=str(config))
    client = TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 12345))
    yield client
    assert db_path.read_bytes() == snapshot


def test_export_uses_approved_order_and_uploads_only_on_confirmation(radio_app, monkeypatch):
    requests = []

    def provider(request):
        requests.append(request)
        multipart = request.read().decode()
        assert request.url == httpx.URL(radio_routes.UPLOAD_URL)
        assert request.headers["Authorization"] == "Bearer test-radio-token"
        assert 'name="unlisted"' in multipart
        assert 'name="mp3"; filename="show.flac"' in multipart
        assert 'name="sections-0-song"\r\n\r\nSong 1' in multipart
        assert 'name="sections-1-start_time"\r\n\r\n480' in multipart
        return httpx.Response(200, json={"result": {"success": True, "key": "/radio-test/episode/"}})

    original = httpx.Client
    monkeypatch.setattr(radio_routes.httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(provider), **kwargs))
    body = {"title": "Night radio", "track_ids": ["1", "0"]}
    assert radio_app.post(f"{PREFIX}/preview", json=body).json()["issues"] == []
    assert radio_app.post(f"{PREFIX}/jobs", json=body, headers={"Origin": "https://elsewhere.example"}).status_code == 403
    started = radio_app.post(f"{PREFIX}/jobs", json=body)
    assert started.status_code == 202
    job_path = f"{PREFIX}/jobs/{started.json()['id']}"
    assert radio_app.get(job_path).json()["status"] == "ready"
    assert radio_app.get(f"{job_path}/tracklist").text.startswith("Artist 1 - Song 1 - 00:00:00")
    assert not requests
    assert radio_app.post(f"{job_path}/upload").status_code == 202
    assert radio_app.get(job_path).json()["url"] == "https://www.mixcloud.com/radio-test/episode/"
    assert radio_app.post(f"{job_path}/upload").status_code == 409
    assert len(requests) == 1
    radio_app.cookies.clear()
    assert radio_app.get(f"{job_path}/audio").status_code == 404


def test_uncertain_upload_keeps_audio_and_cannot_be_replayed(radio_app, monkeypatch):
    def upload(*_):
        raise radio_routes.MixcloudUploadError("Check Mixcloud first.", uncertain=True)

    monkeypatch.setattr(radio_routes, "upload_show", upload)
    bad = radio_app.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["lost"], "upload": True})
    assert bad.status_code == 422
    response = radio_app.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"], "upload": True})
    job_path = f"{PREFIX}/jobs/{response.json()['id']}"
    result = radio_app.get(job_path).json()
    assert result["status"] == "upload_uncertain"
    assert radio_app.get(f"{job_path}/audio").content == b"controlled master"
    assert radio_app.post(f"{job_path}/upload").status_code == 409


def test_channel_selection_supplies_its_archived_tracks_to_generation(radio_app, tmp_path, monkeypatch):
    night = radio_app.post(f"{PREFIX}/channels", json={"name": "Night Radio"}).json()
    morning = radio_app.post(f"{PREFIX}/channels", json={"name": "Morning Radio"}).json()
    path = f"{PREFIX}/channels/{night['id']}/archive"
    imported = radio_app.post(path, json={"title": "Night 1", "aired_on": date.today().isoformat(),
                                          "tracklist": "Artist 0 - Song 0 (Remastered) - 00:00:00"})
    assert imported.status_code == 200
    assert len(radio_app.get(path).json()["episodes"]) == 1
    submit = AsyncMock()
    monkeypatch.setattr(radio_app.app.state.bridge, "submit", submit)
    for channel, blocked in [(night, {"0"}), (morning, set())]:
        response = radio_app.post("/api/generate", json={"artist": "Artist 1", "radio_channel_id": channel["id"]})
        assert response.status_code == 200
        command = submit.call_args.args[0]
        assert command["radio_channel"] == channel
        archive = RadioArchive(Path(command["radio_history_path"]))
        assert archive.excluded_ids(channel["id"], tmp_path / "metadata.db") == blocked
    unknown = radio_app.post("/api/generate", json={"artist": "Artist 1", "radio_channel_id": "a" * 32})
    assert unknown.status_code == 422


def test_upload_holds_its_tracks_until_confirmed_in_its_generation_channel(radio_app, monkeypatch, tmp_path):
    night = radio_app.post(f"{PREFIX}/channels", json={"name": "Night Radio"}).json()["id"]
    morning = radio_app.post(f"{PREFIX}/channels", json={"name": "Morning Radio"}).json()["id"]
    monkeypatch.setattr(radio_routes, "upload_show", lambda *_: "https://www.mixcloud.com/test/night/")
    body = {"title": "Night 1", "track_ids": ["0", "1"], "radio_channel_id": night}
    assert radio_app.post(f"{PREFIX}/jobs", json=body).status_code == 202
    episodes = radio_app.get(f"{PREFIX}/channels/{night}/archive").json()["episodes"]
    assert [episode["status"] for episode in episodes] == ["draft"]
    sent = radio_app.post(f"{PREFIX}/jobs", json={**body, "upload": True})
    assert sent.status_code == 202
    job_path = f"{PREFIX}/jobs/{sent.json()['id']}"
    receipt = radio_app.get(job_path).json()
    assert not receipt["archived"] and receipt["status"] == "uploaded"
    archive = RadioArchive(tmp_path / "data" / "radio_history.db")
    assert archive.excluded_ids(night, tmp_path / "metadata.db") == set()
    pending = radio_app.post(f"{PREFIX}/preview", json={**body, "title": "Night 2"}).json()
    assert len(pending["issues"]) == 2 and "unconfirmed upload" in pending["issues"][0]
    air_date = (date.today() - timedelta(days=3)).isoformat()
    confirmation = radio_app.post(f"{job_path}/archive", json={"aired_on": air_date})
    assert confirmation.status_code == 200 and confirmation.json()["archived"]
    preview = radio_app.post(f"{PREFIX}/preview", json={**body, "title": "Night 2"}).json()
    assert len(preview["issues"]) == 2 and "aired in “Night 1”" in preview["issues"][0]
    assert air_date in preview["issues"][0]
    assert archive.excluded_ids(night, tmp_path / "metadata.db") == {"0", "1"}
    assert radio_app.post(f"{PREFIX}/preview", json={**body, "radio_channel_id": morning}).json()["issues"] == []


def test_channel_folders_preserve_order_and_restore_the_job_and_history(radio_app, tmp_path):
    channel = radio_app.post(f"{PREFIX}/channels", json={"name": "Night Radio"}).json()
    start = radio_app.post(f"{PREFIX}/jobs", json={
        "title": "Night Drive", "track_ids": ["1", "0"], "radio_channel_id": channel["id"],
    })
    job_id = start.json()["id"]
    job_path = f"{PREFIX}/jobs/{job_id}"
    channel_dir = tmp_path / "exports" / "radio" / f"night-radio--{channel['id'][:8]}"
    [episode_dir] = channel_dir.iterdir()
    assert episode_dir.name.endswith(f"-night-drive--{job_id}")
    assert {item.name for item in episode_dir.iterdir()} == {"playlist.m3u8", "episode.json", "tracklist.txt", "show.flac"}
    manifest = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    assert [track["track_id"] for track in manifest["tracks"]] == ["1", "0"]
    assert manifest["channel"] == channel and manifest["aired_on"] is None
    download = radio_app.get(f"{job_path}/playlist")
    assert download.text.splitlines()[::2] == ["#EXTM3U", str(tmp_path / "1.flac"), str(tmp_path / "0.flac")]
    cookie = radio_app.cookies.get(radio_routes._COOKIE)
    assert cookie not in (episode_dir / "episode.json").read_text(encoding="utf-8")

    aired_on = (date.today() - timedelta(days=2)).isoformat()
    assert radio_app.post(f"{job_path}/archive", json={"aired_on": aired_on}).json()["archived"]
    channel_dir.rename(channel_dir.with_name("renamed-channel-folder"))
    (tmp_path / "data" / "radio_history.db").unlink()
    restarted = TestClient(create_app(config_path=str(tmp_path / "config.yaml")), base_url=ORIGIN,
                           client=("127.0.0.1", 12345), cookies=radio_app.cookies)
    assert restarted.get(job_path).json()["archived"]
    assert restarted.get(f"{job_path}/playlist").text == download.text
    rows = restarted.get(f"{PREFIX}/channels/{channel['id']}/archive").json()["episodes"]
    assert rows[0]["aired_on"] == aired_on and rows[0]["has_playlist"]
    rebuilt = RadioArchive(tmp_path / "data" / "radio_history.db")
    assert rebuilt.excluded_ids(channel["id"], tmp_path / "metadata.db") == {"0", "1"}
    restarted.cookies.clear()
    assert restarted.get(f"{job_path}/playlist").status_code == 404
