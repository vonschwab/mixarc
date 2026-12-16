"""Mixcloud upload options: show tags (channel name + chosen genres) and cover art.

Real app factory, temp library, temp radio history, stubbed render, and a mocked
Mixcloud endpoint that records the multipart body MixArc would send.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import httpx
import pytest
from fastapi.testclient import TestClient

from src.playlist_web import radio_routes
from src.playlist_web.app import create_app
from src.playlist_web.radio_audio import RadioMaster, RadioSection

ORIGIN = "http://127.0.0.1:8770"
PREFIX = radio_routes.PREFIX
PNG = b"\x89PNG\r\n\x1a\n" + b"cover art bytes"
JPEG = b"\xff\xd8\xff\xe0" + b"other cover art"


@pytest.fixture
def radio(tmp_path, monkeypatch):
    db_path = tmp_path / "metadata.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT, album TEXT, file_path TEXT, duration_ms)")
        for index in range(2):
            path = tmp_path / f"{index}.flac"
            path.write_bytes(b"local library audio")
            db.execute("INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?)", (
                str(index), f"Song {index}", f"Artist {index}", f"Release {index}", str(path), 480_000))
    config = tmp_path / "config.yaml"
    config.write_text(f'library:\n  music_directory: "{tmp_path.as_posix()}"\n'
                      f'  database_path: "{db_path.as_posix()}"\n', encoding="utf-8")
    monkeypatch.setattr(radio_routes.shutil, "which", lambda command: str(command))
    monkeypatch.setenv(radio_routes.TOKEN_ENV, "test-radio-token")

    def render(tracks, directory, audio_format, title, description, progress):
        directory.mkdir(parents=True)
        path = directory / f"show.{audio_format}"
        path.write_bytes(b"controlled master")
        master = RadioMaster(path, 960_000, tuple(RadioSection(t.artist, t.title, i * 480) for i, t in enumerate(tracks)))
        (directory / "tracklist.txt").write_text(master.tracklist, encoding="utf-8")
        return master

    monkeypatch.setattr(radio_routes, "render_radio", render)
    sent: list[str] = []

    def mixcloud(request):
        sent.append(request.read().decode("latin-1"))
        return httpx.Response(200, json={"result": {"success": True, "key": "/radio-test/episode/"}})

    original = httpx.Client
    monkeypatch.setattr(radio_routes.httpx, "Client",
                        lambda **kwargs: original(transport=httpx.MockTransport(mixcloud), **kwargs))
    client = TestClient(create_app(config_path=str(config)), base_url=ORIGIN, client=("127.0.0.1", 12345))
    client.sent = sent
    client.home = tmp_path
    return client


def _tags(multipart: str) -> list[str]:
    found = []
    for index in range(6):
        marker = f'name="tags-{index}-tag"\r\n\r\n'
        if marker in multipart:
            found.append(multipart.split(marker, 1)[1].split("\r\n", 1)[0])
    return found


def _stage(client, data=PNG, content_type="image/png"):
    return client.put(f"{PREFIX}/cover", content=data, headers={"Content-Type": content_type})


def _manifest(client) -> dict:
    (path,) = (client.home / "exports" / "radio").rglob("episode.json")
    return json.loads(path.read_text(encoding="utf-8")) | {"_folder": path.parent}


def test_channel_name_is_always_the_first_tag_and_chosen_genres_follow(radio):
    channel = radio.post(f"{PREFIX}/channels", json={"name": "Bummer Camp"}).json()["id"]
    body = {"title": "Bummer Camp — Episode 001", "track_ids": ["0", "1"], "radio_channel_id": channel, "upload": True,
            "tags": [" slowcore ", "Indie Rock", "bummer camp", "slowcore", "lo-fi", "dream pop", "shoegaze"]}
    started = radio.post(f"{PREFIX}/jobs", json=body)
    assert started.status_code == 202
    job = radio.get(f"{PREFIX}/jobs/{started.json()['id']}").json()
    assert job["status"] == "uploaded"
    # Channel first; duplicates dropped whatever their case; Mixcloud takes five at most.
    assert _tags(radio.sent[0]) == ["Bummer Camp", "slowcore", "Indie Rock", "lo-fi", "dream pop"]
    assert job["tags"] == ["Bummer Camp", "slowcore", "Indie Rock", "lo-fi", "dream pop"]
    assert _manifest(radio)["tags"] == job["tags"]
    assert 'name="picture"' not in radio.sent[0]


def test_a_show_without_a_channel_sends_only_the_chosen_tags(radio):
    started = radio.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"], "upload": True,
                                                 "tags": ["ambient"]})
    assert radio.get(f"{PREFIX}/jobs/{started.json()['id']}").json()["status"] == "uploaded"
    assert _tags(radio.sent[0]) == ["ambient"]


def test_cover_art_is_kept_with_the_episode_and_sent_as_the_picture(radio):
    staged = _stage(radio)
    assert staged.status_code == 200 and staged.json()["format"] == "png"
    started = radio.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"],
                                                 "cover_id": staged.json()["id"]})
    job_path = f"{PREFIX}/jobs/{started.json()['id']}"
    job = radio.get(job_path).json()
    assert job["status"] == "ready" and job["cover"] == "cover.png"
    manifest = _manifest(radio)
    assert manifest["cover"] == "cover.png"
    assert (manifest["_folder"] / "cover.png").read_bytes() == PNG
    assert not radio.sent  # rendering locally publishes nothing

    assert radio.post(f"{job_path}/upload").status_code == 202
    assert 'name="picture"; filename="cover.png"' in radio.sent[0]
    assert "Content-Type: image/png" in radio.sent[0]
    assert PNG.decode("latin-1") in radio.sent[0]


def test_tags_and_cover_can_still_be_changed_before_a_rendered_show_is_uploaded(radio):
    channel = radio.post(f"{PREFIX}/channels", json={"name": "Bummer Camp"}).json()["id"]
    started = radio.post(f"{PREFIX}/jobs", json={
        "title": "Episode 001", "track_ids": ["0", "1"], "radio_channel_id": channel, "tags": ["slowcore"],
        "cover_id": _stage(radio).json()["id"]})
    job_path = f"{PREFIX}/jobs/{started.json()['id']}"
    replacement = _stage(radio, JPEG, "image/jpeg").json()["id"]
    assert radio.post(f"{job_path}/upload", json={"tags": ["shoegaze"], "cover_id": replacement}).status_code == 202
    assert _tags(radio.sent[0]) == ["Bummer Camp", "shoegaze"]
    assert 'name="picture"; filename="cover.jpg"' in radio.sent[0]
    manifest = _manifest(radio)
    assert manifest["tags"] == ["Bummer Camp", "shoegaze"] and manifest["cover"] == "cover.jpg"
    assert (manifest["_folder"] / "cover.jpg").read_bytes() == JPEG
    assert not (manifest["_folder"] / "cover.png").exists()


def test_cover_art_can_be_removed_before_upload(radio):
    started = radio.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"],
                                                 "cover_id": _stage(radio).json()["id"]})
    job_path = f"{PREFIX}/jobs/{started.json()['id']}"
    assert radio.post(f"{job_path}/upload", json={"remove_cover": True}).status_code == 202
    assert 'name="picture"' not in radio.sent[0]
    manifest = _manifest(radio)
    assert manifest["cover"] is None and not list(manifest["_folder"].glob("cover.*"))


def test_saved_tags_and_cover_survive_a_restart_of_the_browser_session(radio):
    started = radio.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"], "tags": ["ambient"],
                                                 "cover_id": _stage(radio).json()["id"]})
    job_path = f"{PREFIX}/jobs/{started.json()['id']}"
    cookies = dict(radio.cookies)
    # A fresh server process knows the job only from its episode folder.
    reopened = TestClient(create_app(config_path=str(radio.home / "config.yaml")), base_url=ORIGIN,
                          client=("127.0.0.1", 12345), cookies=cookies)
    job = reopened.get(job_path).json()
    assert job["tags"] == ["ambient"] and job["cover"] == "cover.png"
    assert reopened.post(f"{job_path}/upload").status_code == 202
    assert _tags(radio.sent[0]) == ["ambient"] and 'filename="cover.png"' in radio.sent[0]


@pytest.mark.parametrize(("data", "content_type", "status"), [
    (b"GIF89a not a supported image", "image/gif", 415),
    (b"plain text pretending", "image/png", 415),
    (b"", "image/png", 415),
    (PNG + b"x" * (10 * 1024 * 1024), "image/png", 413),
])
def test_cover_art_must_be_a_jpeg_or_png_within_mixclouds_limit(radio, data, content_type, status):
    assert _stage(radio, data, content_type).status_code == status


def test_an_unknown_cover_is_refused_before_anything_is_rendered(radio):
    response = radio.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"], "cover_id": "missing"})
    assert response.status_code == 422 and "cover art" in response.json()["detail"]
    assert not list((radio.home / "exports").rglob("episode.json"))


def test_cover_staging_is_limited_to_the_mixarc_tab(radio):
    response = radio.put(f"{PREFIX}/cover", content=PNG,
                         headers={"Content-Type": "image/png", "Origin": "https://elsewhere.example"})
    assert response.status_code == 403


def _publish_genres(home) -> None:
    """Give the temp library a published genre authority: album per track, three genres."""
    with closing(sqlite3.connect(home / "metadata.db")) as db, db:
        db.execute("ALTER TABLE tracks ADD COLUMN album_id TEXT")
        db.execute("UPDATE tracks SET album_id = 'album-' || track_id")
        db.execute("CREATE TABLE release_effective_genres (album_id TEXT, release_key TEXT, genre_id TEXT,"
                   " assignment_layer TEXT, confidence REAL, source TEXT)")
        db.execute("CREATE TABLE genre_graph_canonical_genres (genre_id TEXT, name TEXT)")
        db.executemany("INSERT INTO genre_graph_canonical_genres VALUES (?, ?)",
                       [("dream_pop", "dream pop"), ("slowcore", "slowcore"), ("rock", "rock")])
        db.executemany("INSERT INTO release_effective_genres VALUES (?, '', ?, ?, 1.0, 'test')", [
            ("album-0", "slowcore", "observed_leaf"), ("album-1", "slowcore", "legacy"),
            ("album-1", "dream_pop", "observed_leaf"),
            # An inferred family is not something the record was tagged with.
            ("album-0", "rock", "inferred_family"), ("album-1", "rock", "inferred_family"),
        ])


def test_preview_suggests_the_most_common_published_genres_of_the_show(radio):
    _publish_genres(radio.home)
    preview = radio.post(f"{PREFIX}/preview", json={"title": "Night radio", "track_ids": ["0", "1"]}).json()
    assert preview["genre_tags"] == [{"name": "slowcore", "count": 2}, {"name": "dream pop", "count": 1}]
    started = radio.post(f"{PREFIX}/jobs", json={"title": "Night radio", "track_ids": ["0", "1"]})
    assert radio.get(f"{PREFIX}/jobs/{started.json()['id']}").json()["genre_tags"] == preview["genre_tags"]


def test_a_library_without_published_genres_offers_no_suggestions(radio):
    preview = radio.post(f"{PREFIX}/preview", json={"title": "Night radio", "track_ids": ["0", "1"]}).json()
    assert preview["issues"] == [] and preview["genre_tags"] == []
