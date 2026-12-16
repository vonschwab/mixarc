"""/api/audio byte ranges: start-end, open-ended, and suffix (bytes=-N) forms."""
from __future__ import annotations

import sqlite3

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.playlist_web.audio import stream_audio

DATA = bytes(range(100))


@pytest.fixture
def client(tmp_path):
    audio = tmp_path / "t.flac"
    audio.write_bytes(DATA)
    db = tmp_path / "metadata.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE tracks (track_id TEXT PRIMARY KEY, file_path TEXT)")
        conn.execute("INSERT INTO tracks VALUES ('t1', ?)", (str(audio),))
    conn.close()
    app = FastAPI()

    @app.get("/audio/{track_id}")
    def audio_route(track_id: str, request: Request):
        return stream_audio(track_id, db, request)

    return TestClient(app)


def _get(client, rng):
    return client.get("/audio/t1", headers={"Range": rng})


@pytest.mark.parametrize("rng, expected, content_range", [
    ("bytes=10-19", DATA[10:20], "bytes 10-19/100"),
    ("bytes=90-", DATA[90:], "bytes 90-99/100"),
    ("bytes=0-0", DATA[:1], "bytes 0-0/100"),
    ("bytes=95-500", DATA[95:], "bytes 95-99/100"),
    ("bytes=-10", DATA[-10:], "bytes 90-99/100"),
    ("bytes=-1", DATA[-1:], "bytes 99-99/100"),
    ("bytes=-500", DATA, "bytes 0-99/100"),
])
def test_satisfiable_ranges_return_the_requested_bytes(client, rng, expected, content_range):
    r = _get(client, rng)
    assert r.status_code == 206
    assert r.content == expected
    assert r.headers["content-range"] == content_range
    assert r.headers["content-length"] == str(len(expected))


@pytest.mark.parametrize("rng", ["bytes=100-", "bytes=-0", "bytes=20-10", "bytes=500-600"])
def test_unsatisfiable_ranges_are_416_with_the_size(client, rng):
    r = _get(client, rng)
    assert r.status_code == 416
    assert r.headers["content-range"] == "bytes */100"


@pytest.mark.parametrize("rng", ["bytes=-", "bytes=a-b", "items=0-5", "bytes=0-1,5-6"])
def test_malformed_ranges_are_416(client, rng):
    assert _get(client, rng).status_code == 416


def test_no_range_returns_the_whole_file(client):
    r = client.get("/audio/t1")
    assert r.status_code == 200 and r.content == DATA
