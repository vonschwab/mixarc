"""POST /api/export/plex against a fake Plex session: counts, no-match refusal, off-loop execution."""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from src.playlist_web.app import create_app
from tests.fixtures.fake_worker import FAKE_WORKER_CMD
from tests.unit.test_plex_exporter import FakePlex

pytestmark = pytest.mark.fake_worker

TRACKS = [
    {"rating_key": "a", "file_path": "/m/a.flac", "artist": "A", "title": "One"},
    {"rating_key": "b", "file_path": "/m/b.flac", "artist": "B", "title": "Two"},
]


@pytest.fixture
def plex(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "library:\n  database_path: data/metadata.db\n"
        "plex:\n  enabled: true\n  base_url: http://plex.test:32400\n  token: fixture-token\n",
        encoding="utf-8")
    fake = FakePlex({"/m/a.flac": "11"})
    fake.on_event_loop = []
    original = fake.request

    def recording(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            fake.on_event_loop.append(True)
        except RuntimeError:
            fake.on_event_loop.append(False)
        return original(*args, **kwargs)

    fake.request = recording
    monkeypatch.setattr("requests.Session", lambda: fake)
    return fake, TestClient(create_app(worker_cmd=FAKE_WORKER_CMD, config_path=str(cfg)))


def test_partial_export_returns_counts_and_unmatched_titles(plex):
    fake, client = plex
    with client:
        body = client.post("/api/export/plex", json={"title": "Mix", "tracks": TRACKS}).json()
    assert body["ok"] is True
    assert (body["matched"], body["total"]) == (1, 2)
    assert body["unmatched"] == [{"artist": "B", "title": "Two"}]
    assert body["playlist_key"] in fake.playlists


def test_nothing_matched_is_an_error_not_a_success(plex):
    fake, client = plex
    fake.files.clear()
    with client:
        r = client.post("/api/export/plex", json={"title": "Mix", "tracks": TRACKS})
    assert r.status_code == 422
    assert "None of the 2 tracks were found in Plex" in r.json()["detail"]
    assert not fake.playlists


def test_blocking_plex_calls_run_off_the_event_loop(plex):
    fake, client = plex
    with client:
        client.post("/api/export/plex", json={"title": "Mix", "tracks": TRACKS})
    assert fake.on_event_loop and not any(fake.on_event_loop)
