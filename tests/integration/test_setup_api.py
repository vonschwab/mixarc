"""Setup API: status carries checks; test/{service} delegates; config writes/409s."""
import sqlite3

import pytest
from fastapi.testclient import TestClient

from src.playlist_web.app import create_app
from tests.fixtures.fake_worker import FAKE_WORKER_CMD

pytestmark = pytest.mark.fake_worker


def _client(tmp_path):
    return TestClient(create_app(config_path=str(tmp_path / "config.yaml")))


def _make_ready_home(tmp_path):
    """Mirrors tests/unit/test_setup_state.py::test_ready — a fully configured,
    already-analyzed home (state == "ready")."""
    music = tmp_path / "music"
    music.mkdir()
    dbdir = tmp_path / "data"
    dbdir.mkdir()
    db = dbdir / "metadata.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE tracks (track_id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO tracks VALUES ('t1')")
    conn.commit()
    conn.close()
    (tmp_path / "config.yaml").write_text(
        f"library:\n  music_directory: {music.as_posix()}\n  database_path: data/metadata.db\n",
        encoding="utf-8")


def test_status_includes_checks(tmp_path):
    r = _client(tmp_path).get("/api/setup/status")
    body = r.json()
    assert r.status_code == 200
    assert body["state"] == "needs_setup"
    assert isinstance(body.get("checks"), list)
    assert len(body["checks"]) > 0
    assert all({"id", "status", "summary"} <= set(c) for c in body["checks"])


def test_ready_status_has_empty_checks(tmp_path):
    """I1: an already-configured/analyzed user must not pay for the full
    doctor-style health sweep (incl. a metadata.db integrity_check) on every
    app load — checks are only ever rendered by the needs_setup Environment
    step."""
    _make_ready_home(tmp_path)
    r = _client(tmp_path).get("/api/setup/status")
    body = r.json()
    assert r.status_code == 200
    assert body["state"] == "ready"
    assert body["checks"] == []


def test_test_service_not_configured_is_pass(tmp_path):
    r = _client(tmp_path).post("/api/setup/test/lastfm", json={"config": {"lastfm": {}}})
    assert r.status_code == 200
    assert r.json()["status"] == "pass"  # not configured -> pass (optional)


def test_config_writes_then_409_without_reconfigure(tmp_path):
    c = _client(tmp_path)
    music = tmp_path / "music"
    music.mkdir()
    body = {"music_directory": str(music), "ai_genre_provider": "zero_touch"}
    r1 = c.post("/api/setup/config", json=body)
    assert r1.status_code == 200 and r1.json()["ok"] is True
    r2 = c.post("/api/setup/config", json=body)
    assert r2.status_code == 409
    r3 = c.post("/api/setup/config", json={**body, "reconfigure": True})
    assert r3.status_code == 200


def test_config_with_empty_music_directory_is_400(tmp_path):
    """C1: the server is the authoritative guard against an empty
    music_directory reaching disk, independent of any client-side guard."""
    r = _client(tmp_path).post("/api/setup/config", json={"music_directory": ""})
    assert r.status_code == 400
    assert "music_directory" in r.json()["detail"]


def test_config_with_missing_music_directory_field_is_422(tmp_path):
    """Pydantic's own required-field validation still applies when the key is
    absent entirely (as opposed to present-but-empty, covered above)."""
    r = _client(tmp_path).post("/api/setup/config", json={})
    assert r.status_code == 422


def _lan_client(tmp_path, peer):
    from base64 import b64encode

    app = create_app(
        worker_cmd=FAKE_WORKER_CMD, config_path=str(tmp_path / "config.yaml"), lan_password="fixture-only",
    )
    auth = {"Authorization": "Basic " + b64encode(b"mixarc:fixture-only").decode()}
    return TestClient(app, client=(peer, 50000), headers=auth)


def test_reconfigure_of_a_set_up_app_is_refused_from_another_device(tmp_path):
    _make_ready_home(tmp_path)
    before = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    body = {"music_directory": str(tmp_path / "music"), "reconfigure": True}
    with _lan_client(tmp_path, "192.168.1.50") as phone:
        r = phone.post("/api/setup/config", json=body)
    assert r.status_code == 403
    assert "this computer" in r.json()["detail"]
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == before


def test_reconfigure_of_a_set_up_app_is_allowed_from_this_computer(tmp_path):
    _make_ready_home(tmp_path)
    body = {"music_directory": str(tmp_path / "music"), "reconfigure": True}
    with _lan_client(tmp_path, "127.0.0.1") as desktop:
        assert desktop.post("/api/setup/config", json=body).status_code == 200
    assert any(p.name.startswith("config.yaml.bak-") for p in tmp_path.iterdir())


def test_first_run_setup_is_not_location_gated(tmp_path):
    music = tmp_path / "music"
    music.mkdir()
    with _lan_client(tmp_path, "192.168.1.50") as phone:
        assert phone.post("/api/setup/config", json={"music_directory": str(music)}).status_code == 200
        # A broken config still needs setup, so the wizard may overwrite it from any device.
        (tmp_path / "config.yaml").write_text("library: [\n", encoding="utf-8")
        again = phone.post("/api/setup/config", json={"music_directory": str(music), "reconfigure": True})
        assert again.status_code == 200


def test_reconfigure_keeps_other_settings_through_the_api(tmp_path):
    _make_ready_home(tmp_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(cfg.read_text(encoding="utf-8") + "playlists:\n  cohesion_mode: narrow\n", encoding="utf-8")
    r = _client(tmp_path).post(
        "/api/setup/config", json={"music_directory": str(tmp_path / "music"), "reconfigure": True})
    assert r.status_code == 200
    assert "cohesion_mode: narrow" in cfg.read_text(encoding="utf-8")


def test_worker_starts_once_setup_succeeds(tmp_path):
    music = tmp_path / "music"
    music.mkdir()
    app = create_app(worker_cmd=FAKE_WORKER_CMD, config_path=str(tmp_path / "config.yaml"))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["worker_running"] is False
        assert client.post("/api/setup/config", json={"music_directory": str(music)}).status_code == 200
        assert client.get("/api/health").json()["worker_running"] is True
        assert client.post("/api/tools/analyze", json={}).status_code != 503


def test_worker_stays_down_when_the_written_config_still_needs_setup(tmp_path):
    app = create_app(worker_cmd=FAKE_WORKER_CMD, config_path=str(tmp_path / "config.yaml"))
    with TestClient(app) as client:
        r = client.post("/api/setup/config", json={"music_directory": str(tmp_path / "missing")})
        assert r.status_code == 200
        assert client.get("/api/health").json()["worker_running"] is False
