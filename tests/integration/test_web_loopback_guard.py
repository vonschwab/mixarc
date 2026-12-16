"""Without LAN mode, the app still refuses cross-site requests and DNS-rebinding Hosts."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.playlist_web.app import create_app
from tests.fixtures.fake_worker import FAKE_WORKER_CMD

pytestmark = pytest.mark.fake_worker


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("MIXARC_LAN_PASSWORD", raising=False)
    monkeypatch.delenv("MIXARC_LAN_ADDRESS", raising=False)
    return create_app(worker_cmd=FAKE_WORKER_CMD, config_path=str(tmp_path / "config.yaml"))


def test_plain_requests_without_origin_still_work(app):
    with TestClient(app) as client:  # conftest gives every TestClient a loopback Host; no Origin
        assert client.get("/api/health").status_code == 200
        assert client.delete("/api/jobs").status_code == 200


def test_testserver_is_not_a_loopback_host(app):
    # Starlette's TestClient default Host is not an allowed name in production.
    with TestClient(app, base_url="http://testserver") as client:
        assert client.get("/api/health").status_code == 403


@pytest.mark.parametrize("base", [
    "http://127.0.0.1:8770", "http://localhost:8771", "http://127.0.0.1", "http://[::1]:8772",
    "http://localhost:5173",
])
def test_same_origin_posts_work_on_any_loopback_host_and_port(app, base):
    with TestClient(app, base_url=base) as client:
        assert client.delete("/api/jobs", headers={"Origin": base}).status_code == 200
        assert client.get("/api/health").status_code == 200


def test_foreign_origin_mutations_are_refused_but_reads_are_not(app):
    with TestClient(app, base_url="http://127.0.0.1:8770") as client:
        foreign = {"Origin": "https://evil.example"}
        assert client.delete("/api/jobs", headers=foreign).status_code == 403
        assert client.post("/api/review/publish", headers=foreign).status_code == 403
        assert client.post("/api/setup/config", json={"music_directory": "x"}, headers={"Origin": "null"}).status_code == 403
        assert client.get("/api/health", headers=foreign).status_code == 200


def test_vite_dev_server_origin_matches_its_forwarded_host(app):
    # The Vite proxy forwards Host and Origin unchanged: both name localhost:5173.
    with TestClient(app, base_url="http://localhost:5173") as client:
        assert client.delete("/api/jobs", headers={"Origin": "http://localhost:5173"}).status_code == 200


def test_rebinding_host_is_refused_for_every_method(app):
    with TestClient(app, base_url="http://attacker.example:8770") as client:
        for response in (client.get("/api/health"), client.get("/api/setup/browse"), client.delete("/api/jobs")):
            assert response.status_code == 403
            assert "Host" in response.text


def test_websocket_with_foreign_origin_or_host_is_refused(app):
    # Name the Host explicitly on every connection.
    def connect(client, host, origin):
        return client.websocket_connect("/ws", headers={"Host": host, "Origin": origin})

    with TestClient(app) as client:
        with connect(client, "127.0.0.1:8770", "http://127.0.0.1:8770"):
            pass
        with pytest.raises(WebSocketDisconnect):
            with connect(client, "127.0.0.1:8770", "https://evil.example"):
                pass
        with pytest.raises(WebSocketDisconnect):
            with connect(client, "attacker.example:8770", "http://attacker.example:8770"):
                pass


def test_lan_mode_keeps_its_own_middleware(tmp_path):
    app = create_app(
        worker_cmd=FAKE_WORKER_CMD, config_path=str(tmp_path / "config.yaml"), lan_password="fixture-only",
    )
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 401
