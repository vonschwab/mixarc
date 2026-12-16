"""In-app Quit: stop the whole MixArc server from its own browser tab (2026-12-14).

Restart keeps the launcher's environment, so there was no way to stop MixArc
completely without killing processes by hand. Quit shares Restart's guards and
is stricter about who may ask: only the host computer.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.mixarc import cli
from src.playlist_web.app import create_app
from src.playlist_web.server_restart import QUIT_PATH, RESTART_PATH, install_restart_routes

ORIGIN = "http://127.0.0.1:8770"


def test_quit_refuses_cross_origin_and_active_jobs_then_stops_once(tmp_path):
    calls = []
    app = create_app(
        config_path=str(tmp_path / "config.yaml"),
        restart_server=lambda: calls.append("restart"), quit_server=lambda: calls.append("quit"),
    )
    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
        assert client.post(QUIT_PATH, headers={"Origin": "http://other.test"}).status_code == 403
        assert client.post(QUIT_PATH).status_code == 403
        app.state.bridge._active_request_id = "running-job"
        busy = client.post(QUIT_PATH, headers={"Origin": ORIGIN})
        assert busy.status_code == 409 and "quit" in busy.json()["detail"]
        assert not calls
        app.state.bridge._active_request_id = None

        for _ in range(2):
            response = client.post(QUIT_PATH, headers={"Origin": ORIGIN})
            assert response.status_code == 202
            assert response.headers["cache-control"] == "no-store"
        assert calls == ["quit"]

        # Nothing new starts while the server is going down, and it cannot turn into a restart.
        refused = client.post("/api/generate", json={"artist": "Acetone"})
        assert refused.status_code == 503 and "shutting down" in refused.json()["detail"]
        assert client.post(RESTART_PATH, headers={"Origin": ORIGIN}).status_code == 409
        assert calls == ["quit"]
        assert client.get("/api/health").status_code == 200


def test_quit_is_only_offered_to_the_host_computer(tmp_path):
    calls = []
    config_path = str(tmp_path / "config.yaml")
    # A signed-in phone may restart MixArc, but quitting would strand it: host only.
    app = create_app(config_path=config_path, quit_server=lambda: calls.append("quit"), lan_password="test-password")
    with TestClient(app, base_url=ORIGIN, client=("192.0.2.50", 50000)) as client:
        response = client.post(QUIT_PATH, headers={"Origin": ORIGIN}, auth=("mixarc", "test-password"))
        assert response.status_code == 403 and "host computer" in response.json()["detail"]
    assert not calls


def test_quit_needs_a_server_that_can_stop_itself(tmp_path):
    app = create_app(config_path=str(tmp_path / "config.yaml"))
    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
        assert client.post(QUIT_PATH, headers={"Origin": ORIGIN}).status_code == 503
        assert client.post("/api/health-fixture").status_code != 503


def test_quit_waits_for_an_in_flight_api_write():
    app = FastAPI()
    stopped = []
    install_restart_routes(app, worker_busy=lambda: False, shutdown=None, authenticated_lan=False,
                           quit=lambda: stopped.append(True))
    started, finish = Event(), Event()

    @app.post("/api/write-fixture")
    def write():
        started.set()
        assert finish.wait(5)
        return {"saved": True}

    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.post, "/api/write-fixture")
            try:
                assert started.wait(5)
                assert client.post(QUIT_PATH, headers={"Origin": ORIGIN}).status_code == 409
            finally:
                finish.set()
            assert pending.result(timeout=5).json() == {"saved": True}
        assert client.post(QUIT_PATH, headers={"Origin": ORIGIN}).status_code == 202
    assert stopped == [True]


class _FakeServer:
    """Stands in for uvicorn.Server: 'runs' by performing one in-app action."""

    def __init__(self, action):
        self.action, self.started, self.should_exit = action, True, False

    def run(self, sockets=None):
        self.action()


def _run_with(action_name, monkeypatch):
    captured = {}

    def fake_create_app(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.delenv("MIXARC_RESTART_CHILD", raising=False)
    monkeypatch.delenv("MIXARC_LAN_ADDRESS", raising=False)
    server = _FakeServer(lambda: captured[action_name]())
    with patch("src.playlist_web.app.create_app", fake_create_app), \
            patch("uvicorn.Server", lambda config: server), patch("uvicorn.Config", lambda *a, **k: None), \
            patch.object(cli, "_relaunch") as relaunch:
        cli.run_server("127.0.0.1", 8770, False, None, None, restart_command=["python", "serve"])
    return server, relaunch


def test_quit_stops_the_server_without_relaunching(monkeypatch):
    server, relaunch = _run_with("quit_server", monkeypatch)
    assert server.should_exit is True
    relaunch.assert_not_called()


def test_restart_still_relaunches(monkeypatch):
    server, relaunch = _run_with("restart_server", monkeypatch)
    assert server.should_exit is True
    relaunch.assert_called_once_with(["python", "serve"])


def test_startup_messages_survive_a_redirected_cp1252_console(monkeypatch, capsys):
    """Python 3.11-3.14 writes redirected output as cp1252 on Windows; an arrow there crashed startup."""
    _run_with("quit_server", monkeypatch)
    assert capsys.readouterr().out.encode("cp1252")
