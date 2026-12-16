from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.playlist_web.app import create_app
from src.playlist_web.server_restart import RESTART_PATH, install_restart_routes

ORIGIN = "http://127.0.0.1:8770"


def test_restart_refuses_cross_origin_and_active_jobs_then_drains(tmp_path):
    restarts = []
    app = create_app(config_path=str(tmp_path / "config.yaml"), restart_server=lambda: restarts.append("exit"))
    with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
        before = client.get(RESTART_PATH)
        assert before.headers["cache-control"] == "no-store"
        assert client.post(RESTART_PATH, headers={"Origin": "http://other.test"}).status_code == 403
        assert client.post(RESTART_PATH, headers={
            "Host": "other.test", "Origin": "http://other.test",
        }).status_code == 403
        app.state.bridge._active_request_id = "running-job"
        assert client.post(RESTART_PATH, headers={"Origin": ORIGIN}).status_code == 409
        assert not restarts
        app.state.bridge._active_request_id = None

        for _ in range(2):
            response = client.post(RESTART_PATH, headers={"Origin": ORIGIN})
            assert response.status_code == 202 and response.json() == before.json()

        assert restarts == ["exit"]
        assert client.post("/api/generate", json={"artist": "Acetone"}).status_code == 503
        assert client.get("/api/health").status_code == 200


def test_restart_requires_an_authenticated_lan_client(tmp_path):
    restarts = []
    config_path = str(tmp_path / "config.yaml")
    app = create_app(config_path=config_path, restart_server=lambda: restarts.append("exit"))
    with TestClient(app, base_url=ORIGIN, client=("192.0.2.50", 50000)) as client:
        assert client.post(RESTART_PATH, headers={"Origin": ORIGIN}).status_code == 403
    assert not restarts

    app = create_app(
        config_path=config_path, restart_server=lambda: restarts.append("exit"), lan_password="test-password",
    )
    with TestClient(app, base_url=ORIGIN, client=("192.0.2.50", 50000)) as client:
        assert client.post(RESTART_PATH, headers={"Origin": ORIGIN}).status_code == 401
        response = client.post(RESTART_PATH, headers={"Origin": ORIGIN}, auth=("mixarc", "test-password"))
        assert response.status_code == 202
    assert restarts == ["exit"]


def test_restart_waits_for_an_in_flight_api_write():
    app = FastAPI()
    install_restart_routes(app, worker_busy=lambda: False, shutdown=lambda: None, authenticated_lan=False)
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
                assert client.post(RESTART_PATH, headers={"Origin": ORIGIN}).status_code == 409
            finally:
                finish.set()
            assert pending.result(timeout=5).json() == {"saved": True}
        assert client.post(RESTART_PATH, headers={"Origin": ORIGIN}).status_code == 202
