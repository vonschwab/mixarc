"""Saved playlists over HTTP: generation is stored, edits are PUT back, restarts keep both.

Every "restart" here is a brand new ``create_app`` (new registry, new bridge) on the same
data folder; the autouse ``MIXARC_HOME`` scratch home keeps it away from the real ``data/``.
"""
import asyncio
import json
import logging
import time
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.mixarc.paths import resolve_home
from src.playlist_web import app as web_app
from src.playlist_web.app import create_app
from src.playlist_web.saved_playlists import SavedPlaylistService, SavedPlaylistStore
from tests.fixtures.fake_worker import FAKE_WORKER_CMD

pytestmark = pytest.mark.fake_worker

SEEDS = {"mode": "seeds", "seed_track_ids": ["s1", "s2"], "tracks": 6, "steering_tags": ["slowcore"]}


@pytest.fixture(autouse=True)
def _six_track_playlists(monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_PLAYLIST_TRACKS", "6")


def _store() -> SavedPlaylistStore:
    return SavedPlaylistStore(resolve_home().anchor_dir / "data" / "saved_playlists.db")


def _client() -> TestClient:
    return TestClient(create_app(worker_cmd=FAKE_WORKER_CMD))


def _generate(client: TestClient, body: dict | None = None) -> str:
    body = body or {"mode": "artist", "artist": "Acetone", "tracks": 6}
    job_id = client.post("/api/generate", json=body).json()["job_id"]
    deadline = time.time() + 10
    while time.time() < deadline:
        if client.get(f"/api/jobs/{job_id}").json()["status"] != "running":
            break
        time.sleep(0.05)
    return job_id


def _swap(playlist: dict, position: int, new_id: str) -> dict:
    tracks = [dict(t) for t in playlist["tracks"]]
    tracks[position] = {**tracks[position], "rating_key": new_id, "artist": "New Artist",
                        "title": f"New {new_id}", "transition_score": 0.93}
    return {**playlist, "tracks": tracks, "edited": True}


def test_a_finished_generation_is_stored_and_survives_a_restart():
    with _client() as first:
        job_id = _generate(first)
        shown = first.get(f"/api/jobs/{job_id}").json()
    assert shown["status"] == "success" and len(shown["playlist"]["tracks"]) == 6

    with _client() as second:  # new registry: the in-memory job list is empty
        listed = second.get("/api/jobs?summary=true").json()
        assert [j["job_id"] for j in listed] == [job_id]
        assert listed[0]["status"] == "success"
        assert listed[0]["playlist"] is None
        assert listed[0]["playlist_summary"]["track_count"] == 6
        assert listed[0]["playlist_summary"]["edited"] is False
        assert listed[0]["created_at"] == shown["created_at"]
        assert listed[0]["request_params"]["artist"] == "Acetone"
        detail = second.get(f"/api/jobs/{job_id}").json()
        assert detail["status"] == "success"
        assert [t["rating_key"] for t in detail["playlist"]["tracks"]] == [f"k{i}" for i in range(6)]
        assert detail["playlist"]["edited"] is False
        assert second.get("/api/jobs/does-not-exist").status_code == 404


def test_put_saves_the_edit_and_a_restart_serves_the_edited_version():
    with _client() as first:
        job_id = _generate(first, {**SEEDS, "artist": None})
        original = first.get(f"/api/jobs/{job_id}").json()["playlist"]
        edit = _swap(original, 2, "kn")
        put = first.put(f"/api/jobs/{job_id}/playlist", json=edit)
        assert put.status_code == 200
        assert put.json()["job_id"] == job_id and put.json()["edited"] is True
        assert put.json()["replacement_count"] == 1
        # The live registry knows the job, yet the saved edit wins over its original playlist.
        live = first.get(f"/api/jobs/{job_id}").json()["playlist"]
        assert live["tracks"][2]["rating_key"] == "kn" and live["edited"] is True

    with _client() as second:
        detail = second.get(f"/api/jobs/{job_id}").json()
        assert detail["playlist"]["tracks"][2]["rating_key"] == "kn"
        assert detail["playlist"]["edited"] is True
        summary, = second.get("/api/jobs?summary=true").json()
        assert summary["playlist_summary"]["edited"] is True

    row, = _store().replacements(job_id)
    assert (row["old_track_id"], row["new_track_id"], row["position"]) == ("k2", "kn", 2)
    assert json.loads(row["seed_track_ids"]) == ["s1", "s2"]
    assert json.loads(row["steering_tags"]) == ["slowcore"]


def test_putting_the_original_back_restores_it_and_drops_the_row():
    with _client() as client:
        job_id = _generate(client)
        original = client.get(f"/api/jobs/{job_id}").json()["playlist"]
        client.put(f"/api/jobs/{job_id}/playlist", json=_swap(original, 3, "kn"))
        back = client.put(f"/api/jobs/{job_id}/playlist", json=original)
        assert back.json()["edited"] is False and back.json()["replacement_count"] == 0
        assert client.get(f"/api/jobs/{job_id}").json()["playlist"]["tracks"][3]["rating_key"] == "k3"
    assert _store().replacements(job_id) == []


@pytest.mark.parametrize("mutate", [
    lambda p: {**p, "tracks": p["tracks"][:-1]},
    lambda p: {**p, "tracks": [{**p["tracks"][0], "rating_key": "x"}, *p["tracks"][1:]]},
    lambda p: {**p, "tracks": [*p["tracks"][:-1], {**p["tracks"][-1], "rating_key": "x"}]},
    lambda p: _swap(p, 2, "k1"),
])
def test_a_playlist_that_does_not_fit_the_generation_is_422_and_changes_nothing(mutate):
    with _client() as client:
        job_id = _generate(client)
        original = client.get(f"/api/jobs/{job_id}").json()["playlist"]
        assert client.put(f"/api/jobs/{job_id}/playlist", json=mutate(original)).status_code == 422
        assert client.get(f"/api/jobs/{job_id}").json()["playlist"]["edited"] is False
    assert _store().replacements(job_id) == []


def test_put_for_an_unknown_job_is_404_and_untrusted_json_is_422():
    with _client() as client:
        job_id = _generate(client)
        original = client.get(f"/api/jobs/{job_id}").json()["playlist"]
        assert client.put("/api/jobs/nope/playlist", json=original).status_code == 404
        url = f"/api/jobs/{job_id}/playlist"
        assert client.put(url, json={"tracks": "not a list"}).status_code == 422
        assert client.put(url, json={**original, "tracks": [{"position": "x"}] * 6}).status_code == 422
        assert client.put(url, content=b"{not json", headers={"content-type": "application/json"}).status_code == 422
        huge = _swap(original, 2, "k" * 5000)
        assert client.put(url, json=huge).status_code == 422
        many = {**original, "tracks": original["tracks"] * 400}
        assert client.put(url, json=many).status_code in (413, 422)
        bloated = {**original, "receipt": {"blob": "x" * (1024 * 1024 + 10)}}
        assert client.put(url, json=bloated).status_code in (413, 422)
        assert client.get(f"/api/jobs/{job_id}").json()["playlist"]["edited"] is False


def test_clear_keeps_edited_playlists_and_reports_it():
    with _client() as client:
        plain, edited = _generate(client), _generate(client)
        original = client.get(f"/api/jobs/{edited}").json()["playlist"]
        client.put(f"/api/jobs/{edited}/playlist", json=_swap(original, 2, "kn"))
        cleared = client.delete("/api/jobs").json()
        assert cleared["cleared"] == 1 and cleared["kept_edited"] == 1
        assert [j["job_id"] for j in client.get("/api/jobs?summary=true").json()] == [edited]
        assert client.get(f"/api/jobs/{plain}").status_code == 404

    with _client() as restarted:
        assert [j["job_id"] for j in restarted.get("/api/jobs").json()] == [edited]


def test_delete_one_removes_an_edited_job_but_not_its_replacements():
    with _client() as client:
        job_id = _generate(client)
        original = client.get(f"/api/jobs/{job_id}").json()["playlist"]
        client.put(f"/api/jobs/{job_id}/playlist", json=_swap(original, 2, "kn"))
        assert client.delete(f"/api/jobs/{job_id}").status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
        assert client.get("/api/jobs").json() == []
        assert client.delete(f"/api/jobs/{job_id}").status_code == 404
    with _client() as restarted:
        assert restarted.get("/api/jobs").json() == []
    assert len(_store().replacements(job_id)) == 1


def test_a_running_job_cannot_be_deleted_one_by_one():
    app = create_app(worker_cmd=FAKE_WORKER_CMD)
    with TestClient(app) as client:
        running = app.state.registry.create()
        assert client.delete(f"/api/jobs/{running}").status_code == 409
        assert client.get(f"/api/jobs/{running}").json()["status"] == "running"


def test_jobs_without_a_stored_playlist_keep_working():
    app = create_app(worker_cmd=FAKE_WORKER_CMD)
    with TestClient(app) as client:
        tool = app.state.registry.create(request_params={"tool": "publish_decided"})
        app.state.registry.apply_event({"type": "result", "result_type": "tool", "job_id": tool, "x": 1})
        app.state.registry.apply_event({"type": "done", "ok": True, "job_id": tool})
        job = client.get(f"/api/jobs/{tool}").json()
        assert job["status"] == "success" and job["playlist"] is None and job["tool_result"]["x"] == 1
        assert [j["job_id"] for j in client.get("/api/jobs").json()] == [tool]
        assert client.get(f"/api/jobs/{tool}/logs").status_code == 200


def test_a_store_failure_never_fails_the_generation(monkeypatch, caplog):
    def broken(self, *args, **kwargs):
        raise OSError("disk full")

    working = SavedPlaylistStore.save_generated
    monkeypatch.setattr(SavedPlaylistStore, "save_generated", broken)
    with caplog.at_level(logging.WARNING), _client() as client:
        job_id = _generate(client)
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "success" and len(job["playlist"]["tracks"]) == 6
        assert any("disk full" in r.getMessage() for r in caplog.records)
        # No stored original: the first edit saves the registry's playlist, then applies.
        monkeypatch.setattr(SavedPlaylistStore, "save_generated", working)
        original = job["playlist"]
        assert client.put(f"/api/jobs/{job_id}/playlist", json=_swap(original, 2, "kn")).status_code == 200
        assert client.get(f"/api/jobs/{job_id}").json()["playlist"]["tracks"][2]["rating_key"] == "kn"


def test_the_stored_playlist_is_written_off_the_event_loop():
    """A slow disk must not stall the loop (and with it the worker bridge's read loop)."""
    class SlowStore(SavedPlaylistStore):
        def save_generated(self, *args, **kwargs):
            time.sleep(0.4)
            super().save_generated(*args, **kwargs)

    async def scenario(tmp):
        service = SavedPlaylistService(SlowStore(tmp / "saved.db"))
        service.schedule_save("j1", {}, {"name": "P", "tracks": [{"rating_key": "a"}]}, 1.0)
        ticks = 0
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            await asyncio.sleep(0.01)
            ticks += 1
        assert service._pending, "the slow save should still be running"
        await service.settle()
        return ticks, service.store.get("j1")

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        ticks, rec = asyncio.run(scenario(Path(d)))
    assert ticks >= 15 and rec is not None


def test_generate_and_replace_tell_the_worker_where_the_replacement_context_lives(monkeypatch):
    submit = AsyncMock()
    command = AsyncMock(return_value={"position": 2, "candidates": []})
    monkeypatch.setattr(web_app.WorkerBridge, "submit", submit)
    monkeypatch.setattr(web_app.WorkerBridge, "command", command)
    with _client() as client:
        client.post("/api/generate", json={"mode": "artist", "artist": "Acetone"})
        client.post("/api/replace_suggestions", json={"job_id": "j", "position": 2})
    expected = str(resolve_home().anchor_dir / "data" / "replacement_context.db")
    assert submit.await_args.args[0]["replacement_context_path"] == expected
    assert command.await_args.args[0]["replacement_context_path"] == expected
