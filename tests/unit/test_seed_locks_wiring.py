"""Seed locks travel intact from the HTTP body to the generator call, and a
re-run (which posts back the stored body) keeps them."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.playlist.request_models import GeneratePlaylistRequest
from src.playlist_gui import worker as worker_module
from src.playlist_web.app import create_app
from src.playlist_web.schemas import GenerateRequestBody

FAKE = [sys.executable, "tests/fixtures/fake_worker.py"]
BODY = {
    "mode": "seeds",
    "tracks": 10,
    "seed_tracks": ["A - X", "B - Y", "C - Z"],
    "seed_track_ids": ["t1", "t2", "t3"],
}


def _post(body: dict) -> dict:
    app = create_app(worker_cmd=FAKE, seed_artist_resolver=lambda ids: [f"a-{t}" for t in ids])
    captured: dict = {}

    async def fake_submit(cmd: dict) -> None:
        captured.update(cmd)

    app.state.bridge.submit = fake_submit
    with TestClient(app) as client:
        resp = client.post("/api/generate", json=body)
        assert resp.status_code == 200, resp.text
    return captured


def test_seed_positions_reach_the_worker_command():
    cmd = _post(dict(BODY, seed_positions={"t1": 0, "t3": -1}))
    assert cmd["args"]["seed_positions"] == {"t1": 0, "t3": -1}
    request = GeneratePlaylistRequest.from_worker_args(cmd["args"])
    assert request.seed_positions == {"t1": 0, "t3": -1}


def test_missing_null_and_empty_positions_send_nothing():
    for extra in ({}, {"seed_positions": None}, {"seed_positions": {}}):
        cmd = _post(dict(BODY, **extra))
        assert "seed_positions" not in cmd["args"], extra


def test_other_modes_ignore_seed_positions():
    cmd = _post({"mode": "artist", "artist": "Acetone", "tracks": 5, "seed_positions": {"t1": 0}})
    assert "seed_positions" not in cmd["args"]


def test_rerun_of_the_stored_body_keeps_locks():
    body = GenerateRequestBody(**dict(BODY, seed_positions={"t2": 0}))
    stored = body.model_dump()
    assert stored["seed_positions"] == {"t2": 0}
    cmd = _post(stored)
    assert cmd["args"]["seed_positions"] == {"t2": 0}


def test_stored_null_positions_are_accepted_on_rerun():
    stored = GenerateRequestBody(**BODY).model_dump()
    assert stored["seed_positions"] is None
    cmd = _post(stored)
    assert "seed_positions" not in cmd["args"]


def test_non_integer_positions_are_rejected_at_the_boundary():
    app = create_app(worker_cmd=FAKE)
    with TestClient(app) as client:
        resp = client.post("/api/generate", json=dict(BODY, seed_positions={"t1": "first"}))
    assert resp.status_code == 422


# --- worker -> generator -------------------------------------------------

class _Stub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class _FakeGenerator:
    calls: list[dict] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def create_playlist_from_seed_tracks(self, *args: Any, **kwargs: Any):
        _FakeGenerator.calls.append(kwargs)
        return None

    def create_playlist_for_artist(self, *args: Any, **kwargs: Any):
        raise AssertionError("seeds mode must not dispatch to artist mode")


@pytest.fixture()
def worker_env(monkeypatch, tmp_path: Path):
    _FakeGenerator.calls = []
    monkeypatch.setattr("src.local_library_client.LocalLibraryClient", _Stub)
    monkeypatch.setattr("src.track_matcher.TrackMatcher", _Stub)
    monkeypatch.setattr("src.metadata_client.MetadataClient", _Stub)
    monkeypatch.setattr("src.playlist_generator.PlaylistGenerator", _FakeGenerator)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "library:\n  database_path: unused.db\nlogging:\n  playlist_logs:\n    enabled: false\n",
        encoding="utf-8",
    )
    return str(cfg)


def _run(cfg: str, args: dict) -> dict:
    worker_module.handle_generate_playlist(
        {"base_config_path": cfg, "overrides": {}, "args": args}
    )
    assert len(_FakeGenerator.calls) == 1
    return _FakeGenerator.calls[0]


def test_worker_hands_seed_positions_to_the_generator(worker_env):
    kwargs = _run(
        worker_env,
        {
            "mode": "seeds", "tracks": 10,
            "seed_tracks": BODY["seed_tracks"], "seed_track_ids": BODY["seed_track_ids"],
            "seed_positions": {"t1": 0, "t3": -1},
        },
    )
    assert kwargs["seed_positions"] == {"t1": 0, "t3": -1}


def test_worker_without_locks_passes_none(worker_env):
    kwargs = _run(
        worker_env,
        {"mode": "seeds", "tracks": 10, "seed_tracks": BODY["seed_tracks"],
         "seed_track_ids": BODY["seed_track_ids"]},
    )
    assert kwargs["seed_positions"] is None


# --- generator layer -----------------------------------------------------

class _Library:
    def get_track_by_key(self, key):
        return {"t9": {"artist": "Ghost", "title": "Gone"}}.get(key)


def _generator():
    from src.playlist_generator import PlaylistGenerator

    gen = PlaylistGenerator.__new__(PlaylistGenerator)
    gen.library = _Library()
    return gen


def test_locks_are_rekeyed_to_bundle_ids():
    out, notices = _generator()._translate_seed_locks(
        {"t1": 0, "t3": -1}, {"t1": "b1", "t2": "b2", "t3": "b3"}, ["b1", "b2", "b3"],
        requested_seed_count=3,
    )
    assert out == {"b1": 0, "b3": -1} and notices == []


def test_lock_on_a_dropped_seed_is_reported_not_fatal(caplog):
    import logging

    caplog.set_level(logging.WARNING)
    out, notices = _generator()._translate_seed_locks(
        {"t1": 0, "t9": -1}, {"t1": "b1", "t2": "b2"}, ["b1", "b2"],
        requested_seed_count=3,
    )
    assert out == {"b1": 0}
    assert len(notices) == 1 and "Ghost - Gone" in notices[0]
    assert any("Seed locks" in r.message for r in caplog.records)


def test_two_locks_resolving_to_one_track_keep_the_first_and_say_so(caplog):
    import logging

    caplog.set_level(logging.WARNING)
    # t1 and t1_dup are different library rows that the pipeline folded into one bundle id.
    out, notices = _generator()._translate_seed_locks(
        {"t1": 0, "t1_dup": -1}, {"t1": "b1", "t1_dup": "b1", "t2": "b2"}, ["b1", "b2"],
        requested_seed_count=3,
    )
    assert out == {"b1": 0}
    assert len(notices) == 1 and "same track" in notices[0]
    assert any("Seed locks" in r.message for r in caplog.records)


def test_single_seed_generation_ignores_locks_quietly():
    out, notices = _generator()._translate_seed_locks(
        {"t1": 0}, {}, None, requested_seed_count=1,
    )
    assert out is None and notices == []


def test_constraint_report_names_the_locks():
    from src.playlist.constraint_report import describe_effective_constraints

    def lines(locks):
        return describe_effective_constraints(
            {}, mode="seeds", lastfm_available=False, seed_locks=locks
        )

    assert any("seed locks: A - X -> first, B - Y -> last" in line for line in lines({"A - X": 0, "B - Y": -1}))
    assert any("seed locks: none" in line for line in lines({}))
    assert not any("seed locks" in line for line in lines(None))
