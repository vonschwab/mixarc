"""The fake worker must keep up with the real one.

Every Playwright spec and web API test runs against ``tests/fixtures/fake_worker.py``.
If the real worker gains a command, or the API schema gains a playlist field, the fake
silently lags and the GUI is exercised against a payload production no longer sends.
These tests fail instead.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.playlist_gui import worker as real_worker
from src.playlist_web.schemas import PlaylistOut, TrackOut
from tests.fixtures import fake_worker

FAKE = Path(fake_worker.__file__)

# Real commands the fake deliberately does not implement. Keep empty unless a
# command truly cannot be stubbed; each entry needs a reason.
REAL_ONLY: dict[str, str] = {}


def _real_commands() -> set[str]:
    return set(real_worker.TRACKED_COMMAND_HANDLERS) | set(real_worker.UNTRACKED_COMMAND_HANDLERS)


def _run_fake(commands):
    """Send commands to a fresh fake worker; return every event it emitted."""
    payload = "".join(json.dumps(c) + "\n" for c in commands)
    proc = subprocess.run(
        [sys.executable, str(FAKE)], input=payload, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def test_fake_routes_exactly_the_real_workers_commands():
    real = _real_commands() - set(REAL_ONLY)
    fake = set(fake_worker.COMMANDS)
    assert real - fake == set(), f"fake worker is missing real commands: {sorted(real - fake)}"
    assert fake - _real_commands() == set(), (
        f"fake worker answers commands the real worker rejects: {sorted(fake - _real_commands())}"
    )


def test_every_command_gets_an_answer_and_none_is_unknown():
    commands = [
        {"cmd": name, "request_id": f"r-{name}", "job_id": f"j-{name}"}
        for name in sorted(_real_commands())
    ]
    events = _run_fake(commands)
    unknown = [e for e in events if e.get("type") == "error" and "unknown cmd" in str(e.get("message"))]
    assert unknown == []
    done = {e["cmd"] for e in events if e.get("type") == "done"}
    # The real worker's cancel/set_logging_level only log; every other command ends in a done.
    silent = {"cancel", "set_logging_level"}
    assert done == _real_commands() - silent


def test_unknown_command_is_refused_like_the_real_worker():
    events = _run_fake([{"cmd": "no_such_command", "request_id": "r", "job_id": "j"}])
    assert [e["type"] for e in events] == ["error", "done"]
    assert events[-1]["ok"] is False


def test_ping_reports_the_protocol_version():
    events = _run_fake([{"cmd": "ping", "request_id": "r"}])
    pong = next(e for e in events if e.get("result_type") == "pong")
    assert pong["protocol_version"] == real_worker.PROTOCOL_VERSION


@pytest.fixture(scope="module")
def playlist():
    events = _run_fake([{"cmd": "generate_playlist", "request_id": "r", "job_id": "j"}])
    return next(e["playlist"] for e in events if e.get("result_type") == "playlist")


def test_playlist_payload_carries_every_field_the_api_defines(playlist):
    # `edited` is set by the saved-playlist store, never sent by the worker.
    assert set(PlaylistOut.model_fields) - {"edited"} <= set(playlist)
    for track in playlist["tracks"]:
        assert set(TrackOut.model_fields) <= set(track)
    parsed = PlaylistOut.from_worker(playlist)
    assert parsed.track_count == len(parsed.tracks) == len(playlist["tracks"])


def test_playlist_metrics_agree_with_the_edge_scores(playlist):
    edges = [t["transition_score"] for t in playlist["tracks"] if t["transition_score"] is not None]
    metrics = playlist["metrics"]
    assert metrics["min_transition"] == pytest.approx(min(edges))
    assert metrics["mean_transition"] == pytest.approx(sum(edges) / len(edges))
    assert metrics["min_transition"] <= metrics["p10_transition"] <= metrics["p90_transition"]
    assert metrics["distinct_artists"] == len({t["artist"] for t in playlist["tracks"]})
    assert playlist["receipt"]["flow"]["worst"] == metrics["min_transition"]


@pytest.mark.parametrize("position", [0, 4])
def test_replacement_refuses_first_and_last_slot(position):
    events = _run_fake([{
        "cmd": "find_replacement_suggestions", "request_id": "r", "position": position,
        "playlist_track_ids": ["a", "b", "c", "d", "e"],
    }])
    done = events[-1]
    assert done["type"] == "done" and done["ok"] is False
    assert "pier" in done["detail"]


def test_replacement_answers_an_interior_slot_with_neighbour_ids():
    events = _run_fake([{
        "cmd": "find_replacement_suggestions", "request_id": "r", "position": 2,
        "playlist_track_ids": ["a", "b", "c", "d", "e"],
    }])
    result = next(e for e in events if e.get("result_type") == "replacement_suggestions")
    assert (result["prev_track_id"], result["current_track_id"], result["next_track_id"]) == ("b", "c", "d")
