"""The worker stamps energy and the seed flag on every track it returns."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.playlist_gui import worker as worker_module

LIBRARY = [("a", "Artist A", "Song A"), ("b", "Artist B", "Song B"), ("c", "Artist C", "Song C")]
ROWS = {k: {"rating_key": k, "artist": ar, "title": t, "album": "Album", "duration": 200_000}
        for k, ar, t in LIBRARY}


class _Stub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


def _sidecar(tmp_path) -> str:
    art = tmp_path / "art" / "data_matrices_step1.npz"
    (art.parent / "energy").mkdir(parents=True)
    np.savez(art.parent / "energy" / "energy_sidecar.npz",
             track_ids=np.array(["a", "b", "c", "d"], dtype=object),
             arousal_p50=np.array([1.0, 2.0, 3.0, 4.0], dtype=float))
    return str(art)


@pytest.fixture
def generate(tmp_path, monkeypatch, capsys):
    library_db = tmp_path / "metadata.db"
    with closing(sqlite3.connect(library_db)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT)")
        db.executemany("INSERT INTO tracks VALUES (?, ?, ?)", [(k, t, ar) for k, ar, t in LIBRARY])

    class _Library(_Stub):
        db_path = str(library_db)

    report: dict[str, Any] = {}

    class _Generator:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.radio_excluded_track_ids = frozenset()

        def create_playlist_from_seed_tracks(self, seed_tracks, **kwargs: Any):
            return {"title": "Mapped", "tracks": [dict(ROWS[k]) for k in ("a", "b", "c")],
                    "ds_report": dict(report)}

    monkeypatch.setattr("src.local_library_client.LocalLibraryClient", _Library)
    monkeypatch.setattr("src.track_matcher.TrackMatcher", _Stub)
    monkeypatch.setattr("src.metadata_client.MetadataClient", _Stub)
    monkeypatch.setattr("src.playlist_generator.PlaylistGenerator", _Generator)
    monkeypatch.setattr(worker_module, "_resolve_display_genres", lambda *a, **k: [])
    monkeypatch.setattr(worker_module, "_build_seed_similarity_components", lambda **k: {})
    monkeypatch.setattr(worker_module, "_populate_last_generation_cache", lambda **k: None)

    config = tmp_path / "config.yaml"
    config.write_text(
        f"library:\n  database_path: {library_db.as_posix()}\n"
        "playlists:\n  recently_played_filter:\n    enabled: false\n    lookback_days: 60\n"
        "logging:\n  playlist_logs:\n    enabled: false\n", encoding="utf-8")

    def run(ds_report: dict[str, Any]) -> dict[str, Any]:
        report.clear()
        report.update(ds_report)
        capsys.readouterr()
        worker_module.handle_generate_playlist({
            "base_config_path": str(config), "overrides": {},
            "args": {"mode": "seeds", "seed_tracks": ["Artist A - Song A"], "seed_track_ids": ["a"], "tracks": 3},
        })
        events = []
        for line in capsys.readouterr().out.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        result = next((e for e in events if e.get("type") == "result"), {})
        return {
            "playlist": result.get("playlist") or result.get("data", {}).get("playlist") or {},
            "done": next(e for e in events if e.get("type") == "done"),
        }

    return run


def test_every_track_carries_energy_and_the_seed_flag(generate, tmp_path):
    out = generate({"pier_seed_ids": ["a", "c"], "artifact_path": _sidecar(tmp_path)})
    assert out["done"]["ok"]
    tracks = out["playlist"]["tracks"]
    assert [t["is_seed"] for t in tracks] == [True, False, True]
    assert all(isinstance(t["energy"], float) for t in tracks)


def test_a_report_without_pier_seed_ids_leaves_seeds_unknown(generate, tmp_path):
    out = generate({"artifact_path": _sidecar(tmp_path)})
    assert out["done"]["ok"]
    tracks = out["playlist"]["tracks"]
    assert [t["is_seed"] for t in tracks] == [None, None, None]
    assert all(isinstance(t["energy"], float) for t in tracks)


def test_a_replacement_candidate_gets_energy_through_the_real_enrichment(tmp_path, monkeypatch):
    db_path = tmp_path / "metadata.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT, album TEXT, duration_ms INTEGER, file_path TEXT)")
        db.execute("INSERT INTO tracks VALUES ('b', 'Song B', 'Artist B', 'Album', 1000, '/b.flac')")
    cache = SimpleNamespace(db_path=str(db_path), artifact_path=_sidecar(tmp_path), artifact_bundle=None)
    monkeypatch.setattr(worker_module, "_top_genres_for_index", lambda *a, **k: [])
    out = worker_module._enrich_replacement_candidates(
        [{"track_id": "b", "index": 0}, {"track_id": "zz", "index": 1}], cache)
    assert isinstance(out[0]["energy"], float)
    assert out[1]["energy"] is None
