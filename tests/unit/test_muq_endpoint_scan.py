import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from src.analyze import muq_endpoint_scan as scanner
from tools.scan_muq_endpoints import write_pair_scores


def test_restart_reuses_unchanged_source_and_requeues_changed_source(tmp_path):
    media = tmp_path / "source.bin"
    media.write_bytes(b"first")
    t = "track"
    catalog = {t: str(media)}
    vectors = np.eye(scanner.DIMENSIONS, dtype=np.float32)[:2]

    with closing(sqlite3.connect(tmp_path / "endpoints.sqlite3")) as conn:
        scanner.setup_database(conn, {"model": "fixture-v1"})
        done, todo = scanner.plan_scan(conn, catalog)
        assert not done and set(todo) == {t}
        scanner.save_success(conn, t, catalog[t], todo[t], vectors)
        conn.commit()

        assert scanner.plan_scan(conn, catalog) == ({t}, {})
        media.write_bytes(b"version two")
        done, todo = scanner.plan_scan(conn, catalog)
        assert not done and set(todo) == {t}
        assert todo[t][0] == len(b"version two")
        with pytest.raises(RuntimeError, match="different model revision"):
            scanner.setup_database(conn, {"model": "fixture-v2"})


def test_export_and_score_use_outro_to_intro_order(tmp_path):
    first = np.zeros(scanner.DIMENSIONS, dtype=np.float32)
    second = np.zeros_like(first)
    first[0] = second[1] = 1.0
    signature = {"model": "fixture"}
    with closing(sqlite3.connect(tmp_path / "endpoints.sqlite3")) as conn:
        scanner.setup_database(conn, signature)
        scanner.save_success(conn, "a", "source-a", (1, 1), np.stack((first, second)))
        scanner.save_success(conn, "b", "source-b", (1, 1), np.stack((second, second)))
        scanner.save_success(conn, "removed", "old-path", (1, 1), np.stack((first, first)))
        scanned = {"a", "b"}
        scanner.export_vectors(conn, tmp_path / "export.npz", scanned, signature)
        write_pair_scores(conn, tmp_path / "scores.json", [
            {"from_track_id": "a", "to_track_id": "b"},
            {"from_track_id": "b", "to_track_id": "a"},
            {"from_track_id": "a", "to_track_id": "removed"},
        ], scanned)

    with np.load(tmp_path / "export.npz") as data:
        assert data["track_ids"].tolist() == ["a", "b"]
        np.testing.assert_array_equal(data["intro"], np.stack((first, second)))
        np.testing.assert_array_equal(data["outro"], np.stack((second, second)))
        assert json.loads(data["signature"].item()) == signature
    report = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert report["planned_pairs"] == 3 and report["scored_pairs"] == 2
    assert [r["outro_to_intro_cosine"] for r in report["pairs"]] == [1.0, 0.0]


def test_cancelled_scan_commits_completed_pairs_before_retry(tmp_path, monkeypatch):
    class WorkerCancelled(Exception):
        pass

    catalog = {}
    for track in ("a", "b"):
        path = tmp_path / f"{track}.flac"
        path.write_bytes(b"fixture audio")
        catalog[track] = str(path)
    output = tmp_path / "checkpoint"
    companion = tmp_path / "endpoint-companion.npz"
    vectors = np.eye(scanner.DIMENSIONS, dtype=np.float32)[:2]
    embedded = []

    def embed(path):
        embedded.append(path)
        return vectors

    def cancel_after_first():
        if embedded:
            raise WorkerCancelled

    monkeypatch.setattr(scanner, "build_muq_endpoint_embedder", lambda *a, **kw: embed)
    monkeypatch.setattr(scanner, "model_signature", lambda: {"model": "fixture"})
    with pytest.raises(WorkerCancelled):
        scanner.scan_catalog(catalog, output, companion=companion, cancellation_check=cancel_after_first)
    assert not companion.exists()
    assert json.loads((output / "status.json").read_text(encoding="utf-8"))["state"] == "interrupted"

    result = scanner.scan_catalog(catalog, output, companion=companion)
    assert result == {"cached": 1, "scanned": 1, "ok": 1, "failed": 0, "remaining": 0, "published": True}
    assert embedded == list(catalog.values())
