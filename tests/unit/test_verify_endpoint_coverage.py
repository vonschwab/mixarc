"""stage_verify checks MuQ intro/outro coverage against the artifact."""
import json
import sqlite3
from argparse import Namespace

import numpy as np

from src.analyze.muq_runner import MODEL_NAME
from src.features.artifacts import load_artifact_bundle

TRACK_IDS = ["t0", "t1", "t2", "t3"]


def _ctx(tmp_path, *, companion_ids=None, seconds=10):
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir()
    whole = np.eye(512, dtype=np.float32)[:4]
    np.savez(
        out_dir / "data_matrices_step1.npz", track_ids=np.array(TRACK_IDS, dtype=object),
        artist_keys=np.array(["a"] * 4), X_sonic=whole, X_sonic_muq=whole, X_sonic_variant="muq",
        muq_model=MODEL_NAME, muq_transform_mean=np.full(512, 0.01, dtype=np.float32),
        X_genre_raw=np.zeros((4, 1), np.float32), X_genre_smoothed=np.zeros((4, 1), np.float32),
        genre_vocab=np.array(["rock"]),
    )
    if companion_ids is not None:
        basis = np.eye(512, dtype=np.float32)
        signature = {"schema": 1, "model": MODEL_NAME, "duration_seconds": seconds, "sample_rate": 24000, "dimensions": 512}
        n = len(companion_ids)
        np.savez(
            out_dir / "data_matrices_step1_muq_endpoints_10s.npz", track_ids=companion_ids,
            intro=basis[10:10 + n], outro=basis[20:20 + n], signature=json.dumps(signature),
        )
    db_path = tmp_path / "metadata.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE tracks (track_id TEXT, file_path TEXT)")
    conn.executemany("INSERT INTO tracks VALUES (?, 'x')", [(t,) for t in TRACK_IDS])
    conn.commit()
    conn.row_factory = sqlite3.Row
    args = Namespace(
        force=False, limit=None, dry_run=False, progress=False, verbose=False,
        progress_interval=15.0, progress_every=500, max_tracks=0, workers="auto",
    )
    load_artifact_bundle.cache_clear()
    return {
        "config_path": str(tmp_path / "config.yaml"), "db_path": str(db_path), "out_dir": out_dir,
        "args": args, "conn": conn, "config_hash": "test", "library_root": str(tmp_path),
        "genres_dirty": False, "sonic_dirty": False, "artifacts_dirty": False, "force_stage": False,
    }


def _verify(ctx):
    from scripts.analyze_library import stage_verify

    try:
        return stage_verify(ctx)
    finally:
        ctx["conn"].close()


def test_verify_fails_when_the_scan_file_cannot_be_used(tmp_path):
    result = _verify(_ctx(tmp_path, companion_ids=TRACK_IDS, seconds=20))
    assert "muq_endpoints_unusable" in result["issues"]


def test_verify_fails_when_most_rows_lack_a_real_intro_and_outro(tmp_path):
    result = _verify(_ctx(tmp_path, companion_ids=TRACK_IDS[:2]))
    assert "muq_endpoints_coverage_low" in result["issues"]


def test_verify_passes_a_fully_scanned_library(tmp_path):
    result = _verify(_ctx(tmp_path, companion_ids=TRACK_IDS))
    assert not [i for i in result["issues"] if i.startswith("muq_endpoints")]


def test_verify_only_warns_when_the_library_was_never_scanned(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        result = _verify(_ctx(tmp_path))
    assert not [i for i in result["issues"] if i.startswith("muq_endpoints")]
    assert "MuQ intro/outro scan" in caplog.text
