"""CheckResult library: pure check functions return structured results."""
import sqlite3

from src.mixarc.paths import MixarcHome
from src.setup.result import CheckResult
from src.setup.checks import (
    check_python_version, check_config_file, check_database, run_all_checks,
    check_satellite_data_paths,
)


def _home(tmp_path, source="platformdirs"):
    return MixarcHome(config_path=tmp_path / "config.yaml", anchor_dir=tmp_path, source=source)


def test_python_version_passes_on_current_interpreter():
    r = check_python_version()
    assert isinstance(r, CheckResult)
    assert r.id == "python_version"
    assert r.status == "pass"  # test runs on 3.11+


def test_config_file_fails_when_absent(tmp_path):
    r = check_config_file(_home(tmp_path))
    assert r.id == "config_file" and r.status == "fail"
    assert r.fix_hint is not None


def test_config_file_passes_when_present(tmp_path):
    (tmp_path / "config.yaml").write_text("library: {}\n", encoding="utf-8")
    assert check_config_file(_home(tmp_path)).status == "pass"


def test_database_warns_when_absent(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "library:\n  database_path: data/metadata.db\n", encoding="utf-8")
    r = check_database(_home(tmp_path))
    assert r.id == "database" and r.status == "warn"


def test_database_passes_with_tracks(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "library:\n  database_path: data/metadata.db\n", encoding="utf-8")
    dbdir = tmp_path / "data"
    dbdir.mkdir()
    conn = sqlite3.connect(dbdir / "metadata.db")
    conn.execute("CREATE TABLE tracks (track_id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO tracks VALUES ('t1')")
    conn.commit()
    conn.close()
    assert check_database(_home(tmp_path)).status == "pass"


def test_satellite_check_noops_for_platformdirs(tmp_path):
    r = check_satellite_data_paths(_home(tmp_path, source="platformdirs"))
    assert r.status == "pass"


def test_run_all_checks_returns_ordered_list(tmp_path):
    results = run_all_checks(_home(tmp_path))
    assert all(isinstance(r, CheckResult) for r in results)
    ids = [r.id for r in results]
    assert ids[0] == "python_version"
    assert "config_file" in ids and "database" in ids


def test_database_degrades_gracefully_on_malformed_config(tmp_path):
    # A YAML syntax error (unclosed flow sequence) must not crash the check
    # -- doctor.py tolerates a bad config.yaml (except Exception: pass) and
    # this extraction must match, never raise out of check_database.
    (tmp_path / "config.yaml").write_text("library: [unclosed\n", encoding="utf-8")
    r = check_database(_home(tmp_path))
    assert isinstance(r, CheckResult)
    assert r.id == "database"
    assert r.status in ("pass", "warn", "fail")


def test_run_all_checks_does_not_raise_on_malformed_config(tmp_path):
    (tmp_path / "config.yaml").write_text("library: [unclosed\n", encoding="utf-8")
    results = run_all_checks(_home(tmp_path))
    assert isinstance(results, list)
    assert all(isinstance(r, CheckResult) for r in results)


def _muq_artifact_home(tmp_path, with_companion):
    import json

    import numpy as np

    from src.analyze.muq_runner import MODEL_NAME
    from src.features.artifacts import load_artifact_bundle

    out = tmp_path / "data" / "artifacts" / "beat3tower_32k"
    out.mkdir(parents=True)
    artifact = out / "data_matrices_step1.npz"
    ids = [f"t{i}" for i in range(4)]
    whole = np.eye(512, dtype=np.float32)[:4]
    np.savez(
        artifact, track_ids=ids, artist_keys=ids, X_sonic_muq=whole, X_sonic_variant="muq",
        muq_model=MODEL_NAME, muq_transform_mean=np.full(512, 0.01, dtype=np.float32),
        X_genre_raw=np.ones((4, 1)), X_genre_smoothed=np.ones((4, 1)), genre_vocab=["jazz"],
    )
    if with_companion:
        basis = np.eye(512, dtype=np.float32)
        signature = {"schema": 1, "model": MODEL_NAME, "duration_seconds": 10, "sample_rate": 24000, "dimensions": 512}
        np.savez(
            out / "data_matrices_step1_muq_endpoints_10s.npz", track_ids=ids[:2],
            intro=basis[[10, 11]], outro=basis[[12, 13]], signature=json.dumps(signature),
        )
    load_artifact_bundle.cache_clear()
    return _home(tmp_path)


def test_muq_endpoint_check_warns_when_the_library_was_never_scanned(tmp_path):
    from src.setup.checks import check_muq_endpoints

    r = check_muq_endpoints(_muq_artifact_home(tmp_path, with_companion=False))
    assert (r.id, r.status) == ("muq_endpoints", "warn")
    assert "Analyze Library" in r.summary


def test_muq_endpoint_check_fails_when_most_rows_lack_an_intro_and_outro(tmp_path):
    from src.setup.checks import check_muq_endpoints

    r = check_muq_endpoints(_muq_artifact_home(tmp_path, with_companion=True))
    assert r.status == "fail"
    assert "2/4 tracks" in r.summary
    assert r.fix_hint


def test_muq_endpoint_check_skips_when_there_is_no_artifact(tmp_path):
    from src.setup.checks import check_muq_endpoints

    assert check_muq_endpoints(_home(tmp_path)).status == "pass"
