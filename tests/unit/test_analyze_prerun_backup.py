"""Analyze Library: verified pre-write backup of metadata.db, and --stages ordering."""
import sqlite3
from pathlib import Path

import pytest

import scripts.analyze_library as analyze
from src import db_backup


def _setup(tmp_path: Path):
    db_path = tmp_path / "metadata.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE tracks (track_id TEXT PRIMARY KEY, file_path TEXT)")
    conn.execute("INSERT INTO tracks VALUES ('t1', 'p1')")
    conn.commit()
    conn.close()
    config = tmp_path / "config.yaml"
    config.write_text(
        "library:\n"
        f"  database_path: {db_path}\n"
        f"  music_directory: {tmp_path / 'music'}\n",
        encoding="utf-8",
    )
    return db_path, config


def _args(config, db_path, tmp_path, stages, *extra):
    return analyze.parse_args(
        ["--config", str(config), "--db-path", str(db_path), "--stages", stages,
         "--out-dir", str(tmp_path / "out"), "--no-preflight",
         "--log-file", str(tmp_path / "analyze.log"), *extra]
    )


def _prerun(tmp_path):
    return sorted(tmp_path.glob("metadata.db.analyze_prerun.*.db"))


def _stub_map(calls, tmp_path, names):
    def make(name):
        def stage(ctx):
            calls.append((name, [p.name for p in _prerun(tmp_path)]))
            return {"skipped": True}
        return stage
    return {n: make(n) for n in names}


def test_backup_is_taken_before_the_first_writing_stage_and_in_canonical_order(tmp_path, monkeypatch):
    db_path, config = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(analyze, "STAGE_FUNCS", _stub_map(calls, tmp_path, ["scan", "publish", "verify"]))
    # typed out of order on purpose
    rc = analyze.run_pipeline(_args(config, db_path, tmp_path, "verify,publish,scan"), console_logging=False)
    assert rc == 0
    assert [name for name, _ in calls] == ["scan", "publish", "verify"]
    assert all(len(backups) == 1 for _, backups in calls), "backup must exist before scan runs, and only one"
    assert len(_prerun(tmp_path)) == 1


def test_failed_backup_stops_the_run_before_any_stage_writes(tmp_path, monkeypatch):
    db_path, config = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(analyze, "STAGE_FUNCS", _stub_map(calls, tmp_path, ["scan"]))
    monkeypatch.setattr(db_backup, "check_integrity", lambda p: (False, "index mismatch"))
    with pytest.raises(RuntimeError, match="stopped before writing metadata.db"):
        analyze.run_pipeline(_args(config, db_path, tmp_path, "scan"), console_logging=False)
    assert calls == []


def test_dry_run_and_non_writing_stages_take_no_backup(tmp_path, monkeypatch):
    db_path, config = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(
        analyze, "STAGE_FUNCS", _stub_map(calls, tmp_path, ["scan", "genre-sim", "verify"])
    )
    assert analyze.run_pipeline(_args(config, db_path, tmp_path, "scan", "--dry-run"), console_logging=False) == 0
    assert calls == [] and _prerun(tmp_path) == []
    assert analyze.run_pipeline(_args(config, db_path, tmp_path, "genre-sim,verify"), console_logging=False) == 0
    assert [n for n, _ in calls] == ["genre-sim", "verify"]
    assert _prerun(tmp_path) == []


def test_keeps_newest_three_and_leaves_hand_made_backups_alone(tmp_path, monkeypatch):
    db_path, config = _setup(tmp_path)
    hand_made = tmp_path / "metadata.db.bak.20260714_205749"
    hand_made.write_bytes(b"irreplaceable")
    monkeypatch.setattr(analyze, "STAGE_FUNCS", _stub_map([], tmp_path, ["scan"]))
    stamps = iter(f"2026121{d}_101010" for d in range(1, 6))

    class _Now:
        @staticmethod
        def now(*_a, **_k):
            from datetime import datetime
            return datetime.strptime(next(stamps), "%Y%m%d_%H%M%S")

    monkeypatch.setattr(db_backup, "datetime", _Now)
    for _ in range(5):
        analyze.run_pipeline(_args(config, db_path, tmp_path, "scan", "--force"), console_logging=False)
    names = [p.name for p in _prerun(tmp_path)]
    assert names == [f"metadata.db.analyze_prerun.2026121{d}_101010.db" for d in (3, 4, 5)]
    assert hand_made.read_bytes() == b"irreplaceable"
    assert db_path.exists()


def test_stage_normalization_and_help_text():
    assert analyze._normalize_stages("verify, scan,genres,scan") == ["scan", "genres", "verify"]
    assert analyze._normalize_stages("enrich,mbid,publish,apply,scan") == [
        "scan", "mbid", "apply", "enrich", "publish",
    ]
    with pytest.raises(ValueError, match="Unknown stage: nope"):
        analyze._normalize_stages("scan,nope")
    # every runnable stage has a place in the canonical order
    assert set(analyze.STAGE_FUNCS) == set(analyze.STAGE_RUN_ORDER)

    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf), pytest.raises(SystemExit):
        analyze.parse_args(["--help"])
    text = " ".join(buf.getvalue().split())
    assert f"all {len(analyze.STAGE_ORDER_DEFAULT)}" in text
    assert ",".join(analyze.STAGE_ORDER_DEFAULT) in text.replace(" ", "")
