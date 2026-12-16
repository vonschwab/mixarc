"""rotating_backup: verified pre-write backups that keep only the newest N of their own kind."""
import sqlite3
from datetime import datetime

import pytest

from src import db_backup
from src.db_backup import DatabaseBackupError, rotating_backup


def _make_db(path, rows: int = 3) -> None:
    con = sqlite3.connect(str(path))
    try:
        con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        con.executemany("INSERT INTO t (v) VALUES (?)", [(f"r{i}",) for i in range(rows)])
        con.commit()
    finally:
        con.close()


def _at(minute: int) -> datetime:
    return datetime(2026, 12, 15, 10, minute, 0)


def test_creates_distinctly_named_verified_copy(tmp_path):
    src = tmp_path / "metadata.db"
    _make_db(src)
    res = rotating_backup(src, tag="analyze_prerun", now=_at(1))
    assert res.integrity_ok is True
    assert res.dest.name == "metadata.db.analyze_prerun.20261215_100100.db"
    con = sqlite3.connect(f"file:{res.dest}?mode=ro", uri=True)
    try:
        assert con.execute("SELECT count(*) FROM t").fetchone()[0] == 3
    finally:
        con.close()
    assert not list(tmp_path.glob("*.partial"))


def test_keeps_newest_three_and_never_touches_other_files(tmp_path):
    src = tmp_path / "metadata.db"
    _make_db(src)
    # Files that must survive every prune.
    others = [
        tmp_path / "metadata.db.bak.20260714_205749",
        tmp_path / "metadata.db.bak.20260710_231544_CLEAN",
        tmp_path / "metadata.db.bak.20260710_231544_CLEAN-wal",
        tmp_path / "metadata.db.analyze_prerun.20260101_000000.db.notclean",
        tmp_path / "other.db.analyze_prerun.20260101_000000.db",
        tmp_path / "metadata.db.analyze_prerun.notastamp.db",
        tmp_path / "notes.txt",
    ]
    for p in others:
        p.write_bytes(b"keep me")
    for minute in range(1, 6):
        rotating_backup(src, tag="analyze_prerun", keep=3, now=_at(minute))

    ours = sorted(p.name for p in tmp_path.glob("metadata.db.analyze_prerun.2*.db"))
    assert ours == [
        "metadata.db.analyze_prerun.20261215_100300.db",
        "metadata.db.analyze_prerun.20261215_100400.db",
        "metadata.db.analyze_prerun.20261215_100500.db",
    ]
    assert src.exists()
    for p in others:
        assert p.read_bytes() == b"keep me", p.name


def test_tag_cannot_alias_existing_backups(tmp_path):
    src = tmp_path / "metadata.db"
    _make_db(src)
    for bad in ("bak", "BAK", "a.b", "", "x/y"):
        with pytest.raises(ValueError):
            rotating_backup(src, tag=bad)


def test_not_clean_source_raises_and_does_not_prune(tmp_path, monkeypatch):
    src = tmp_path / "metadata.db"
    _make_db(src)
    rotating_backup(src, tag="t", keep=1, now=_at(1))
    monkeypatch.setattr(
        db_backup, "check_integrity", lambda p: (False, "row 1 missing from index idx_x")
    )
    with pytest.raises(DatabaseBackupError, match="integrity_check"):
        rotating_backup(src, tag="t", keep=1, now=_at(2))
    # the earlier verified backup is still there; the bad snapshot is kept aside, not pruned.
    assert (tmp_path / "metadata.db.t.20261215_100100.db").exists()
    assert (tmp_path / "metadata.db.t.20261215_100200.db.notclean").exists()
    assert not (tmp_path / "metadata.db.t.20261215_100200.db").exists()
    assert not list(tmp_path.glob("*.partial"))


def test_backup_failure_raises_and_leaves_no_partial(tmp_path):
    missing = tmp_path / "nope.db"
    with pytest.raises(DatabaseBackupError, match="failed"):
        rotating_backup(missing, tag="t", now=_at(1))
    assert not list(tmp_path.glob("nope.db.*"))


def test_two_backups_in_the_same_second_do_not_collide(tmp_path):
    src = tmp_path / "metadata.db"
    _make_db(src)
    first = rotating_backup(src, tag="t", now=_at(1))
    second = rotating_backup(src, tag="t", now=_at(1))
    assert first.dest != second.dest
    assert first.dest.exists() and second.dest.exists()


def _make_wal_db(path) -> None:
    con = sqlite3.connect(str(path))
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        con.execute("INSERT INTO t (v) VALUES ('a')")
        con.commit()
    finally:
        con.close()


def test_wal_source_leaves_no_sidecar_files(tmp_path):
    src = tmp_path / "metadata.db"
    _make_wal_db(src)
    # Keep a reader open so the source's own -wal/-shm remain; only partial sidecars matter.
    rotating_backup(src, tag="t", now=_at(1))
    assert not [p.name for p in tmp_path.iterdir() if ".partial" in p.name]


def test_failure_removes_partial_sidecars(tmp_path, monkeypatch):
    src = tmp_path / "metadata.db"
    _make_db(src)

    def boom(s, d, verify=True):
        d = type(d)(d)
        d.write_bytes(b"x")
        (d.parent / (d.name + "-wal")).write_bytes(b"x")
        (d.parent / (d.name + "-shm")).write_bytes(b"x")
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db_backup, "backup_database", boom)
    with pytest.raises(DatabaseBackupError):
        rotating_backup(src, tag="t", now=_at(1))
    assert not [p.name for p in tmp_path.iterdir() if ".partial" in p.name]


def _age(path, seconds: float) -> None:
    import os
    import time

    t = time.time() - seconds
    os.utime(path, (t, t))


def test_stale_partials_of_this_name_and_tag_are_removed_fresh_ones_kept(tmp_path):
    src = tmp_path / "metadata.db"
    _make_db(src)
    stale = tmp_path / "metadata.db.t.20261201_000000.db.partial"
    stale_wal = tmp_path / "metadata.db.t.20261201_000000.db.partial-wal"
    stale_shm = tmp_path / "metadata.db.t.20261201_000000.db.partial-shm"
    fresh = tmp_path / "metadata.db.t.20261215_095959.db.partial"
    other_tag = tmp_path / "metadata.db.u.20261201_000000.db.partial"
    other_db = tmp_path / "other.db.t.20261201_000000.db.partial"
    odd = tmp_path / "metadata.db.t.notastamp.db.partial"
    for p in (stale, stale_wal, stale_shm, fresh, other_tag, other_db, odd):
        p.write_bytes(b"x")
    for p in (stale, stale_wal, stale_shm, other_tag, other_db, odd):
        _age(p, 3 * 24 * 3600)
    rotating_backup(src, tag="t", now=_at(1))
    assert not stale.exists() and not stale_wal.exists() and not stale_shm.exists()
    assert fresh.exists()  # could be another run writing right now
    assert other_tag.exists() and other_db.exists() and odd.exists()


def test_prune_failure_is_a_warning_not_an_error(tmp_path, monkeypatch, caplog):
    import logging
    from pathlib import Path

    src = tmp_path / "metadata.db"
    _make_db(src)
    rotating_backup(src, tag="t", keep=1, now=_at(1))
    real_unlink = Path.unlink

    def deny(self, *a, **k):
        if self.name == "metadata.db.t.20261215_100100.db":
            raise PermissionError("in use")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", deny)
    with caplog.at_level(logging.WARNING, logger="src.db_backup"):
        res = rotating_backup(src, tag="t", keep=1, now=_at(2))
    assert res.integrity_ok is True and res.dest.exists()
    assert any(
        r.levelno == logging.WARNING and "20261215_100100" in r.getMessage()
        for r in caplog.records
    )
