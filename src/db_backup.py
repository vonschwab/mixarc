"""Safe, atomic SQLite backups + integrity verification.

Why this module exists (2026-07 incident): the pre-write ``metadata.db`` backup was a raw
``shutil.copy2`` of an *open* database. Copying an open SQLite file can capture a torn WAL
state, producing a snapshot whose table and indexes disagree. That is the root cause of the
``idx_tracks_file_path`` corruption that was found propagated into *every* retained ``.bak``
(the torn copy became the working DB, and each subsequent file-copy carried it forward),
undetected for over a month because backups were never verified.

Prevention, two prongs:

* **Atomic copy** — :func:`backup_database` uses SQLite's online-backup API
  (``sqlite3.Connection.backup``), which reads a transactionally consistent snapshot even
  while another connection is writing. It cannot produce a torn copy.
* **Detection** — it then runs ``PRAGMA integrity_check`` on the copy. Because the snapshot
  is consistent, a *not-clean* result means the **source** is corrupt. Since a backup is
  taken before every write, this surfaces corruption within one write cycle instead of
  silently propagating it. A not-clean result is logged loudly (never silently swallowed).
"""
from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

_PathLike = Union[str, Path]


@dataclass(frozen=True)
class BackupResult:
    """Outcome of :func:`backup_database`.

    ``integrity_ok`` is ``True``/``False`` when the copy was verified, or ``None`` when
    verification was skipped. ``integrity_detail`` is ``"ok"``, ``"not-verified"``, or the
    joined ``integrity_check`` messages.
    """

    dest: Path
    integrity_ok: Optional[bool]
    integrity_detail: str


_SQLITE_DEFAULT_INTEGRITY_LIMIT = 100
# Far above any realistic count of benign "never used" messages, so real errors are not
# crowded out of the result.
_INTEGRITY_LIMIT = 100_000


def _classify_integrity(
    rows: list[str], limit: int = _SQLITE_DEFAULT_INTEGRITY_LIMIT
) -> tuple[bool, str]:
    """Classify ``PRAGMA integrity_check`` output as clean-enough or not.

    Clean: ``["ok"]``, or output whose only complaints are benign ``"Page N: never used"``
    orphan pages (wasted free space, not data loss). Not clean: any index-vs-table or other
    structural error, and any result that reached ``limit`` messages (SQLite stops there, so
    real errors may be hidden behind the benign ones). Returns ``(clean, detail)``.
    """
    if rows == ["ok"]:
        return True, "ok"
    if len(rows) >= limit:
        return False, (
            f"integrity_check output truncated at {limit} messages; "
            + "; ".join(rows[:5])
        )
    serious = [
        r for r in rows
        if "never used" not in r and r not in ("ok", "*** in database main ***")
    ]
    detail = "; ".join((serious + rows)[:10])
    return (len(serious) == 0), detail


def check_integrity(db_path: _PathLike) -> tuple[bool, str]:
    """Run ``PRAGMA integrity_check`` read-only on ``db_path``.

    Returns ``(clean, detail)`` per :func:`_classify_integrity`. Read-only: opens the DB
    with ``mode=ro`` and never writes.
    """
    con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    try:
        rows = [
            r[0]
            for r in con.execute(f"PRAGMA integrity_check({_INTEGRITY_LIMIT})").fetchall()
        ]
    finally:
        con.close()
    return _classify_integrity(rows, _INTEGRITY_LIMIT)


def backup_database(src: _PathLike, dest: _PathLike, *, verify: bool = True) -> BackupResult:
    """Atomically back up SQLite database ``src`` to ``dest`` via the online-backup API.

    Unlike a file copy, this reads a transactionally consistent snapshot and cannot capture
    a torn WAL state. The source is opened read-only; only ``dest`` is written. When
    ``verify`` is true, the copy is integrity-checked and a not-clean result (which implies a
    corrupt *source*) is logged as a warning — never swallowed.
    """
    src, dest = Path(src), Path(dest)
    scon = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    dcon = sqlite3.connect(str(dest))
    try:
        with dcon:
            scon.backup(dcon)
    finally:
        dcon.close()
        scon.close()

    if not verify:
        return BackupResult(dest=dest, integrity_ok=None, integrity_detail="not-verified")

    ok, detail = check_integrity(dest)
    if not ok:
        logger.warning(
            "DB backup of %s is NOT CLEAN — the source database is likely corrupt (%s). "
            "This backup is not a trustworthy rollback point; run REINDEX/repair on the source.",
            src.name, detail,
        )
    return BackupResult(dest=dest, integrity_ok=ok, integrity_detail=detail)


class DatabaseBackupError(RuntimeError):
    """A required pre-write backup could not be made or did not verify clean."""


_TAG_RE = re.compile(r"[A-Za-z0-9_-]+")
_STAMP_FORMAT = "%Y%m%d_%H%M%S"


def _rotating_name_pattern(src_name: str, tag: str) -> "re.Pattern[str]":
    return re.compile(
        re.escape(src_name) + r"\." + re.escape(tag) + r"\.(\d{8}_\d{6})\.db"
    )


_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
# A backup that has not been touched for this long was abandoned by a killed run; a live one
# is rewritten continuously while it is being copied.
_STALE_PARTIAL_SECONDS = 6 * 3600


def _remove_partial_sidecars(partial: Path) -> None:
    for suffix in _SIDECAR_SUFFIXES:
        try:
            partial.with_name(partial.name + suffix).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not remove %s%s: %s", partial.name, suffix, exc)


def _remove_stale_partials(src: Path, tag: str) -> None:
    """Delete abandoned ``<name>.<tag>.<stamp>.db.partial`` files (and their WAL sidecars).

    Matches the same strict pattern as pruning and only files not modified for
    ``_STALE_PARTIAL_SECONDS``, so a partial another run is writing right now is never touched.
    """
    pattern = re.compile(
        _rotating_name_pattern(src.name, tag).pattern
        + r"\.partial(?:-wal|-shm|-journal)?"
    )
    cutoff = time.time() - _STALE_PARTIAL_SECONDS
    for entry in src.parent.iterdir():
        if not pattern.fullmatch(entry.name) or entry.is_symlink() or not entry.is_file():
            continue
        try:
            if entry.stat().st_mtime > cutoff:
                continue
            entry.unlink()
            logger.info("Removed abandoned partial backup %s", entry.name)
        except OSError as exc:
            logger.warning("Could not remove abandoned partial backup %s: %s", entry.name, exc)


def rotating_backup(
    src: _PathLike,
    *,
    tag: str,
    keep: int = 3,
    now: Optional[datetime] = None,
) -> BackupResult:
    """Back up ``src`` beside itself as ``<name>.<tag>.<YYYYmmdd_HHMMSS>.db``, keeping the newest ``keep``.

    The copy is atomic (:func:`backup_database`) and integrity-checked before it is given its
    final name; a failed or not-clean copy raises :class:`DatabaseBackupError`, a not-clean one
    being kept under a ``.notclean`` suffix for inspection. Only after the new backup verified
    clean are older backups pruned, and pruning matches the exact
    ``<name>.<tag>.<stamp>.db`` pattern only, so ``src`` itself and any other file (including
    hand-made ``<name>.bak.*`` copies) can never be selected.
    """
    if not _TAG_RE.fullmatch(tag) or tag.lower() == "bak":
        raise ValueError(f"invalid backup tag: {tag!r}")
    if keep < 1:
        raise ValueError("keep must be >= 1")
    src = Path(src)
    _remove_stale_partials(src, tag)
    moment = now or datetime.now()
    for _ in range(60):
        # Stamps have one-second resolution; a run started within the same second as an
        # earlier backup takes the next free second instead of overwriting it.
        final = src.with_name(f"{src.name}.{tag}.{moment.strftime(_STAMP_FORMAT)}.db")
        partial = final.with_name(final.name + ".partial")
        if not (final.exists() or partial.exists()):
            break
        moment += timedelta(seconds=1)
    else:
        raise DatabaseBackupError(f"no free backup name near {final}")

    try:
        result = backup_database(src, partial, verify=True)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        _remove_partial_sidecars(partial)
        raise DatabaseBackupError(f"backup of {src.name} failed: {exc}") from exc
    if not result.integrity_ok:
        notclean = final.with_name(final.name + ".notclean")
        os.replace(partial, notclean)
        _remove_partial_sidecars(partial)
        raise DatabaseBackupError(
            f"{src.name} failed integrity_check ({result.integrity_detail}); "
            f"the snapshot was kept at {notclean} and nothing was written"
        )
    os.replace(partial, final)
    _remove_partial_sidecars(partial)
    _prune_rotating(src, tag=tag, keep=keep, newest=final)
    return BackupResult(dest=final, integrity_ok=True, integrity_detail=result.integrity_detail)


def _prune_rotating(src: Path, *, tag: str, keep: int, newest: Path) -> list[Path]:
    pattern = _rotating_name_pattern(src.name, tag)
    found: list[tuple[str, Path]] = []
    for entry in src.parent.iterdir():
        m = pattern.fullmatch(entry.name)
        if m and entry != src and entry.is_file() and not entry.is_symlink():
            found.append((m.group(1), entry))
    found.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    keepers = {newest}
    for _, path in found:
        if len(keepers) >= keep:
            break
        keepers.add(path)
    removed = []
    for _, path in found:
        if path not in keepers:
            try:
                path.unlink()
            except OSError as exc:
                logger.warning("Could not prune old %s backup %s: %s", tag, path.name, exc)
                continue
            removed.append(path)
            logger.info("Pruned old %s backup %s", tag, path.name)
    return removed
