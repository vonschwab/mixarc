"""Bounded process-local library snapshots invalidated by SQLite commits."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass
class _Snapshot:
    monitor: sqlite3.Connection
    file_identity: tuple[int, int]
    data_version: int = -1
    tracks: tuple[dict, ...] | None = None


_snapshots: OrderedDict[str, _Snapshot] = OrderedDict()
_lock = threading.RLock()
_MAX_SNAPSHOTS = 2


def clear_library_snapshots() -> None:
    with _lock:
        for snapshot in _snapshots.values():
            snapshot.monitor.close()
        _snapshots.clear()


def get_library_snapshot(db_path: str, load: Callable[[], list[dict]]) -> list[dict]:
    """Return independent dictionaries; never let caller annotations pollute cache.

    A dedicated read-only monitor survives per-request client construction.
    SQLite data_version notices commits from ANY other connection, including
    blacklist/scan edits made by the same client that supplied ``load``.
    """
    path = Path(db_path).resolve()
    key = str(path)
    with _lock:
        try:
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            snapshot = _snapshots.get(key)
            if snapshot is not None and snapshot.file_identity != identity:
                snapshot.monitor.close()
                del _snapshots[key]
                snapshot = None
            if snapshot is None:
                monitor = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
                monitor.execute("PRAGMA query_only=ON")
                snapshot = _Snapshot(monitor=monitor, file_identity=identity)
                _snapshots[key] = snapshot
                while len(_snapshots) > _MAX_SNAPSHOTS:
                    _, old = _snapshots.popitem(last=False)
                    old.monitor.close()
            _snapshots.move_to_end(key)
            version = int(snapshot.monitor.execute("PRAGMA data_version").fetchone()[0])
            if snapshot.tracks is not None and snapshot.data_version == version:
                logger.info("Library snapshot cache hit: tracks=%d", len(snapshot.tracks))
                return [dict(t) for t in snapshot.tracks]
        except (OSError, sqlite3.Error):
            broken = _snapshots.pop(key, None)
            if broken is not None:
                broken.monitor.close()
            logger.debug("Library snapshot monitor unavailable; reading directly", exc_info=True)
            return load()
        tracks = load()
        # A concurrent commit during the query means this snapshot cannot be
        # safely reused. The next request will reload instead of caching it.
        try:
            after = int(snapshot.monitor.execute("PRAGMA data_version").fetchone()[0])
        except sqlite3.Error:
            _snapshots.pop(key, None)
            snapshot.monitor.close()
            logger.debug("Library snapshot monitor failed after read; skipping cache update", exc_info=True)
            return tracks
        if after == version:
            snapshot.tracks = tuple(dict(t) for t in tracks)
            snapshot.data_version = version
        else:
            snapshot.tracks = None
            logger.info("Library changed during snapshot read; skipping cache update")
        return tracks
