"""Saved playlists and replacement memory: ``data/saved_playlists.db``.

Owned by the web server. A finished generation is stored automatically; the
browser PUTs the displayed (edited) playlist back after each replacement. The
``replacements`` table holds the NET change per position (original track vs the
current one) and outlives its playlist: generation reads it read-only to lean
away from tracks the listener replaced out.

Spec: docs/superpowers/specs/2026-12-16-saved-playlists-replacement-memory-design.md
(Part B). The table layout is a contract with the reader; don't rename columns.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Optional, TypeVar

from pydantic import field_validator, model_validator

from .schemas import MetricsOut, PlaylistOut, PlaylistSummary

logger = logging.getLogger(__name__)

# Newest unedited playlists kept; edited ones are never pruned automatically.
RETENTION_UNEDITED = 200

# The browser's JSON is untrusted: bound what we will parse, validate and persist.
MAX_PUT_BYTES = 1024 * 1024
MAX_TRACKS = 1000
MAX_FIELD_CHARS = 2048
MAX_GENRES_PER_TRACK = 64
MAX_LIST_ITEMS = 200

_T = TypeVar("_T")

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS playlists (
        job_id TEXT PRIMARY KEY, created_at REAL, updated_at REAL, request_json TEXT,
        original_json TEXT, current_json TEXT, edited INTEGER NOT NULL DEFAULT 0)""",
    """CREATE TABLE IF NOT EXISTS replacements (
        job_id TEXT, position INTEGER, at REAL,
        old_track_id TEXT, old_artist TEXT, old_title TEXT,
        new_track_id TEXT, new_artist TEXT, new_title TEXT,
        prev_track_id TEXT, next_track_id TEXT,
        old_in REAL, old_out REAL, new_in REAL, new_out REAL,
        seed_track_ids TEXT, steering_tags TEXT, radio_channel_id TEXT,
        PRIMARY KEY (job_id, position))""",
    "CREATE INDEX IF NOT EXISTS replacements_old_track ON replacements(old_track_id)",
)

_REPLACEMENT_COLUMNS = (
    "job_id", "position", "at", "old_track_id", "old_artist", "old_title", "new_track_id",
    "new_artist", "new_title", "prev_track_id", "next_track_id", "old_in", "old_out", "new_in",
    "new_out", "seed_track_ids", "steering_tags", "radio_channel_id",
)


class PlaylistRejected(ValueError):
    """The displayed playlist does not fit the generation it claims to be an edit of."""


class PlaylistPut(PlaylistOut):
    """Body of ``PUT /api/jobs/{id}/playlist``: PlaylistOut, with size caps."""

    @field_validator("tracks")
    @classmethod
    def _cap_tracks(cls, tracks: list) -> list:
        if len(tracks) > MAX_TRACKS:
            raise ValueError(f"at most {MAX_TRACKS} tracks")
        return tracks

    @field_validator("relaxations", "warnings")
    @classmethod
    def _cap_lists(cls, items: list) -> list:
        if len(items) > MAX_LIST_ITEMS:
            raise ValueError(f"at most {MAX_LIST_ITEMS} entries")
        return items

    @model_validator(mode="after")
    def _cap_sizes(self) -> "PlaylistPut":
        if len(self.name) > MAX_FIELD_CHARS:
            raise ValueError("playlist name is too long")
        for track in self.tracks:
            strings = [track.rating_key, track.artist, track.artist_key, track.title, track.album,
                       track.file_path, *track.genres]
            if any(s is not None and len(s) > MAX_FIELD_CHARS for s in strings):
                raise ValueError("a track field is too long")
            if len(track.genres) > MAX_GENRES_PER_TRACK:
                raise ValueError("a track has too many genres")
        if len(self.model_dump_json()) > MAX_PUT_BYTES:
            raise ValueError("playlist is too large")
        return self


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _ids(playlist: dict) -> list[str]:
    return [str(t.get("rating_key") or "") for t in playlist.get("tracks") or []]


def edit_problem(original: dict, current: dict) -> Optional[str]:
    """Why ``current`` cannot be an edit of ``original``, or None when it can."""
    before, after = _ids(original), _ids(current)
    if len(after) != len(before):
        return f"The displayed playlist must keep its length ({len(before)} tracks)."
    if not after:
        return "The displayed playlist has no tracks."
    if not all(after):
        return "Every track needs a track id."
    if len(set(after)) != len(after):
        return "The displayed playlist repeats a track."
    if after[0] != before[0]:
        return "The displayed playlist must keep its first track."
    if after[-1] != before[-1]:
        return "The displayed playlist must keep its last track."
    return None


def _score(track: dict) -> Optional[float]:
    value = track.get("transition_score")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _context(request: dict, original: dict) -> tuple[str, str, Optional[str]]:
    """(seed ids, steering tags, radio channel) JSON as stored on every replacement row."""
    ids = _ids(original)
    seeds = [str(s) for s in request.get("seed_track_ids") or [] if s]
    if request.get("mode") != "seeds" or not seeds:
        seeds = [ids[0], ids[-1]] if ids else []
    tags = [str(t) for t in request.get("steering_tags") or []]
    channel = request.get("radio_channel_id")
    return _dumps(seeds), _dumps(tags), str(channel) if channel else None


def net_replacements(original: dict, current: dict, request: dict) -> list[dict]:
    """The net change per position: a row where the track differs from the original
    AND the original track is no longer anywhere in the playlist. A pure reorder is
    an edit, not a replacement."""
    before, after = original.get("tracks") or [], current.get("tracks") or []
    kept = set(_ids(current))
    seeds, tags, channel = _context(request, original)
    rows: list[dict] = []
    for pos in range(1, len(before) - 1):
        old, new = before[pos], after[pos]
        old_id, new_id = str(old.get("rating_key") or ""), str(new.get("rating_key") or "")
        if old_id == new_id or old_id in kept:
            continue
        rows.append({
            "position": pos,
            "old_track_id": old_id, "old_artist": old.get("artist"), "old_title": old.get("title"),
            "new_track_id": new_id, "new_artist": new.get("artist"), "new_title": new.get("title"),
            "prev_track_id": str(after[pos - 1].get("rating_key") or ""),
            "next_track_id": str(after[pos + 1].get("rating_key") or ""),
            "old_in": _score(old), "old_out": _score(before[pos + 1]),
            "new_in": _score(new), "new_out": _score(after[pos + 1]),
            "seed_track_ids": seeds, "steering_tags": tags, "radio_channel_id": channel,
        })
    return rows


@dataclass
class StoredPlaylist:
    job_id: str
    created_at: float
    updated_at: float
    edited: bool
    request_json: str
    current_json: str
    original_json: Optional[str] = None

    @cached_property
    def request(self) -> dict:
        return json.loads(self.request_json) if self.request_json else {}

    @cached_property
    def current(self) -> dict:
        return json.loads(self.current_json)

    @cached_property
    def original(self) -> Optional[dict]:
        return json.loads(self.original_json) if self.original_json else None


@dataclass(frozen=True)
class UpdateResult:
    edited: bool
    replacement_count: int
    updated_at: float


class SavedPlaylistStore:
    """Small SQLite store; every call opens its own short-lived connection."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA:
                db.execute(statement)
            yield db

    @contextmanager
    def _read(self) -> Iterator[Optional[sqlite3.Connection]]:
        """Read-only; None when there is no store yet (nothing is created by reading)."""
        if not self.path.exists():
            yield None
            return
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            yield db

    def _query(self, run: Callable[[sqlite3.Connection], _T], empty: _T) -> _T:
        with self._read() as db:
            if db is None:
                return empty
            try:
                return run(db)
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return empty
                raise

    # ---- playlists ---------------------------------------------------------------

    def save_generated(self, job_id: str, request: dict, playlist: dict, *, created_at: float) -> None:
        """Store a finished generation (original = current). Prunes old unedited ones."""
        body = _dumps({**playlist, "edited": False})
        now = time.time()
        with self._write() as db:
            db.execute(
                "INSERT OR IGNORE INTO playlists (job_id, created_at, updated_at, request_json, original_json,"
                " current_json, edited) VALUES (?, ?, ?, ?, ?, ?, 0)",
                (job_id, created_at, now, _dumps(request), body, body),
            )
            db.execute(
                "DELETE FROM playlists WHERE edited = 0 AND job_id NOT IN ("
                " SELECT job_id FROM playlists WHERE edited = 0 ORDER BY created_at DESC, job_id DESC LIMIT ?)",
                (RETENTION_UNEDITED,),
            )

    def get(self, job_id: str) -> Optional[StoredPlaylist]:
        def run(db: sqlite3.Connection) -> Optional[StoredPlaylist]:
            row = db.execute(
                "SELECT job_id, created_at, updated_at, edited, request_json, current_json, original_json"
                " FROM playlists WHERE job_id = ?", (job_id,)).fetchone()
            return StoredPlaylist(row[0], row[1], row[2], bool(row[3]), row[4], row[5], row[6]) if row else None
        return self._query(run, None)

    def list_all(self) -> list[StoredPlaylist]:
        """Newest first. The original version is not loaded (use :meth:`get`)."""
        def run(db: sqlite3.Connection) -> list[StoredPlaylist]:
            rows = db.execute(
                "SELECT job_id, created_at, updated_at, edited, request_json, current_json FROM playlists"
                " ORDER BY created_at DESC, job_id DESC").fetchall()
            return [StoredPlaylist(r[0], r[1], r[2], bool(r[3]), r[4], r[5]) for r in rows]
        return self._query(run, [])

    def edited_ids(self) -> set[str]:
        return self._query(
            lambda db: {r[0] for r in db.execute("SELECT job_id FROM playlists WHERE edited = 1")}, set())

    def update_current(self, job_id: str, playlist: dict) -> Optional[UpdateResult]:
        """Save the displayed playlist and recompute the net replacements.

        None when the job is unknown; :class:`PlaylistRejected` when it does not fit.
        """
        with self._write() as db:
            row = db.execute(
                "SELECT original_json, request_json FROM playlists WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            original, request = json.loads(row[0]), json.loads(row[1] or "{}")
            problem = edit_problem(original, playlist)
            if problem:
                raise PlaylistRejected(problem)
            tracks = [{**t, "position": i} for i, t in enumerate(playlist["tracks"])]
            edited = _ids(playlist) != _ids(original)
            current = {**playlist, "tracks": tracks, "track_count": len(tracks), "edited": edited}
            rows = net_replacements(original, current, request)
            kept_at = {(r[0], r[1]): r[2] for r in db.execute(
                "SELECT position, new_track_id, at FROM replacements WHERE job_id = ?", (job_id,))}
            now = time.time()
            db.execute("DELETE FROM replacements WHERE job_id = ?", (job_id,))
            for r in rows:
                values = {**r, "job_id": job_id, "at": kept_at.get((r["position"], r["new_track_id"]), now)}
                db.execute(
                    f"INSERT INTO replacements ({', '.join(_REPLACEMENT_COLUMNS)})"
                    f" VALUES ({', '.join('?' for _ in _REPLACEMENT_COLUMNS)})",
                    tuple(values[c] for c in _REPLACEMENT_COLUMNS),
                )
            db.execute(
                "UPDATE playlists SET current_json = ?, updated_at = ?, edited = ? WHERE job_id = ?",
                (_dumps(current), now, int(edited), job_id),
            )
            return UpdateResult(edited, len(rows), now)

    def delete(self, job_id: str) -> bool:
        """Remove one playlist. Its replacements stay (they are the memory)."""
        if not self.path.exists():
            return False
        with self._write() as db:
            return db.execute("DELETE FROM playlists WHERE job_id = ?", (job_id,)).rowcount > 0

    def delete_unedited(self) -> list[str]:
        """Remove every unedited playlist; edited ones are kept. Returns the removed ids."""
        if not self.path.exists():
            return []
        with self._write() as db:
            ids = [r[0] for r in db.execute("SELECT job_id FROM playlists WHERE edited = 0")]
            db.execute("DELETE FROM playlists WHERE edited = 0")
            return ids

    # ---- replacement memory ------------------------------------------------------

    def replacements(self, job_id: Optional[str] = None) -> list[dict]:
        def run(db: sqlite3.Connection) -> list[dict]:
            db.row_factory = sqlite3.Row
            sql = "SELECT * FROM replacements" + (" WHERE job_id = ?" if job_id else "")
            return [dict(r) for r in db.execute(sql + " ORDER BY job_id, position", (job_id,) if job_id else ())]
        return self._query(run, [])


# ---- job views -------------------------------------------------------------------

def stored_summary(rec: StoredPlaylist) -> PlaylistSummary:
    cur = rec.current
    metrics = {k: v for k, v in (cur.get("metrics") or {}).items() if k in MetricsOut.model_fields}
    return PlaylistSummary(
        name=str(cur.get("name") or "Generated Playlist"),
        track_count=int(cur.get("track_count") or len(cur.get("tracks") or [])),
        metrics=MetricsOut(**metrics), edited=rec.edited,
    )


def stored_playlist(rec: StoredPlaylist) -> PlaylistOut:
    return PlaylistOut.model_validate({**rec.current, "edited": rec.edited})


class SavedPlaylistService:
    """Async face of the store for the web server.

    SQLite runs in a worker thread so neither the event loop nor the worker
    bridge's read loop waits on disk. A finished generation is saved in a
    background task (``schedule_save``); every endpoint that reads or writes the
    store first awaits that task (``settle``), so a client never sees a job whose
    save is still in flight as missing. Store failures log a warning and never
    fail or lose a generation.
    """

    def __init__(self, store: SavedPlaylistStore) -> None:
        self.store = store
        self._pending: set[asyncio.Task] = set()
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None

    def _write_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

    def schedule_save(self, job_id: str, request: dict, playlist: dict, created_at: float) -> None:
        async def save() -> None:
            try:
                async with self._write_lock():
                    await asyncio.to_thread(
                        self.store.save_generated, job_id, request, playlist, created_at=created_at)
            except Exception as exc:  # a store problem must never cost the listener a generation
                logger.warning("Could not save playlist %s to %s: %s", job_id, self.store.path, exc)

        task = asyncio.get_running_loop().create_task(save())
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    def on_event(self, registry: Any, event: dict) -> None:
        """Called after the registry applied ``event``: save a finished generation.

        Synchronous and cheap (it only serializes and schedules), because it runs in
        the worker bridge's read loop; the SQLite write happens in a background task.
        """
        if event.get("type") != "done" or not event.get("ok"):
            return
        finished = registry.finished_playlist(event.get("job_id"))
        if finished is not None:
            request, playlist, created_at = finished
            self.schedule_save(str(event["job_id"]), request, playlist.model_dump(mode="json"), created_at)

    async def settle(self) -> None:
        """Wait for in-flight saves (never raises; failures were logged)."""
        while self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)

    async def read(self, fn: Callable[..., _T], *args: Any) -> _T:
        await self.settle()
        return await asyncio.to_thread(fn, *args)

    async def write(self, fn: Callable[..., _T], *args: Any) -> _T:
        await self.settle()
        async with self._write_lock():
            return await asyncio.to_thread(fn, *args)
