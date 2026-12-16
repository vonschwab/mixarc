"""The seed-track search query and its optional, read-only FTS accelerator."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
from threading import Lock
from time import perf_counter


logger = logging.getLogger(__name__)

_CREATE_INDEX = """
    CREATE VIRTUAL TABLE track_trigrams
    USING fts5(title, artist, album, tokenize='trigram case_sensitive 1', content='')
"""
_INDEX_TRACKS = """
    INSERT INTO track_trigrams(rowid, title, artist, album)
    SELECT _rowid_, lower(title), lower(artist), lower(album) FROM library.tracks
"""
_INDEX_JOIN = "track_trigrams JOIN library.tracks t ON t._rowid_ = track_trigrams.rowid"
_VERSION = "PRAGMA library.data_version"
TrackRow = tuple[str, str | None, str | None, str | None, int | None, str | None]
FileIdentity = tuple[Path, int, int]


def _match_fields(param: str) -> str:
    return f"(lower(t.title) LIKE {param} OR lower(t.artist) LIKE {param} OR lower(t.album) LIKE {param})"


@dataclass(frozen=True)
class TrackSearchQuery:
    matches: str
    rank: str
    params: dict[str, str | int]
    trigrams: str

    @classmethod
    def from_terms(cls, terms: list[str], *, limit: int, offset: int) -> TrackSearchQuery:
        unique_terms = list(dict.fromkeys(terms))
        params: dict[str, str | int] = {
            f"term{i}": f"%{term}%" for i, term in enumerate(unique_terms)
        }
        matches = " AND ".join(_match_fields(f":{name}") for name in params)
        params.update(limit=limit, offset=offset)
        rank = ""
        if len(terms) > 1:
            phrase = " ".join(terms)
            params.update(query=phrase, phrase=f"%{phrase}%")
            # Preserve the exact artist/title rank ahead of album-name matches.
            artist_title = "lower(t.artist || ' ' || t.title)"
            title_artist = "lower(t.title || ' ' || t.artist)"
            rank = f"""
                CASE
                    WHEN {artist_title} = :query OR {title_artist} = :query THEN 0
                    WHEN {_match_fields(":phrase")} OR {artist_title} LIKE :phrase
                         OR {title_artist} LIKE :phrase THEN 1
                    ELSE 2
                END,
            """
        # Every literal term is required by the real LIKE query. Short terms,
        # wildcard terms, and NUL-terminated SQLite patterns stay in that query.
        trigrams = " AND ".join(
            '"' + term.replace('"', '""') + '"'
            for term in unique_terms
            if len(term) >= 3 and not any(char in term for char in "%_\0")
        )
        return cls(matches=matches, rank=rank, params=params, trigrams=trigrams)

    def fetch(self, conn: sqlite3.Connection, *, indexed: bool = False) -> list[TrackRow]:
        source = _INDEX_JOIN if indexed else "tracks t"
        required_trigrams = "track_trigrams MATCH :trigrams AND" if indexed else ""
        return conn.execute(
            f"""
            SELECT t.track_id, t.title, t.artist, t.album, t.duration_ms, t.file_path
            FROM {source}
            WHERE {required_trigrams} {self.matches}
            ORDER BY {self.rank} t.artist, t.title, t.track_id
            LIMIT :limit OFFSET :offset
            """,
            {**self.params, "trigrams": self.trigrams},
        ).fetchall()


def _file_identity(path: Path) -> FileIdentity:
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino


@dataclass
class _Snapshot:
    conn: sqlite3.Connection
    file_identity: FileIdentity
    version: int

    def is_current(self, identity: FileIdentity) -> bool:
        return self.file_identity == identity and self.conn.execute(_VERSION).fetchone()[0] == self.version


class TrackSearchIndex:
    """One disposable in-memory index per web app, with a live scan fallback."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._build_lock = Lock()
        self._snapshot: _Snapshot | None = None
        self._fts_available = True
        self._unsupported_file: FileIdentity | None = None
        self._closed = False

    def search(self, db_path: Path, query: TrackSearchQuery) -> list[TrackRow] | None:
        """Return None when the caller should use the ordinary SQLite query."""
        if not query.trigrams or not self._lock.acquire(blocking=False):
            return None
        try:
            snapshot = self._snapshot
            if snapshot is None or not snapshot.is_current(_file_identity(db_path)):
                return None
            rows = query.fetch(snapshot.conn, indexed=True)
            # Changes between the check and the query could have made the
            # index incomplete, even though the joined metadata was current.
            return rows if snapshot.is_current(_file_identity(db_path)) else None
        except (OSError, sqlite3.Error):
            logger.debug("Track search index unavailable for this query", exc_info=True)
            return None
        finally:
            self._lock.release()

    def ensure(self, db_path: Path) -> None:
        """Build after a fallback response, with at most one builder at a time."""
        if not self._build_lock.acquire(blocking=False):
            return
        try:
            identity = _file_identity(db_path)
            with self._lock:
                if self._closed or not self._fts_available or identity == self._unsupported_file:
                    return
                if self._snapshot is not None:
                    if self._snapshot.is_current(identity):
                        return
                    self._snapshot.conn.close()
                    self._snapshot = None
            self._build(db_path, identity)
        except (OSError, sqlite3.Error):
            logger.debug("Track search index build deferred", exc_info=True)
        finally:
            self._build_lock.release()

    def _build(self, db_path: Path, identity: FileIdentity) -> None:
        started = perf_counter()
        conn = sqlite3.connect(":memory:", uri=True, check_same_thread=False, isolation_level=None, timeout=0.2)
        try:
            try:
                conn.execute(_CREATE_INDEX)
            except sqlite3.OperationalError as exc:
                if "no such module" not in str(exc) and "no such tokenizer" not in str(exc):
                    raise
                self._fts_available = False
                logger.info("SQLite trigram support unavailable. Track search will use live queries.")
                return
            conn.execute("ATTACH DATABASE ? AS library", (db_path.resolve().as_uri() + "?mode=ro",))
            table_type = conn.execute("SELECT type FROM library.sqlite_schema WHERE name = 'tracks'").fetchone()
            columns = conn.execute("PRAGMA library.table_info(tracks)").fetchall()
            if table_type != ("table",) or any(column[1].lower() == "_rowid_" for column in columns):
                self._unsupported_file = identity
                return
            try:
                conn.execute("SELECT _rowid_ FROM library.tracks LIMIT 0")
            except sqlite3.OperationalError as exc:
                if "no such column" not in str(exc):
                    raise
                # Some compatible metadata tables use WITHOUT ROWID.
                self._unsupported_file = identity
                logger.info("Track search will use live queries for this library table.")
                return
            version = conn.execute(_VERSION).fetchone()[0]
            conn.execute(_INDEX_TRACKS)
            snapshot = _Snapshot(conn, identity, version)
            with self._lock:
                if not self._closed and snapshot.is_current(_file_identity(db_path)):
                    self._snapshot = snapshot
                    logger.info("Track search index built in %.3fs", perf_counter() - started)
                    return
        finally:
            if self._snapshot is None or self._snapshot.conn is not conn:
                conn.close()

    def close(self) -> None:
        with self._build_lock, self._lock:
            self._closed = True
            if self._snapshot is not None:
                self._snapshot.conn.close()
                self._snapshot = None
