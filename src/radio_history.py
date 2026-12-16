"""Persistent episode and track history shared by Radio generation and export."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Iterator, Protocol
from uuid import uuid4

from src.playlist.artist_identity_resolver import ArtistIdentityConfig, resolve_canonical_artist_keys
from src.playlist.identity_keys import normalize_primary_artist_key, normalize_title_key
from src.radio_episodes import EpisodeChannel, EpisodeFolders, EpisodeManifest, EpisodeTrack

_TIMESTAMP = re.compile(r"\s+-\s+\d{1,3}:\d{2}:\d{2}\s*$")
MAX_ARTIST_COOLDOWN_EPISODES = 12
MAX_TRACK_COOLDOWN_DAYS = 3650
_IDENTITY = ArtistIdentityConfig(enabled=True)

# Columns added after the first release of the archive. Applied with ALTER TABLE so
# an existing radio_history.db keeps its rows; every default reproduces the rule a
# channel gets when nothing was configured.
_ADDED_COLUMNS = {
    "channels": (
        ("artist_rotation", "INTEGER NOT NULL DEFAULT 1"),
        ("artist_cooldown_episodes", "INTEGER NOT NULL DEFAULT 1"),
        ("track_cooldown", "INTEGER NOT NULL DEFAULT 1"),
        ("track_cooldown_days", "INTEGER NOT NULL DEFAULT 90"),
        ("seed_overrides", "INTEGER NOT NULL DEFAULT 1"),
    ),
    "episodes": (("finalized_at", "TEXT"), ("duration_ms", "INTEGER"), ("location", "TEXT")),
    "episode_tracks": (
        ("album", "TEXT"), ("album_id", "TEXT"), ("duration_ms", "INTEGER"), ("artist_keys", "TEXT"),
        ("seed", "INTEGER NOT NULL DEFAULT 0"), ("overrides", "TEXT"),
    ),
}


def artist_identity_keys(artist: str) -> tuple[str, ...]:
    """Canonical identities of a credit: one per participant, alias groups merged.

    The same resolver One Each uses inside an episode, so "the same artist" means
    one thing within a playlist and across episodes.
    """
    return tuple(sorted(key for key in resolve_canonical_artist_keys(artist or "", _IDENTITY) if key))


@dataclass(frozen=True)
class ChannelRules:
    """Programming rules of one Radio channel. Each rule is independent of the others."""

    artist_rotation_enabled: bool = True
    artist_cooldown_episodes: int = 1
    track_cooldown_enabled: bool = True
    track_cooldown_days: int = 90
    allow_seed_overrides: bool = True

    def checked(self) -> ChannelRules:
        for value, limit, label in (
            (self.artist_cooldown_episodes, MAX_ARTIST_COOLDOWN_EPISODES, "Artist cooldown (episodes)"),
            (self.track_cooldown_days, MAX_TRACK_COOLDOWN_DAYS, "Track cooldown (days)"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
                raise ValueError(f"{label} must be between 1 and {limit}.")
        return self


class TrackCredit(Protocol):
    @property
    def artist(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def track_id(self) -> str | None: ...


@dataclass(frozen=True)
class ArchiveTrack:
    artist: str
    title: str
    track_id: str | None = None


@dataclass(frozen=True)
class ArchiveHit:
    episode: str
    aired_on: str
    pending: bool
    number: int | None = None
    episode_id: str = ""


@dataclass(frozen=True)
class ArchivedTrack:
    position: int
    track_id: str | None
    artist: str
    title: str
    album: str = ""
    album_id: str | None = None
    duration_ms: int = 0
    artist_keys: tuple[str, ...] = ()
    seed: bool = False
    overrides: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArchivedEpisode:
    """A finalized episode. ``number`` is its place in the channel's air-date order."""

    id: str
    number: int
    title: str
    aired_on: str
    finalized_at: str | None
    url: str | None
    duration_ms: int | None
    location: str | None
    tracks: tuple[ArchivedTrack, ...]


def _track_key(artist: str, title: str) -> tuple[str, str]:
    return normalize_primary_artist_key(artist), normalize_title_key(title)


def _cutoff(today: date, days: int) -> str:
    # A track aired on day D is eligible again on D + days.
    return (today - timedelta(days=days)).isoformat()


def _json_list(value: str | None) -> tuple[str, ...]:
    try:
        return tuple(str(item) for item in json.loads(value)) if value else ()
    except ValueError:
        return ()


def parse_tracklist(text: str) -> list[ArchiveTrack]:
    """Read MixArc/Mixcloud text tracklists or tab-separated artist and title."""
    tracks: list[ArchiveTrack] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        artist, sep, title = _TIMESTAMP.sub("", raw).partition("\t" if "\t" in raw else " - ")
        if not sep or not all(_track_key(artist, title)):
            raise ValueError(f"Tracklist line {line_number} needs an artist and song title.")
        tracks.append(ArchiveTrack(artist.strip(), title.strip()))
    if not 1 <= len(tracks) <= 500:
        raise ValueError("Enter between 1 and 500 tracks for the episode.")
    return tracks


@dataclass
class RecentRadioTracks:
    by_id: dict[str, ArchiveHit]
    by_credit: dict[tuple[str, str], ArchiveHit]

    def match(self, track: TrackCredit) -> ArchiveHit | None:
        if (hit := self.by_id.get(track.track_id or "")) is not None:
            return hit
        return self.by_credit.get(_track_key(track.artist, track.title))

    def issues(self, tracks: Iterable[TrackCredit], *, allow: Iterable[str] = ()) -> list[str]:
        """Blocking problems for a tracklist. ``allow`` holds track IDs the listener
        explicitly kept despite the track cooldown; a repeat inside the episode and an
        unconfirmed upload are never overridable."""
        allowed = set(allow)
        issues: list[str] = []
        seen_ids: set[str] = set()
        seen_credits: set[tuple[str, str]] = set()
        for position, track in enumerate(tracks, 1):
            label = f"Track {position} ({track.artist} – {track.title})"
            credit = _track_key(track.artist, track.title)
            if credit in seen_credits or (track.track_id and track.track_id in seen_ids):
                issues.append(f"{label} repeats a track in this episode.")
            elif (hit := self.match(track)) is not None and (hit.pending or track.track_id not in allowed):
                placement = "is in the unconfirmed upload" if hit.pending else "aired in"
                issues.append(f"{label} {placement} “{hit.episode}” on {hit.aired_on}.")
            if track.track_id:
                seen_ids.add(track.track_id)
            if all(credit):
                seen_credits.add(credit)
        return issues


class RadioArchive:
    def __init__(self, path: Path, folders: EpisodeFolders | None = None) -> None:
        self.path = path
        self.folders = folders
        self._restored = False
        self._restore_lock = Lock()
        self._schema_ready = False

    def restore_folders(self) -> None:
        if self.folders is None or self._restored:
            return
        with self._restore_lock:
            if self._restored:
                return
            records = self.folders.records()
            if any(record.manifest.channel for record in records):
                with self._write() as db:
                    for record in records:
                        self._project_episode(db, record.manifest, str(record.directory))
            self._restored = True

    @classmethod
    def _project_episode(cls, db: sqlite3.Connection, manifest: EpisodeManifest, location: str | None = None) -> None:
        channel = manifest.channel
        if channel is None:
            return
        if not db.execute("SELECT 1 FROM channels WHERE id = ?", (channel.id,)).fetchone():
            name_key = " ".join(channel.name.casefold().split())
            label = channel.name
            if db.execute("SELECT 1 FROM channels WHERE name_key = ?", (name_key,)).fetchone():
                # A restored channel may have shared a name with a newer channel.
                label = f"{label[:64]} ({channel.id})"
                name_key = " ".join(label.casefold().split())
            db.execute("INSERT INTO channels (id, name, name_key) VALUES (?, ?, ?)", (channel.id, label, name_key))
        previous = db.execute("SELECT channel_id, location, finalized_at, status FROM episodes WHERE id = ?",
                              (manifest.id,)).fetchone()
        if previous is not None and previous[0] != channel.id:
            raise ValueError("A Radio episode ID appears in more than one channel.")
        if previous is not None:
            db.execute("DELETE FROM episodes WHERE id = ?", (manifest.id,))
        event_date = manifest.aired_on or manifest.attempted_on
        if event_date is not None:
            finalized_at = manifest.finalized_at.isoformat(timespec="seconds") if manifest.finalized_at else (
                previous[2] if previous is not None and previous[3] == "aired" else None)
            cls._save(db, channel.id, manifest.id, manifest.title, event_date, manifest.status, manifest.tracks,
                      finalized_at=finalized_at, location=location or (previous[1] if previous else None),
                      duration_ms=manifest.duration_ms)
            if manifest.mixcloud_url:
                db.execute("UPDATE episodes SET url = ? WHERE id = ?", (manifest.mixcloud_url, manifest.id))

    def index_episode(self, manifest: EpisodeManifest, location: str | None = None) -> None:
        if manifest.channel is not None:
            self.restore_folders()
            try:
                with self._write() as db:
                    self._project_episode(db, manifest, location)
            except (sqlite3.Error, OSError, ValueError):
                with self._restore_lock:
                    self._restored = False
                raise

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS channels (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, aired_on TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('aired', 'pending')), url TEXT,
                channel_id TEXT NOT NULL REFERENCES channels(id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS episode_tracks (
                episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                position INTEGER NOT NULL, track_id TEXT, artist TEXT NOT NULL, title TEXT NOT NULL,
                PRIMARY KEY (episode_id, position)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS radio_airdate ON episodes(channel_id, aired_on)")
            for table, columns in _ADDED_COLUMNS.items():
                present = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, definition in columns:
                    if name not in present:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
            self._schema_ready = True
            yield db

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection | None]:
        self.restore_folders()
        if not self._schema_ready and self.path.exists():
            # A reader (the generation worker only reads) may be the first to open an
            # archive written before the rule columns existed: add them, then read.
            with self._write():
                pass
        try:
            db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
        except sqlite3.OperationalError:
            if self.path.exists():
                raise
            yield None
        else:
            with closing(db):
                yield db

    @staticmethod
    def _rules(db: sqlite3.Connection, channel: str) -> ChannelRules:
        row = db.execute("SELECT artist_rotation, artist_cooldown_episodes, track_cooldown, track_cooldown_days,"
                         " seed_overrides FROM channels WHERE id = ?", (channel,)).fetchone()
        return ChannelRules(bool(row[0]), int(row[1]), bool(row[2]), int(row[3]), bool(row[4])) if row else ChannelRules()

    @staticmethod
    def _numbers(db: sqlite3.Connection, channel: str) -> dict[str, int]:
        """Episode numbers: finalized episodes in air-date order, so a backfilled import slots in."""
        rows = db.execute("SELECT id FROM episodes WHERE channel_id = ? AND status = 'aired' "
                          "ORDER BY aired_on, COALESCE(finalized_at, ''), id", (channel,))
        return {key: number for number, (key,) in enumerate(rows, 1)}

    @classmethod
    def _recent(cls, db: sqlite3.Connection, channel: str, today: date, include_pending: bool = True) -> RecentRadioTracks:
        """Tracks the channel's track cooldown holds back, plus unconfirmed uploads."""
        index = RecentRadioTracks({}, {})
        rules = cls._rules(db, channel)
        numbers = cls._numbers(db, channel)
        rows = db.execute("""SELECT e.title, e.aired_on, e.status, t.track_id, t.artist, t.title, e.id
                             FROM episodes e JOIN episode_tracks t ON t.episode_id = e.id
                             WHERE e.channel_id = ? AND e.aired_on <= ?
                               AND ((e.status = 'pending' AND ?) OR (e.status = 'aired' AND ? AND e.aired_on > ?))
                             ORDER BY e.aired_on DESC, e.id""",
                          (channel, today.isoformat(), include_pending, rules.track_cooldown_enabled,
                           _cutoff(today, rules.track_cooldown_days)))
        for episode, day, status, track_id, artist, title, episode_id in rows:
            hit = ArchiveHit(episode, day, status == "pending", numbers.get(episode_id), episode_id)
            if track_id:
                index.by_id.setdefault(track_id, hit)
            credit = _track_key(artist, title)
            if all(credit):
                index.by_credit.setdefault(credit, hit)
        return index

    def channels(self) -> list[dict[str, str]]:
        with self._read() as db:
            return [dict(id=key, name=name) for key, name in db.execute(
                "SELECT id, name FROM channels ORDER BY name_key"
            )] if db else []

    def channel(self, key: str) -> dict[str, str] | None:
        with self._read() as db:
            row = db.execute("SELECT id, name FROM channels WHERE id = ?", (key,)).fetchone() if db else None
            return dict(id=row[0], name=row[1]) if row else None

    def add_channel(self, name: str) -> dict[str, str]:
        self.restore_folders()
        with self._write() as db:
            key = uuid4().hex
            db.execute("INSERT INTO channels (id, name, name_key) VALUES (?, ?, ?)",
                       (key, name, " ".join(name.casefold().split())))
            return dict(id=key, name=name)

    def rules(self, channel: str) -> ChannelRules:
        with self._read() as db:
            return self._rules(db, channel) if db else ChannelRules()

    def set_rules(self, channel: str, rules: ChannelRules) -> ChannelRules:
        rules.checked()
        self.restore_folders()
        with self._write() as db:
            saved = db.execute(
                "UPDATE channels SET artist_rotation = ?, artist_cooldown_episodes = ?, track_cooldown = ?,"
                " track_cooldown_days = ?, seed_overrides = ? WHERE id = ?",
                (rules.artist_rotation_enabled, rules.artist_cooldown_episodes, rules.track_cooldown_enabled,
                 rules.track_cooldown_days, rules.allow_seed_overrides, channel))
            if saved.rowcount == 0:
                raise ValueError("Radio channel not found.")
        return rules

    def finalized(self, channel: str) -> list[ArchivedEpisode]:
        """Finalized (aired) episodes of a channel, newest air date first, with their tracklists."""
        with self._read() as db:
            if db is None:
                return []
            numbers = self._numbers(db, channel)
            tracks: dict[str, list[ArchivedTrack]] = {key: [] for key in numbers}
            for row in db.execute(
                """SELECT t.episode_id, t.position, t.track_id, t.artist, t.title, t.album, t.album_id,
                          t.duration_ms, t.artist_keys, t.seed, t.overrides
                   FROM episode_tracks t JOIN episodes e ON e.id = t.episode_id
                   WHERE e.channel_id = ? AND e.status = 'aired' ORDER BY t.episode_id, t.position""", (channel,)):
                key, position, track_id, artist, title, album, album_id, duration, keys, seed, overrides = row
                tracks[key].append(ArchivedTrack(
                    position, track_id, artist, title, album or "", album_id, duration or 0,
                    _json_list(keys) or artist_identity_keys(artist), bool(seed), _json_list(overrides)))
            episodes = [
                ArchivedEpisode(key, numbers[key], title, day, finalized_at, url, duration, location, tuple(tracks[key]))
                for key, title, day, finalized_at, url, duration, location in db.execute(
                    "SELECT id, title, aired_on, finalized_at, url, duration_ms, location FROM episodes "
                    "WHERE channel_id = ? AND status = 'aired'", (channel,))
            ]
            return sorted(episodes, key=lambda episode: -episode.number)

    def remove_episode(self, channel: str, key: str) -> bool:
        """Drop an episode from the channel's history; rotation and numbering follow at once."""
        self.restore_folders()
        with self._write() as db:
            return db.execute("DELETE FROM episodes WHERE id = ? AND channel_id = ?", (key, channel)).rowcount > 0

    def recent(self, channel: str, on: date | None = None, *, include_pending: bool = True) -> RecentRadioTracks:
        with self._read() as db:
            return self._recent(db, channel, on or date.today(), include_pending) if db else RecentRadioTracks({}, {})

    def episodes(self, channel: str) -> list[dict]:
        with self._read() as db:
            if db is None:
                return []
            numbers = self._numbers(db, channel)
            rows = db.execute("""SELECT e.id, e.title, e.aired_on, e.status, e.url, count(t.position),
                                        e.finalized_at, e.duration_ms
                                 FROM episodes e JOIN episode_tracks t ON t.episode_id = e.id
                                 WHERE e.channel_id = ? GROUP BY e.id
                                 ORDER BY e.aired_on DESC, COALESCE(e.finalized_at, '') DESC, e.id DESC LIMIT 100""",
                              (channel,))
            return [dict(id=key, title=title, aired_on=day, status=status, url=url, track_count=count,
                         number=numbers.get(key), finalized_at=finalized_at, duration_ms=duration)
                    for key, title, day, status, url, count, finalized_at, duration in rows]

    @staticmethod
    def _save(db: sqlite3.Connection, channel: str, key: str, title: str, aired_on: date, status: str,
              tracks: Sequence[TrackCredit], *, finalized_at: str | None = None, location: str | None = None,
              duration_ms: int | None = None) -> None:
        """Store an episode with everything rotation and later analytics need.

        Tracks may be bare credits (a pasted tracklist) or full episode tracks; the
        optional details are read when present.
        """
        rows = []
        for position, track in enumerate(tracks):
            keys = list(getattr(track, "artist_keys", None) or artist_identity_keys(track.artist))
            rows.append((
                key, position, track.track_id, track.artist, track.title, getattr(track, "album", "") or None,
                getattr(track, "album_id", None), int(getattr(track, "duration_ms", 0) or 0) or None,
                json.dumps(keys, ensure_ascii=False), bool(getattr(track, "seed", False)),
                json.dumps(list(getattr(track, "overrides", None) or ())),
            ))
        if status == "aired" and finalized_at is None:
            finalized_at = datetime.now().isoformat(timespec="seconds")
        total = duration_ms or sum(row[7] or 0 for row in rows) or None
        db.execute("INSERT INTO episodes (id, title, aired_on, status, url, channel_id, finalized_at, duration_ms, location)"
                   " VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)",
                   (key, title, aired_on.isoformat(), status, channel, finalized_at, total, location))
        db.executemany("INSERT INTO episode_tracks (episode_id, position, track_id, artist, title, album, album_id,"
                       " duration_ms, artist_keys, seed, overrides) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def import_episode(self, channel: str, title: str, aired_on: date, tracks: Sequence[TrackCredit]) -> None:
        if aired_on > date.today():
            raise ValueError("Use the date the episode already aired.")
        identity = repr((channel, title.casefold(), aired_on.isoformat(), [_track_key(t.artist, t.title) for t in tracks]))
        key = "import-" + sha256(identity.encode()).hexdigest()[:32]
        if self.folders is not None:
            existing = next((record for record in self.folders.records() if record.manifest.id == key), None)
            if existing is not None:
                self.index_episode(existing.manifest, str(existing.directory))
                return
            saved_channel = self.channel(channel)
            if saved_channel is None:
                raise ValueError("Radio channel not found.")
            manifest = EpisodeManifest(
                id=key, channel=EpisodeChannel.model_validate(saved_channel), title=title, created_on=aired_on,
                status="aired", aired_on=aired_on, finalized_at=datetime.now().replace(microsecond=0),
                tracks=[EpisodeTrack(
                    track_id=t.track_id, artist=t.artist, title=t.title, album=getattr(t, "album", "") or "",
                    album_id=getattr(t, "album_id", None), duration_ms=int(getattr(t, "duration_ms", 0) or 0),
                    artist_keys=list(getattr(t, "artist_keys", None) or artist_identity_keys(t.artist)),
                    seed=bool(getattr(t, "seed", False)), overrides=list(getattr(t, "overrides", None) or ()),
                ) for t in tracks],
            )
            directory = self.folders.destination(manifest)
            directory.mkdir(parents=True, exist_ok=True)
            self.folders.write_manifest(directory, manifest)
            self.index_episode(manifest, str(directory))
            return
        with self._write() as db:
            if not db.execute("SELECT 1 FROM episodes WHERE id = ?", (key,)).fetchone():
                self._save(db, channel, key, title, aired_on, "aired", tracks)

    def duplicate_of(self, channel: str, key: str, tracks: Sequence[TrackCredit]) -> ArchivedEpisode | None:
        """A finalized episode of this channel, other than ``key``, with the same ordered tracklist."""
        wanted = [_track_key(track.artist, track.title) for track in tracks]
        return next((episode for episode in self.finalized(channel) if episode.id != key
                     and [_track_key(t.artist, t.title) for t in episode.tracks] == wanted), None)

    def set_air_date(self, channel: str, key: str, aired_on: date) -> bool:
        """Correct the broadcast date of a finalized episode (archives without episode folders)."""
        with self._write() as db:
            return db.execute("UPDATE episodes SET aired_on = ? WHERE id = ? AND channel_id = ? AND status = 'aired'",
                              (aired_on.isoformat(), key, channel)).rowcount > 0

    def record(self, channel: str, key: str, title: str, tracks: Sequence[TrackCredit], *, pending: bool,
               allow: Iterable[str] = ()) -> list[str]:
        today = date.today()
        with self._write() as db:
            if db.execute("SELECT 1 FROM episodes WHERE id = ?", (key,)).fetchone():
                return ["This episode is already in the Radio archive."]
            issues = self._recent(db, channel, today).issues(tracks, allow=allow)
            if not issues:
                self._save(db, channel, key, title, today, "pending" if pending else "aired", tracks)
            return issues

    def resolve(
        self, channel: str, key: str, *, aired: bool, url: str | None = None, aired_on: date | None = None,
    ) -> bool:
        with self._write() as db:
            if aired:
                result = db.execute("UPDATE episodes SET status = 'aired', url = ?, aired_on = COALESCE(?, aired_on), "
                                    "finalized_at = ? WHERE id = ? AND channel_id = ? AND status = 'pending'",
                                    (url, aired_on.isoformat() if aired_on else None,
                                     datetime.now().isoformat(timespec="seconds"), key, channel))
            else:
                result = db.execute("DELETE FROM episodes WHERE id = ? AND channel_id = ? AND status = 'pending'",
                                    (key, channel))
            return result.rowcount > 0

    def excluded_ids(self, channel: str, library_db: Path) -> set[str]:
        """Library tracks inside the channel's TRACK cooldown. Artist rotation is separate:
        src/radio_programming.py::build_programming applies both."""
        recent = self.recent(channel, include_pending=False)
        if not recent.by_id and not recent.by_credit:
            return set()
        with closing(sqlite3.connect(library_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            return {str(key) for key, artist, title in db.execute("SELECT track_id, artist, title FROM tracks")
                    if recent.match(ArchiveTrack(artist or "", title or "", str(key)))}
