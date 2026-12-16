"""Validate the ordered local tracks in a music-only Mixcloud show."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mutagen import File as audio_tags
from mutagen import MutagenError

from src.playlist.artist_aliases import resolve_alias
from src.playlist.artist_identity_resolver import ArtistIdentityConfig, resolve_artist_identity_keys

AudioFormat = Literal["flac", "mp3"]
MIN_SHOW_MS = 15 * 60 * 1000
MAX_UPLOAD_BYTES = 4_000_000_000


@dataclass(frozen=True)
class RadioTrack:
    track_id: str
    title: str
    artist: str
    album: str
    path: Path
    duration_ms: int
    release_keys: tuple[str, ...] = ()
    album_id: str | None = None


def _key(value: str) -> str:
    folded = unicodedata.normalize("NFKC", value).casefold()
    # A name with no letters or digits ("@", "!!!", "( )") is still a name: key it as written.
    return " ".join(re.findall(r"\w+", folded)) or " ".join(folded.split())


def _missing_credit(position: int, title: str, artist: str, album: str) -> str:
    """Name the track, what the library lacks, and what the listener can do about it."""
    missing = [name for name, value in (("title", title), ("artist credit", artist), ("release", album)) if not value]
    known = " – ".join(value for value in (artist, title) if value)
    label = f"Track {position} ({known})" if known else f"Track {position}"
    return (f"{label} has no {' or '.join(missing)} in the library. "
            "Fix the file's tags and rescan the library, or replace the track.")


def _first_tag(tags, key: str) -> str:
    values = tags.get(key, []) if tags is not None else []
    return str(values[0]).strip() if values else ""


def _release_keys(path: Path, album: str, artist: str) -> tuple[str, ...]:
    try:
        audio = audio_tags(path, easy=True)
    except (MutagenError, OSError):
        audio = None
    tags = audio.tags if audio is not None else None
    album_artist = _first_tag(tags, "albumartist") or _first_tag(tags, "album artist")
    release_id = _first_tag(tags, "musicbrainz_albumid")
    primary = resolve_alias(_key(album_artist or artist))
    album_key = _key(album)
    folder = path.parent
    if re.fullmatch(r"(?:cd|disc|disk) \d+", _key(folder.name)):
        folder = folder.parent
    # The folder key also groups a compilation whose tracks lack album-artist tags.
    keys = [f"release:{primary}/{album_key}", f"folder:{folder}/{album_key}"]
    if release_id:
        keys.append(f"mbid:{release_id.casefold()}")
    return tuple(keys)


def read_tracks(db_path: Path, ids: list[str | None]) -> tuple[list[RadioTrack], list[str]]:
    """Resolve IDs once, preserving the editor order and keeping the DB read-only."""
    wanted = list(dict.fromkeys(i for i in ids if i))
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        placeholders = ",".join("?" for _ in wanted)
        rows = db.execute(
            "SELECT track_id, title, artist, album, file_path, duration_ms FROM tracks "
            f"WHERE track_id IN ({placeholders or 'NULL'})",
            wanted,
        )
        indexed = {str(row[0]): row for row in rows}
        # Album identity for the episode history; older library schemas have no album_id.
        album_ids: dict[str, str] = {}
        if any(column[1] == "album_id" for column in db.execute("PRAGMA table_info(tracks)")):
            album_ids = {str(key): str(album) for key, album in db.execute(
                f"SELECT track_id, album_id FROM tracks WHERE track_id IN ({placeholders or 'NULL'})", wanted) if album}
    tracks: list[RadioTrack] = []
    issues: list[str] = []
    for position, track_id in enumerate(ids, 1):
        row = indexed.get(track_id or "")
        if row is None:
            issues.append(f"Track {position} has no matching local library record.")
            continue
        key, title, artist, album, filename, duration = row
        title, artist, album = (str(value or "").strip() for value in (title, artist, album))
        path = Path(filename or "")
        if not path.is_absolute() or not path.is_file():
            issues.append(f"Track {position} ({artist} – {title}) has no readable local audio file.")
        elif not all((title, artist, album)):
            issues.append(_missing_credit(position, title, artist, album))
        else:
            tracks.append(RadioTrack(key, title, artist, album, path, duration or 0, _release_keys(path, album, artist),
                                     album_ids.get(str(key))))
    return tracks, issues


def genre_tag_suggestions(db_path: Path, ids: list[str | None], limit: int = 12) -> list[dict]:
    """The most common published genres across the show's tracks, as tag suggestions."""
    from src.genre.authority import genre_track_counts

    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        counts = genre_track_counts(db, [i for i in ids if i])
    return [{"name": name, "count": count} for name, count in counts[:limit]]


def rule_issues(tracks: list[RadioTrack], durations: list[int], title: str, description: str) -> list[str]:
    """Use conservative all-listener limits and apply the 30-second gap to the actual order."""
    artists: dict[str, list[int]] = defaultdict(list)
    releases: dict[str, list[int]] = defaultdict(list)
    starts = [0]
    for duration in durations:
        starts.append(starts[-1] + duration)
    issues = []
    # Missing library durations are resolved by the audio render.
    known_durations = all(duration > 0 for duration in durations)
    if known_durations and starts[-1] <= MIN_SHOW_MS:
        issues.append("Mixcloud shows must run longer than 15 minutes.")
    identity = ArtistIdentityConfig(enabled=True)
    episode_metadata = (f" {_key(title)} ", f" {_key(description)} ")
    for i, track in enumerate(tracks):
        for artist in sorted({resolve_alias(key) for key in resolve_artist_identity_keys(track.artist, identity)}):
            artists[artist].append(i)
        for release in track.release_keys:
            releases[release].append(i)
        song_key = _key(track.title)
        if len(song_key) > 2 and any(f" {song_key} " in field for field in episode_metadata):
            issues.append(f"Keep the song title “{track.title}” in the tracklist. Edit the show title or description.")

    def positions(indices: list[int]) -> str:
        return ", ".join(str(index + 1) for index in indices)

    for indices in artists.values():
        if len(indices) > 3:
            issues.append(f"Tracks {positions(indices)} share a recording artist. Keep at most three for free listeners.")
    for indices in releases.values():
        album = tracks[indices[0]].album
        if len(indices) > 3:
            issues.append(f"Tracks {positions(indices)} share “{album}”. Keep at most three tracks per release.")
        elif len(indices) == 3:
            gaps = [starts[second] - starts[first + 1] for first, second in zip(indices, indices[1:])]
            consecutive = indices[-1] - indices[0] == 2
            if consecutive or (known_durations and max(gaps) < 30_000):
                issues.append(f"Tracks {positions(indices)} share “{album}”. Leave a 30-second break from that release.")
    return list(dict.fromkeys(issues))
