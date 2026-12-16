"""Export an album catalog from local audio tags without modifying the library."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
from itertools import chain, islice
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Iterable, Iterator
from unicodedata import normalize

from mutagen import File, MutagenError
from mutagen.apev2 import APEv2, APENoHeaderError


AUDIO_EXTENSIONS = {
    ".aac",
    ".aif",
    ".aiff",
    ".ape",
    ".asf",
    ".dsf",
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".mpc",
    ".oga",
    ".ogg",
    ".opus",
    ".tak",
    ".tta",
    ".wav",
    ".wma",
    ".wv",
}
DISC_FOLDER = re.compile(r"(?:cd|dis[ck])[\s._-]*\d+(?:\s+of\s+\d+)?", re.IGNORECASE)
YEAR = re.compile(r"^(\d{4})(?:\D|$)")
HEADER = ("album_artist", "album", "year", "genres", "local_track_count", "other_track_artists")
FULL_SCAN_INTERVAL = 7 * 24 * 60 * 60
LibraryFile = tuple[os.DirEntry[str], os.DirEntry[str] | None]


@dataclass(frozen=True)
class TrackTags:
    album: str
    album_artist: str
    artists: tuple[str, ...]
    original_year: str
    year: str
    genres: tuple[str, ...]


def key(value: str) -> str:
    return normalize("NFC", " ".join(value.split())).casefold()


def unique(values: Iterable[str]) -> list[str]:
    distinct = {}
    for value in values:
        distinct.setdefault(key(value), value)
    return [distinct[label] for label in sorted(distinct)]


def representative(values: Iterable[str]) -> str:
    values = [value for value in values if value]
    counts = Counter(map(key, values))
    if not counts:
        return ""
    winner = min(counts, key=lambda label: (-counts[label], label))
    spellings = Counter(value for value in values if key(value) == winner)
    return min(spellings, key=lambda value: (-spellings[value], value))


def tag_values(tags, *names: str) -> tuple[str, ...]:
    for name in names:
        raw = tags.get(name)
        if raw is None:
            continue
        values = (raw,) if isinstance(raw, str) else raw
        if cleaned := tuple(text for value in values if (text := str(value).strip())):
            return cleaned
    return ()


def parse_track_tags(tags) -> TrackTags | None:
    if tags is None:
        return None

    def year(*names: str) -> str:
        for value in tag_values(tags, *names):
            if match := YEAR.match(value):
                return match[1]
        return ""

    album = tag_values(tags, "album", "WM/AlbumTitle", "TALB")
    if not album:
        return None
    return TrackTags(
        album=album[0],
        album_artist="; ".join(tag_values(tags, "albumartist", "album artist", "WM/AlbumArtist", "TPE2")),
        artists=tag_values(tags, "artists", "artist", "Author", "TPE1"),
        original_year=year("originaldate", "originalyear", "original release date", "TDOR", "TORY"),
        year=year("date", "year", "WM/Year", "TDRC", "TYER"),
        genres=tag_values(tags, "genre", "WM/Genre", "TCON"),
    )


def read_track(path: Path, sidecar: os.DirEntry[str] | None) -> TrackTags | None:
    if sidecar is not None:
        # Foobar2000's External Tags component stores edited tags in APEv2 sidecars.
        try:
            external = parse_track_tags(APEv2(sidecar.path))
        except APENoHeaderError:
            external = None
        if external is not None:
            return external
    audio = File(path, easy=True)
    return parse_track_tags(audio.tags if audio is not None else None)


def library_files(root: Path) -> Iterator[LibraryFile]:
    pending = [os.fspath(root)]
    while pending:
        with os.scandir(pending.pop()) as directory:
            entries = sorted(directory, key=lambda entry: entry.name)
        files = {}
        folders = []
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                folders.append(entry.path)
            else:
                files[entry.name] = entry
        sidecars = {name.casefold(): entry for name, entry in files.items() if name.lower().endswith(".tag")}
        for name, entry in files.items():
            if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                yield entry, sidecars.get(name.casefold() + ".tag")
        pending.extend(reversed(folders))


def read_tracks(files: Iterable[LibraryFile]) -> Iterator[tuple[Path, TrackTags | None, bool]]:
    def read(entry: LibraryFile) -> tuple[Path, TrackTags | None, bool]:
        audio, sidecar = entry
        path = Path(audio.path)
        try:
            return path, read_track(path, sidecar), False
        except (OSError, MutagenError, ValueError):
            return path, None, True

    # Keep a small batch of reads in flight on large libraries.
    entries = iter(files)
    with ThreadPoolExecutor(max_workers=4) as workers:
        while batch := list(islice(entries, 128)):
            yield from workers.map(read, batch)


def folder_credits(tracks: list[TrackTags]) -> Iterator[tuple[str, TrackTags]]:
    explicit = representative(track.album_artist for track in tracks)
    fallback = ""
    if not explicit:
        credits = ["; ".join(track.artists) for track in tracks if track.artists]
        fallback = representative(credits)
        if fallback and sum(key(credit) == key(fallback) for credit in credits) <= len(credits) / 2:
            fallback = "Various Artists"

    for track in tracks:
        yield track.album_artist or explicit or fallback, track


def album_rows(root: Path, files: Iterable[LibraryFile]) -> tuple[list[tuple[str, str, str, str, int, str]], int]:
    folders: dict[tuple[Path, str], list[TrackTags]] = defaultdict(list)
    scanned = untagged = unreadable = 0
    for path, track, had_read_error in read_tracks(files):
        scanned += 1
        if scanned % 10000 == 0:
            print(f"Read tags for {scanned:,} audio files so far.", flush=True)
        if track is None:
            unreadable += had_read_error
            untagged += not had_read_error
            continue
        folder = path.parent
        if folder != root and DISC_FOLDER.fullmatch(folder.name):
            folder = folder.parent
        folders[folder, key(track.album)].append(track)

    albums: dict[tuple[str, str], list[tuple[str, TrackTags]]] = defaultdict(list)
    for (_, album), tracks in folders.items():
        for credit, track in folder_credits(tracks):
            albums[key(credit), album].append((credit, track))

    print(f"Scanned {scanned:,} audio files, skipped {untagged:,} without album tags and {unreadable:,} unreadable.")
    rows = []
    for _, entries in sorted(albums.items()):
        credits, tracks = zip(*entries)
        credit = representative(credits)
        album_artists = {key(artist) for artist in credit.split("; ")}
        year = representative(track.original_year for track in tracks) or representative(track.year for track in tracks)
        other_artists = unique(
            artist for track in tracks for artist in track.artists if key(artist) not in album_artists
        )
        rows.append(
            (
                credit,
                representative(track.album for track in tracks),
                year,
                "; ".join(unique(chain.from_iterable(track.genres for track in tracks))),
                len(tracks),
                "; ".join(other_artists),
            )
        )
    return rows, unreadable


def csv_value(value: str | int) -> str | int:
    # Treat metadata beginning with a formula prefix as literal text in spreadsheets.
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def library_fingerprint(files: Iterable[LibraryFile]) -> str:
    # DirEntry usually supplies these attributes without opening the file on Windows.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for audio, sidecar in files:
        for entry in (audio, sidecar):
            if entry is not None:
                stat = entry.stat()
                record = (entry.path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                digest.update(repr(record).encode("utf-8", errors="surrogatepass"))
    return digest.hexdigest()


def cached_album_count(state: Path, output: Path, fingerprint: str) -> int | None:
    try:
        # Periodically re-read tags to catch edits that preserve file sizes and timestamps.
        if time.time() - state.stat().st_mtime >= FULL_SCAN_INTERVAL:
            return None
        saved_fingerprint, saved_checksum, album_count = state.read_text(encoding="ascii").splitlines()
        if saved_fingerprint == fingerprint and hashlib.sha256(output.read_bytes()).hexdigest() == saved_checksum:
            return int(album_count)
    except (FileNotFoundError, ValueError):
        pass
    return None


@contextmanager
def atomic_text(path: Path, encoding: str):
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding=encoding, newline="", dir=path.parent, suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            yield handle
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music-dir", required=True, type=Path, help="Foobar2000 library folder to scan")
    parser.add_argument("--output", required=True, type=Path, help="CSV to create or refresh")
    parser.add_argument(
        "--if-changed", action="store_true", help="Reuse a verified export when the library is unchanged"
    )
    args = parser.parse_args()
    root = args.music_dir.resolve()
    output = args.output.resolve()
    if output.suffix.lower() != ".csv" or output.is_relative_to(root):
        parser.error("--output must be a .csv file outside --music-dir")

    try:
        files = library_files(root)
        fingerprint = None
        state = output.with_suffix(".fingerprint")
        if args.if_changed:
            inventory = list(files)
            fingerprint = library_fingerprint(inventory)
            if (count := cached_album_count(state, output, fingerprint)) is not None:
                print(f"Library unchanged. Reusing the verified CSV with {count:,} albums at {output}")
                return 0
            files = iter(inventory)

        rows, unreadable = album_rows(root, files)
        if not rows:
            raise ValueError(f"No tagged albums found under {root}")
        if fingerprint is not None and library_fingerprint(library_files(root)) != fingerprint:
            raise ValueError("Music files changed during the scan. Run the export again after the changes finish.")

        output.parent.mkdir(parents=True, exist_ok=True)
        checksum = None
        with atomic_text(output, "utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            writer.writerows(map(csv_value, row) for row in rows)
            if fingerprint is not None and not unreadable:
                handle.flush()
                checksum = hashlib.sha256(Path(handle.name).read_bytes()).hexdigest()
        if checksum is not None:
            with atomic_text(state, "ascii") as handle:
                handle.write(f"{fingerprint}\n{checksum}\n{len(rows)}\n")
        print(f"Exported {len(rows):,} albums to {output}")
    except (OSError, ValueError) as error:
        print(f"Album export failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
