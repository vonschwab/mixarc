"""Durable, portable Radio episode folders."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, StringConstraints, model_validator

from src.m3u_exporter import write_m3u8

EpisodeKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
ChannelKey = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
EPISODE_FILE = "episode.json"
PLAYLIST_FILE = "playlist.m3u8"


# Mixcloud accepts five tags per show and cover art up to 10.0 MB (JPEG or PNG).
MAX_SHOW_TAGS = 5
MAX_TAG_LENGTH = 50
MAX_COVER_BYTES = 10 * 1024 * 1024
CoverFile = Literal["cover.jpg", "cover.png"]


def show_tags(channel_name: str | None, chosen: list[str]) -> list[str]:
    """The tags a show is published with: its channel name first, so shows can be grouped by
    channel, then the chosen tags, without repeats (whatever their case), five at most."""
    tags: list[str] = []
    seen: set[str] = set()
    for value in ([channel_name] if channel_name else []) + list(chosen):
        tag = " ".join(str(value).split())[:MAX_TAG_LENGTH].strip()
        if tag and tag.casefold() not in seen:
            seen.add(tag.casefold())
            tags.append(tag)
    return tags[:MAX_SHOW_TAGS]


def cover_format(data: bytes) -> Literal["jpg", "png"] | None:
    """The image type by its leading bytes; the browser's stated type is not trusted."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    return None


def mixcloud_show_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return (
        parts.scheme == "https" and parts.netloc in {"www.mixcloud.com", "mixcloud.com"}
        and len(parts.path.strip("/").split("/")) == 2 and not parts.query and not parts.fragment
    )


class EpisodeChannel(BaseModel):
    id: ChannelKey
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class EpisodeTrack(BaseModel):
    track_id: str | None = None
    artist: str
    title: str
    album: str = ""
    file_path: str | None = None
    duration_ms: int = Field(default=0, ge=0)
    start_second: int | None = Field(default=None, ge=0)
    # Programming history (2026-12-14). All optional, so older manifests still load.
    album_id: str | None = None
    # Canonical artist identities when the episode was finalized (aliases merged, one
    # entry per credited participant). A snapshot for history and analytics: rotation
    # re-resolves the credit against the current alias map.
    artist_keys: list[str] = Field(default_factory=list)
    seed: bool = False
    # Programming rules this track was knowingly allowed to break.
    overrides: list[Literal["artist_rotation", "track_cooldown"]] = Field(default_factory=list)


class EpisodeManifest(BaseModel):
    version: Literal[1] = 1
    id: EpisodeKey
    channel: EpisodeChannel | None
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]
    created_on: date
    status: Literal["draft", "pending", "aired"] = "draft"
    aired_on: date | None = None
    # When the episode was committed to channel history; aired_on is the broadcast date.
    finalized_at: datetime | None = None
    attempted_on: date | None = None
    mixcloud_url: str | None = None
    description: str = ""
    unlisted: bool = True
    # Mixcloud show tags (channel name first) and the cover art kept beside the audio.
    tags: list[Annotated[str, StringConstraints(min_length=1, max_length=MAX_TAG_LENGTH)]] = Field(
        default_factory=list, max_length=MAX_SHOW_TAGS)
    cover: CoverFile | None = None
    owner_sha256: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")] | None = None
    audio_format: Literal["flac", "mp3"] | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    tracks: list[EpisodeTrack] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_state(self) -> EpisodeManifest:
        if (self.status == "aired") != (self.aired_on is not None):
            raise ValueError("Only aired episodes have an air date.")
        if (self.status == "pending") != (self.attempted_on is not None):
            raise ValueError("Only pending episodes have an upload attempt date.")
        if self.mixcloud_url and not mixcloud_show_url(self.mixcloud_url):
            raise ValueError("Invalid Mixcloud show URL.")
        return self


@dataclass(frozen=True)
class SavedEpisode:
    directory: Path
    manifest: EpisodeManifest


def _slug(value: str) -> str:
    text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:48].rstrip("-") or "episode"


class EpisodeFolders:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = Lock()

    def contains(self, path: Path) -> bool:
        return path.resolve().is_relative_to(self.root)

    def records(self) -> list[SavedEpisode]:
        with self._lock:
            return self._read_records()

    def _read_records(self) -> list[SavedEpisode]:
        records: list[SavedEpisode] = []
        seen: set[str] = set()
        for path in sorted(self.root.glob(f"*/*/{EPISODE_FILE}")):
            if not self.contains(path):
                continue
            try:
                with path.open("rb") as stream:
                    manifest = EpisodeManifest.model_validate_json(stream.read(4_000_000))
            except ValueError as exc:
                raise ValueError(f"Invalid Radio episode manifest in {path.parent.name}.") from exc
            if manifest.id in seen:
                raise ValueError(f"Multiple Radio folders contain episode {manifest.id}.")
            seen.add(manifest.id)
            records.append(SavedEpisode(path.parent, manifest))
        return records

    def destination(self, manifest: EpisodeManifest) -> Path:
        channel = manifest.channel
        parent = self.root / (f"{_slug(channel.name)}--{channel.id[:8]}" if channel else "_unassigned")
        if channel and not parent.is_dir():
            for record in self.records():
                stored_channel = record.manifest.channel
                if stored_channel and stored_channel.id == channel.id:
                    parent = record.directory.parent
                    break
        folder = parent / f"{manifest.created_on.isoformat()}-{_slug(manifest.title)}--{manifest.id}"
        if not self.contains(folder):
            raise ValueError("The Radio episode folder is outside the archive.")
        return folder

    def write_manifest(self, directory: Path, manifest: EpisodeManifest) -> None:
        path = directory / EPISODE_FILE
        tmp: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(manifest.model_dump_json(indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            with self._lock:
                tmp.replace(path)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)

    @staticmethod
    def write_playlist(directory: Path, manifest: EpisodeManifest) -> None:
        entries = []
        for track in manifest.tracks:
            if not track.file_path:
                raise ValueError("The Radio playlist needs a saved path for every track.")
            filename = track.file_path
            if "\n" in filename or "\r" in filename:
                filename = Path(filename).as_uri()
            entries.append((" ".join(track.artist.split()), " ".join(track.title.split()), track.duration_ms, filename))
        write_m3u8(directory / PLAYLIST_FILE, entries)
