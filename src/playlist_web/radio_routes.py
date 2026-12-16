"""Local Radio export jobs and confirmed Mixcloud uploads."""

from __future__ import annotations

import logging
import os
import secrets
import shutil
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from src.radio_history import (
    MAX_ARTIST_COOLDOWN_EPISODES,
    MAX_TRACK_COOLDOWN_DAYS,
    ArchiveTrack,
    ChannelRules,
    RadioArchive,
    RecentRadioTracks,
    TrackCredit,
    artist_identity_keys,
    parse_tracklist,
)
from src.radio_programming import ARTIST_ROTATION, TRACK_COOLDOWN, RadioProgramming, build_programming
from src.radio_episodes import (
    EPISODE_FILE,
    MAX_COVER_BYTES,
    MAX_TAG_LENGTH,
    PLAYLIST_FILE,
    ChannelKey,
    CoverFile,
    EpisodeChannel,
    EpisodeFolders,
    EpisodeManifest,
    EpisodeTrack,
    SavedEpisode,
    cover_format,
    mixcloud_show_url,
    show_tags,
)

from .lan_access import LAN_AUTHENTICATED
from .radio_audio import RadioMaster, RadioRenderError, RadioSection, render_radio
from .radio_playlist import AudioFormat, RadioTrack, genre_tag_suggestions, read_tracks, rule_issues
from .server_restart import _is_loopback

PREFIX = "/api/export/radio"
UPLOAD_URL = "https://upload-api.mixcloud.com/"
TOKEN_ENV = "MIXARC_MIXCLOUD_ACCESS_TOKEN"
_COOKIE = "mixarc_radio_owner"
_NO_CACHE = {"Cache-Control": "no-store"}
_FIELDS = {"flac": "audio/flac", "mp3": "audio/mpeg"}
_COVER_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}
_COVER_FILES: tuple[CoverFile, ...] = ("cover.jpg", "cover.png")
logger = logging.getLogger(__name__)


_TrackId = Annotated[str, StringConstraints(min_length=1, max_length=512)]
_Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TAG_LENGTH)]
_CoverId = Annotated[str, StringConstraints(min_length=1, max_length=64)]


class RadioInput(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]
    description: Annotated[str, StringConstraints(max_length=1000)] = ""
    track_ids: list[Annotated[str, StringConstraints(min_length=1, max_length=512)] | None] = Field(
        min_length=1, max_length=500,
    )
    audio_format: AudioFormat = "flac"
    upload: bool = False
    unlisted: bool = True
    radio_channel_id: ChannelKey | None = None
    # Editorial context for the episode history. Seeds are the listener's explicit
    # picks; overrides are tracks they chose to keep although the channel's artist
    # rotation or track cooldown would exclude them (recorded, never silent).
    seed_track_ids: list[_TrackId] = Field(default_factory=list, max_length=500)
    override_track_ids: list[_TrackId] = Field(default_factory=list, max_length=500)
    # Mixcloud show tags chosen by the listener; the channel name is always added first.
    tags: list[_Tag] = Field(default_factory=list, max_length=20)
    # Cover art staged with PUT /cover.
    cover_id: _CoverId | None = None


class UploadOptions(BaseModel):
    """Last changes to a rendered show before it is published. ``None`` keeps what is saved."""

    tags: list[_Tag] | None = Field(default=None, max_length=20)
    cover_id: _CoverId | None = None
    remove_cover: bool = False


class RulesInput(BaseModel):
    artist_rotation_enabled: bool = True
    artist_cooldown_episodes: int = Field(default=1, ge=1, le=MAX_ARTIST_COOLDOWN_EPISODES)
    track_cooldown_enabled: bool = True
    track_cooldown_days: int = Field(default=90, ge=1, le=MAX_TRACK_COOLDOWN_DAYS)
    allow_seed_overrides: bool = True


class ProgrammingInput(BaseModel):
    seed_track_ids: list[_TrackId] = Field(default_factory=list, max_length=500)
    artists: list[Annotated[str, StringConstraints(max_length=512)]] = Field(default_factory=list, max_length=50)


class CorrectionInput(BaseModel):
    aired_on: date


class ChannelInput(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class ArchiveInput(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]
    aired_on: date
    tracklist: Annotated[str, StringConstraints(min_length=1, max_length=100_000)]


class ArchiveResolution(BaseModel):
    aired: bool
    aired_on: date | None = None


class AirDateInput(BaseModel):
    aired_on: date | None = None


class MixcloudUploadError(RuntimeError):
    def __init__(self, message: str, *, uncertain: bool = False) -> None:
        super().__init__(message)
        self.uncertain = uncertain


def _token() -> str:
    return os.getenv(TOKEN_ENV, "").strip()


def _show_url(body: object) -> str | None:
    if not isinstance(body, dict):
        return None
    result = body.get("result", body)
    if not isinstance(result, dict) or result.get("success") is False:
        return None
    key = result.get("key", "")
    url = result.get("url") or ("https://www.mixcloud.com" + key if isinstance(key, str) else "")
    if isinstance(url, str) and mixcloud_show_url(url):
        return url
    return None


def upload_show(master: RadioMaster, body: RadioInput, token: str, tags: tuple[str, ...] = (),
                cover: Path | None = None) -> str:
    fields = {"name": body.title, "description": body.description}
    if body.unlisted:
        fields["unlisted"] = "1"
    for index, tag in enumerate(tags):
        fields[f"tags-{index}-tag"] = tag
    picture: dict = {}
    if cover is not None:
        try:
            picture["picture"] = (cover.name, cover.read_bytes(), _COVER_TYPES[cover.suffix])
        except (OSError, KeyError) as exc:
            raise MixcloudUploadError("MixArc could not read the cover art. Choose it again or remove it.") from exc
    for index, section in enumerate(master.sections):
        fields[f"sections-{index}-artist"] = section.artist
        fields[f"sections-{index}-song"] = section.title
        fields[f"sections-{index}-start_time"] = str(section.start_second)
    uncertain = "Mixcloud did not confirm the upload. Check your Mixcloud shows and drafts before trying again."
    try:
        with master.path.open("rb") as audio, httpx.Client(
            timeout=httpx.Timeout(120, connect=15), follow_redirects=False, trust_env=False,
        ) as client:
            response = client.post(
                UPLOAD_URL, headers={"Authorization": f"Bearer {token}"}, data=fields,
                files={"mp3": (master.path.name, audio, _FIELDS[body.audio_format]), **picture},
            )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise MixcloudUploadError("Could not connect to Mixcloud. Your local render is ready to retry.") from exc
    except (httpx.HTTPError, OSError) as exc:
        raise MixcloudUploadError(uncertain, uncertain=True) from exc
    if response.status_code in {400, 401, 403, 413, 415, 422, 429}:
        if response.status_code in {401, 403} and "retry-after" not in response.headers:
            raise MixcloudUploadError("Mixcloud refused the upload. Check the account and its read-and-write token.")
        if response.status_code == 415:
            raise MixcloudUploadError("Mixcloud refused this file format. Try the MP3 export option.")
        if response.status_code == 429 or "retry-after" in response.headers:
            raise MixcloudUploadError("Mixcloud is limiting uploads. Retry later using this local render.")
        raise MixcloudUploadError(f"Mixcloud rejected the upload (HTTP {response.status_code}).")
    if response.is_success:
        try:
            url = _show_url(response.json())
        except ValueError:
            url = None
        if url:
            return url
    raise MixcloudUploadError(uncertain, uncertain=True)


RadioStatus = Literal["rendering", "ready", "uploading", "uploaded", "failed", "upload_uncertain"]


@dataclass
class _RadioJob:
    id: str
    owner: str
    body: RadioInput
    credits: tuple[ArchiveTrack, ...]
    status: RadioStatus = "rendering"
    master: RadioMaster | None = None
    position: int = 0
    error: str | None = None
    url: str | None = None
    archived: bool = False
    saved: SavedEpisode | None = None
    # track id -> the channel rules that track was explicitly allowed to break.
    overrides: dict[str, list[str]] = field(default_factory=dict)
    # What the show is published with: tags (channel name first) and the cover file beside the audio.
    tags: list[str] = field(default_factory=list)
    cover: CoverFile | None = None
    staged_cover: tuple[str, bytes] | None = None
    genre_tags: list[dict] = field(default_factory=list)

    def snapshot(self) -> dict:
        return {
            "id": self.id, "status": self.status, "title": self.body.title, "unlisted": self.body.unlisted,
            "position": self.position, "count": len(self.body.track_ids), "error": self.error, "url": self.url,
            "duration_ms": self.master.duration_ms if self.master else None,
            "has_audio": self.master is not None, "track_ids": self.body.track_ids, "upload_available": bool(_token()),
            "archived": self.archived,
            "has_playlist": self.saved is not None,
            "channel_id": self.body.radio_channel_id,
            "channel_name": self.saved.manifest.channel.name if self.saved and self.saved.manifest.channel else None,
            "tags": self.tags, "cover": self.cover, "genre_tags": self.genre_tags,
        }


def _check_access(request: Request) -> None:
    if not getattr(request.state, LAN_AUTHENTICATED, False):
        peer = request.client.host if request.client else None
        hostname = request.url.hostname
        if not _is_loopback(peer) or not (hostname == "localhost" or _is_loopback(hostname)):
            raise HTTPException(403, "Open MixArc locally or sign in through its private network access.")
    origin = request.headers.get("origin")
    expected = f"{request.url.scheme}://{request.headers.get('host', '')}"
    if origin is not None and origin != expected:
        raise HTTPException(403, "Start Radio Mode from the MixArc browser tab.")


@dataclass
class _Check:
    """Outcome of the pre-export check. ``issues`` block the export; ``notices`` are
    conflicts the listener explicitly overrode."""

    issues: list[str]
    notices: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    can_override: bool = False
    episode_number: int | None = None

    def overrides(self) -> dict[str, list[str]]:
        kept: dict[str, list[str]] = {}
        for conflict in self.conflicts:
            if conflict["overridden"]:
                kept.setdefault(conflict["track_id"], []).append(conflict["kind"])
        return kept


def _check_history(check: _Check, tracks: Sequence[TrackCredit], allowed: set[str], plan: RadioProgramming,
                   recent: RecentRadioTracks) -> None:
    """Add the channel's history conflicts for ``tracks`` to ``check``. ``allowed`` holds
    the track IDs the listener chose to keep."""
    # In-episode repeats, unconfirmed uploads, and tracks inside the track cooldown.
    check.issues.extend(recent.issues(tracks, allow=allowed))
    span = plan.rules.artist_cooldown_episodes
    for position, track in enumerate(tracks, 1):
        label = f"Track {position} ({track.artist} – {track.title})"
        overridden = track.track_id in allowed
        hit = recent.match(track)
        aired = hit if hit is not None and not hit.pending else None
        if aired is not None:
            message = f"{label} aired in “{aired.episode}” on {aired.aired_on}."
            check.conflicts.append({"kind": TRACK_COOLDOWN, "track_id": track.track_id, "position": position,
                                    "overridden": overridden, "message": message})
            if overridden:
                check.notices.append(f"{message} Kept as an explicit override of the track cooldown.")
        keys = [key for key in artist_identity_keys(track.artist) if key in plan.rotation_artists]
        if keys:
            ref = plan.rotation_artists[keys[0]]
            message = (f"{label}: this artist was featured in “{ref.title}” on {ref.aired_on} and is still in "
                       f"the channel's artist rotation (previous {span} episode{'' if span == 1 else 's'}).")
            check.conflicts.append({"kind": ARTIST_ROTATION, "track_id": track.track_id, "position": position,
                                    "overridden": overridden, "message": message})
            # The same episode already explains the track line above: say it once.
            same_episode = aired is not None and aired.episode_id == ref.id
            if overridden and not same_episode:
                check.notices.append(f"{message} Kept as an explicit override.")
            elif not overridden and not same_episode:
                check.issues.append(message)


def _owner_digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _air_date(value: date | None) -> date:
    day = value or date.today()
    if day > date.today():
        raise HTTPException(422, "Use the date the episode actually aired.")
    return day


def install_radio_routes(app: FastAPI, db_path: Path, folders: EpisodeFolders, archive: RadioArchive) -> None:
    router = APIRouter(prefix=PREFIX)
    lock = Lock()
    jobs: dict[str, _RadioJob] = {}
    # Cover art chosen in the dialog and not yet attached to an episode: id -> (format, bytes).
    covers: dict[str, tuple[str, bytes]] = {}

    def suggestions(track_ids: list[str | None]) -> list[dict]:
        try:
            return genre_tag_suggestions(db_path, track_ids)
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Radio tag suggestions unavailable: could not read published genres (%s).",
                           type(exc).__name__)
            return []

    def staged_cover(cover_id: str | None) -> tuple[str, bytes] | None:
        if cover_id is None:
            return None
        staged = covers.get(cover_id)
        if staged is None:
            raise HTTPException(422, "MixArc no longer has that cover art. Choose the file again.")
        return staged

    def write_cover(directory: Path, staged: tuple[str, bytes] | None) -> CoverFile | None:
        """Make ``staged`` the only cover in the episode folder; ``None`` removes it."""
        kept: CoverFile | None = None
        if staged is not None:
            kept = "cover.png" if staged[0] == "png" else "cover.jpg"
            (directory / kept).write_bytes(staged[1])
        for name in _COVER_FILES:
            if name != kept:
                (directory / name).unlink(missing_ok=True)
        return kept

    def remember(job: _RadioJob) -> None:
        jobs[job.id] = job
        if len(jobs) > 32:
            stale = next(key for key, other in jobs.items()
                         if key != job.id and other.status not in {"rendering", "uploading"})
            del jobs[stale]

    def saved_episode(job_id: str) -> SavedEpisode | None:
        try:
            return next((record for record in folders.records() if record.manifest.id == job_id), None)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not read the Radio episode folders.") from exc

    def authorized_job(request: Request, job_id: str) -> _RadioJob:
        _check_access(request)
        owner = _owner_digest(request.cookies.get(_COOKIE, ""))
        job = jobs.get(job_id)
        if job is None:
            record = saved_episode(job_id)
            if record is not None:
                entry = record.manifest
                if entry.owner_sha256 and compare_digest(owner, entry.owner_sha256) and entry.audio_format:
                    sections = tuple(RadioSection(t.artist, t.title, t.start_second or 0, t.duration_ms) for t in entry.tracks)
                    master = RadioMaster(record.directory / f"show.{entry.audio_format}", entry.duration_ms or 0, sections)
                    body = RadioInput(
                        title=entry.title, description=entry.description, track_ids=[t.track_id for t in entry.tracks],
                        audio_format=entry.audio_format, unlisted=entry.unlisted,
                        radio_channel_id=entry.channel.id if entry.channel else None,
                        seed_track_ids=[t.track_id for t in entry.tracks if t.seed and t.track_id],
                        override_track_ids=[t.track_id for t in entry.tracks if t.overrides and t.track_id],
                        tags=entry.tags,
                    )
                    status: RadioStatus = "uploaded" if entry.mixcloud_url else (
                        "upload_uncertain" if entry.status == "pending" else "ready"
                    )
                    job = _RadioJob(job_id, owner, body, tuple(ArchiveTrack(t.artist, t.title, t.track_id) for t in entry.tracks),
                                    status=status, master=master, position=len(sections), url=entry.mixcloud_url,
                                    archived=entry.status == "aired", saved=record,
                                    overrides={t.track_id: list(t.overrides) for t in entry.tracks
                                               if t.overrides and t.track_id},
                                    tags=list(entry.tags), cover=entry.cover,
                                    genre_tags=suggestions(body.track_ids))
                    remember(job)
        if job is None or not compare_digest(owner, job.owner):
            raise HTTPException(404, "This Radio export is no longer in this browser session.")
        return job

    def update_episode(job: _RadioJob, **changes) -> None:
        record = job.saved
        if record is None:
            raise ValueError("This Radio export has no saved episode.")
        manifest = EpisodeManifest.model_validate({**record.manifest.model_dump(), **changes})
        folders.write_manifest(record.directory, manifest)
        job.saved = SavedEpisode(record.directory, manifest)
        archive.index_episode(manifest, str(record.directory))

    def preflight(body: RadioInput) -> tuple[list[RadioTrack], _Check]:
        """Validate the FINAL tracklist (after any manual substitution or reordering)
        against Mixcloud's rules and the channel's programming history."""
        try:
            tracks, issues = read_tracks(db_path, body.track_ids)
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "MixArc could not read the local library for this export.") from exc
        check = _Check(issues)
        if issues:
            return tracks, check
        check.issues = rule_issues(tracks, [t.duration_ms for t in tracks], body.title, body.description)
        if not body.radio_channel_id:
            return tracks, check
        require_channel(body.radio_channel_id)
        try:
            plan = build_programming(archive, body.radio_channel_id, db_path, enforce=False)
            recent = archive.recent(body.radio_channel_id)
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not check the Radio archive.") from exc
        check.can_override = plan.rules.allow_seed_overrides
        check.episode_number = plan.episode_number
        allowed = set(body.override_track_ids) if check.can_override else set()
        _check_history(check, tracks, allowed, plan, recent)
        return tracks, check

    def require_channel(channel_id: str) -> EpisodeChannel:
        try:
            channel = archive.channel(channel_id)
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not open the Radio channel.") from exc
        if channel is None:
            raise HTTPException(404, "Radio channel not found.")
        return EpisodeChannel.model_validate(channel)

    def busy() -> bool:
        return any(job.status in {"rendering", "uploading"} for job in jobs.values())

    def clear_attempt(job: _RadioJob) -> None:
        if job.saved is not None and job.saved.manifest.status == "draft":
            archive.index_episode(job.saved.manifest)
        else:
            update_episode(job, status="draft", attempted_on=None)

    def publish(job: _RadioJob, master: RadioMaster, token: str) -> None:
        channel = job.body.radio_channel_id
        if not folders.contains(master.path) or not master.path.is_file():
            with lock:
                job.error, job.status = "MixArc could not find the archived audio.", "ready"
            return
        if channel:
            try:
                # Other episodes may have aired since this one was checked for export.
                kept, check = set(job.overrides), _Check([])
                plan = build_programming(archive, channel, db_path, enforce=False)
                _check_history(check, job.credits, kept, plan, archive.recent(channel))
                issues = check.issues
                if issues:
                    remedy = "change or keep" if plan.rules.allow_seed_overrides else "change"
                    issues.append(f"Choose New export to {remedy} these tracks.")
                else:
                    issues = archive.record(channel, job.id, job.body.title, job.credits, pending=True, allow=kept)
            except (sqlite3.Error, OSError, ValueError):
                issues = ["MixArc could not check and save the Radio history. Your audio is ready locally."]
            if issues:
                with lock:
                    job.error, job.status = " ".join(issues), "ready"
                return
        try:
            update_episode(job, status="pending", attempted_on=date.today())
        except (sqlite3.Error, OSError, ValueError):
            try:
                clear_attempt(job)
            except (sqlite3.Error, OSError, ValueError):
                status: RadioStatus = "upload_uncertain"
            else:
                status = "ready"
            with lock:
                job.error, job.status = "MixArc could not save the upload attempt in the archive.", status
            return
        try:
            url = upload_show(master, job.body, token, tuple(job.tags),
                              master.path.with_name(job.cover) if job.cover else None)
        except MixcloudUploadError as exc:
            uncertain = exc.uncertain
            if not uncertain:
                try:
                    clear_attempt(job)
                except (sqlite3.Error, OSError, ValueError):
                    uncertain = True
            with lock:
                job.error = str(exc)
                job.status = "upload_uncertain" if uncertain else "ready"
        except Exception as exc:
            logger.error("Radio upload failed (%s).", type(exc).__name__)
            with lock:
                job.error = "Mixcloud did not confirm this upload. Check your Mixcloud account before retrying."
                job.status = "upload_uncertain"
        else:
            try:
                update_episode(job, mixcloud_url=url)
            except (sqlite3.Error, OSError, ValueError):
                error = "Mixcloud accepted the show. Its link could not be saved in the Radio archive."
            else:
                error = None
            with lock:
                job.url, job.status = url, "uploaded"
                job.error = error

    def render(job: _RadioJob, tracks: list[RadioTrack], token: str) -> None:
        def progress(position: int) -> None:
            with lock:
                job.position = position

        try:
            body = job.body
            channel = require_channel(body.radio_channel_id) if body.radio_channel_id else None
            seeds = set(body.seed_track_ids)
            folder_entry = EpisodeManifest(
                id=job.id, channel=channel, title=body.title, description=body.description, created_on=date.today(),
                owner_sha256=job.owner, unlisted=body.unlisted, audio_format=body.audio_format, tags=job.tags,
                tracks=[EpisodeTrack(track_id=t.track_id, title=t.title, artist=t.artist, album=t.album,
                                     duration_ms=max(0, t.duration_ms), file_path=str(t.path),
                                     album_id=t.album_id, artist_keys=list(artist_identity_keys(t.artist)),
                                     seed=t.track_id in seeds, overrides=job.overrides.get(t.track_id, []))
                        for t in tracks],
            )
            target = folders.destination(folder_entry)
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent, prefix=".render-") as scratch:
                staged = Path(scratch) / "episode"
                master = render_radio(tracks, staged, body.audio_format, body.title, body.description, progress)
                manifest = folder_entry.model_copy(update={
                    "duration_ms": master.duration_ms, "cover": write_cover(staged, job.staged_cover),
                    "tracks": [track.model_copy(update={
                        "start_second": section.start_second,
                        "duration_ms": section.duration_ms or track.duration_ms,
                    }) for track, section in zip(folder_entry.tracks, master.sections, strict=True)],
                })
                folders.write_playlist(staged, manifest)
                folders.write_manifest(staged, manifest)
                staged.rename(target)
            master = replace(master, path=target / master.path.name)
        except Exception as exc:
            logger.error("Radio render failed (%s).", type(exc).__name__)
            with lock:
                job.error = str(exc) if isinstance(exc, RadioRenderError) else "Could not write the Radio export."
                job.status = "failed"
            return
        with lock:
            job.master = master
            job.saved = SavedEpisode(target, manifest)
            job.cover, job.staged_cover = manifest.cover, None
            job.status = "uploading" if token else "ready"
        if token:
            publish(job, master, token)

    @router.post("/preview")
    def preview(body: RadioInput, request: Request, response: Response) -> dict:
        _check_access(request)
        response.headers.update(_NO_CACHE)
        tracks, check = preflight(body)
        return {
            "issues": check.issues, "notices": check.notices, "conflicts": check.conflicts,
            "can_override": check.can_override, "episode_number": check.episode_number,
            "duration_ms": sum(t.duration_ms for t in tracks),
            "render_available": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
            "upload_available": bool(_token()),
            "genre_tags": suggestions(body.track_ids),
        }

    @router.put("/cover")
    async def stage_cover(request: Request, response: Response) -> dict:
        """Hold cover art chosen in the dialog until an episode is rendered or published with it."""
        _check_access(request)
        response.headers.update(_NO_CACHE)
        too_large = HTTPException(413, "Cover art must be 10 MB or smaller.")
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_COVER_BYTES:
            raise too_large
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_COVER_BYTES:
                raise too_large
        kind = cover_format(bytes(data[:16]))
        if kind is None:
            raise HTTPException(415, "Cover art must be a JPEG or PNG image.")
        cover_id = secrets.token_urlsafe(18)
        with lock:
            covers[cover_id] = (kind, bytes(data))
            while len(covers) > 4:
                del covers[next(iter(covers))]
        return {"id": cover_id, "format": kind, "bytes": len(data)}

    @router.post("/jobs", status_code=202)
    def start(body: RadioInput, request: Request, response: Response, tasks: BackgroundTasks) -> dict:
        _check_access(request)
        token = _token() if body.upload else ""
        if body.upload and not token:
            raise HTTPException(503, f"Set {TOKEN_ENV} to connect Mixcloud before uploading.")
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise HTTPException(503, "FFmpeg and ffprobe must be available on the MixArc host.")
        tracks, check = preflight(body)
        if check.issues:
            raise HTTPException(422, " ".join(check.issues))
        channel_name = require_channel(body.radio_channel_id).name if body.radio_channel_id else None
        genre_tags = suggestions(body.track_ids)
        with lock:
            cover = staged_cover(body.cover_id)
            if busy():
                raise HTTPException(409, "A Radio export is already running.")
            owner = request.cookies.get(_COOKIE) or secrets.token_urlsafe(32)
            credits = tuple(ArchiveTrack(t.artist, t.title, t.track_id) for t in tracks)
            job = _RadioJob(secrets.token_urlsafe(18), _owner_digest(owner), body, credits,
                            overrides=check.overrides(), tags=show_tags(channel_name, body.tags),
                            staged_cover=cover, genre_tags=genre_tags)
            remember(job)
            receipt = job.snapshot()
        response.set_cookie(_COOKIE, owner, httponly=True, samesite="strict", secure=request.url.scheme == "https",
                            path=PREFIX)
        response.headers.update(_NO_CACHE)
        tasks.add_task(render, job, tracks, token)
        return receipt

    @router.get("/jobs/{job_id}")
    def status(job_id: str, request: Request, response: Response) -> dict:
        response.headers.update(_NO_CACHE)
        with lock:
            return authorized_job(request, job_id).snapshot()

    @router.get("/jobs/{job_id}/{asset}")
    def download(job_id: str, asset: Literal["audio", "tracklist", "playlist", "cover"],
                 request: Request) -> FileResponse:
        with lock:
            job = authorized_job(request, job_id)
            master, cover = job.master, job.cover
        if master is None:
            raise HTTPException(409, "The local Radio export is still being prepared.")
        if asset == "cover" and cover is None:
            raise HTTPException(404, "This Radio export has no cover art.")
        path = master.path if asset == "audio" else master.path.with_name(
            cover if asset == "cover" and cover else PLAYLIST_FILE if asset == "playlist" else "tracklist.txt"
        )
        if not folders.contains(path) or not path.is_file():
            raise HTTPException(404, "The local export file could not be found.")
        return FileResponse(path, filename=path.name, headers=_NO_CACHE)

    @router.get("/channels")
    def channels(request: Request, response: Response) -> dict:
        _check_access(request)
        response.headers.update(_NO_CACHE)
        try:
            return {"channels": [{**channel, "rules": asdict(archive.rules(channel["id"]))}
                                 for channel in archive.channels()]}
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not read the Radio channels.") from exc

    @router.put("/channels/{channel_id}/rules")
    def save_rules(channel_id: ChannelKey, body: RulesInput, request: Request) -> dict:
        _check_access(request)
        require_channel(channel_id)
        try:
            return asdict(archive.set_rules(channel_id, ChannelRules(**body.model_dump())))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "MixArc could not save the Radio channel's rules.") from exc

    @router.post("/channels/{channel_id}/programming")
    def programming(channel_id: ChannelKey, request: Request, response: Response,
                    body: ProgrammingInput | None = None) -> dict:
        """What the channel's history would exclude from the next episode. Read-only:
        asking, like generating a candidate, never writes history."""
        _check_access(request)
        require_channel(channel_id)
        response.headers.update(_NO_CACHE)
        try:
            return build_programming(
                archive, channel_id, db_path, seed_track_ids=body.seed_track_ids if body else (),
                seed_artists=body.artists if body else (), enforce=False,
            ).summary()
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not read the Radio channel's history.") from exc

    @router.post("/channels", status_code=201)
    def create_channel(body: ChannelInput, request: Request) -> dict:
        _check_access(request)
        try:
            return archive.add_channel(body.name)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "A Radio channel already uses that name.") from exc
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not create the Radio channel.") from exc

    @router.get("/channels/{channel_id}/archive")
    def archive_list(channel_id: ChannelKey, request: Request, response: Response) -> dict:
        _check_access(request)
        require_channel(channel_id)
        response.headers.update(_NO_CACHE)
        try:
            entries = {row["id"]: row for row in archive.episodes(channel_id)}
            owner = _owner_digest(request.cookies.get(_COOKIE, ""))
            for record in folders.records():
                episode = record.manifest
                if episode.channel is None or episode.channel.id != channel_id:
                    continue
                indexed = entries.get(episode.id, {})
                entries[episode.id] = {
                    "id": episode.id, "title": episode.title, "aired_on": episode.aired_on,
                    "created_on": episode.created_on, "status": episode.status, "url": episode.mixcloud_url,
                    "track_count": len(episode.tracks),
                    # Episode numbers count finalized episodes only, in air-date order.
                    "number": indexed.get("number") if episode.status == "aired" else None,
                    "finalized_at": indexed.get("finalized_at") if episode.status == "aired" else None,
                    "duration_ms": episode.duration_ms or indexed.get("duration_ms"),
                    "has_playlist": bool(episode.owner_sha256 and compare_digest(owner, episode.owner_sha256)
                                         and (record.directory / PLAYLIST_FILE).is_file()),
                }
            return {"episodes": sorted(entries.values(), key=lambda row: str(
                row.get("aired_on") or row.get("created_on") or ""
            ), reverse=True)[:100]}
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not read the Radio archive.") from exc

    @router.post("/channels/{channel_id}/archive")
    def archive_import(channel_id: ChannelKey, body: ArchiveInput, request: Request) -> dict:
        _check_access(request)
        require_channel(channel_id)
        with lock:
            if any(job.status == "uploading" and job.body.radio_channel_id == channel_id for job in jobs.values()):
                raise HTTPException(409, "Wait for the current Mixcloud upload before importing another episode.")
            try:
                archive.import_episode(channel_id, body.title, body.aired_on, parse_tracklist(body.tracklist))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except (sqlite3.Error, OSError) as exc:
                raise HTTPException(503, "MixArc could not save the Radio episode.") from exc
        return {"ok": True}

    def refuse_duplicate(channel_id: str, episode_id: str, tracks) -> None:
        try:
            twin = archive.duplicate_of(channel_id, episode_id, tracks)
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not check the Radio archive.") from exc
        if twin is not None:
            raise HTTPException(409, f"This tracklist is already in the channel's history as “{twin.title}” "
                                     f"(aired {twin.aired_on}). Remove that episode first if this one replaces it.")

    @router.get("/channels/{channel_id}/archive/{episode_id}")
    def archive_detail(channel_id: ChannelKey, episode_id: str, request: Request, response: Response) -> dict:
        """One finalized episode with the tracklist that actually aired."""
        _check_access(request)
        require_channel(channel_id)
        response.headers.update(_NO_CACHE)
        try:
            episode = next((e for e in archive.finalized(channel_id) if e.id == episode_id), None)
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "MixArc could not read the Radio archive.") from exc
        if episode is None:
            raise HTTPException(404, "This channel has no finalized episode with that ID.")
        return asdict(episode)

    @router.patch("/channels/{channel_id}/archive/{episode_id}")
    def correct_archive(channel_id: ChannelKey, episode_id: str, body: CorrectionInput, request: Request) -> dict:
        """Correct the air date of a finalized episode. Rotation order follows air dates."""
        _check_access(request)
        require_channel(channel_id)
        day = _air_date(body.aired_on)
        with lock:
            job = jobs.get(episode_id)
            record = job.saved if job is not None and job.saved is not None else saved_episode(episode_id)
            try:
                if record is not None:
                    entry = record.manifest
                    if entry.channel is None or entry.channel.id != channel_id or entry.status != "aired":
                        raise HTTPException(404, "This channel has no finalized episode with that ID.")
                    updated = entry.model_copy(update={"aired_on": day})
                    folders.write_manifest(record.directory, updated)
                    if job is not None:
                        job.saved = SavedEpisode(record.directory, updated)
                    archive.index_episode(updated, str(record.directory))
                elif not archive.set_air_date(channel_id, episode_id, day):
                    raise HTTPException(404, "This channel has no finalized episode with that ID.")
            except (sqlite3.Error, OSError, ValueError) as exc:
                raise HTTPException(503, "MixArc could not update the Radio archive.") from exc
        return {"ok": True}

    @router.delete("/channels/{channel_id}/archive/{episode_id}")
    def remove_archive(channel_id: ChannelKey, episode_id: str, request: Request) -> dict:
        """Take an episode out of the channel's history (finalized by mistake, never aired).

        A rendered episode goes back to a draft and keeps its audio, playlist and
        tracklist. A pasted import has nothing but its record, so the record is deleted.
        Rotation, track cooldown and episode numbers are derived, so they follow at once.
        """
        _check_access(request)
        require_channel(channel_id)
        with lock:
            job = jobs.get(episode_id)
            if job is not None and job.status == "uploading":
                raise HTTPException(409, "Wait for the current Mixcloud upload before removing this episode.")
            record = job.saved if job is not None and job.saved is not None else saved_episode(episode_id)
            try:
                if record is not None:
                    entry = record.manifest
                    if entry.channel is None or entry.channel.id != channel_id or entry.status != "aired":
                        raise HTTPException(404, "This channel has no finalized episode with that ID.")
                    if entry.audio_format is None:
                        (record.directory / EPISODE_FILE).unlink(missing_ok=True)
                        try:
                            record.directory.rmdir()
                        except OSError:
                            pass  # the listener put something else in the folder: leave it
                        archive.remove_episode(channel_id, episode_id)
                    else:
                        updated = EpisodeManifest.model_validate({
                            **entry.model_dump(), "status": "draft", "aired_on": None, "attempted_on": None,
                            "finalized_at": None,
                        })
                        folders.write_manifest(record.directory, updated)
                        if job is not None:
                            job.saved = SavedEpisode(record.directory, updated)
                        archive.index_episode(updated, str(record.directory))
                elif not archive.remove_episode(channel_id, episode_id):
                    raise HTTPException(404, "This channel has no finalized episode with that ID.")
            except (sqlite3.Error, OSError, ValueError) as exc:
                raise HTTPException(503, "MixArc could not update the Radio archive.") from exc
            if job is not None:
                job.archived = False
        return {"ok": True}

    @router.post("/channels/{channel_id}/archive/{episode_id}/resolve")
    def resolve_archive(channel_id: ChannelKey, episode_id: str, body: ArchiveResolution, request: Request) -> dict:
        _check_access(request)
        require_channel(channel_id)
        with lock:
            job = jobs.get(episode_id)
            if job is not None and job.status == "uploading":
                raise HTTPException(409, "This upload cannot be cleared from the archive.")
            record = job.saved if job is not None else saved_episode(episode_id)
            try:
                if record is not None:
                    entry = record.manifest
                    if entry.channel is None or entry.channel.id != channel_id or entry.status != "pending":
                        raise HTTPException(404, "This channel has no pending upload for that episode.")
                    if body.aired:
                        refuse_duplicate(channel_id, episode_id, entry.tracks)
                    updated = EpisodeManifest.model_validate({
                        **entry.model_dump(), "status": "aired" if body.aired else "draft", "attempted_on": None,
                        "aired_on": _air_date(body.aired_on) if body.aired else None,
                        "finalized_at": datetime.now().replace(microsecond=0) if body.aired else None,
                    })
                    folders.write_manifest(record.directory, updated)
                    if job is not None:
                        job.saved = SavedEpisode(record.directory, updated)
                    archive.index_episode(updated, str(record.directory))
                    resolved = True
                else:
                    resolved = archive.resolve(channel_id, episode_id, aired=body.aired,
                                               aired_on=_air_date(body.aired_on) if body.aired else None)
            except (sqlite3.Error, OSError, ValueError) as exc:
                raise HTTPException(503, "MixArc could not update the Radio archive.") from exc
            if not resolved:
                raise HTTPException(404, "This episode no longer has an unconfirmed upload.")
            if job is not None:
                job.archived = body.aired
                job.error = None
                job.status = "uploaded" if job.url else "ready"
        return {"ok": True}

    @router.post("/jobs/{job_id}/archive")
    def archive_render(job_id: str, request: Request, body: AirDateInput | None = None) -> dict:
        with lock:
            job = authorized_job(request, job_id)
            if job.status not in {"ready", "uploaded", "upload_uncertain"} or job.saved is None:
                raise HTTPException(409, "Only a completed Radio episode can be marked as aired.")
            if not job.archived:
                channel_id = job.body.radio_channel_id
                if channel_id:
                    refuse_duplicate(channel_id, job.id, job.saved.manifest.tracks)
                try:
                    # Finalizing is the only step that commits an episode to channel history.
                    update_episode(job, status="aired", aired_on=_air_date(body.aired_on if body else None),
                                   attempted_on=None, mixcloud_url=job.url,
                                   finalized_at=datetime.now().replace(microsecond=0))
                except (sqlite3.Error, OSError, ValueError) as exc:
                    raise HTTPException(503, "MixArc could not save the episode as aired.") from exc
                job.archived = True
            return job.snapshot()

    @router.post("/jobs/{job_id}/upload", status_code=202)
    def retry(job_id: str, request: Request, response: Response, tasks: BackgroundTasks,
              options: UploadOptions | None = None) -> dict:
        response.headers.update(_NO_CACHE)
        with lock:
            job = authorized_job(request, job_id)
            if job.status != "ready" or job.master is None or job.archived or busy():
                raise HTTPException(409, "This Radio export is not available to upload.")
            token = _token()
            if not token:
                raise HTTPException(503, f"Set {TOKEN_ENV} to connect Mixcloud before uploading.")
            if options is not None:
                channel = job.saved.manifest.channel if job.saved else None
                tags = job.tags if options.tags is None else show_tags(channel.name if channel else None, options.tags)
                staged = staged_cover(options.cover_id)
                try:
                    cover = job.cover
                    if staged is not None or options.remove_cover:
                        cover = write_cover(job.master.path.parent, staged)
                    if job.saved is not None:
                        update_episode(job, tags=tags, cover=cover)
                except (sqlite3.Error, OSError, ValueError) as exc:
                    raise HTTPException(503, "MixArc could not save the show's tags and cover art.") from exc
                job.tags, job.cover = tags, cover
            job.error, job.status = None, "uploading"
            tasks.add_task(publish, job, job.master, token)
            return job.snapshot()

    app.include_router(router)
