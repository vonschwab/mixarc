"""Read-only local metadata and corroborated recording matches for TIDAL export."""

from __future__ import annotations

import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.string_utils import normalize_artist_name
from src.title_dedupe import VERSION_KEYWORDS

logger = logging.getLogger(__name__)

_VERSION_WORDS = VERSION_KEYWORDS | {
    "arranged", "arrangement", "cover", "karaoke", "recorded", "recording", "rerecorded",
}
_TITLE_SUFFIX = re.compile(r"\s*(?:\(([^()]+)\)|\[([^\[\]]+)\])$")
_YEAR = re.compile(r"(?:19|20)\d\d")
_ALBUM_VERSION = re.compile(
    r"^(?:live|mono|stereo)$|\b(?:live (?:at|from|in)|in concert|remaster(?:ed)?|unplugged|"
    r"karaoke|acoustic|instrumental|re[- ]?record(?:ed|ing))\b"
)
_PACKAGING_LABEL = r"(?:deluxe(?: edition)?|ep)"
_PACKAGING_SUFFIX = re.compile(rf"\s+(?:\({_PACKAGING_LABEL}\)|\[{_PACKAGING_LABEL}\]|- {_PACKAGING_LABEL})$")
_PLACEHOLDER_ARTISTS = {"unknown", "unknown artist", "various artists"}
_CREDIT_SEPARATORS = (", ", " & ", " and ", " feat. ", " featuring ", " with ", "; ")
_CREDIT_JOIN = "(?:" + "|".join(map(re.escape, (", and ", ", & ", *_CREDIT_SEPARATORS))) + ")"
_DISPLAY_LIST_SEPARATOR = re.compile(r", (?:and |& )?| and | & ")
# TIDAL credits the 2017 release to Spencer Radcliffe. Keep the equivalence
# scoped to that release because his solo recordings are a separate catalogue.
_RELEASE_CREDIT_ALIASES = {
    "enjoy the great outdoors": frozenset({"spencer radcliffe", "spencer radcliffe & everyone else"}),
}
# Accommodates catalogue duration rounding and minor encoder silence.
_DURATION_TOLERANCE_MS = 3000
_DISPLAY_CANDIDATES = 8


class CatalogueUnavailable(RuntimeError):
    """The catalogue could not reliably answer this lookup."""

    public_reason = "TIDAL catalogue lookup is temporarily unavailable."


class CatalogueRateLimited(CatalogueUnavailable):
    public_reason = "TIDAL is limiting catalogue requests. Try refreshing the preview shortly."


@dataclass(frozen=True)
class Candidate:
    id: str
    title: str
    artists: tuple[str, ...]
    album: str = ""
    version: str = ""
    duration_ms: int | None = None
    isrc: str | None = None
    albums: tuple[str, ...] = ()


@dataclass(frozen=True)
class Recording:
    id: str
    title: str
    artist: str
    album: str
    version: str
    duration_ms: int | None

    @classmethod
    def from_candidate(cls, candidate: Candidate) -> Recording:
        return cls(
            candidate.id, candidate.title, ", ".join(candidate.artists),
            candidate.album or " · ".join(candidate.albums),
            candidate.version, candidate.duration_ms,
        )


@dataclass(frozen=True)
class MatchRow:
    position: int
    track_id: str | None
    title: str
    artist: str
    status: Literal["matched", "ambiguous", "missing", "unavailable"]
    reason: str
    match: Recording | None = None
    candidates: tuple[Recording, ...] = ()
    local_album: str = ""
    local_duration_ms: int | None = None


@dataclass(frozen=True)
class _LocalTrack:
    title: str
    artist: str
    album: str
    duration_ms: int | None


def _key(value: str) -> str:
    # Keep accents, punctuation, version qualifiers, ensemble names and artist credits.
    return normalize_artist_name(
        value, strip_ensemble=False, strip_collaborations=False, normalize_unicode=False,
    )


def _version_like(value: str) -> bool:
    words = re.findall(r"\b\w+\b", value)
    return bool(_VERSION_WORDS.intersection(words) or any(_YEAR.fullmatch(word) for word in words))


def _split_title(title: str, catalogue_version: str = "") -> tuple[str, frozenset[str]]:
    """Compare tagged versions whether they appear in the title or their own field."""
    base = _key(title)
    catalogue_version = _key(catalogue_version)
    versions = {catalogue_version} if catalogue_version else set()
    while base:
        bracket = _TITLE_SUFFIX.search(base)
        if bracket is not None:
            suffix = (bracket.group(1) or bracket.group(2)).strip()
            prefix = base[:bracket.start()].strip()
        else:
            prefix, separator, suffix = base.rpartition(" - ")
            if not separator:
                break
        if not prefix or not _version_like(suffix):
            break
        base = prefix
        versions.add(suffix)
    return base, frozenset(versions)


def recording_title_key(title: str) -> str:
    return _split_title(title)[0]


def _same_credits(local_artist: str, candidate_artists: tuple[str, ...]) -> bool:
    local = _key(local_artist)
    remote = tuple(_key(artist) for artist in candidate_artists)
    if not local or local in _PLACEHOLDER_ARTISTS or not remote or not all(remote):
        return False
    if len(remote) == 1:
        credit = remote[0]
        if local == credit:
            return True
        # The catalogue sometimes stores an entire credit list as one artist.
        # Treat both strings as lists only if they have comma-separated entries
        # and name at least three artists in the same order.
        if ", " in local and ", " in credit:
            names = _DISPLAY_LIST_SEPARATOR.split(local)
            return len(names) >= 3 and all(names) and names == _DISPLAY_LIST_SEPARATOR.split(credit)
        return False
    return re.fullmatch(_CREDIT_JOIN.join(map(re.escape, remote)), local) is not None


def _corroborates(local: _LocalTrack, candidate: Candidate) -> bool:
    local_album = _key(local.album)
    remote_albums = {_key(album) for album in candidate.albums or (candidate.album,)} - {""}
    have_both_albums = bool(local_album and remote_albums)
    if local.duration_ms and candidate.duration_ms:
        if abs(local.duration_ms - candidate.duration_ms) > _DURATION_TOLERANCE_MS:
            return False
        if not have_both_albums:
            known_albums = (local_album,) if local_album else remote_albums
            return not any(_ALBUM_VERSION.search(album) or _split_title(album)[1] for album in known_albums)
    return have_both_albums and local_album in remote_albums


def _same_release_packaging(local: _LocalTrack, candidate: Candidate) -> bool:
    if not local.duration_ms or not candidate.duration_ms:
        return False
    if abs(local.duration_ms - candidate.duration_ms) > _DURATION_TOLERANCE_MS:
        return False
    album = _PACKAGING_SUFFIX.sub("", _key(local.album))
    return bool(album) and any(
        album == _PACKAGING_SUFFIX.sub("", _key(release)) for release in candidate.albums or (candidate.album,)
    )


def _alternate_credit(local: _LocalTrack, candidate: Candidate) -> Literal["alias", "shortened"] | None:
    if len(candidate.artists) != 1 or not local.duration_ms or not candidate.duration_ms:
        return None
    album = _key(local.album)
    if not album or abs(local.duration_ms - candidate.duration_ms) > _DURATION_TOLERANCE_MS:
        return None
    if album not in {_key(name) for name in candidate.albums or (candidate.album,)}:
        return None

    full = _key(local.artist)
    remote = _key(candidate.artists[0])
    if not remote or remote in _PLACEHOLDER_ARTISTS:
        return None
    if full.removeprefix("the ") == remote.removeprefix("the "):
        return "alias"
    if {full, remote} == _RELEASE_CREDIT_ALIASES.get(album):
        return "alias"
    if any(full.startswith(remote + separator) or remote.startswith(full + separator) for separator in _CREDIT_SEPARATORS):
        return "shortened"
    return None


def _match(
    position: int, track_id: str | None, local: _LocalTrack, reply: Sequence[Candidate],
) -> MatchRow:
    local_title, local_versions = _split_title(local.title)
    candidates_by_identity = tuple(dict.fromkeys(reply))
    id_counts = Counter(candidate.id for candidate in candidates_by_identity)
    related = []
    safe = []
    credit_variants = {}
    for candidate in candidates_by_identity:
        remote_title, remote_versions = _split_title(candidate.title, candidate.version)
        if local_title != remote_title:
            continue
        exact = _same_credits(local.artist, candidate.artists)
        credit_variant = None if exact else _alternate_credit(local, candidate)
        if not exact and credit_variant is None:
            continue
        credit_variants[candidate] = credit_variant
        related.append(candidate)
        if (
            id_counts[candidate.id] == 1
            and local_versions == remote_versions
            and (credit_variant == "alias" or exact and _corroborates(local, candidate))
        ):
            safe.append(candidate)

    identity = (position, track_id, local.title, local.artist)
    if len(safe) == 1:
        reason = (
            "Alternate artist credit corroborated by title, version, release and duration."
            if credit_variants[safe[0]] else "Credited artist, title and version agree with local metadata."
        )
        return MatchRow(
            *identity, "matched", reason,
            match=Recording.from_candidate(safe[0]),
        )
    if not related:
        return MatchRow(*identity, "missing", "The TIDAL search returned no recording with matching title and credits.")

    if len(related) == 1:
        candidate = related[0]
        if (
            id_counts[candidate.id] == 1
            and credit_variants[candidate] is None
            and local_versions == _split_title(candidate.title, candidate.version)[1]
            and _same_release_packaging(local, candidate)
        ):
            return MatchRow(
                *identity, "matched", "Artist, title, version and runtime agree. The album label differs by edition.",
                match=Recording.from_candidate(candidate),
            )

    # Put corroborated versions first. A conflicting document for the same ID
    # cannot be a selectable edition because both documents point to one recording.
    candidates = tuple(
        Recording.from_candidate(candidate)
        for candidate in dict.fromkeys([*safe, *related])
        if id_counts[candidate.id] == 1
    )[:_DISPLAY_CANDIDATES]
    if safe:
        reason = "More than one TIDAL recording agrees with the local version and release details."
    elif candidates and "shortened" in credit_variants.values():
        reason = "TIDAL uses a different artist credit for a related recording. Review it before including it."
    elif len(candidates) == 1:
        reason = "TIDAL returned one candidate with conflicting or incomplete details."
    elif candidates:
        reason = "Related recordings were found with conflicting or incomplete details."
    else:
        reason = "TIDAL reported conflicting details for the same recording."
    return MatchRow(
        *identity, "ambiguous", reason, candidates=candidates,
        local_album=local.album, local_duration_ms=local.duration_ms,
    )


def _read_local(db_path: Path, track_ids: Sequence[str | None]) -> dict[str, _LocalTrack]:
    ids = list(dict.fromkeys(track_id for track_id in track_ids if track_id))
    if not ids:
        return {}
    local = {}
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        # Conservative parameter chunks also support old SQLite builds.
        for offset in range(0, len(ids), 500):
            chunk = ids[offset:offset + 500]
            placeholders = ",".join("?" for _ in chunk)
            for track_id, title, artist, album, duration in db.execute(
                f"""SELECT track_id, title, artist, album, duration_ms
                    FROM tracks WHERE track_id IN ({placeholders})""",
                chunk,
            ):
                local[track_id] = _LocalTrack(
                    (title or "").strip(), (artist or "").strip(), (album or "").strip(),
                    duration if isinstance(duration, int) and duration > 0 else None,
                )
    return local


def preview_matches(
    db_path: Path,
    track_ids: Sequence[str | None],
    lookup: Callable[[str, str], Sequence[Candidate]],
) -> list[MatchRow]:
    """Account for each input position, including repeated tracks and lookup failures.

    The local metadata database stores MusicBrainz IDs without an ISRC or TIDAL crosswalk.
    The catalogue receives only the track title and full credited artist from this database.
    """
    try:
        local = _read_local(db_path, track_ids)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("TIDAL preview could not read local metadata (%s)", type(exc).__name__)
        return [
            MatchRow(position, track_id, "", "", "unavailable", "Local metadata is unavailable.")
            for position, track_id in enumerate(track_ids, 1)
        ]

    result = []
    replies: dict[tuple[str, str], tuple[Candidate, ...] | str] = {}
    for position, track_id in enumerate(track_ids, 1):
        track = local.get(track_id or "")
        if track is None:
            result.append(MatchRow(position, track_id, "", "", "missing", "Local track is missing."))
            continue
        if not recording_title_key(track.title) or _key(track.artist) in _PLACEHOLDER_ARTISTS | {""}:
            result.append(MatchRow(
                position, track_id, track.title, track.artist, "missing",
                "Local title or credited artist is missing.",
            ))
            continue

        query = track.title, track.artist
        if query not in replies:
            try:
                replies[query] = tuple(lookup(*query))
            except CatalogueUnavailable as exc:
                replies[query] = exc.public_reason
        reply = replies[query]
        if isinstance(reply, str):
            result.append(MatchRow(
                position, track_id, track.title, track.artist, "unavailable", reply,
            ))
        else:
            result.append(_match(position, track_id, track, reply))

    logger.info("TIDAL preview results: %s", dict(Counter(row.status for row in result)))
    return result
