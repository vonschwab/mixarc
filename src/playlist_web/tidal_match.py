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

# Words that mark a different performance, mix or edit of a song.
_PERFORMANCE_WORDS = frozenset({
    "acapella", "acoustic", "alternate", "arranged", "arrangement", "clean", "cover", "demo", "dub", "early",
    "edit", "extended", "instrumental", "karaoke", "live", "mix", "mono", "orchestral", "outtake", "radio",
    "recorded", "recording", "remix", "reprise", "rerecord", "rerecorded", "rough", "session", "single",
    "stripped", "symphonic", "take", "unplugged",
})
_WORD_FORMS = {"alt": "alternate", "alternative": "alternate", "rmx": "remix"}
# Words that only describe how the same performance was mastered or packaged.
_RELEASE_WORDS = frozenset({
    "album", "anniversary", "bit", "bonus", "deluxe", "digital", "digitally", "edition", "expanded", "explicit",
    "from", "gelder", "hd", "khz", "legacy", "master", "mastering", "original", "previously", "reissue",
    "remaster", "remastered", "remastering", "rudy", "rvg", "special", "stereo", "super", "the", "track",
    "unissued", "unreleased", "van", "version",
})
_RELEASE_NUMBER = re.compile(r"\d+(?:st|nd|rd|th|bit|khz)?")
_VERSION_WORDS = VERSION_KEYWORDS | _PERFORMANCE_WORDS | {
    "mastering", "remastering", "rvg", "unissued", "unreleased",
}
_TITLE_SUFFIX = re.compile(r"\s*(?:\(([^()]+)\)|\[([^\[\]]+)\])$")
_BRACKETED_GUESTS = re.compile(r"\s*[(\[](?:feat\.?|ft\.?|featuring)\s[^()\[\]]*[)\]]")
_OPEN_GUESTS = re.compile(r"(?<=\S)\s+(?:feat\.|featuring)\s.+$")
_DROPPED_G = re.compile(r"\b(\w{2,}in)'(?!\w)")
_YEAR = re.compile(r"(?:19|20)\d\d")
_OTHER_PERFORMANCE_ALBUM = re.compile(
    r"^live$|[(\[]live\b|\b(?:live (?:at|from|in)|in concert|unplugged|karaoke|acoustic|instrumentals?|"
    r"remix(?:es|ed)?|demos|re[- ]?record(?:ed|ing))\b"
)
# Albums whose tracks TIDAL may label live while local tags leave it out.
_VENUE_ALBUM = re.compile(r"\b(?:live|concert|at)\b")
_ALBUM_SUFFIX = re.compile(r"(?:\s+-\s+[^-]*\b(?:anniversary|edition|deluxe|remaster(?:ed)?)\b.*|\s+(?:-\s+)?(?:ep|(?:cd|dis[ck])\s?\d+))$")
_PLACEHOLDER_ARTISTS = {"unknown", "unknown artist", "various artists"}
_CREDIT_SEPARATOR = re.compile(r"\s*[,;]\s*(?:(?:and|&)\s+)?|\s+(?:&|and|feat\.?|ft\.?|featuring|with)\s+")
# Runtimes drift with mastering speed, encoder silence and TIDAL's whole seconds.
# A shared release corroborates the recording, so it may drift further.
_DURATION_TOLERANCE_MS = 3500
_SAME_RELEASE_TOLERANCE_MS = 8000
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
    explicit: bool = False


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
    return normalize_artist_name(
        value, strip_ensemble=False, strip_collaborations=False, normalize_unicode=False,
    )


def _fold(value: str) -> str:
    """Ignore case, accents and punctuation. Different words never compare equal."""
    text = normalize_artist_name(value, strip_ensemble=False, strip_collaborations=False)
    words = _DROPPED_G.sub(r"\1g", text).replace("'", "").replace("&", " and ")
    return " ".join(re.findall(r"\w+", words)) or text


def _version_like(value: str) -> bool:
    words = re.findall(r"\b\w+\b", value)
    return bool(_VERSION_WORDS.intersection(words) or any(_YEAR.fullmatch(word) for word in words))


def _pop_versions(text: str) -> tuple[str, set[str]]:
    """Take trailing version labels such as "(Live)" or "- 2019 Remaster" off a title."""
    versions = set()
    while True:
        bracket = _TITLE_SUFFIX.search(text)
        if bracket is not None:
            prefix, suffix = text[:bracket.start()], bracket.group(1) or bracket.group(2)
        else:
            prefix, _, suffix = text.rpartition(" - ")
        prefix, suffix = prefix.strip(), suffix.strip()
        if not prefix or not _version_like(suffix):
            return text, versions
        text = prefix
        versions.add(suffix)


def _split_title(title: str, catalogue_version: str = "") -> tuple[str, frozenset[str]]:
    """Compare tagged versions whether they appear in the title or their own field."""
    key = _key(title)
    base = _BRACKETED_GUESTS.sub("", key).strip() or key
    catalogue_version = _key(catalogue_version)
    versions = {catalogue_version} if catalogue_version else set()
    guests = _OPEN_GUESTS.search(base)
    if guests is not None:
        # A label can follow the guest's name: "Song feat. Guest (Live)".
        versions |= _pop_versions(guests.group().strip())[1]
        base = base[:guests.start()].strip()
    base, labels = _pop_versions(base)
    return _fold(base), frozenset(versions | labels)


def recording_title_key(title: str) -> str:
    return _split_title(title)[0]


def _performance(versions: frozenset[str]) -> frozenset[str]:
    """The words that set a performance apart, without its mastering and packaging."""
    words = {_WORD_FORMS.get(word, word) for version in versions for word in _fold(version).split()}
    words -= _RELEASE_WORDS
    if all(_RELEASE_NUMBER.fullmatch(word) for word in words):
        return frozenset()
    return frozenset(words)


def _same_performance(local: frozenset[str], remote: frozenset[str]) -> bool:
    if local == remote:
        return True
    marks = local & _PERFORMANCE_WORDS
    return bool(marks) and marks == remote & _PERFORMANCE_WORDS and (local <= remote or remote <= local)


def _credit_names(credit: str) -> frozenset[str]:
    names = (
        _fold(normalize_artist_name(name, strip_collaborations=False, strip_the=True))
        for name in _CREDIT_SEPARATOR.split(_key(credit)) if name
    )
    return frozenset(name for name in names if name)


def _credit_agreement(
    local_artist: str, candidate_artists: tuple[str, ...],
) -> Literal["same", "shortened", "related"] | None:
    """Compare credited names without ensemble suffixes, billing order or a leading "The"."""
    local = _credit_names(local_artist)
    remote = frozenset().union(*map(_credit_names, candidate_artists))
    if _key(local_artist) in _PLACEHOLDER_ARTISTS or not local or not remote or remote & _PLACEHOLDER_ARTISTS:
        return None
    if local == remote:
        return "same"
    if local < remote or remote < local:
        return "shortened"
    words = ({word for name in names for word in name.split() if len(word) > 3} for names in (local, remote))
    return "related" if next(words) & next(words) else None


def _plain_query(track: _LocalTrack) -> tuple[str, str]:
    """The song title without version labels, and the first credited artist."""
    lead = next((name for name in _CREDIT_SEPARATOR.split(_key(track.artist)) if name), track.artist)
    return recording_title_key(track.title), _fold(lead)


def _album_key(album: str) -> str:
    """Drop edition labels. Labels such as (Live) stay, wherever they are listed."""
    key, performance = _key(album), ""
    while (bracket := _TITLE_SUFFIX.search(key)) is not None and bracket.start():
        if _OTHER_PERFORMANCE_ALBUM.search(bracket.group().strip()):
            performance = f"{bracket.group()} {performance}"
        key = key[:bracket.start()].strip()
    return _fold(f"{_ALBUM_SUFFIX.sub('', key) or key} {performance}")


def _same_album(local: str, remote: str) -> bool:
    """Match a release across edition labels, or a name the other one contains."""
    if not local or not remote:
        return False
    short, long = sorted((_album_key(local), _album_key(remote)), key=len)
    return short == long or len(short.split()) > 1 and f" {short} " in f" {long} "


def _other_performance_album(album: str) -> bool:
    return _OTHER_PERFORMANCE_ALBUM.search(_key(album)) is not None


def _runtime_gap(local: _LocalTrack, candidate: Candidate) -> int | None:
    if not local.duration_ms or not candidate.duration_ms:
        return None
    return abs(local.duration_ms - candidate.duration_ms)


def _match_rank(
    local: _LocalTrack, local_versions: frozenset[str], candidate: Candidate, remote_versions: frozenset[str],
    credit: str | None,
) -> tuple[int, ...] | None:
    """Order listings of the local recording, or None if the evidence is incomplete.

    The title already agrees. A matching release or a close runtime must back
    the credited artist. A shortened credit needs both.
    """
    if credit not in {"same", "shortened"}:
        return None
    gap = _runtime_gap(local, candidate)
    remote_albums = candidate.albums or (candidate.album,)
    local_kind = _other_performance_album(local.album)
    comparable = [album for album in remote_albums if _other_performance_album(album) == local_kind]
    same_album = any(_same_album(local.album, album) for album in comparable)

    here, there = _performance(local_versions), _performance(remote_versions)
    if not _same_performance(here, there):
        # Local tags often leave "live" to the album name.
        on_venue_album = _VENUE_ALBUM.search(_key(local.album)) and any(
            _same_album(local.album, album) for album in remote_albums
        )
        if here or there & _PERFORMANCE_WORDS != {"live"} or not on_venue_album:
            return None
        if gap is None or gap > _DURATION_TOLERANCE_MS:
            return None
        same_album = True
    elif not here and not comparable:
        return None
    elif local_kind and not same_album:
        # Another live or remix album is another performance, unless both titles
        # name the same venue, date or remixer, or a compilation repeats the label.
        named = (here & there) - _PERFORMANCE_WORDS
        if not here or not named and len(comparable) == len(remote_albums):
            return None

    if gap is None:
        if not same_album or credit != "same":
            return None
    elif gap > (_SAME_RELEASE_TOLERANCE_MS if same_album else _DURATION_TOLERANCE_MS):
        return None
    if credit == "shortened" and not same_album:
        return None
    return (
        0 if _fold(local.album) in map(_fold, remote_albums) else 1 if same_album else 2,
        _SAME_RELEASE_TOLERANCE_MS if gap is None else gap,
        credit != "same",
        local_versions != remote_versions,
        not candidate.explicit,
    )


def _match(
    position: int, track_id: str | None, local: _LocalTrack, reply: Sequence[Candidate],
) -> MatchRow:
    local_title, local_versions = _split_title(local.title)
    candidates_by_identity = tuple(dict.fromkeys(reply))
    id_counts = Counter(candidate.id for candidate in candidates_by_identity)
    related = []
    loosely_related = []
    ranked = []
    credits = {}
    for candidate in candidates_by_identity:
        remote_title, remote_versions = _split_title(candidate.title, candidate.version)
        if local_title != remote_title:
            continue
        credit = credits[candidate] = _credit_agreement(local.artist, candidate.artists)
        if credit not in {"same", "shortened"}:
            gap = _runtime_gap(local, candidate)
            if credit and gap is not None and gap <= _SAME_RELEASE_TOLERANCE_MS:
                loosely_related.append(candidate)
            continue
        related.append(candidate)
        rank = _match_rank(local, local_versions, candidate, remote_versions, credit)
        if rank is not None and id_counts[candidate.id] == 1:
            ranked.append((rank, candidate))

    identity = (position, track_id, local.title, local.artist)
    if ranked:
        # Equal ranks keep TIDAL's own order.
        rank, best = min(ranked, key=lambda item: item[0])
        if credits[best] == "shortened":
            reason = "Alternate artist credit corroborated by title, version, release and duration."
        elif rank[0] == 2 and local.album and best.albums + (best.album,) != ("",):
            reason = "Artist, title, version and runtime agree. TIDAL lists it on a different release."
        else:
            reason = "Credited artist, title and version agree with local metadata."
        return MatchRow(*identity, "matched", reason, match=Recording.from_candidate(best))

    offered = related or loosely_related
    if not offered:
        return MatchRow(*identity, "missing", "The TIDAL search returned no recording with matching title and credits.")

    # A conflicting document for the same ID cannot be a selectable edition
    # because both documents point to one recording.
    def runtime_order(candidate: Candidate) -> float:
        gap = _runtime_gap(local, candidate)
        return float("inf") if gap is None else gap

    candidates = tuple(
        Recording.from_candidate(candidate)
        for candidate in sorted(offered, key=runtime_order)
        if id_counts[candidate.id] == 1
    )[:_DISPLAY_CANDIDATES]
    if not candidates:
        reason = "TIDAL reported conflicting details for the same recording."
    elif any(credits[candidate] != "same" for candidate in offered):
        reason = "TIDAL uses a different artist credit for a related recording. Review it before including it."
    elif len(candidates) == 1:
        reason = "TIDAL returned one candidate with conflicting or incomplete details."
    else:
        reason = "Related recordings were found with conflicting or incomplete details."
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

    def search(query: tuple[str, str]) -> tuple[Candidate, ...] | str:
        if query not in replies:
            try:
                replies[query] = tuple(lookup(*query))
            except CatalogueUnavailable as exc:
                replies[query] = exc.public_reason
        return replies[query]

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

        reply = search((track.title, track.artist))
        if isinstance(reply, str):
            result.append(MatchRow(
                position, track_id, track.title, track.artist, "unavailable", reply,
            ))
            continue
        row = _match(position, track_id, track, reply)
        plain = _plain_query(track)
        if row.status != "matched" and plain != (_fold(track.title), _fold(track.artist)):
            # Version labels and full-band credits can push the recording off
            # TIDAL's first page. The full tags still decide the match.
            more = search(plain)
            if not isinstance(more, str):
                row = _match(position, track_id, track, (*reply, *more))
        result.append(row)

    logger.info("TIDAL preview results: %s", dict(Counter(row.status for row in result)))
    return result
