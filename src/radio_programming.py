"""Radio channel programming rules for one generation.

A Radio channel carries two history rules that are independent of each other and
of everything else that constrains a playlist:

=====================  ==========================================  ==================
Constraint             Scope                                       Where it lives
=====================  ==========================================  ==================
Artist gap             distance between tracks within an episode   pier-bridge beam
Artist diversity       artist frequency within an episode          ``ArtistCapLedger``
Radio artist rotation  artist frequency ACROSS episodes            this module
Radio track cooldown   track repetition across episodes            this module
Freshness              personal listening history (Last.fm)        ``recently_played_filter``
=====================  ==========================================  ==================

Rotation and cooldown read only the channel's *finalized* episodes
(``RadioArchive``). Generating a candidate never writes history.

Enforcement is one hard, pre-order exclusion set: ``RadioProgramming.excluded_track_ids``
becomes ``PlaylistGenerator.radio_excluded_track_ids``, which the generator removes
from every pool before ordering (seed resolution, candidate pool, corridors, widening,
variable bridges, mini-piers, tail-DP, edge repair all draw from what is left). Nothing
downstream can reintroduce an excluded track because it is not in the universe. The
two rules stay separate in the report (``rotation_track_ids`` / ``cooldown_track_ids``)
and are re-checked against the final tracklist by :meth:`RadioProgramming.review`.

Artist identity is ``radio_history.artist_identity_keys`` -- the canonical resolver
One Each uses (alias groups merged, every credited participant counted) -- resolved
from the stored credit against the *current* alias map, so a link added later applies
to past episodes too and a library rescan that reissues track IDs changes nothing.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from src.radio_history import (
    ArchiveHit,
    ArchiveTrack,
    ChannelRules,
    RadioArchive,
    RecentRadioTracks,
    artist_identity_keys,
)

logger = logging.getLogger(__name__)

ARTIST_ROTATION = "artist_rotation"
TRACK_COOLDOWN = "track_cooldown"


def _plural(count: int, noun: str, plural: str | None = None) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {plural or noun + 's'}"


@dataclass(frozen=True)
class EpisodeRef:
    id: str
    number: int | None
    title: str
    aired_on: str

    @property
    def label(self) -> str:
        number = f"episode {self.number}, " if self.number else ""
        return f"“{self.title}” ({number}aired {self.aired_on})"

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "number": self.number, "title": self.title, "aired_on": self.aired_on}


def _why(kind: str) -> str:
    return "artist was featured in" if kind == ARTIST_ROTATION else "track aired in"


@dataclass(frozen=True)
class SeedConflict:
    """An explicitly chosen seed that a channel rule would exclude."""

    kind: str
    track_id: str | None  # None: a seed ARTIST (artist mode), not one track
    artist: str
    title: str
    episode: EpisodeRef
    overridden: bool

    def describe(self) -> str:
        what = f"{self.artist} – {self.title}" if self.title else self.artist
        text = f"Seed {what}: {_why(self.kind)} {self.episode.label}"
        return f"{text} — kept as an explicit seed override" if self.overridden else text

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "track_id": self.track_id, "artist": self.artist, "title": self.title,
                "episode": self.episode.as_dict(), "overridden": self.overridden, "message": self.describe()}


class RadioSeedConflictError(ValueError):
    """A seed conflicts with the channel's history and the channel forbids overrides."""

    def __init__(self, channel_name: str, conflicts: Sequence[SeedConflict]) -> None:
        self.conflicts = tuple(conflicts)
        details = "; ".join(conflict.describe() for conflict in conflicts)
        super().__init__(
            f"Radio channel “{channel_name}” does not allow seed overrides, and "
            f"{_plural(len(conflicts), 'seed')} conflict with its programming history: {details}. "
            "Replace the seed, or turn on “Allow explicit seed overrides” for this channel."
        )


@dataclass(frozen=True)
class ReviewItem:
    kind: str
    track_id: str | None
    position: int  # 1-based position in the final tracklist
    artist: str
    title: str
    episode: EpisodeRef

    def describe(self) -> str:
        return f"track {self.position} ({self.artist} – {self.title}): {_why(self.kind)} {self.episode.label}"


@dataclass
class ProgrammingReview:
    """The final tracklist checked against the channel's rules."""

    artist_overlap: list[ReviewItem] = field(default_factory=list)
    track_overlap: list[ReviewItem] = field(default_factory=list)
    overrides: list[ReviewItem] = field(default_factory=list)
    violations: list[ReviewItem] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """Unexpected violations, in the ``<invariant>: detail`` shape the GUI's degraded notice reads."""
        return [f"radio_{item.kind}_violation: {item.describe()}" for item in self.violations]

    def as_dict(self) -> dict[str, Any]:
        def rows(items: list[ReviewItem]) -> list[dict[str, Any]]:
            return [{"kind": i.kind, "track_id": i.track_id, "position": i.position, "artist": i.artist,
                     "title": i.title, "episode": i.episode.as_dict(), "message": i.describe()} for i in items]

        return {"artist_overlap": len(self.artist_overlap), "track_overlap": len(self.track_overlap),
                "overrides": rows(self.overrides), "violations": rows(self.violations)}


@dataclass(frozen=True)
class RadioProgramming:
    """What a channel's history excludes from the next episode, and why."""

    channel_id: str
    channel_name: str
    rules: ChannelRules
    episode_number: int
    rotation_episodes: tuple[EpisodeRef, ...]
    rotation_artists: Mapping[str, EpisodeRef]  # canonical identity -> latest episode featuring it
    rotation_track_ids: frozenset[str]
    cooldown_track_ids: frozenset[str]
    seed_conflicts: tuple[SeedConflict, ...]
    override_track_ids: frozenset[str]
    override_artist_keys: frozenset[str]
    excluded_track_ids: frozenset[str]
    recent: RecentRadioTracks = field(repr=False, default_factory=lambda: RecentRadioTracks({}, {}))

    # ------------------------------------------------------------------ reporting

    def _rotation_line(self) -> str:
        span = f"previous {_plural(self.rules.artist_cooldown_episodes, 'episode')}"
        if not self.rules.artist_rotation_enabled:
            return f"artist rotation: DISABLED (configured: {span}; inactive)"
        if not self.rotation_episodes:
            return f"artist rotation: ENABLED — {span}: no finalized episode yet, nothing excluded"
        used = ", ".join(ref.label for ref in self.rotation_episodes)
        return (f"artist rotation: ENABLED — {span} [{used}]: "
                f"{_plural(len(self.rotation_artists), 'artist identity', 'artist identities')}, "
                f"{_plural(len(self.rotation_track_ids), 'library track')} excluded")

    def _cooldown_line(self) -> str:
        span = _plural(self.rules.track_cooldown_days, "day")
        if not self.rules.track_cooldown_enabled:
            return f"track cooldown: DISABLED (configured: {span}; inactive)"
        return f"track cooldown: ENABLED — {span}: {_plural(len(self.cooldown_track_ids), 'library track')} excluded"

    def _override_line(self) -> str:
        policy = "allowed, with a warning" if self.rules.allow_seed_overrides else "NOT allowed"
        if not self.seed_conflicts:
            return f"seed overrides: {policy} — no seed conflicts with this channel's history"
        details = "; ".join(conflict.describe() for conflict in self.seed_conflicts)
        return f"seed overrides: {policy} — {_plural(len(self.seed_conflicts), 'seed conflict')}: {details}"

    def describe(self) -> list[str]:
        """Generation-start lines: every rule on its own line, configured vs active."""
        return [
            f"radio channel: {self.channel_name} — Episode {self.episode_number:03d}",
            self._rotation_line(),
            self._cooldown_line(),
            self._override_line(),
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id, "channel_name": self.channel_name, "episode_number": self.episode_number,
            "rules": asdict(self.rules),
            "rotation_episodes": [ref.as_dict() for ref in self.rotation_episodes],
            "artists_excluded": len(self.rotation_artists),
            "rotation_tracks_excluded": len(self.rotation_track_ids),
            "cooldown_tracks_excluded": len(self.cooldown_track_ids),
            "tracks_excluded": len(self.excluded_track_ids),
            "seed_conflicts": [conflict.as_dict() for conflict in self.seed_conflicts],
        }

    def conflict_diagnostic(self) -> str:
        """Appended to a failed generation: the rules that were in force, never relaxed."""
        active = [line for line in (self._rotation_line(), self._cooldown_line()) if "ENABLED" in line]
        if not active:
            return ""
        return (f"Radio channel “{self.channel_name}” programming rules were in force and were not relaxed "
                f"({'; '.join(active)}). If no playlist fits, change the seeds or loosen this channel's "
                "rules under Archives.")

    # ------------------------------------------------------------------ validation

    def _rotation_keys(self, artist: str) -> list[str]:
        return [key for key in artist_identity_keys(artist) if key in self.rotation_artists]

    def review(self, tracks: Iterable[Mapping[str, Any]]) -> ProgrammingReview:
        """Check a final tracklist. An override is an editorial decision; a violation is a bug."""
        review = ProgrammingReview()
        for position, track in enumerate(tracks, 1):
            raw = track.get("rating_key") or track.get("track_id") or track.get("id")
            track_id = str(raw) if raw is not None else None
            artist, title = str(track.get("artist") or ""), str(track.get("title") or "")
            seed_override = track_id is not None and track_id in self.override_track_ids
            keys = self._rotation_keys(artist)
            if keys:
                item = ReviewItem(ARTIST_ROTATION, track_id, position, artist, title, self.rotation_artists[keys[0]])
                review.artist_overlap.append(item)
                intentional = seed_override or all(key in self.override_artist_keys for key in keys)
                (review.overrides if intentional else review.violations).append(item)
            hit = self.recent.match(ArchiveTrack(artist, title, track_id))
            if hit is not None and not hit.pending:
                item = ReviewItem(TRACK_COOLDOWN, track_id, position, artist, title, _ref(hit))
                review.track_overlap.append(item)
                (review.overrides if seed_override else review.violations).append(item)
        logger.info(
            "Radio programming validation | channel=%s episode=%03d | artist_overlap=%d track_overlap=%d "
            "intentional_overrides=%d unexpected_violations=%d",
            self.channel_name, self.episode_number, len(review.artist_overlap), len(review.track_overlap),
            len(review.overrides), len(review.violations),
        )
        for item in review.overrides:
            logger.info("Radio programming validation | intentional override (%s) | %s", item.kind, item.describe())
        for item in review.violations:
            logger.warning("Radio programming validation | UNEXPECTED VIOLATION (%s) | %s", item.kind, item.describe())
        return review


def _ref(hit: ArchiveHit) -> EpisodeRef:
    return EpisodeRef(hit.episode_id, hit.number, hit.episode, hit.aired_on)


def build_programming(
    archive: RadioArchive,
    channel_id: str,
    library_db: Path,
    *,
    seed_track_ids: Iterable[str] = (),
    seed_artists: Iterable[str] = (),
    on: date | None = None,
    enforce: bool = True,
) -> RadioProgramming:
    """Resolve a channel's rules against its finalized history and the local library.

    Read-only on both databases. ``seed_track_ids`` / ``seed_artists`` are the listener's
    explicit choices: a conflicting one is kept as a recorded override when the channel
    allows it (that one track only -- the artist's other songs stay excluded), and
    otherwise raises :class:`RadioSeedConflictError`. ``enforce=False`` reports the
    conflicts without raising, for the pre-generation preview.
    """
    today = on or date.today()
    channel = archive.channel(channel_id)
    if channel is None:
        raise ValueError("Radio channel not found.")
    rules = archive.rules(channel_id)
    finalized = archive.finalized(channel_id)  # newest first
    aired = [episode for episode in finalized if episode.aired_on <= today.isoformat()]

    rotation_episodes: list[EpisodeRef] = []
    rotation_artists: dict[str, EpisodeRef] = {}
    if rules.artist_rotation_enabled:
        for episode in aired[:rules.artist_cooldown_episodes]:
            ref = EpisodeRef(episode.id, episode.number, episode.title, episode.aired_on)
            rotation_episodes.append(ref)
            for track in episode.tracks:
                for key in artist_identity_keys(track.artist):
                    rotation_artists.setdefault(key, ref)
    recent = archive.recent(channel_id, today, include_pending=False)

    seeds = list(dict.fromkeys(str(key) for key in seed_track_ids if key))
    rotation_hits: dict[str, list[str]] = {}
    cooldown_hits: dict[str, ArchiveHit] = {}
    seed_rows: dict[str, tuple[str, str]] = {}
    if rotation_artists or recent.by_id or recent.by_credit:
        keys_of: dict[str, tuple[str, ...]] = {}
        wanted = set(seeds)
        with closing(sqlite3.connect(Path(library_db).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            for raw_id, raw_artist, raw_title in db.execute("SELECT track_id, artist, title FROM tracks"):
                track_id, artist, title = str(raw_id), raw_artist or "", raw_title or ""
                if track_id in wanted:
                    seed_rows[track_id] = (artist, title)
                if rotation_artists:
                    keys = keys_of.get(artist)
                    if keys is None:
                        keys = keys_of[artist] = artist_identity_keys(artist)
                    hit_keys = [key for key in keys if key in rotation_artists]
                    if hit_keys:
                        rotation_hits[track_id] = hit_keys
                hit = recent.match(ArchiveTrack(artist, title, track_id))
                if hit is not None:
                    cooldown_hits[track_id] = hit

    allowed = rules.allow_seed_overrides
    conflicts: list[SeedConflict] = []
    for track_id in seeds:
        artist, title = seed_rows.get(track_id, ("", ""))
        if track_id in rotation_hits:
            conflicts.append(SeedConflict(ARTIST_ROTATION, track_id, artist, title,
                                          rotation_artists[rotation_hits[track_id][0]], allowed))
        if track_id in cooldown_hits:
            conflicts.append(SeedConflict(TRACK_COOLDOWN, track_id, artist, title, _ref(cooldown_hits[track_id]), allowed))
    override_artist_keys: set[str] = set()
    for name in dict.fromkeys(str(name).strip() for name in seed_artists if name and str(name).strip()):
        hit_keys = [key for key in artist_identity_keys(name) if key in rotation_artists]
        if hit_keys:
            conflicts.append(SeedConflict(ARTIST_ROTATION, None, name, "", rotation_artists[hit_keys[0]], allowed))
            if allowed:
                override_artist_keys.update(hit_keys)
    if conflicts and not allowed and enforce:
        raise RadioSeedConflictError(channel["name"], conflicts)

    override_track_ids = frozenset(c.track_id for c in conflicts if c.overridden and c.track_id)
    # A requested seed ARTIST (artist mode) frees that artist's tracks from rotation --
    # the request is the artist. A track stays out if another rotating artist is on it.
    released = {key for key, hits in rotation_hits.items() if all(hit in override_artist_keys for hit in hits)}
    excluded = ((set(rotation_hits) - released) | set(cooldown_hits)) - override_track_ids
    for conflict in conflicts:
        if conflict.overridden:
            logger.warning("Radio seed override | channel=%s | %s", channel["name"], conflict.describe())
    return RadioProgramming(
        channel_id=channel_id, channel_name=channel["name"], rules=rules, episode_number=len(finalized) + 1,
        rotation_episodes=tuple(rotation_episodes), rotation_artists=rotation_artists,
        rotation_track_ids=frozenset(rotation_hits), cooldown_track_ids=frozenset(cooldown_hits),
        seed_conflicts=tuple(conflicts), override_track_ids=override_track_ids,
        override_artist_keys=frozenset(override_artist_keys), excluded_track_ids=frozenset(excluded), recent=recent,
    )
