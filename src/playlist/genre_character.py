"""Sonic selection for a named genre, independent of playlist transitions."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import RidgeClassifier

from src.cancellation import raise_if_cancelled
from src.features.artifacts import load_artifact_bundle
from src.genre.authority import canonical_genre_names, resolved_genres_by_album
from src.playlist import genre_mode
from src.playlist.artist_aliases import get_active_map
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.taxonomy_steering import get_taxonomy_steering

_ARTIST_SHARE = 1 / 3


@dataclass(frozen=True)
class CharacterSettings:
    pool_per_track: int = 8
    discovery_fraction: float = 0.25
    artist_weight: float = 0.20
    release_weight: float = 0.08
    short_length: int = 10

    @classmethod
    def from_config(cls, raw: dict) -> CharacterSettings:
        settings = cls(
            pool_per_track=int(raw.get("pool_per_track", 8)),
            discovery_fraction=float(raw.get("discovery_fraction", 0.25)),
            artist_weight=float(raw.get("artist_weight", 0.20)),
            release_weight=float(raw.get("release_weight", 0.08)),
            short_length=int(raw.get("short_length", 10)),
        )
        for key, value, minimum, maximum in (
            ("pool_per_track", settings.pool_per_track, 2, 40),
            ("discovery_fraction", settings.discovery_fraction, 0, 1),
            ("artist_weight", settings.artist_weight, 0, 1),
            ("release_weight", settings.release_weight, 0, 1),
            ("short_length", settings.short_length, 2, 12),
        ):
            if not minimum <= value <= maximum:
                raise ValueError(f"playlists.genre_playlist.character.{key} must be between {minimum} and {maximum}")
        return settings


@dataclass(frozen=True)
class _Track:
    track_id: str
    album: str
    artist: int
    recording: str
    duration_ms: int


@dataclass(frozen=True)
class _Catalog:
    tracks: tuple[_Track, ...]
    audio: np.ndarray
    artists: np.ndarray
    tags: dict[str, set[str]]
    names: dict[str, str]
    valid_audio: np.ndarray


@dataclass(frozen=True)
class _Candidate:
    track: _Track
    tagged: bool
    artist_share: float
    sound: float
    discovery: bool

    @property
    def established(self) -> bool:
        return self.artist_share >= _ARTIST_SHARE


@dataclass(frozen=True)
class CharacterProfile:
    candidates: tuple[_Candidate, ...]
    reference_artists: int
    reference_tracks: int
    validation_auc: float | None
    fallback_reason: str | None = None

    def shortlist(
        self, track_count: int, settings: CharacterSettings, *, excluded_track_ids: frozenset[str] = frozenset(),
    ) -> CharacterShortlist:
        eligible = self.candidates
        if excluded_track_ids:
            eligible = tuple(c for c in eligible if c.track.track_id not in excluded_track_ids)
        order = sorted(
            eligible,
            key=lambda c: (
                -(c.sound + settings.artist_weight * c.artist_share**0.5 + settings.release_weight * c.tagged)
            ),
        )
        core = [c for c in order if (c.tagged or c.established) and c.sound >= 0.18]
        limit = track_count * settings.pool_per_track
        core_tracks = _balanced(core, per_artist=5, per_album=3, limit=limit)
        if len(core_tracks) < track_count * 2:
            core = [c for c in order if c.tagged or (c.established and c.sound >= 0.18)]
            core_tracks = _balanced(core, per_artist=5, per_album=3, limit=limit)
        discovery_count = int(track_count * settings.discovery_fraction)
        discoveries = _balanced(
            [c for c in order if c.discovery],
            per_artist=1,
            per_album=1,
            limit=discovery_count,
        )
        approved = {c.track.track_id for c in (*core_tracks, *discoveries)}
        return CharacterShortlist(tuple(c for c in order if c.track.track_id in approved))


@dataclass(frozen=True)
class CharacterShortlist:
    candidates: tuple[_Candidate, ...]

    @property
    def track_ids(self) -> tuple[str, ...]:
        return tuple(c.track.track_id for c in self.candidates)

    def anchors(self, count: int) -> tuple[str, ...]:
        return tuple(c.track.track_id for c in self.candidates if c.tagged)[: max(40, count * 3)]

    def diagnostics(self, ids) -> dict:
        present = set(ids)
        candidates = [c for c in self.candidates if c.track.track_id in present]
        return {
            "tagged": sum(c.tagged for c in candidates),
            "established_artist": sum(c.established for c in candidates),
            "discovery": sum(c.discovery for c in candidates),
            "distinct_artists": len({c.track.artist for c in candidates}),
        }


def _file_revision(path: Path) -> tuple[int, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


def load_character_profile(
    db_path: str,
    artifact_path: str,
    sonic_variant_override: str | None,
    family: set[str],
    genre_name: str,
    *,
    min_seconds: int,
    max_seconds: int,
) -> CharacterProfile:
    db = Path(db_path).resolve()
    artifact = Path(artifact_path).resolve()
    revision = (_file_revision(db), _file_revision(Path(f"{db}-wal")), _file_revision(artifact))
    aliases = tuple(sorted(get_active_map().alias_key.items()))
    catalog_key = str(db), str(artifact), sonic_variant_override, revision, aliases
    return _fit_profile(catalog_key, frozenset(family), genre_name, min_seconds, max_seconds)


@lru_cache(maxsize=1)
def _read_catalog(catalog_key) -> _Catalog:
    db, artifact, variant, _revision, aliases = catalog_key
    bundle = load_artifact_bundle(artifact, sonic_variant_override=variant or None)
    with closing(sqlite3.connect(Path(db).as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        rows = dict(
            (track_id, (album_id, duration_ms))
            for track_id, album_id, duration_ms in conn.execute(
                "SELECT track_id, album_id, duration_ms FROM tracks "
                "WHERE is_blacklisted = 0 AND file_path IS NOT NULL AND file_path != ''"
            )
        )
        tags = {
            album: {row.genre_id for row in genres if row.assignment_layer in {"observed_leaf", "legacy"}}
            for album, genres in resolved_genres_by_album(conn).items()
        }
        names = canonical_genre_names(conn)

    identities = [identity_keys_for_index(bundle, i) for i in range(len(bundle.track_ids))]
    alias_map = dict(aliases)
    _, artists = np.unique(
        [alias_map.get(key.artist_key, key.artist_key) for key in identities],
        return_inverse=True,
    )
    tracks = []
    for i, raw_id in enumerate(bundle.track_ids):
        tid = str(raw_id)
        album, duration = rows.get(tid, ("", 0))
        tracks.append(_Track(tid, album or "", int(artists[i]), identities[i].title_key, duration or 0))
    audio = np.asarray(bundle.X_sonic, dtype=np.float32).copy()
    finite = np.isfinite(audio).all(axis=1)
    audio[~finite] = 0
    if finite.any():
        audio -= audio.sum(axis=0) / int(finite.sum())
    norms = np.linalg.norm(audio, axis=1)
    valid = finite & (norms > 1e-8)
    np.divide(audio, norms[:, None], out=audio, where=valid[:, None])
    audio[~valid] = 0
    return _Catalog(tuple(tracks), audio, artists, tags, names, valid)


def _balanced(candidates, *, per_artist: int, per_album: int, limit: int):
    if limit <= 0:
        return []
    artists: Counter = Counter()
    albums: Counter = Counter()
    recordings = set()
    selected = []
    for candidate in candidates:
        track = candidate.track
        key = track.artist, track.recording
        if artists[track.artist] >= per_artist or albums[track.album] >= per_album or key in recordings:
            continue
        artists[track.artist] += 1
        albums[track.album] += 1
        recordings.add(key)
        selected.append(candidate)
        if len(selected) == limit:
            break
    return selected


@dataclass(frozen=True)
class _Reference:
    index: int
    track: _Track


def _reference_indices(catalog, order, *, per_artist: int, per_album: int, limit: int) -> np.ndarray:
    selected = _balanced(
        (_Reference(i, catalog.tracks[i]) for i in order),
        per_artist=per_artist,
        per_album=per_album,
        limit=limit,
    )
    return np.array([r.index for r in selected], dtype=int)


def _artist_share(catalog, ready, member):
    releases = defaultdict(set)
    tagged = defaultdict(set)
    for i in np.flatnonzero(ready):
        t = catalog.tracks[i]
        if catalog.tags.get(t.album):
            releases[t.artist].add(t.album)
            if member[i]:
                tagged[t.artist].add(t.album)
    return np.array([len(tagged[a]) / (len(releases[a]) + 1) for a in catalog.artists])


def _reference_support(catalog, references) -> np.ndarray:
    """Average the three best matches from distinct artists other than the query artist."""
    refs = references[np.argsort(catalog.artists[references], kind="stable")]
    artists, starts = np.unique(catalog.artists[refs], return_index=True)
    group_for_artist = np.full(int(catalog.artists.max()) + 1, -1, dtype=int)
    group_for_artist[artists] = np.arange(len(artists))
    reference_audio = catalog.audio[refs].T.copy()
    scores = np.empty(len(catalog.tracks), dtype=np.float32)
    for start in range(0, len(scores), 1024):
        raise_if_cancelled()
        stop = min(start + 1024, len(scores))
        similarities = catalog.audio[start:stop] @ reference_audio
        grouped = np.maximum.reduceat(similarities, starts, axis=1)
        own = group_for_artist[catalog.artists[start:stop]]
        present = np.flatnonzero(own >= 0)
        grouped[present, own[present]] = -np.inf
        scores[start:stop] = np.partition(grouped, -3, axis=1)[:, -3:].mean(axis=1)
    return scores


def _auc(positive, negative) -> float:
    ranks = rankdata(np.r_[positive, negative])
    p, n = len(positive), len(negative)
    return float((ranks[:p].sum() - p * (p + 1) / 2) / (p * n))


def _cross_fit(catalog, positive, nearby, negative_limit, rng):
    """Score every track with a model trained without any tracks by its artist."""
    groups = rng.integers(0, 3, size=int(catalog.artists.max()) + 1)
    scores = np.empty(len(catalog.tracks))
    aucs = []
    for fold in range(3):
        raise_if_cancelled()
        held = groups[catalog.artists] == fold
        pos_train, pos_test = positive[~held[positive]], positive[held[positive]]
        if len(set(catalog.artists[pos_train])) < 4 or not len(pos_test):
            return None, None
        neg_test = _reference_indices(
            catalog,
            rng.permutation(np.flatnonzero(nearby & held)),
            per_artist=3,
            per_album=2,
            limit=max(30, len(pos_test) * 2),
        )
        neg_train = _reference_indices(
            catalog,
            rng.permutation(np.flatnonzero(nearby & ~held)),
            per_artist=5,
            per_album=2,
            limit=negative_limit,
        )
        if not len(neg_train):
            return None, None
        training = np.r_[pos_train, neg_train]
        labels = np.r_[np.ones(len(pos_train)), np.zeros(len(neg_train))]
        counts = Counter(catalog.artists[training])
        weights = np.array([1 / counts[a] for a in catalog.artists[training]])
        for mask in (labels == 0, labels == 1):
            weights[mask] *= len(weights) / (2 * weights[mask].sum())
        model = RidgeClassifier(alpha=2.0)
        model.fit(catalog.audio[training], labels, sample_weight=weights)
        scores[held] = model.decision_function(catalog.audio[held])
        if len(neg_test):
            aucs.append(_auc(scores[pos_test], scores[neg_test]))
    return scores, float(np.mean(aucs)) if aucs else None


def _published_only(catalog, ready, member, share, refs, artist_count, reason):
    candidates = tuple(
        _Candidate(catalog.tracks[i], True, float(share[i]), 0.0, False) for i in np.flatnonzero(ready & member)
    )
    return CharacterProfile(candidates, artist_count, len(refs), None, reason)


@lru_cache(maxsize=8)
def _fit_profile(catalog_key, family, genre_name, min_seconds, max_seconds):
    catalog = _read_catalog(catalog_key)
    rng = np.random.default_rng(1441)
    ready = catalog.valid_audio & np.array(
        [bool(t.album and min_seconds * 1000 <= t.duration_ms <= max_seconds * 1000) for t in catalog.tracks],
        dtype=bool,
    )
    member = np.array([bool(catalog.tags.get(t.album, set()) & family) for t in catalog.tracks], dtype=bool)
    known = np.array([bool(catalog.tags.get(t.album)) for t in catalog.tracks], dtype=bool)
    share = _artist_share(catalog, ready, member)
    positive = _reference_indices(
        catalog,
        rng.permutation(np.flatnonzero(ready & member)),
        per_artist=6,
        per_album=3,
        limit=1050,
    )
    artist_count = len(set(catalog.artists[positive]))
    if artist_count < 6:
        return _published_only(catalog, ready, member, share, positive, artist_count, "too few reference artists")

    similar = _reference_support(catalog, positive)
    eligible_negative = ready & known & (share == 0)
    order = np.argsort(-similar, kind="stable")
    hard_negative = _reference_indices(
        catalog,
        order[eligible_negative[order]],
        per_artist=5,
        per_album=2,
        limit=min(1000, max(150, 2 * len(positive))),
    )
    related = (
        set(
            genre_mode.neighbors_above_threshold(
                get_taxonomy_steering(),
                genre_name,
                catalog.names,
                0.08,
            )
        )
        - family
    )
    nearby = eligible_negative & np.array([bool(catalog.tags.get(t.album, set()) & related) for t in catalog.tracks])
    if not len(hard_negative) or not nearby.any():
        return _published_only(
            catalog, ready, member, share, positive, artist_count, "too few examples from related genres"
        )
    margin, auc = _cross_fit(catalog, positive, nearby, len(hard_negative), rng)
    if margin is None or auc is None or auc <= 0.5:
        return _published_only(
            catalog,
            ready,
            member,
            share,
            positive,
            artist_count,
            "the audio model did not separate genres on held-out artists",
        )

    rank = np.searchsorted(np.sort(margin[positive]), margin, side="right") / len(positive)
    support = np.searchsorted(np.sort(similar[positive]), similar, side="right") / len(positive)
    sound = 0.8 * rank + 0.2 * support
    established = share >= _ARTIST_SHARE
    discover = (
        ~(member | established)
        & (similar >= np.quantile(similar[positive], 0.55))
        & (margin >= max(np.quantile(margin[positive], 0.75), np.quantile(margin[hard_negative], 0.90)))
    )
    candidates = tuple(
        _Candidate(catalog.tracks[i], bool(member[i]), float(share[i]), float(sound[i]), bool(discover[i]))
        for i in np.flatnonzero(ready & (member | (established & (sound >= 0.18)) | discover))
    )
    return CharacterProfile(candidates, artist_count, len(positive), auc)
