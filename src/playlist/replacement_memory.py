"""Replacement memory: a soft lean away from tracks the listener replaced by hand.

The web server records every manual replacement in ``saved_playlists.db`` (table
``replacements``: which track was swapped out, and the seeds of the playlist it was
swapped out of). Generation only READS that table. For every library track that was
replaced out, in the context of seeds S:

    closeness = cosine(centroid of S, centroid of this run's seeds)   (live sonic space)
    ramp      = 0 at or below similarity_floor, 1 at or above similarity_full, linear between
    penalty   = weight * max ramp over that track's rows

The penalty array is bundle-aligned, exactly like ``voice_prob`` for the instrumental
lean, and acts where that lean acts: candidate-pool ranking and the beam. Passes that
cannot score a candidate (tail-DP, edge repair, micro-pier, the terminal greedy fill,
mini-pier waypoints) skip full-strength tracks instead. It is never a ban: a run that
has no other candidate can still use the track. A seed or pier is never penalized, and
a track the listener put IN is recorded but gets no boost.

Spec: docs/superpowers/specs/2026-12-16-saved-playlists-replacement-memory-design.md
(Part C). Tuning: docs/PLAYLIST_ORDERING_TUNING.md, Knob 14.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

STORE_FILENAME = "saved_playlists.db"

# Calibrated 2026-12-16 on the five aired Radio episodes (see the tuning doc, Knob 14):
# disjoint 5-track subsets of one channel's tracklist sit at 0.80-0.95 centroid cosine,
# one-seed swaps and dropped seeds at 0.82-0.99, clearly different channels at -0.4..0.28,
# and unrelated random seed sets at p95 0.41 / p99 0.55.
DEFAULT_SIMILARITY_FLOOR = 0.55
DEFAULT_SIMILARITY_FULL = 0.85
DEFAULT_WEIGHT = 0.50

_ALLOWED_KEYS = frozenset({"enabled", "weight", "similarity_floor", "similarity_full", "store_path"})
_STRONGEST_SHOWN = 5

# Test seam: when set, it wins over every other source of the store path, so a test can
# never read (or be changed by) the listener's real store. tests/conftest.py points it at
# a file that does not exist for every test.
_STORE_PATH_OVERRIDE: Optional[Path] = None


def set_store_path_for_testing(path: Any) -> None:
    global _STORE_PATH_OVERRIDE
    _STORE_PATH_OVERRIDE = None if path is None else Path(path)


# --- config ------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplacementMemoryConfig:
    enabled: bool = True
    weight: float = DEFAULT_WEIGHT
    similarity_floor: float = DEFAULT_SIMILARITY_FLOOR
    similarity_full: float = DEFAULT_SIMILARITY_FULL
    store_path: Optional[str] = None

    @classmethod
    def from_overrides(cls, overrides: Optional[Mapping[str, Any]]) -> "ReplacementMemoryConfig":
        """Read ``playlists.ds_pipeline.replacement_memory`` from the ds overrides.

        Absent section = the defaults (on). A section that cannot act is an error, not a
        silent no-op: an unknown key (a typo), a non-numeric weight, a negative weight or a
        ramp whose floor is not below its top raises ``ValueError``.
        """
        section = (overrides or {}).get("replacement_memory") if isinstance(overrides, Mapping) else None
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise ValueError(
                "playlists.ds_pipeline.replacement_memory must be a mapping "
                f"(enabled/weight/similarity_floor/similarity_full), got {type(section).__name__}"
            )
        unknown = sorted(set(section) - _ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"playlists.ds_pipeline.replacement_memory has unknown key(s) {unknown}; "
                f"allowed: {sorted(_ALLOWED_KEYS)}"
            )
        defaults = cls()
        enabled = section.get("enabled", defaults.enabled)
        if not isinstance(enabled, bool):
            raise ValueError(f"replacement_memory.enabled must be true or false, got {enabled!r}")

        def number(key: str, default: float) -> float:
            value = section.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"replacement_memory.{key} must be a number, got {value!r}")
            return float(value)

        weight = number("weight", defaults.weight)
        if weight < 0.0:
            raise ValueError(f"replacement_memory.weight must be >= 0, got {weight}")
        floor = number("similarity_floor", defaults.similarity_floor)
        full = number("similarity_full", defaults.similarity_full)
        if not floor < full:
            raise ValueError(
                f"replacement_memory.similarity_floor ({floor}) must be below similarity_full ({full}); "
                "the ramp could never rise"
            )
        store = section.get("store_path")
        if store is not None and not isinstance(store, str):
            raise ValueError(f"replacement_memory.store_path must be a path string, got {store!r}")
        return cls(enabled=enabled, weight=weight, similarity_floor=floor, similarity_full=full,
                   store_path=store or None)


def ramp(closeness: float, floor: float, full: float) -> float:
    """0 at or below ``floor``, 1 at or above ``full``, linear between."""
    if closeness <= floor:
        return 0.0
    if closeness >= full:
        return 1.0
    return float((closeness - floor) / (full - floor))


# --- the store ---------------------------------------------------------------------


def default_store_path(metadata_db_path: Optional[str]) -> Path:
    """The web server writes ``<app data folder>/saved_playlists.db``; the metadata
    database lives in that same folder, so resolve beside it."""
    return Path(metadata_db_path or "data/metadata.db").parent / STORE_FILENAME


def resolve_store_path(cfg: ReplacementMemoryConfig, metadata_db_path: Optional[str]) -> Path:
    if _STORE_PATH_OVERRIDE is not None:
        return _STORE_PATH_OVERRIDE
    if cfg.store_path:
        return Path(cfg.store_path)
    return default_store_path(metadata_db_path)


@dataclass(frozen=True)
class ReplacementRow:
    job_id: str
    position: int
    old_track_id: str
    old_artist: str
    old_title: str
    seed_track_ids: tuple[str, ...]


@dataclass(frozen=True)
class RowsResult:
    rows: list[ReplacementRow]
    exists: bool
    error: Optional[str] = None


def _connect_read_only(path: Path) -> sqlite3.Connection:
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=2.0)


def _parse_seed_ids(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    except (TypeError, ValueError):
        return ()
    if not isinstance(data, (list, tuple)):
        return ()
    return tuple(str(item) for item in data if item)


def read_replacement_rows(path: Path) -> RowsResult:
    """Every row of the store's ``replacements`` table, read-only.

    A store that does not exist is the normal first-run state (0 rows, no warning). One
    that exists but cannot be read logs a WARNING and yields 0 rows: replacement memory
    must never fail a generation.
    """
    path = Path(path)
    if not path.exists():
        return RowsResult([], exists=False)
    try:
        con = _connect_read_only(path)
        try:
            cur = con.execute(
                "SELECT job_id, position, old_track_id, old_artist, old_title, seed_track_ids FROM replacements"
            )
            raw_rows = cur.fetchall()
        finally:
            con.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning(
            "Replacement memory: cannot read the store %s (%s); no replacements are applied this run",
            path, exc,
        )
        return RowsResult([], exists=True, error=str(exc))
    rows = [
        ReplacementRow(
            job_id=str(job_id or ""),
            position=int(position or 0),
            old_track_id=str(old_id or ""),
            old_artist=str(old_artist or ""),
            old_title=str(old_title or ""),
            seed_track_ids=_parse_seed_ids(seeds),
        )
        for job_id, position, old_id, old_artist, old_title, seeds in raw_rows
        if old_id
    ]
    return RowsResult(rows, exists=True)


# --- the lean ----------------------------------------------------------------------


def _centroid(X: np.ndarray, indices: Iterable[int]) -> Optional[np.ndarray]:
    """Unit-normalized mean of the unit-normalized rows; None when no row has a direction."""
    acc = None
    count = 0
    for i in indices:
        v = np.asarray(X[int(i)], dtype=np.float64)
        norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm < 1e-12:
            continue
        acc = v / norm if acc is None else acc + v / norm
        count += 1
    if acc is None or count == 0:
        return None
    norm = float(np.linalg.norm(acc))
    if norm < 1e-12:
        return None
    return acc / norm


@dataclass
class ReplacementLean:
    """What replacement memory can do for one run.

    ``penalty`` is bundle-aligned (0 for an unaffected track, up to ``weight`` for a
    full-strength one) and is None whenever nothing acts this run, so every consumer is a
    strict no-op in that case. ``reason`` says why nothing acts when it does not.
    """

    penalty: Optional[np.ndarray]
    weight: float
    enabled: bool = True
    reason: Optional[str] = None
    store_path: Optional[Path] = None
    store_exists: bool = False
    rows_read: int = 0
    rows_ignored: int = 0
    rows_unmatched: int = 0
    leaned: dict[int, float] = field(default_factory=dict)
    labels: dict[int, str] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.penalty is not None

    @property
    def n_leaned(self) -> int:
        return len(self.leaned)

    def blocked_indices(self) -> np.ndarray:
        """Tracks at full strength: the ones passes that cannot score must skip."""
        return full_strength_indices(self.penalty, self.weight)

    def still_in(self, final_indices: Iterable[int]) -> int:
        final = {int(i) for i in final_indices}
        return sum(1 for i in self.leaned if i in final)

    def summary_line(self, final_indices: Iterable[int] = ()) -> str:
        head = "Replacement memory:"
        if not self.enabled:
            return f"{head} off ({self.reason or 'disabled'})"
        if self.reason and self.rows_read == 0:
            return f"{head} rows=0 ({self.reason})"
        if not self.store_exists:
            return f"{head} rows=0 (no store at {self.store_path})"
        parts = [
            f"rows={self.rows_read}",
            f"ignored={self.rows_ignored} (no usable seeds)",
            f"unmatched={self.rows_unmatched} (track not available this run)",
            f"leaned={self.n_leaned}",
        ]
        text = f"{head} " + " ".join(parts)
        if self.leaned:
            top = sorted(self.leaned.items(), key=lambda kv: (-kv[1], kv[0]))[:_STRONGEST_SHOWN]
            names = ", ".join(f"{self.labels.get(i, i)} ({p:.2f})" for i, p in top)
            text += (
                f"; strongest: {names}; {self.still_in(final_indices)} of {self.n_leaned} "
                "still in the playlist"
            )
        elif self.reason:
            text += f" ({self.reason})"
        return text

    def log_summary(self, final_indices: Iterable[int] = ()) -> None:
        logger.info("%s", self.summary_line(final_indices))

    def receipt(self, final_indices: Iterable[int] = ()) -> dict[str, Any]:
        if not self.active:
            return {"enabled": bool(self.enabled), "leaned": 0, "rows": int(self.rows_read),
                    "inactive_reason": self.reason}
        return {
            "enabled": True,
            "rows": int(self.rows_read),
            "rows_ignored": int(self.rows_ignored),
            "leaned": int(self.n_leaned),
            "still_in_playlist": int(self.still_in(final_indices)),
        }


def _label(bundle: Any, idx: int) -> str:
    try:
        return f"{bundle.track_artists[idx]} - {bundle.track_titles[idx]}"
    except Exception:
        return str(idx)


def resolve_replacement_lean(
    bundle: Any,
    seed_indices: Sequence[int],
    *,
    cfg: ReplacementMemoryConfig,
    store_path: Optional[Path] = None,
    metadata_db_path: Optional[str] = None,
    library: Any = None,
) -> ReplacementLean:
    """Read the store and build this run's penalty array.

    ``seed_indices`` are the run's actual seeds/piers (bundle rows). ``library`` is the
    unrestricted bundle, used only to look up the STORED seeds: Radio history and Freshness
    drop recent tracks from ``bundle``, and those are exactly the seeds of the playlists the
    listener edited last. Never raises for a store problem: an unreadable store is a WARNING
    and a lean that does nothing.
    """
    if not cfg.enabled:
        return ReplacementLean(None, cfg.weight, enabled=False, reason="disabled")
    path = Path(store_path) if store_path is not None else resolve_store_path(cfg, metadata_db_path)
    if not cfg.weight > 0.0:
        logger.warning(
            "Replacement memory is enabled but replacement_memory.weight=%s; the lean does nothing this run",
            cfg.weight,
        )
        return ReplacementLean(None, cfg.weight, reason="its weight is zero", store_path=path)

    result = read_replacement_rows(path)
    lean = ReplacementLean(
        None, cfg.weight, store_path=path, store_exists=result.exists, rows_read=len(result.rows),
    )
    if result.error:
        lean.reason = "the store could not be read"
        return lean
    if not result.rows:
        return lean

    X = np.asarray(bundle.X_sonic)
    seed_set = {int(i) for i in seed_indices}
    run_centroid = _centroid(X, seed_set)
    if run_centroid is None:
        logger.warning(
            "Replacement memory: this run's seeds have no usable sonic vector; the lean does nothing this run"
        )
        lean.reason = "no usable seed vectors"
        return lean

    t2i = bundle.track_id_to_index
    library = bundle if library is None else library
    library_t2i, X_library = library.track_id_to_index, np.asarray(library.X_sonic)
    n = int(len(bundle.track_ids))
    penalty = np.zeros(n, dtype=np.float64)
    stored_centroids: dict[tuple[str, ...], Optional[np.ndarray]] = {}
    for r in result.rows:
        old_idx = t2i.get(r.old_track_id)
        if old_idx is None:
            lean.rows_unmatched += 1
            continue
        key = r.seed_track_ids
        if key not in stored_centroids:
            rows = [library_t2i[s] for s in key if s in library_t2i]
            stored_centroids[key] = _centroid(X_library, rows) if rows else None
        stored = stored_centroids[key]
        if stored is None:
            lean.rows_ignored += 1
            continue
        closeness = float(stored @ run_centroid)
        strength = cfg.weight * ramp(closeness, cfg.similarity_floor, cfg.similarity_full)
        if strength > penalty[old_idx]:
            penalty[old_idx] = strength
    for i in seed_set:  # never penalize a seed or pier the listener asked for
        if 0 <= i < n:
            penalty[i] = 0.0
    leaned_idx = np.flatnonzero(penalty > 0.0)
    if leaned_idx.size == 0:
        return lean
    lean.penalty = penalty
    lean.leaned = {int(i): float(penalty[i]) for i in leaned_idx}
    lean.labels = {i: _label(bundle, i) for i in lean.leaned}
    return lean


def propagate_same_song(
    lean: ReplacementLean,
    *,
    universe_indices: Sequence[int],
    track_keys: Sequence[Any],
    key_of: Callable[[int], Any],
    protected: Iterable[int] = (),
) -> Optional[np.ndarray]:
    """A copy of the penalty array where every other version of a replaced song (same
    exact dedupe key, ``identity_keys.track_key``) carries the same lean.

    ``track_keys`` is aligned with ``universe_indices`` (the builder already computes it
    once per generation for its same-song guard, so this adds no per-track work);
    ``key_of`` gives the key of the replaced tracks themselves, which may sit outside the
    universe. ``protected`` (the run's seeds/piers) never receive a penalty.
    """
    if lean.penalty is None:
        return None
    out = lean.penalty.copy()
    by_key: dict[Any, float] = {}
    for idx, pen in lean.leaned.items():
        key = key_of(int(idx))
        if pen > by_key.get(key, 0.0):
            by_key[key] = pen
    skip = {int(i) for i in protected}
    for idx, key in zip(universe_indices, track_keys):
        pen = by_key.get(key)
        if pen and int(idx) not in skip and pen > out[int(idx)]:
            out[int(idx)] = pen
    return out


def full_strength_indices(penalty: Optional[np.ndarray], weight: float) -> np.ndarray:
    """Bundle rows whose lean is at full strength (ramp 1)."""
    if penalty is None or weight <= 0.0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.asarray(penalty) >= weight * (1.0 - 1e-9))


def drop_full_strength(
    candidates: Iterable[int],
    penalty: Optional[np.ndarray],
    *,
    weight: float,
) -> list[int]:
    """``candidates`` without the full-strength replaced tracks, for the passes that
    cannot score (tail-DP, edge repair, micro-pier, the terminal fill, waypoints).

    Never empties the list: when every candidate is a replaced track, the originals are
    returned unchanged, so the lean stays a preference and a run that needs the track can
    still use it.
    """
    items = [int(c) for c in candidates]
    if penalty is None or weight <= 0.0:
        return items
    cut = weight * (1.0 - 1e-9)
    kept = [c for c in items if not penalty[c] >= cut]
    return kept if kept else items
