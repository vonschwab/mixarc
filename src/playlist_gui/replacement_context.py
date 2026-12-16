"""What the worker needs to score replacements for a past generation.

A generation leaves a ``_LastGenerationCache`` in the worker (artifact arrays, BPM,
candidate pool, scoring context). It lives in memory, so after a restart Replace used
to fail. This module (a) fills a cache from a generation's results, the one path both
the live cache and a rebuilt one go through, so their suggestions cannot drift, and
(b) persists just enough to rebuild it: ``data/replacement_context.db``, owned by the
worker process. The web server owns ``saved_playlists.db`` and tells the worker where
both live, so the two always agree on the data folder.

Stored per job: artifact path and which sonic space to read from it, library DB path, the
original track ids, the candidate pool as track IDS (Radio exclusions already applied),
the transition scoring scalars, the transition floor and the artist rules. Never arrays: BPM and the artifact bundle are
reloaded, so an artifact rebuilt since (other row order, extra tracks) still works.
"""

from __future__ import annotations

import json
import sqlite3
import time
import zlib
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

# Newest contexts kept (one per generation shown in the job list, plus slack).
MAX_CONTEXTS = 300
_VERSION = 1

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS contexts ("
    " job_id TEXT PRIMARY KEY, created_at REAL NOT NULL, context_z BLOB NOT NULL)"
)

_GONE = "Re-run it to find new candidates."


class ReplacementContextError(Exception):
    """The stored context cannot be turned back into a cache; the message is for the listener."""


def transition_options(bundle: Any, scalars: dict[str, Any]) -> dict[str, Any]:
    """Arguments for ``build_transition_metric_context``: the bundle's arrays + stored scalars."""
    return dict(
        X_sonic=bundle.X_sonic,
        X_start=bundle.X_sonic_start,
        X_mid=bundle.X_sonic_mid,
        X_end=bundle.X_sonic_end,
        sonic_centering=getattr(bundle, "sonic_centering", None),
        **scalars,
    )


def load_bpm(bundle: Any, db_path: str, warn: Callable[[str], None]) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(perceptual BPM, tempo stability) aligned to ``bundle``'s rows, or Nones with a warning."""
    from src.playlist.bpm_loader import load_bpm_arrays

    try:
        arrays = load_bpm_arrays(bundle.track_ids, db_path=db_path)
        return arrays.get("perceptual_bpm"), arrays.get("tempo_stability")
    except Exception as exc:
        warn(f"Replacement cache BPM load failed: {exc}")
        return None, None


def fill_cache(
    cache: Any,
    *,
    bundle: Any,
    db_path: str,
    artifact_path: str,
    playlist_name: str,
    playlist_track_ids: list[str],
    candidate_pool_indices: np.ndarray,
    transition_scalars: dict[str, Any],
    transition_floor: float,
    artist_rules: dict[str, Any],
    bpm: tuple[Optional[np.ndarray], Optional[np.ndarray]],
) -> None:
    """Populate a ``_LastGenerationCache`` from a bundle plus a generation's results."""
    cache.playlist_id = playlist_name
    cache.db_path = str(db_path)
    cache.artifact_path = str(artifact_path)
    cache.track_ids = bundle.track_ids
    cache.artist_keys = bundle.artist_keys
    cache.X_sonic = bundle.X_sonic
    cache.X_full = bundle.X_sonic
    cache.X_start = bundle.X_sonic_start
    cache.X_mid = bundle.X_sonic_mid
    cache.X_end = bundle.X_sonic_end
    cache.X_genre_smoothed = bundle.X_genre_smoothed
    cache.genre_vocab = bundle.genre_vocab
    cache.perceptual_bpm, cache.tempo_stability = bpm
    cache.candidate_pool_indices = candidate_pool_indices
    cache.track_id_to_index = bundle.track_id_to_index
    cache.artifact_bundle = bundle
    cache.transition_scalars = transition_scalars
    cache.transition_options = transition_options(bundle, transition_scalars)
    cache.transition_floor = float(transition_floor)
    cache.playlist_track_ids = playlist_track_ids
    cache.artist_rules = artist_rules


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) if isinstance(value, (float, np.floating)) else int(value)
    raise TypeError(f"not a plain scalar: {value!r}")


def context_of(cache: Any) -> dict[str, Any]:
    """The cache as plain JSON data: ids and scalars, never arrays."""
    from src.features.artifacts import get_sonic_variant_override

    rules = cache.artist_rules or {}
    identity = rules.get("artist_identity_cfg")
    return {
        "version": _VERSION,
        "playlist_name": cache.playlist_id,
        "artifact_path": cache.artifact_path,
        # Process-wide state set when a generation loads config.yaml; a freshly started
        # worker has not done that yet, and the live artifact is unreadable without it.
        "sonic_variant_override": get_sonic_variant_override(),
        "db_path": cache.db_path,
        "playlist_track_ids": [str(t) for t in cache.playlist_track_ids],
        "candidate_pool_track_ids": [str(cache.track_ids[int(i)]) for i in cache.candidate_pool_indices],
        "transition_scalars": {k: _plain(v) for k, v in (cache.transition_scalars or {}).items()},
        "transition_floor": float(cache.transition_floor),
        "artist_rules": {
            "artist_cap": rules.get("artist_cap"),
            "min_gap": int(rules.get("min_gap") or 0),
            "artist_identity_cfg": asdict(identity) if identity is not None else None,
        },
    }


def save_context(path: Path, job_id: str, cache: Any, *, now: Optional[float] = None) -> None:
    """Persist ``cache``'s context for ``job_id`` (replacing one), pruning to the newest 300."""
    blob = zlib.compress(json.dumps(context_of(cache), separators=(",", ":")).encode("utf-8"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(_SCHEMA)
        db.execute(
            "INSERT OR REPLACE INTO contexts (job_id, created_at, context_z) VALUES (?, ?, ?)",
            (job_id, time.time() if now is None else now, blob),
        )
        db.execute(
            "DELETE FROM contexts WHERE job_id NOT IN ("
            " SELECT job_id FROM contexts ORDER BY created_at DESC, job_id DESC LIMIT ?)",
            (MAX_CONTEXTS,),
        )


def load_context(path: Path, job_id: str) -> Optional[dict[str, Any]]:
    """The stored context for ``job_id``, or None (no store, no such job). Creates nothing."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            row = db.execute("SELECT context_z FROM contexts WHERE job_id = ?", (job_id,)).fetchone()
        return json.loads(zlib.decompress(row[0]).decode("utf-8")) if row else None
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise ReplacementContextError(f"The saved replacement data could not be read ({exc}). {_GONE}") from exc
    except (sqlite3.Error, zlib.error, ValueError) as exc:
        raise ReplacementContextError(f"The saved replacement data is damaged ({exc}). {_GONE}") from exc


def rebuild_cache(cache: Any, context: dict[str, Any], warn: Callable[[str], None]) -> None:
    """Fill ``cache`` from a stored context, resolving ids against the CURRENT artifact."""
    from src.features.artifacts import (
        get_sonic_variant_override,
        load_artifact_bundle,
        set_sonic_variant_override,
    )
    from src.playlist.artist_identity_resolver import ArtistIdentityConfig

    artifact_path = context["artifact_path"]
    variant = context.get("sonic_variant_override")
    if variant and get_sonic_variant_override() is None:
        # A fresh worker: publish what a generation would. Left unset, the next generation's
        # config load would change it, drop the cached artifact and hold a second copy.
        set_sonic_variant_override(variant)
    try:
        bundle = load_artifact_bundle(artifact_path, sonic_variant_override=variant)
    except (OSError, ValueError, KeyError) as exc:
        raise ReplacementContextError(
            f"The library data this playlist was built from can't be loaded ({exc}). {_GONE}") from exc
    index = bundle.track_id_to_index
    playlist_ids = [str(t) for t in context["playlist_track_ids"]]
    missing = [t for t in playlist_ids if t not in index]
    if missing:
        raise ReplacementContextError(
            f"{len(missing)} track(s) from this playlist are no longer in your library data, "
            f"so its replacements can't be found. {_GONE}")
    pool = np.array([index[t] for t in context["candidate_pool_track_ids"] if t in index], dtype=int)
    rules = dict(context["artist_rules"])
    identity = rules.get("artist_identity_cfg")
    rules["artist_identity_cfg"] = ArtistIdentityConfig(**identity) if identity is not None else None
    fill_cache(
        cache, bundle=bundle, db_path=context["db_path"], artifact_path=artifact_path,
        playlist_name=context.get("playlist_name") or "",
        playlist_track_ids=playlist_ids, candidate_pool_indices=pool,
        transition_scalars=dict(context["transition_scalars"]),
        transition_floor=context["transition_floor"], artist_rules=rules,
        bpm=load_bpm(bundle, context["db_path"], warn),
    )
