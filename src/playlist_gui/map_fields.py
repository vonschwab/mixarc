"""Per-track fields the playlist Map draws: library-wide energy and a seed flag.

The worker stamps both onto every track of a generated playlist, and onto each
replacement candidate (energy only). ``None`` means "not known" -- the Map says
so instead of guessing -- and every gap is logged once per call.
"""
from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from src.playlist.energy_loader import load_energy_matrix

logger = logging.getLogger(__name__)


def energy_sidecar_path(artifact_path: str) -> Path:
    """``<artifact folder>/energy/energy_sidecar.npz`` (the rule the pipeline uses)."""
    return Path(artifact_path).parent / "energy" / "energy_sidecar.npz"


@lru_cache(maxsize=1)
def _energy_table(path: str, mtime_ns: int) -> Dict[str, float]:
    """Track id -> library-wide z-scored energy, for one version of the sidecar.

    ``mtime_ns`` is only the cache key: a rewritten sidecar is read again, an
    unchanged one is not (the replacement dialog asks on every open).
    """
    with np.load(path, allow_pickle=True) as sidecar:
        ids = [str(t) for t in sidecar["track_ids"]]
    values = load_energy_matrix(ids, sidecar_path=path)[:, 0]
    table = {tid: float(v) for tid, v in zip(ids, values) if math.isfinite(v)}
    if not table:
        raise ValueError("the sidecar holds no arousal_p50 values")
    return table


def stamp_energy(
    tracks: List[Dict[str, Any]], *, artifact_path: Optional[str], id_key: str = "rating_key"
) -> int:
    """Set ``track["energy"]`` on every dict to a finite float (3 places) or None.

    Returns how many tracks got a value. A missing or unreadable sidecar leaves
    every energy None and logs one warning.
    """
    table: Dict[str, float] = {}
    try:
        if not artifact_path:
            raise ValueError("the generation report has no artifact_path")
        path = energy_sidecar_path(artifact_path)
        table = _energy_table(str(path), path.stat().st_mtime_ns)
    except Exception as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        where = energy_sidecar_path(artifact_path) if artifact_path else "<no artifact path>"
        logger.warning(
            "Map energy unavailable: %s (%s); the playlist map will have no energy line", where, reason
        )
    stamped = 0
    for track in tracks:
        value = table.get(str(track.get(id_key)))
        track["energy"] = None if value is None else round(value, 3)
        stamped += value is not None
    return stamped


def stamp_map_fields(
    tracks: List[Dict[str, Any]],
    *,
    pier_seed_ids: Optional[Iterable[str]],
    artifact_path: Optional[str],
) -> None:
    """Stamp ``energy`` and ``is_seed`` on every track (``is_seed`` None when seeds are unknown)."""
    stamp_energy(tracks, artifact_path=artifact_path)
    if pier_seed_ids is None:
        logger.warning(
            "Map seeds unknown: the generation report has no pier_seed_ids; the playlist map will not mark seeds"
        )
        for track in tracks:
            track["is_seed"] = None
        return
    seeds = {str(s) for s in pier_seed_ids}
    if not seeds:
        logger.warning(
            "Map seeds empty: the generation report lists no seeds; the playlist map will show no seed marks or bridges"
        )
    for track in tracks:
        track["is_seed"] = str(track.get("rating_key")) in seeds
