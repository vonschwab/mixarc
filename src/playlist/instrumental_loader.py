"""Read path for the isolated instrumental sidecar (per-track voice_prob).

Mirrors src/playlist/energy_loader.py's index-map alignment, but degrades to an
all-NaN array (+ WARNING) on a missing sidecar instead of raising — the
Instrumental guard must be inert-but-safe when the data is absent, never fatal.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# A final track above this stored probability is reported as vocal.
VOCAL_TRACK_THRESHOLD = 0.5


def instrumental_sidecar_path(artifact_path: str) -> str:
    return str(Path(artifact_path).parent / "instrumental" / "instrumental_sidecar.npz")


def load_voice_prob(track_ids: Sequence[str], *, sidecar_path: str) -> np.ndarray:
    n = len(track_ids)
    out = np.full(n, np.nan, dtype=np.float64)
    if not os.path.exists(sidecar_path):
        logger.warning(
            "instrumental_loader: sidecar %s absent; voice_prob all-NaN (Instrumental guard inert)",
            sidecar_path,
        )
        return out
    try:
        data = np.load(sidecar_path, allow_pickle=True)
        if "voice_prob" not in data or "track_ids" not in data:
            logger.warning(
                "instrumental_loader: sidecar %s missing keys; voice_prob all-NaN", sidecar_path
            )
            return out
        # np.load() on a .npz is lazy: it only opens the zip central directory.
        # The actual decompression (and any corruption in the compressed
        # payload) only surfaces here, on array access — so this must stay
        # inside the try, not just the np.load() call above.
        side_ids = [str(t) for t in data["track_ids"]]
        side_vp = np.asarray(data["voice_prob"], dtype=np.float64)
        pos = {t: i for i, t in enumerate(side_ids)}
        for i, t in enumerate(track_ids):
            j = pos.get(str(t))
            if j is not None:
                out[i] = side_vp[j]
        return out
    except Exception as exc:
        logger.warning(
            "instrumental_loader: failed to read sidecar %s (%s); voice_prob all-NaN", sidecar_path, exc
        )
        return np.full(n, np.nan, dtype=np.float64)


@dataclass(frozen=True)
class InstrumentalLean:
    """What the Instrumental checkbox can actually do for one run.

    ``voice_prob`` is the array the pool and the beam penalize against, with
    tracks that have no stored probability filled with ``fill_value`` so they
    are neither favored nor punished against the tracks that do. ``raw`` keeps
    the stored values (NaN where absent) for reporting. ``voice_prob`` is None
    and ``reason`` names the cause when the lean cannot act.
    """

    voice_prob: Optional[np.ndarray]
    raw: Optional[np.ndarray]
    reason: Optional[str]
    n_missing: int = 0
    fill_value: float = float("nan")

    @property
    def active(self) -> bool:
        return self.voice_prob is not None

    def receipt(self, indices: Iterable[int]) -> dict[str, Any]:
        """Playlist stat for the listener's receipt: vocal tracks kept, or why the lean did nothing.

        Counted on the stored probabilities, so tracks with no data are not counted.
        """
        if not self.active or self.raw is None:
            return {"enabled": False, "inactive_reason": self.reason}
        stored = self.raw[np.asarray(list(indices), dtype=int)]
        # NaN compares False, so a track with no stored probability never counts.
        return {
            "enabled": True,
            "admitted_count": int(np.count_nonzero(stored > VOCAL_TRACK_THRESHOLD)),
            "threshold": VOCAL_TRACK_THRESHOLD,
        }


def resolve_instrumental_lean(
    track_ids: Sequence[str], *, sidecar_path: str, weight: float
) -> InstrumentalLean:
    """Load voice probabilities for ``track_ids`` and decide whether the lean can act.

    Logs a WARNING when the checkbox is on but cannot act (weight <= 0, or no
    voice data for any track). Tracks missing from the sidecar get the mean
    stored probability of the tracks that have one.
    """
    if not weight > 0.0:
        logger.warning(
            "Instrumental lean ON but instrumental_penalty_weight=%s; the lean does nothing this run",
            weight,
        )
        return InstrumentalLean(None, None, "its strength is set to zero")
    raw = load_voice_prob(track_ids, sidecar_path=sidecar_path)
    finite = np.isfinite(raw)
    if not finite.any():
        logger.warning(
            "Instrumental lean ON but no voice data was found for these tracks at %s; the lean does nothing this run",
            sidecar_path,
        )
        return InstrumentalLean(None, raw, "no vocal data for this library")
    fill = float(raw[finite].mean())
    filled = np.where(finite, raw, fill)
    n_missing = int((~finite).sum())
    if n_missing:
        logger.info(
            "Instrumental lean: %d of %d tracks have no voice data; treated as the library mean (%.3f)",
            n_missing,
            len(raw),
            fill,
        )
    return InstrumentalLean(filled, raw, None, n_missing, fill)
