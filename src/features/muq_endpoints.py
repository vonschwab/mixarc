"""Load optional exact-boundary MuQ embeddings alongside a playlist artifact."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.analyze.muq_runner import MODEL_NAME, MUQ_CLIP_SECONDS, MUQ_SAMPLE_RATE
from src.features.sonic_centering import apply_center_l2


def muq_endpoints_path(artifact_path: Path) -> Path:
    return artifact_path.with_name(f"{artifact_path.stem}_muq_endpoints_10s.npz")


# Fraction of the library's rows that must carry a real intro and outro before
# a coverage check passes outright / fails. Between the two is a warning.
ENDPOINT_COVERAGE_OK = 0.99
ENDPOINT_COVERAGE_FAIL = 0.90


@dataclass(frozen=True)
class EndpointCoverage:
    """How much of the artifact carries real intro/outro vectors, and why not.

    ``status``: ``loaded`` (companion read), ``absent`` (no companion file: the
    scan was never run), ``unreadable`` (a companion exists but cannot be used:
    corrupt, stale or built for another model) or ``disabled`` (not asked for,
    or the sonic space is not MuQ). A row counts as scanned only when both its
    intro and outro differ from its whole-track vector: an export row that
    equals the whole-track vector carries no boundary information.
    """

    status: str
    total: int
    scanned: int = 0
    in_export: int = 0
    reason: str = ""
    path: Optional[str] = None

    @property
    def fraction(self) -> float:
        return self.scanned / self.total if self.total else 0.0

    @property
    def has_endpoint_file(self) -> bool:
        """True when the library has intro/outro data on disk, usable or not."""
        return self.status in ("loaded", "unreadable")

    def verdict(self) -> tuple[str, str]:
        """(``pass``|``warn``|``fail``, one-line summary) for health checks."""
        if self.status == "disabled":
            return "pass", "MuQ intro/outro scoring is not in use for this sonic space"
        if self.status == "absent":
            return "warn", (
                "No MuQ intro/outro scan found; transitions are scored on middle-of-track "
                "similarity only. Run Analyze Library to scan intros and outros."
            )
        if self.status == "unreadable":
            return "fail", (
                f"The MuQ intro/outro scan file exists but cannot be used ({self.reason}); "
                "every transition falls back to middle-of-track similarity. Re-run Analyze Library."
            )
        text = f"{self.scanned}/{self.total} tracks ({self.fraction:.1%}) have a real intro and outro"
        if self.scanned >= self.total * ENDPOINT_COVERAGE_OK:
            return "pass", f"MuQ intro/outro scan: {text}"
        level = "fail" if self.scanned < self.total * ENDPOINT_COVERAGE_FAIL else "warn"
        return level, f"MuQ intro/outro scan: {text}; {self.reason}. Re-run Analyze Library."


def endpoint_scanned_rows(start: np.ndarray, end: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """Rows whose intro AND outro differ from the whole-track vector."""
    if start.shape != whole.shape or end.shape != whole.shape:
        return np.zeros(len(whole), dtype=bool)
    return np.any(start != whole, axis=1) & np.any(end != whole, axis=1)


def describe_endpoint_gap(total: int, in_export: int, scanned: int) -> str:
    """Plain reason that ``total - scanned`` rows lack a real intro and outro."""
    parts = []
    if total > in_export:
        parts.append(f"{total - in_export} tracks are not in the scan file")
    if in_export > scanned:
        parts.append(f"{in_export - scanned} scanned tracks have an intro/outro identical to the whole track")
    return "; ".join(parts)


def load_muq_endpoints(
    path: Path,
    *,
    rows_by_track_id: dict[str, int],
    whole: np.ndarray,
    transform_mean: np.ndarray,
    model: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align and transform scan vectors. Unscanned tracks keep their whole-track vectors."""
    width = whole.shape[1]
    if model != MODEL_NAME or transform_mean.shape != (width,) or not np.isfinite(transform_mean).all():
        raise ValueError("the base artifact lacks a compatible MuQ model or transform")

    with np.load(path, allow_pickle=False) as scan:
        signature = json.loads(scan["signature"].item())
        expected = {"schema": 1, "model": model, "duration_seconds": MUQ_CLIP_SECONDS,
                    "sample_rate": MUQ_SAMPLE_RATE, "dimensions": width}
        if not isinstance(signature, dict) or any(signature.get(key) != value for key, value in expected.items()):
            raise ValueError("expected a matching 10-second MuQ endpoint export")
        ids = scan["track_ids"]
        if ids.ndim != 1 or ids.dtype.kind != "U" or len(set(ids)) != len(ids):
            raise ValueError("expected unique track IDs in the endpoint export")
        matched = [(row, rows_by_track_id[track_id]) for row, track_id in enumerate(ids) if track_id in rows_by_track_id]
        if not matched:
            raise ValueError("the endpoint export has no track IDs in common with the artifact")
        source_rows, target_rows = np.asarray(matched, dtype=np.intp).T

        def align(key: str) -> np.ndarray:
            vectors = scan[key]
            if vectors.shape != (len(ids), width) or vectors.dtype.kind != "f":
                raise ValueError(f"unexpected {key} matrix shape or dtype in the endpoint export")
            aligned = whole.copy()
            # Bound temporary allocations while centering the complete library.
            for offset in range(0, len(matched), 4096):
                batch = slice(offset, offset + 4096)
                raw = vectors[source_rows[batch]]
                if not np.isfinite(raw).all() or not np.allclose(np.linalg.norm(raw, axis=1), 1.0, atol=1e-4):
                    raise ValueError(f"invalid {key} vectors in the endpoint export")
                aligned[target_rows[batch]] = apply_center_l2(raw, transform_mean, np.ones(len(raw), dtype=bool))
            return aligned

        return align("intro"), align("outro"), len(matched)
