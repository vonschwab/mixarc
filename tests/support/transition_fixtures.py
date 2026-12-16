"""Fixture matrices whose whole, start, mid and end vectors are four different signals.

Fixtures that hand the transition scorer one array for all four slots cannot tell
a correct scorer from one that reads the wrong matrix (swapping start and end
changes nothing), which is how a scorer fed identical matrices went unnoticed.
"""
from __future__ import annotations

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def distinct_random_matrices(n: int = 10, dim: int = 16, seed: int = 0) -> dict[str, np.ndarray]:
    """Unit-norm whole/start/mid/end matrices with a different shared component each.

    The shared components put the middle cosine near the live sigmoid's centre
    (0.594) and the outro->intro cosine near its own (0.20), so scored T values are
    neither saturated nor equal, and swapping any two matrices moves them.
    """
    rng = np.random.default_rng(seed)
    common = {name: _unit(rng.standard_normal((1, dim))) for name in ("whole", "start", "mid", "end")}
    strength = {"whole": 1.5, "start": 0.5, "mid": 1.4, "end": 0.5}
    return {
        name: _unit(strength[name] * common[name] + rng.standard_normal((n, dim)) / np.sqrt(dim)).astype(np.float64)
        for name in common
    }


def rotated_segments(
    whole: np.ndarray, *, start_deg: float = 12.0, end_deg: float = -12.0, mid_jitter_deg: float = 3.0,
) -> dict[str, np.ndarray]:
    """Segment matrices for 2-D unit-circle geometry fixtures.

    ``start``/``end`` are the whole-track vectors rotated by a constant angle, so an
    outro->intro cosine is the whole-track angle difference shifted by
    ``start_deg - end_deg`` (and the two are different from the whole-track
    matrix); ``mid`` is jittered row by row. Each matrix differs from the others.
    """
    def rotate(deg_per_row: np.ndarray) -> np.ndarray:
        theta = np.arctan2(whole[:, 1], whole[:, 0]) + np.radians(deg_per_row)
        return np.column_stack([np.cos(theta), np.sin(theta)])

    rows = np.arange(len(whole))
    return {
        "start": rotate(np.full(len(whole), start_deg)),
        "end": rotate(np.full(len(whole), end_deg)),
        "mid": rotate(mid_jitter_deg * np.where(rows % 2 == 0, 1.0, -1.0)),
    }
