"""Stable artifact-level reference means for transition scoring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def apply_center_l2(X: np.ndarray, mu: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Mean-center and L2-normalize embeddings, preserving zeros for missing rows."""
    centered = X.astype(np.float64) - mu
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    out = (centered / np.where(norms < 1e-12, 1.0, norms)).astype(np.float32)
    out[~valid] = 0.0
    return out


@dataclass(frozen=True)
class SonicCentering:
    full: np.ndarray
    start: Optional[np.ndarray]
    mid: Optional[np.ndarray]
    end: Optional[np.ndarray]
    track_count: int

    @classmethod
    def from_matrices(
        cls, full: np.ndarray, start: Optional[np.ndarray] = None,
        mid: Optional[np.ndarray] = None, end: Optional[np.ndarray] = None,
    ) -> SonicCentering:
        def mean(matrix):
            if matrix is None:
                return None
            value = (matrix.mean(axis=0, keepdims=True) if len(matrix)
                     else np.zeros((1, matrix.shape[1]), dtype=matrix.dtype))
            value.setflags(write=False)
            return value

        return cls(mean(full), mean(start), mean(mid), mean(end), len(full))
