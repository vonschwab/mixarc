"""The live artifact's start, end and whole-track matrices must be three different signals.

For months every transition matrix held the same middle-of-track vector, so the
"outro -> intro" term was never measured and nothing failed. This reads the real
artifact through the real loader and fails if that state returns.
"""
from pathlib import Path

import numpy as np
import pytest

from src.features.artifacts import load_artifact_bundle

ARTIFACT = Path("data/artifacts/beat3tower_32k/data_matrices_step1.npz")
NEARLY_ALL = 0.99

pytestmark = pytest.mark.skipif(not ARTIFACT.exists(), reason="live artifact not present")


@pytest.fixture(scope="module")
def bundle():
    return load_artifact_bundle(ARTIFACT, sonic_variant_override="muq")


def _differing_fraction(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([np.any(a[i : i + 4096] != b[i : i + 4096], axis=1).mean() for i in range(0, len(a), 4096)]))


def test_start_end_and_whole_differ_for_nearly_all_rows(bundle):
    whole, start, end = bundle.X_sonic, bundle.X_sonic_start, bundle.X_sonic_end
    assert start is not None and end is not None
    assert _differing_fraction(start, whole) >= NEARLY_ALL, "intro vectors equal the whole-track vectors"
    assert _differing_fraction(end, whole) >= NEARLY_ALL, "outro vectors equal the whole-track vectors"
    assert _differing_fraction(start, end) >= NEARLY_ALL, "intro vectors equal the outro vectors"


def test_bundle_reports_nearly_full_endpoint_coverage(bundle):
    coverage = bundle.endpoint_coverage
    assert coverage is not None and coverage.status == "loaded", coverage
    assert coverage.fraction >= NEARLY_ALL, coverage.verdict()
    assert coverage.verdict()[0] == "pass"
