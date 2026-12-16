"""The long-track penalty must act in runs that exclude tracks.

Excluding tracks slices the artifact bundle. The slice used to drop the
durations column, which silently switched off both the duration penalty and
the over-length cutoff for exactly those runs (the pool logged
``reference_ms=None``). Generates through ``generate_like_gui`` with a nonempty
exclusion set, as a recency/freshness-filtered GUI run does.
"""
from __future__ import annotations

import random

import pytest

from tests.integration.test_gui_fidelity_regressions import ART, SEEDS
from tests.support.gui_fidelity import generate_like_gui
from src.features.artifacts import load_artifact_bundle

_requires_artifact = pytest.mark.skipif(not ART.exists(), reason="live artifact required")


@pytest.mark.integration
@pytest.mark.slow
@_requires_artifact
def test_duration_penalty_is_active_when_tracks_are_excluded():
    bundle = load_artifact_bundle(str(ART), sonic_variant_override="muq")
    ids = [str(t) for t in bundle.track_ids if str(t) not in set(SEEDS)]
    excluded = set(random.Random(0).sample(ids, 300))

    res = generate_like_gui(
        seeds=SEEDS, length=20, random_seed=0, excluded_track_ids=excluded,
    )

    pool = res.effective["candidate_pool"]
    assert pool.get("duration_reference_ms", 0) > 0, (
        "duration penalty did not act in an exclusion run: "
        f"{ {k: v for k, v in pool.items() if 'duration' in k} }"
    )
    assert excluded.isdisjoint(res.track_ids)
