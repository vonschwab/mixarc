"""Bit-identical replay gates for the lossless-speedup work.

Two gates, both asserting IDENTICAL ordered track_ids and exactly equal
min/mean transition (delta-T == 0), because any speedup must be lossless
(docs/archive/superpowers/plans/2026-07-03-lossless-generation-speedup.md):

1. ``test_synthetic_bit_identical`` runs always (locally; it is ``slow``). It replays
   the checked-in synthetic goldens (tests/fixtures/golden_playlists) against an
   artifact generated from a fixed RNG seed, so nothing in it depends on the library
   or the live artifact. This is the standing guard for beam/pool/repair code.

2. ``test_golden_bit_identical`` replays a capture of a REAL generation against the
   live artifact and database. Those grow and are rebuilt, so a capture is only
   valid until the next rebuild: take a fresh one immediately before the change under
   test, and point this test at it:

       PLAYLIST_GOLDEN_CAPTURE=<dir> PLAYLIST_GOLDEN_LABEL=<name> python main_app.py ...
       PLAYLIST_GOLDEN_FIXTURE_DIR=<dir> python -m pytest tests/integration/test_lossless_speedup_golden.py

   Without PLAYLIST_GOLDEN_FIXTURE_DIR it is skipped, because the committed
   tests/fixtures/lossless_speedup/*.json predate several artifact rebuilds and can
   no longer be replayed bit-identically.
"""
import glob
import os

import pytest

from tests.integration.test_playlist_golden_files import (
    GOLDEN_CASES,
    _load_golden,
    generate_synthetic_playlist,
    synthetic_artifact,  # noqa: F401  (fixture)
)
from tests.support.lossless_golden import load_golden, replay_golden

FIXTURE_DIR = os.environ.get("PLAYLIST_GOLDEN_FIXTURE_DIR")
FIXTURES = sorted(glob.glob(os.path.join(FIXTURE_DIR, "*.json"))) if FIXTURE_DIR else []


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.golden
@pytest.mark.parametrize(("mode", "seed_track_id", "filename"), GOLDEN_CASES)
def test_synthetic_bit_identical(mode, seed_track_id, filename, synthetic_artifact):  # noqa: F811
    golden = _load_golden(filename)
    assert golden is not None, f"Golden file not found: {filename}"
    data = generate_synthetic_playlist(mode, seed_track_id, synthetic_artifact)

    assert data["track_ids"] == golden["track_ids"], f"track_ids diverged for {filename}: NOT lossless"
    for key, want in golden["metrics"].items():
        assert data["metrics"].get(key) == want, (
            f"{key} drift for {filename}: {data['metrics'].get(key)!r} != {want!r} (delta-T != 0)"
        )


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(
    not FIXTURES,
    reason="set PLAYLIST_GOLDEN_FIXTURE_DIR to a fresh capture (see module docstring)",
)
@pytest.mark.parametrize("fixture_path", FIXTURES, ids=lambda p: os.path.basename(p))
def test_golden_bit_identical(fixture_path):
    golden = load_golden(fixture_path)
    artifact = golden["kwargs"]["artifact_path"]
    if not os.path.exists(artifact):
        pytest.skip(f"artifact missing: {artifact}")

    result = replay_golden(golden)

    assert list(result.track_ids) == list(golden["track_ids"]), (
        f"track_ids diverged for {os.path.basename(fixture_path)} — NOT lossless"
    )
    for key in ("min_transition", "mean_transition"):
        got, want = result.metrics.get(key), golden[key]
        if want is not None:
            assert got == want, f"{key} drift: {got!r} != {want!r} (delta-T != 0)"
