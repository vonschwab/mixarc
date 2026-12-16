# tests/integration/test_mini_pier_integration.py
from pathlib import Path
import pytest
from src.features.artifacts import load_artifact_bundle
from src.playlist.ds_pipeline_runner import generate_playlist_ds
from tests.support.gui_fidelity import gui_ui_state, resolve_gui_overrides, resolve_gui_genre_params

ART = Path("data/artifacts/beat3tower_32k/data_matrices_step1.npz")
_req = pytest.mark.skipif(not ART.exists(), reason="live artifact required")
SEEDS = ["f28fd5cebac845cf64fee59d5ac3b3aa", "b8f8aa0e86f977f9fcb26f615e130ac9",
         "42473b911cef5674e56b8e2ce87df7cb", "49f8bba75408d4e0e0e000d1dc708add"]


def _gen(mini_pier: bool):
    ui = gui_ui_state(cohesion_mode="dynamic", genre_mode="dynamic",
                      sonic_mode="dynamic", pace_mode="dynamic")
    ov = resolve_gui_overrides(ui)
    # Explicitly force enabled on/off: config.yaml ships mini_pier_enabled=true, so the
    # off arm MUST override it to false, otherwise "off" is really just a different
    # max_interior. (With balance_gaps=True the live default, max_interior=5 tops up to
    # the same waypoint count as 4, so a 5-vs-4 comparison no longer differs.)
    pb = dict(ov.get("pier_bridge", {}) or {})
    pb["mini_pier_enabled"] = bool(mini_pier)
    if mini_pier:
        pb["mini_pier_max_interior"] = 4
    ov = {**ov, "pier_bridge": pb}
    gp = resolve_gui_genre_params(ui)
    b = load_artifact_bundle(str(ART))
    seeds = [s for s in SEEDS if s in b.track_id_to_index]
    if len(seeds) < 3:
        pytest.skip("seeds absent from this artifact build")
    return generate_playlist_ds(artifact_path=str(ART), seed_track_id=seeds[0],
        anchor_seed_ids=seeds, mode="dynamic", pace_mode="dynamic", length=30,
        random_seed=0, overrides=ov, artist_style_enabled=False, artist_playlist=False, **gp)


@pytest.mark.integration
@pytest.mark.slow
@_req
def test_mini_pier_off_stays_in_the_length_band():
    load_artifact_bundle.cache_clear()
    n = len(_gen(mini_pier=False).track_ids)
    # Variable bridge length is add-only, up to flex=2 tracks on each of at most 3
    # segments: length is a soft band, not an exact target.
    assert 30 <= n <= 30 + 2 * 3


@pytest.mark.integration
@pytest.mark.slow
@_req
def test_mini_pier_on_generates_and_changes_ordering():
    load_artifact_bundle.cache_clear()
    off = _gen(mini_pier=False).track_ids
    load_artifact_bundle.cache_clear()
    on = _gen(mini_pier=True).track_ids
    # Waypoints take interior slots, so they add no length of their own. Variable
    # bridge length (live default, add-only) may still add up to flex=2 tracks on
    # each of at most 3 segments; total length is a soft band, not an exact target.
    assert 30 <= len(on) <= 30 + 2 * 3
    assert list(on) != list(off)         # the flag actually changed the playlist
