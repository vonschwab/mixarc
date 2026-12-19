"""Per-track Map fields: library-wide energy and the seed flag (map_fields.py)."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from src import playlist_generator as playlist_generator_module
from src.playlist.energy_loader import load_energy_matrix
from src.playlist_gui import map_fields
from src.playlist_gui.map_fields import energy_sidecar_path, stamp_energy, stamp_map_fields
from src.playlist_web.schemas import PlaylistOut, ReplaceSuggestionsResponse
from src.playlist_generator import anchor_ids_for_report
from tests.conftest_playlist_generator import make_synthetic_generator
from tests.unit.test_anchor_ids_threaded import _build_anchor_narrowing_test_generator


def _sidecar(tmp_path, ids, values):
    art = tmp_path / "art" / "data_matrices_step1.npz"
    (art.parent / "energy").mkdir(parents=True)
    np.savez(art.parent / "energy" / "energy_sidecar.npz",
             track_ids=np.array(ids, dtype=object), arousal_p50=np.array(values, dtype=float))
    return str(art)


def test_seeds_and_energy_are_stamped_on_every_track(tmp_path):
    art = _sidecar(tmp_path, ["a", "b", "c", "d"], [1.0, 2.0, 3.0, 4.0])
    tracks = [{"rating_key": "a"}, {"rating_key": "c"}, {"rating_key": "zz"}]
    stamp_map_fields(tracks, pier_seed_ids=["a"], artifact_path=art)
    assert [t["is_seed"] for t in tracks] == [True, False, False]
    want = load_energy_matrix(["a", "c"], sidecar_path=str(energy_sidecar_path(art)))[:, 0]
    assert tracks[0]["energy"] == pytest.approx(want[0], abs=1e-3)   # library-wide units, not playlist-wide
    assert tracks[1]["energy"] == pytest.approx(want[1], abs=1e-3)
    assert tracks[2]["energy"] is None
    json.dumps(tracks)                                               # plain floats, bools and None only


def test_a_missing_energy_file_warns_once_and_leaves_energy_empty(tmp_path, caplog):
    tracks = [{"rating_key": "a"}, {"rating_key": "b"}]
    with caplog.at_level(logging.WARNING):
        stamp_map_fields(tracks, pier_seed_ids=["b"], artifact_path=str(tmp_path / "nowhere" / "x.npz"))
    assert [t["energy"] for t in tracks] == [None, None]
    assert [t["is_seed"] for t in tracks] == [False, True]
    assert sum("Map energy unavailable" in r.message for r in caplog.records) == 1


def test_a_reading_that_is_not_a_number_is_empty(tmp_path):
    art = _sidecar(tmp_path, ["a", "b"], [float("nan"), 1.0])
    tracks = [{"rating_key": "a"}]
    stamp_energy(tracks, artifact_path=art)
    assert tracks[0]["energy"] is None


def test_unknown_seeds_are_none_and_warned(tmp_path, caplog):
    art = _sidecar(tmp_path, ["a"], [1.0])
    tracks = [{"rating_key": "a"}]
    with caplog.at_level(logging.WARNING):
        stamp_map_fields(tracks, pier_seed_ids=None, artifact_path=art)
    assert tracks[0]["is_seed"] is None
    assert sum("Map seeds unknown" in r.message for r in caplog.records) == 1


def test_an_empty_seed_list_is_warned_and_marks_no_track(tmp_path, caplog):
    art = _sidecar(tmp_path, ["a"], [1.0])
    tracks = [{"rating_key": "a"}, {"rating_key": "b"}]
    with caplog.at_level(logging.WARNING):
        stamp_map_fields(tracks, pier_seed_ids=[], artifact_path=art)
    assert [t["is_seed"] for t in tracks] == [False, False]
    assert sum("Map seeds empty" in r.message for r in caplog.records) == 1


def test_a_non_empty_seed_list_does_not_warn_about_empty_seeds(tmp_path, caplog):
    art = _sidecar(tmp_path, ["a"], [1.0])
    with caplog.at_level(logging.WARNING):
        stamp_map_fields([{"rating_key": "a"}], pier_seed_ids=["a"], artifact_path=art)
    assert not any("Map seeds" in r.message for r in caplog.records)


def test_the_energy_file_is_read_once_per_version(tmp_path, monkeypatch):
    art = _sidecar(tmp_path, ["a", "b"], [1.0, 2.0])
    calls = []
    real = map_fields.load_energy_matrix
    monkeypatch.setattr(map_fields, "load_energy_matrix", lambda *a, **k: calls.append(1) or real(*a, **k))
    stamp_energy([{"rating_key": "a"}], artifact_path=art)
    stamp_energy([{"rating_key": "b"}], artifact_path=art)
    assert len(calls) == 1


def test_from_worker_carries_map_fields():
    out = PlaylistOut.from_worker({"tracks": [{"position": 0, "energy": -0.25, "is_seed": True}]})
    assert (out.tracks[0].energy, out.tracks[0].is_seed) == (-0.25, True)


def test_a_payload_from_before_the_map_still_loads():
    out = PlaylistOut.from_worker({"tracks": [{"position": 0}]})
    assert (out.tracks[0].energy, out.tracks[0].is_seed) == (None, None)


def test_replacement_candidates_carry_energy():
    resp = ReplaceSuggestionsResponse.from_worker_candidates(3, [{"track_id": "x", "energy": 0.5}])
    assert resp.candidates[0].energy == 0.5


def test_post_order_validation_records_the_pier_seeds_on_the_report():
    gen = make_synthetic_generator()
    gen._last_ds_report = {"metrics": {}}
    gen._post_order_validate_ds_output(
        ordered_tracks=[{"rating_key": "a"}, {"rating_key": "b"}], expected_length=2,
        excluded_track_ids=set(), exempt_pier_track_ids={"b", "a"})
    assert gen._last_ds_report["pier_seed_ids"] == ["a", "b"]


def test_post_order_validation_with_no_exempt_piers_keeps_the_baseline_seeds():
    gen = make_synthetic_generator()
    gen._last_ds_report = {"metrics": {}, "pier_seed_ids": ["a", "b"]}
    gen._post_order_validate_ds_output(
        ordered_tracks=[{"rating_key": "a"}, {"rating_key": "b"}], expected_length=2,
        excluded_track_ids=set(), exempt_pier_track_ids=set())
    assert gen._last_ds_report["pier_seed_ids"] == ["a", "b"]


def test_post_order_validation_replaces_the_baseline_when_it_has_piers():
    gen = make_synthetic_generator()
    gen._last_ds_report = {"metrics": {}, "pier_seed_ids": ["a", "b"]}
    gen._post_order_validate_ds_output(
        ordered_tracks=[{"rating_key": "a"}, {"rating_key": "c"}], expected_length=2,
        excluded_track_ids=set(), exempt_pier_track_ids={"c"})
    assert gen._last_ds_report["pier_seed_ids"] == ["c"]


def test_post_order_validation_without_a_report_does_not_crash():
    gen = make_synthetic_generator()
    gen._last_ds_report = None
    gen._post_order_validate_ds_output(
        ordered_tracks=[{"rating_key": "a"}], expected_length=1,
        excluded_track_ids=set(), exempt_pier_track_ids={"a"})
    assert gen._last_ds_report is None


# ── the report's baseline: the anchors this run handed to the pipeline ───────

def test_report_anchor_ids_are_the_sorted_anchors():
    assert anchor_ids_for_report(["k1", "t0", "k0"], "t0") == ["k0", "k1", "t0"]


def test_report_anchor_ids_fall_back_to_the_single_seed():
    assert anchor_ids_for_report(None, "t0") == ["t0"]
    assert anchor_ids_for_report([], "t0") == ["t0"]


def test_report_anchor_ids_drop_empty_entries_and_collapse_duplicates():
    assert anchor_ids_for_report(["b", None, "", "  ", "a", "b"], "t0") == ["a", "b"]
    assert anchor_ids_for_report(None, None) == []
    assert anchor_ids_for_report([7, "7"], None) == ["7"]


def _genre_shaped_run(monkeypatch, *, anchors):
    """The real `_maybe_generate_ds_playlist`, called the way genre mode's run_bridge calls it."""
    gen, anchor_tracks, _ = _build_anchor_narrowing_test_generator(monkeypatch, blacklisted_ids=())
    ds_result = SimpleNamespace(track_ids=["k0", "t0", "k1"], metrics={}, playlist_stats={"playlist": {}})
    monkeypatch.setattr(playlist_generator_module, "run_ds_pipeline", lambda **kw: ds_result)
    gen.library.get_tracks_by_ids.return_value = [{"rating_key": t} for t in ds_result.track_ids]
    chosen = anchor_tracks[:anchors]
    gen._maybe_generate_ds_playlist(
        seed_track_id=chosen[0]["rating_key"], target_length=3,
        anchor_seed_tracks=chosen, anchor_seed_ids=[t["rating_key"] for t in chosen],
        pool_source="genre_mode", artist_style_enabled=False, artist_playlist=False,
    )
    return gen


def test_a_genre_shaped_run_records_its_resolved_anchors_on_the_report(monkeypatch):
    gen = _genre_shaped_run(monkeypatch, anchors=3)
    assert gen._last_ds_report["pier_seed_ids"] == ["k0", "k1", "t0"]


def test_a_single_anchor_run_records_the_seed_it_used(monkeypatch):
    gen = _genre_shaped_run(monkeypatch, anchors=1)
    assert gen._last_ds_report["pier_seed_ids"] == ["t0"]
