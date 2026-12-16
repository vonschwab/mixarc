"""Endpoint (outro -> intro) transition term: own sigmoid, lower weight.

2026-12-15: the end->start cosine sits in a much lower band than the
middle-of-track cosine, so scoring it on the middle sigmoid made the 70% term
near-binary and dragged the whole T scale down. Blind listening (clips +
whole playlists) preferred orders where the middle carries most of the score.
Live default: 20% endpoint on its own sigmoid, 80% middle. Evidence:
test-results/muq-weight-study/ and docs/MUQ_TRANSITION_HANDOFF_2026-12-15.md.
"""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.playlist import transition_metrics as tm
from src.playlist.pier_bridge.config import PierBridgeConfig, _compute_transition_score
from src.playlist.pier_bridge.tail_dp import batch_T


def _sig(x, center, scale):
    return 1.0 / (1.0 + math.exp(-(x - center) / scale))


def _unit(rng, n, d=16):
    X = rng.standard_normal((n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _scanned_library(n=8, seed=3):
    """Whole-track vectors plus distinct intro/outro vectors for every row."""
    rng = np.random.default_rng(seed)
    return _unit(rng, n), _unit(rng, n), _unit(rng, n)


def _context(whole, start, end, **kwargs):
    return tm.build_transition_metric_context(
        X_sonic=whole, X_start=start, X_mid=whole, X_end=end, center_transitions=True, **kwargs,
    )


def test_live_default_gives_the_endpoint_a_fifth_of_the_score():
    assert tm.DEFAULT_TRANSITION_WEIGHTS == pytest.approx((0.20, 0.40, 0.40))
    cfg = PierBridgeConfig()
    assert (cfg.weight_end_start, cfg.weight_mid_mid, cfg.weight_full_full) == pytest.approx((0.20, 0.40, 0.40))
    whole, start, end = _scanned_library()
    ctx = _context(whole, start, end)
    assert (ctx.weight_end_start, ctx.weight_mid_mid, ctx.weight_full_full) == pytest.approx((0.20, 0.40, 0.40))
    assert (ctx.endpoint_calib_center, ctx.endpoint_calib_scale) == pytest.approx((0.20, 0.10))


def test_endpoint_term_uses_its_own_sigmoid_and_the_middle_keeps_the_shared_one():
    whole, start, end = _scanned_library()
    ctx = _context(whole, start, end)
    es = float(ctx.X_end[0] @ ctx.X_start[1])
    mid = float(ctx.X_full[0] @ ctx.X_full[1])
    expected = 0.20 * _sig(es, 0.20, 0.10) + 0.80 * _sig(mid, 0.594, 0.092)
    edge = tm.score_transition_edge(ctx, 0, 1)
    assert edge["T"] == pytest.approx(expected, abs=1e-12)
    assert edge["endpoint_scored"] is True
    # A typical low end->start cosine is no longer crushed to ~0 by the middle sigmoid.
    assert _sig(0.25, 0.20, 0.10) > 0.5 > 0.05 > _sig(0.25, 0.594, 0.092)


def test_endpoint_sigmoid_is_tunable_and_can_roll_back_to_the_shared_one():
    whole, start, end = _scanned_library()
    legacy = _context(
        whole, start, end, weight_end_start=0.70, weight_mid_mid=0.15, weight_full_full=0.15,
        endpoint_calib_center=0.594, endpoint_calib_scale=0.092,
    )
    es = float(legacy.X_end[2] @ legacy.X_start[5])
    mid = float(legacy.X_full[2] @ legacy.X_full[5])
    expected = 0.70 * _sig(es, 0.594, 0.092) + 0.30 * _sig(mid, 0.594, 0.092)
    assert tm.score_transition_edge(legacy, 2, 5)["T"] == pytest.approx(expected, abs=1e-12)


def test_tracks_without_an_intro_outro_scan_are_scored_on_the_middle_only():
    whole, start, end = _scanned_library()
    start[4] = whole[4]  # unscanned: the loader leaves the whole-track vector in place
    end[4] = whole[4]
    ctx = _context(whole, start, end)
    for a, b in ((4, 1), (1, 4)):
        mid = float(ctx.X_full[a] @ ctx.X_full[b])
        edge = tm.score_transition_edge(ctx, a, b)
        assert edge["T"] == pytest.approx(_sig(mid, 0.594, 0.092), abs=1e-12)
        assert edge["endpoint_scored"] is False
        assert edge["T_centered_cos"] == pytest.approx(mid, abs=1e-12)
    assert tm.score_transition_edge(ctx, 0, 1)["endpoint_scored"] is True


@pytest.mark.parametrize("centered", [False, True])
def test_batch_scorer_matches_the_edge_scorer_with_scanned_and_unscanned_rows(centered):
    whole, start, end = _scanned_library(n=9, seed=21)
    start[2] = whole[2]
    end[2] = whole[2]
    end[6] = whole[6]  # outro missing only
    start[7] = np.nan
    ctx = tm.build_transition_metric_context(
        X_sonic=whole, X_start=start, X_mid=whole, X_end=end, center_transitions=centered,
    )
    rows = list(range(9))
    expected = np.array([[tm.score_transition_edge(ctx, a, b)["T"] for b in rows] for a in rows])
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(batch_T(ctx, rows, rows), expected, atol=1e-12)


def test_config_scorer_matches_the_edge_scorer_on_scanned_rows():
    whole, start, end = _scanned_library()
    ctx = _context(whole, start, end)
    cfg = PierBridgeConfig(center_transitions=True)
    got = _compute_transition_score(0, 3, ctx.X_full, ctx.X_start, ctx.X_mid, ctx.X_end, cfg)
    assert got == pytest.approx(tm.score_transition_edge(ctx, 0, 3)["T"], abs=1e-12)


def test_endpoint_calibration_resolves_per_variant_and_refuses_unknown_spaces():
    assert tm.resolve_endpoint_transition_calib("muq") == pytest.approx((0.20, 0.10))
    assert tm.resolve_endpoint_transition_calib(None) == pytest.approx((0.20, 0.10))
    assert tm.resolve_endpoint_transition_calib("muq", override=(0.3, 0.2)) == pytest.approx((0.3, 0.2))
    with pytest.raises(ValueError, match="endpoint"):
        tm.resolve_endpoint_transition_calib("some_future_space")
    with pytest.raises(ValueError, match="scale"):
        tm.resolve_endpoint_transition_calib("muq", override=(0.3, 0.0))


def test_endpoint_weight_splits_the_remainder_across_the_middle_terms():
    assert tm.transition_weights_for_endpoint_weight(0.35) == pytest.approx((0.35, 0.325, 0.325))
    assert tm.transition_weights_for_endpoint_weight(0.0) == pytest.approx((0.0, 0.5, 0.5))
    for bad in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="endpoint_weight"):
            tm.transition_weights_for_endpoint_weight(bad)


def _apply(pb_overrides):
    from src.playlist.pipeline.pier_bridge_overrides import apply_pier_bridge_overrides

    pb_cfg, _tuning, _sources = apply_pier_bridge_overrides(
        pier_bridge_config=PierBridgeConfig(), cfg=SimpleNamespace(mode="dynamic", candidate=SimpleNamespace(similarity_floor=0.0)),
        overrides={"pier_bridge": pb_overrides}, pb_overrides=pb_overrides,
        artist_playlist=False, dry_run=True, audit_cfg=SimpleNamespace(enabled=False),
    )
    return pb_cfg


def test_config_knob_sets_the_weight_and_the_endpoint_sigmoid():
    pb_cfg = _apply({"transition_scoring": {"endpoint_weight": 0.35, "endpoint_calib_center": 0.25, "endpoint_calib_scale": 0.15}})
    assert (pb_cfg.weight_end_start, pb_cfg.weight_mid_mid, pb_cfg.weight_full_full) == pytest.approx((0.35, 0.325, 0.325))
    assert (pb_cfg.transition_endpoint_calib_center, pb_cfg.transition_endpoint_calib_scale) == pytest.approx((0.25, 0.15))
    untouched = _apply({})
    assert (untouched.weight_end_start, untouched.transition_endpoint_calib_center) == (pytest.approx(0.20), None)


@pytest.mark.parametrize("bad", [
    {"endpoint_weight": 1.2},
    {"endpoint_weight": "high"},
    {"endpoint_calib_scale": 0.0},
    {"endpoint_calib_center": 0.3},  # center without scale: a half-set sigmoid can't act
    {"endpoint_wieght": 0.2},
])
def test_config_knob_that_cannot_act_is_an_error(bad):
    with pytest.raises(ValueError, match="transition_scoring"):
        _apply({"transition_scoring": bad})


def test_report_scoring_rebuilds_the_same_definition_from_playlist_stats():
    kwargs = tm.transition_scoring_kwargs("muq", weights=[0.35, 0.325, 0.325], endpoint_calib=[0.25, 0.15])
    assert kwargs == pytest.approx({
        "weight_end_start": 0.35, "weight_mid_mid": 0.325, "weight_full_full": 0.325,
        "calib_center": 0.594, "calib_scale": 0.092, "calib_gain": 1.0,
        "endpoint_calib_center": 0.25, "endpoint_calib_scale": 0.15,
    })
    default = tm.transition_scoring_kwargs("muq")
    assert (default["weight_end_start"], default["endpoint_calib_center"], default["endpoint_calib_scale"]) == pytest.approx((0.20, 0.20, 0.10))


def test_reporter_scores_final_edges_with_the_generation_endpoint_sigmoid(monkeypatch):
    from src.playlist import reporter

    whole, start, end = _scanned_library()
    bundle = SimpleNamespace(
        track_id_to_index={f"t{i}": i for i in range(len(whole))}, track_ids=[f"t{i}" for i in range(len(whole))],
        X_sonic=whole, X_sonic_start=start, X_sonic_mid=whole, X_sonic_end=end,
        X_genre_smoothed=None, genre_vocab=[], sonic_variant="muq", sonic_centering=None,
    )
    monkeypatch.setattr(reporter, "load_artifact_bundle", lambda _path: bundle)
    tracks = [{"rating_key": "t0"}, {"rating_key": "t1"}, {"rating_key": "t2"}]
    edges = reporter.compute_edge_scores_from_artifact(
        tracks=tracks, artifact_path="x.npz", center_transitions=True,
        transition_weights=(0.35, 0.325, 0.325), transition_endpoint_calib=(0.25, 0.15),
    )
    ctx = _context(
        whole, start, end, weight_end_start=0.35, weight_mid_mid=0.325, weight_full_full=0.325,
        endpoint_calib_center=0.25, endpoint_calib_scale=0.15,
    )
    assert [e["T"] for e in edges] == pytest.approx([tm.score_transition_edge(ctx, 0, 1)["T"], tm.score_transition_edge(ctx, 1, 2)["T"]])
    live = reporter.compute_edge_scores_from_artifact(tracks=tracks, artifact_path="x.npz", center_transitions=True)
    assert live[0]["T"] == pytest.approx(tm.score_transition_edge(_context(whole, start, end), 0, 1)["T"])


def test_builder_config_resolves_the_endpoint_sigmoid_for_the_active_variant():
    from src.playlist.pier_bridge.config import resolve_transition_scoring

    resolved = resolve_transition_scoring(PierBridgeConfig(), "muq")
    assert (resolved.transition_calib_center, resolved.transition_calib_scale) == pytest.approx((0.594, 0.092))
    assert (resolved.transition_endpoint_calib_center, resolved.transition_endpoint_calib_scale) == pytest.approx((0.20, 0.10))
    tuned = resolve_transition_scoring(
        replace(PierBridgeConfig(), transition_endpoint_calib_center=0.25, transition_endpoint_calib_scale=0.15), "muq",
    )
    assert (tuned.transition_endpoint_calib_center, tuned.transition_endpoint_calib_scale) == pytest.approx((0.25, 0.15))
