"""The opt-in audit path and the live beam scorer must compute the SAME T.

After the calibrated-sigmoid rescale was single-sourced into
vec._calibrate_transition_cos, both score_transition_edge (live beam) and the
audit's _compute_transition_score_raw_and_transformed (via the PierBridgeConfig
wrapper) route through that one function. This guards the latent divergence the
old duplicate (x+1)/2 copies would have caused post-fix.

The fixture gives whole, start, mid and end four different vectors and scores
with the live weights and sigmoids, so a scorer that reads the wrong matrix (or
swaps start and end) produces a different T and fails here.
"""
import pytest

from src.playlist.pier_bridge.config import (
    PierBridgeConfig,
    _compute_transition_score_raw_and_transformed,
)
from src.playlist.transition_metrics import (
    DEFAULT_TRANSITION_WEIGHTS,
    TransitionMetricContext,
    score_transition_edge,
    transition_scoring_kwargs,
)
from tests.support.transition_fixtures import distinct_random_matrices

PAIRS = [(0, 1), (2, 4), (3, 5), (6, 7)]


def _ctx(m, **swap):
    parts = {**m, **swap}
    return TransitionMetricContext(
        X_full=parts["whole"], X_start=parts["start"], X_mid=parts["mid"], X_end=parts["end"],
        X_sonic_norm=parts["whole"], center_transitions=True, **transition_scoring_kwargs("muq"),
    )


def _cfg():
    return PierBridgeConfig(center_transitions=True)


def _audit_T(m, a, b, *, start, end):
    return _compute_transition_score_raw_and_transformed(a, b, m["whole"], start, m["mid"], end, _cfg())[1]


def test_audit_uses_the_live_weights():
    cfg = _cfg()
    assert (cfg.weight_end_start, cfg.weight_mid_mid, cfg.weight_full_full) == DEFAULT_TRANSITION_WEIGHTS


def test_audit_transformed_equals_beam_T():
    m = distinct_random_matrices()
    ctx = _ctx(m)
    for a, b in PAIRS:
        beam_t = score_transition_edge(ctx, a, b)["T"]
        assert abs(float(_audit_T(m, a, b, start=m["start"], end=m["end"])) - float(beam_t)) < 1e-9, (a, b)


def test_swapping_start_and_end_changes_the_score():
    m = distinct_random_matrices()
    ctx = _ctx(m)
    moved = [
        abs(float(_audit_T(m, a, b, start=m["end"], end=m["start"])) - float(score_transition_edge(ctx, a, b)["T"]))
        for a, b in PAIRS
    ]
    assert max(moved) > 0.05, moved
    swapped_ctx = _ctx(m, start=m["end"], end=m["start"])
    assert any(
        abs(score_transition_edge(swapped_ctx, a, b)["T"] - score_transition_edge(ctx, a, b)["T"]) > 0.05
        for a, b in PAIRS
    )


@pytest.mark.parametrize("a,b", PAIRS)
def test_scored_values_are_not_saturated(a, b):
    t = score_transition_edge(_ctx(distinct_random_matrices()), a, b)["T"]
    assert 0.2 < t < 0.95
