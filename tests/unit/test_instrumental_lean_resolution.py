"""The Instrumental checkbox must act, or say plainly that it did not.

One default strength everywhere; a checkbox with no strength or no voice data
warns and is dropped; tracks with no stored voice probability are neutral, not
favored (an unknown track used to carry a zero penalty, i.e. look instrumental).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from src.playlist.config import (
    DEFAULT_INSTRUMENTAL_PENALTY_WEIGHT,
    CandidatePoolConfig,
    default_ds_config,
)
from src.playlist.instrumental_loader import resolve_instrumental_lean
from src.playlist.pier_bridge.config import PierBridgeConfig


def _sidecar(tmp_path, ids, vp):
    path = tmp_path / "instrumental_sidecar.npz"
    np.savez(path, track_ids=np.array(ids, dtype=object), voice_prob=np.array(vp, dtype=np.float32))
    return str(path)


def test_one_default_weight_everywhere():
    assert DEFAULT_INSTRUMENTAL_PENALTY_WEIGHT == pytest.approx(1.5)
    assert PierBridgeConfig().instrumental_penalty_weight == DEFAULT_INSTRUMENTAL_PENALTY_WEIGHT
    assert CandidatePoolConfig.__dataclass_fields__["instrumental_penalty_weight"].default == DEFAULT_INSTRUMENTAL_PENALTY_WEIGHT
    # A config with no instrumental_penalty_weight key still gets the default.
    cfg = default_ds_config("dynamic", playlist_len=5, overrides={"pier_bridge": {"instrumental_enabled": True}})
    assert cfg.candidate.instrumental_penalty_weight == DEFAULT_INSTRUMENTAL_PENALTY_WEIGHT


def test_zero_weight_warns_and_is_inactive(tmp_path, caplog):
    path = _sidecar(tmp_path, ["a", "b"], [0.9, 0.1])
    with caplog.at_level(logging.WARNING):
        lean = resolve_instrumental_lean(["a", "b"], sidecar_path=path, weight=0.0)
    assert not lean.active and lean.voice_prob is None
    assert lean.reason
    assert any(r.levelno == logging.WARNING and "instrumental" in r.getMessage().lower() for r in caplog.records)


def test_missing_sidecar_warns_and_is_inactive(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        lean = resolve_instrumental_lean(["a", "b"], sidecar_path=str(tmp_path / "nope.npz"), weight=0.6)
    assert not lean.active
    assert any(r.levelno == logging.WARNING and "Instrumental lean ON" in r.getMessage() for r in caplog.records)


def test_sidecar_with_no_overlap_is_inactive(tmp_path):
    path = _sidecar(tmp_path, ["x", "y"], [0.9, 0.1])
    lean = resolve_instrumental_lean(["a", "b"], sidecar_path=path, weight=0.6)
    assert not lean.active


def test_tracks_without_voice_data_get_the_mean_of_those_with_it(tmp_path):
    path = _sidecar(tmp_path, ["a", "b", "c"], [0.9, 0.1, 0.5])
    lean = resolve_instrumental_lean(["a", "b", "c", "new"], sidecar_path=path, weight=0.6)
    assert lean.active
    assert lean.n_missing == 1
    assert lean.fill_value == pytest.approx(0.5)
    assert lean.voice_prob[3] == pytest.approx(0.5)
    assert lean.voice_prob[:3].tolist() == pytest.approx([0.9, 0.1, 0.5])
    # Reporting keeps the stored values: an unknown track is not counted as vocal.
    assert np.isnan(lean.raw[3])
