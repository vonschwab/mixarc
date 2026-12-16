"""Durations survive bundle restriction, and a dead duration setting is loud.

The long-track penalty and cutoff read ``bundle.durations_ms``. Excluding tracks
(recency, freshness, live albums) slices the bundle; if the slice drops the
column the setting silently stops acting for exactly those runs.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.candidate_pool import build_candidate_pool
from src.playlist.config import CandidatePoolConfig
from src.playlist.pipeline.bundle_restrict import restrict_bundle

DURATIONS = np.array([200_000, 210_000, 600_000, 220_000, 230_000], dtype=np.int32)


def _bundle(n: int = 5) -> ArtifactBundle:
    ids = [f"t{i}" for i in range(n)]
    return ArtifactBundle(
        artifact_path=Path("test://bundle"),
        track_ids=np.array(ids),
        artist_keys=np.array([f"a{i}" for i in range(n)]),
        track_artists=np.array([f"a{i}" for i in range(n)]),
        track_titles=np.array([f"title {i}" for i in range(n)]),
        X_sonic=np.zeros((n, 4)),
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        X_genre_raw=np.zeros((n, 1)),
        X_genre_smoothed=np.zeros((n, 1)),
        genre_vocab=np.array(["g0"]),
        track_id_to_index={t: i for i, t in enumerate(ids)},
        durations_ms=DURATIONS[:n].copy(),
    )


def _restrict(bundle, *, allowed=None, excluded=None):
    return restrict_bundle(
        bundle,
        "t0",
        0,
        anchor_seed_ids=["t0"],
        allowed_track_ids=allowed,
        excluded_track_ids=excluded,
        allowed_track_ids_set=None,
    )


def test_exclusion_only_slice_keeps_durations_aligned():
    out, _, _ = _restrict(_bundle(), excluded={"t1"})
    assert out.durations_ms is not None
    kept_ids = [str(t) for t in out.track_ids]
    assert kept_ids == ["t0", "t2", "t3", "t4"]
    assert out.durations_ms.tolist() == [200_000, 600_000, 220_000, 230_000]


def test_allowed_plus_excluded_slice_keeps_durations_aligned():
    out, _, _ = _restrict(_bundle(), allowed=["t0", "t1", "t2", "t3"], excluded={"t3"})
    assert [str(t) for t in out.track_ids] == ["t0", "t1", "t2"]
    assert out.durations_ms.tolist() == [200_000, 210_000, 600_000]


def test_slice_has_no_include_durations_switch():
    import inspect

    from src.playlist.pipeline import bundle_restrict

    assert "include_durations" not in inspect.signature(bundle_restrict._slice_bundle).parameters


def _cfg(**kw) -> CandidatePoolConfig:
    base = dict(
        similarity_floor=-1.0,
        min_sonic_similarity=None,
        max_pool_size=20,
        target_artists=4,
        candidates_per_artist=20,
        seed_artist_bonus=0,
        max_artist_fraction_final=1.0,
        genre_compatibility_enabled=False,
        title_hard_exclude_flags=frozenset(),
        genre_idf_enabled=False,
        pace_admission_floor=0.0,
    )
    base.update(kw)
    return CandidatePoolConfig(**base)


def _pool(durations, cfg):
    n = 5
    return build_candidate_pool(
        seed_idx=0,
        embedding=np.ones((n, 4)),
        artist_keys=np.array([f"a{i}" for i in range(n)]),
        durations_ms=durations,
        cfg=cfg,
        random_seed=0,
    )


def test_pool_warns_when_penalty_enabled_but_durations_missing(caplog):
    with caplog.at_level(logging.WARNING, logger="src.playlist.candidate_pool"):
        _pool(None, _cfg(duration_penalty_enabled=True))
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and "duration" in r.getMessage().lower()]
    assert warned, "enabled duration penalty with no durations must warn"


def test_pool_warns_when_no_seed_has_a_known_duration(caplog):
    durations = np.array([0, 210_000, 600_000, 220_000, 230_000], dtype=np.int32)
    with caplog.at_level(logging.WARNING, logger="src.playlist.candidate_pool"):
        _pool(durations, _cfg(duration_penalty_enabled=True))
    assert any(r.levelno == logging.WARNING and "duration" in r.getMessage().lower() for r in caplog.records)


def test_pool_is_quiet_when_penalty_disabled_or_data_present(caplog):
    with caplog.at_level(logging.WARNING, logger="src.playlist.candidate_pool"):
        _pool(None, _cfg(duration_penalty_enabled=False))
        _pool(DURATIONS, _cfg(duration_penalty_enabled=True))
    assert not [r for r in caplog.records if "duration" in r.getMessage().lower()]


def test_cutoff_excludes_long_track_after_slice():
    out, seed_idx, _ = _restrict(_bundle(), excluded={"t1"})
    res = build_candidate_pool(
        seed_idx=seed_idx,
        embedding=np.ones((len(out.track_ids), 4)),
        artist_keys=out.artist_keys,
        durations_ms=out.durations_ms,
        cfg=_cfg(similarity_floor=0.0, duration_penalty_enabled=True, duration_cutoff_multiplier=2.5),
        random_seed=0,
    )
    # t2 is 600s against a 200s reference (>2.5x = 500s): cut.
    kept = {str(out.track_ids[i]) for i in res.pool_indices.tolist()}
    assert "t2" not in kept
    assert {"t3", "t4"} <= kept
