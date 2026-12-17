"""
Pier-bridge goldens with the LIVE features switched on.

The smoke goldens (test_pier_bridge_smoke_golden.py) pin the core beam with variable
bridge length and edge delete OFF. This file pins what listeners actually get: variable
bridge length, tail-DP, break-glass edge repair, edge delete, mini-piers with balanced
gap spacing, One Each (max_non_seed_tracks_per_artist=1) and seed locks, all at once.
It is the safety net for splitting ``build_pier_bridge_playlist`` into stage modules: the
playlist, the per-segment lengths, the warnings and what each repair pass did must come
out identical.

Compared exactly: track ids, seed positions, warning types, per-segment target/actual
lengths, repair/delete swap logs, tail-DP / flex / mini-pier activity (read from the
builder's INFO log, which the stages must keep writing under the builder's logger name).
Compared within 1e-4: every score (CI runs a different BLAS than the machine that wrote
the goldens).

Each scenario asserts the features it is meant to exercise really fired, so a golden can
never quietly degrade into a plain beam run. Re-baseline after an INTENTIONAL behaviour
change with --generate-golden and review the diff.
"""
from __future__ import annotations

import collections
import functools
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge_builder import PierBridgeConfig, build_pier_bridge_playlist
from src.playlist.run_audit import InfeasibleHandlingConfig
from tests.support.golden import load_golden

GOLDEN_DIR = Path(__file__).parent / "goldens" / "pier_bridge_stages"
BUILDER_LOGGER = "src.playlist.pier_bridge_builder"
SCORE_TOL = 1e-4


@functools.lru_cache(maxsize=None)
def _make_bundle(seed: int, n: int = 150, dim: int = 16, n_artists: int = 60, gdim: int = 12):
    """A synthetic library: a noisy 1-D sonic manifold with some outliers (so weak edges
    exist and the repair passes have work), genre clusters along the manifold, and
    ~2.5 tracks per artist (so One Each actually bites)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.random(n))
    base = rng.standard_normal((3, dim))
    X = (
        np.outer(np.cos(3 * t), base[0])
        + np.outer(np.sin(3 * t), base[1])
        + np.outer(t, base[2])
        + 0.35 * rng.standard_normal((n, dim))
    )
    outliers = rng.choice(n, size=n // 12, replace=False)
    X[outliers] = rng.standard_normal((len(outliers), dim)) * 1.3
    perm = rng.permutation(n)
    X, t = X[perm], t[perm]
    ids = np.array([f"t{i}" for i in range(n)])
    artist = rng.integers(0, n_artists, size=n)
    genre = (np.exp(-((t[:, None] - np.linspace(0, 1, gdim)[None, :]) ** 2) / 0.02) > 0.5).astype(float)
    genre_smoothed = np.clip(genre + 0.05 * rng.standard_normal(genre.shape), 0.0, 1.0)
    bundle = ArtifactBundle(
        artifact_path=Path("stages_golden"),
        track_ids=ids,
        artist_keys=np.array([f"a{a}" for a in artist]),
        track_artists=np.array([f"Artist {a}" for a in artist]),
        track_titles=np.array([f"Song {i}" for i in range(n)]),
        X_sonic=X,
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        X_genre_raw=genre,
        X_genre_smoothed=genre_smoothed,
        genre_vocab=np.array([f"g{i}" for i in range(gdim)]),
        track_id_to_index={str(x): i for i, x in enumerate(ids)},
        durations_ms=rng.integers(150_000, 300_000, size=n).astype(np.int64),
    )
    return bundle, t


# bundle seed, where on the manifold the seeds sit (quantiles), total tracks, cfg overrides,
# seed locks {seed ordinal in the quantile list: slot}, features that MUST fire.
HARD_FLOORS = dict(tail_dp_floor=0.7, edge_repair_t_floor=0.7, variable_bridge_min_edge=0.7, transition_floor=0.5)
SCENARIOS: Dict[str, Dict[str, Any]] = {
    # Everything fires: weak landings swapped by tail-DP, an edge repaired, one deleted,
    # lengths flexed, waypoints inserted.
    "all_features_four_seeds": dict(
        bundle_seed=1, quantiles=[0.05, 0.4, 0.7, 0.95], total=36, cfg={},
        must={"tail_dp", "repair", "delete", "flex", "mini"},
    ),
    "repair_and_tail_four_seeds": dict(
        bundle_seed=3, quantiles=[0.05, 0.4, 0.7, 0.95], total=36, cfg={},
        must={"tail_dp", "repair", "flex", "mini"},
    ),
    # Two piers: one long segment split by mini-piers, then repaired and trimmed.
    "two_seeds_repair_delete": dict(
        bundle_seed=3, quantiles=[0.2, 0.8], total=24, cfg={},
        must={"repair", "delete", "flex", "mini"},
    ),
    # High floors make every pass hunt harder.
    "hard_floors_tail_delete": dict(
        bundle_seed=1, quantiles=[0.2, 0.8], total=24, cfg=HARD_FLOORS,
        must={"tail_dp", "delete", "flex", "mini"},
    ),
    "hard_floors_all_passes": dict(
        bundle_seed=0, quantiles=[0.2, 0.8], total=24, cfg=HARD_FLOORS,
        must={"tail_dp", "repair", "flex", "mini"},
    ),
    # First/Last locks on seeds that would otherwise be ordered differently.
    "seed_locks_first_and_last": dict(
        bundle_seed=1, quantiles=[0.05, 0.4, 0.7, 0.95], total=36, cfg={}, locks={2: 0, 0: -1},
        must={"repair", "flex", "mini", "locks"},
    ),
    # Variable length at its busiest, no repair passes needed.
    "flexed_three_seeds": dict(
        bundle_seed=2, quantiles=[0.1, 0.5, 0.9], total=30, cfg={},
        must={"flex", "mini"},
    ),
}


class _Collector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _plain(value: Any) -> Any:
    """JSON-safe copy: numpy scalars/arrays to Python, floats rounded, dict keys sorted."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return round(f, 6) if np.isfinite(f) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def _seed_ids(spec: Dict[str, Any]) -> List[str]:
    bundle, manifold = _make_bundle(spec["bundle_seed"])
    order = np.argsort(manifold)
    return [str(bundle.track_ids[int(order[int(len(order) * q)])]) for q in spec["quantiles"]]


def _run(name: str) -> Dict[str, Any]:
    spec = SCENARIOS[name]
    bundle, _ = _make_bundle(spec["bundle_seed"])
    seed_ids = _seed_ids(spec)
    seed_idx = {bundle.track_id_to_index[s] for s in seed_ids}
    cfg = PierBridgeConfig(
        variable_bridge_length=True,
        edge_repair_enabled=True,
        tail_dp_enabled=True,
        edge_delete_enabled=True,
        mini_pier_enabled=True,
        center_transitions=True,
        max_non_seed_tracks_per_artist=1,  # One Each
        **spec["cfg"],
    )
    locks = {seed_ids[k]: v for k, v in (spec.get("locks") or {}).items()} or None

    collector = _Collector()
    logger = logging.getLogger(BUILDER_LOGGER)
    old_level = logger.level
    logger.addHandler(collector)
    logger.setLevel(logging.INFO)
    try:
        result = build_pier_bridge_playlist(
            seed_track_ids=seed_ids,
            total_tracks=spec["total"],
            bundle=bundle,
            candidate_pool_indices=[i for i in range(len(bundle.track_ids)) if i not in seed_idx],
            cfg=cfg,
            infeasible_handling=InfeasibleHandlingConfig(guarantee_feasible=True),
            min_gap=3,
            seed_locks=locks,
        )
    finally:
        logger.removeHandler(collector)
        logger.setLevel(old_level)

    stats = result.stats or {}
    swap_log = stats.get("edge_repair_swap_log", [])
    msgs = collector.messages
    activity = {
        "tail_dp_swaps": sum(m.startswith("Tail-DP seg") for m in msgs),
        "flexed_segments": sum(m.startswith("Var-bridge seg") and "flexed=True" in m for m in msgs),
        "mini_piers_inserted": sum(
            int(m.group(1)) for m in (re.match(r"Mini-piers: (\d+) waypoint", x) for x in msgs) if m
        ),
    }
    return {
        "track_ids": list(result.track_ids),
        "seed_positions": [int(p) for p in result.seed_positions],
        "success": bool(result.success),
        "warning_types": [str(w.get("type")) for w in stats.get("warnings", [])],
        "seed_lock_notices": list(stats.get("seed_lock_notices", [])),
        "segments": [
            {
                "pier_a": d.pier_a_id,
                "pier_b": d.pier_b_id,
                "target_length": int(d.target_length),
                "actual_length": int(d.actual_length),
                "success": bool(d.success),
                "worst_edge_score": _plain(d.worst_edge_score),
                "mean_edge_score": _plain(d.mean_edge_score),
            }
            for d in result.segment_diagnostics
        ],
        "activity": activity,
        "edge_repair_applied": bool(stats.get("edge_repair_applied")),
        # The log also lists every candidate it REJECTED (tens of KB); pin the swaps that
        # happened in full and the rejections as counts per reason.
        "edge_repair_swaps": _plain([e for e in swap_log if isinstance(e, dict) and "new_idx" in e]),
        "edge_repair_rejections": dict(
            sorted(
                collections.Counter(
                    str(e.get("reason")) for e in swap_log if isinstance(e, dict) and "new_idx" not in e
                ).items()
            )
        ),
        "edge_delete_applied": bool(stats.get("edge_delete_applied")),
        "edge_delete_log": _plain(stats.get("edge_delete_log", [])),
        "min_transition": _plain(stats.get("min_transition")),
        "mean_transition": _plain(stats.get("mean_transition")),
        "edge_T": [_plain(e.get("T")) for e in stats.get("edge_scores", [])],
    }


def _assert_same(path: str, got: Any, want: Any) -> None:
    """Exact for everything but floats; floats within SCORE_TOL."""
    if isinstance(want, float) or isinstance(got, float):
        assert got is not None and want is not None, f"{path}: {got!r} vs {want!r}"
        assert abs(float(got) - float(want)) <= SCORE_TOL, f"{path}: {got!r} vs {want!r}"
    elif isinstance(want, dict):
        assert isinstance(got, dict) and sorted(got) == sorted(want), f"{path}: keys {sorted(got)!r} vs {sorted(want)!r}"
        for k in want:
            _assert_same(f"{path}.{k}", got[k], want[k])
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), (
            f"{path}: length {len(got)} vs {len(want)}\n  got  {got}\n  want {want}"
        )
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_same(f"{path}[{i}]", g, w)
    else:
        assert got == want, f"{path}: {got!r} vs {want!r}"


def _fired(snapshot: Dict[str, Any]) -> set:
    a = snapshot["activity"]
    fired = set()
    if a["tail_dp_swaps"] > 0:
        fired.add("tail_dp")
    if snapshot["edge_repair_applied"]:
        fired.add("repair")
    if snapshot["edge_delete_applied"]:
        fired.add("delete")
    if a["flexed_segments"] > 0:
        fired.add("flex")
    if a["mini_piers_inserted"] > 0:
        fired.add("mini")
    return fired


@pytest.mark.parametrize("scenario_name", sorted(SCENARIOS))
def test_pier_bridge_stages_golden(scenario_name, request):
    spec = SCENARIOS[scenario_name]
    snapshot = _run(scenario_name)

    fired = _fired(snapshot)
    if spec.get("locks"):
        # Locks are real: the seed locked first opens the playlist, the one locked last closes it.
        ids = _seed_ids(spec)
        first_seed = [k for k, v in spec["locks"].items() if v == 0][0]
        last_seed = [k for k, v in spec["locks"].items() if v == -1][0]
        assert snapshot["track_ids"][0] == ids[first_seed]
        assert snapshot["track_ids"][-1] == ids[last_seed]
        assert not snapshot["seed_lock_notices"]
        fired.add("locks")
    missing = spec["must"] - fired
    assert not missing, (
        f"{scenario_name}: expected features did not fire: {sorted(missing)} (fired: {sorted(fired)}). "
        "The scenario no longer exercises what it is named for; pick new parameters."
    )
    assert snapshot["success"]

    expected = load_golden(request, GOLDEN_DIR / f"{scenario_name}.json", snapshot)
    _assert_same(scenario_name, snapshot, expected)
