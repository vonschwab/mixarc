# tests/unit/test_var_bridge_add_only.py
"""Variable-bridge length must be ADD-only (Task 3, 2026-07-02 cascade reorder
plan): a segment's chosen interior length may only be >= its nominal
even-split length, never shorter. Shortening a segment (deleting a track) is
now the exclusive job of the remove-only edge_delete pass that runs later,
after break-glass repair.

Drives the real ``build_pier_bridge_playlist`` entry point directly (same
pattern as tests/unit/test_edge_delete.py's outlier-bundle test and
tests/unit/test_builder_pair_floor_wiring.py) with a hand-built two-pier
ArtifactBundle -- NOT a single-seed arc (num_seeds=1 hits the special-cased
``is_single_seed_arc`` path). This is the harness pattern the multi-pier
tests in this repo use when the live artifact isn't required (see
tests/unit/test_edge_delete.py's comment for why gui_fidelity isn't used
here: engineering a deterministic length-flex trigger against the live
artifact's real sonic vectors is not reliable).

Fixture geometry: pier A (0deg) and pier B (20deg) are a CLOSE pier pair
bridged by a candidate pool of exactly nominal-length (4) interior tracks --
three "good" tracks evenly spaced between the piers (5/10/15deg) and one bad
OUTLIER (200deg). Because the pool has exactly 4 usable candidates, the
nominal-length (4) build is FORCED to include the outlier, producing a badly
broken bottleneck edge (~-0.99, far below the 0.30 variable_bridge_min_edge
"good enough" threshold) that triggers the length-flex evaluation. Under the
pre-Task-3 bidirectional selector this reliably SHRINKS the segment (to 2 or
3, excluding the outlier, bottleneck ~0.98-0.99) -- the genuine RED this test
pins. Under the Task-3 add-only selector, shrinking is no longer an option
(lo == nominal): lengths above nominal have no additional usable candidates
in the pool (len(pool) < interior_len at 5/6), so the selector must fall back
to the forced nominal(4) build every time -- chosen == nominal, never below.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge.config import PierBridgeConfig
from src.playlist.pier_bridge_builder import build_pier_bridge_playlist

_VAR_BRIDGE_LOG_RE = re.compile(r"Var-bridge seg (\d+): nominal=(\d+) chosen=(\d+)")
_VAR_BRIDGE_STOP_RE = re.compile(
    r"Var-bridge seg (\d+): no path at interior=(\d+) — stopped probing "
    r"\(built (\d+) of (\d+) candidate lengths, skipped (\d+)\)"
)


def _vec(deg: float) -> list[float]:
    r = math.radians(deg)
    return [math.cos(r), math.sin(r)]


def _close_pier_pair_with_outlier_bundle() -> ArtifactBundle:
    # t0 = pier A (0deg), t1/t2/t3 = good interior chain (5/10/15deg), t4 = bad
    # outlier (200deg), t5 = pier B (20deg). Pool = exactly 4 candidates
    # (t1..t4) == nominal interior length, so the outlier is UNAVOIDABLE at
    # the nominal length but excludable at any shorter length.
    degs = [0, 5, 10, 15, 200, 20]
    X = np.array([_vec(d) for d in degs], dtype=float)
    n = X.shape[0]
    track_ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=track_ids,
        artist_keys=np.array([f"artist-{i}" for i in range(n)], dtype=object),
        track_artists=np.array([f"Artist {i}" for i in range(n)], dtype=object),
        track_titles=np.array([f"Track {i}" for i in range(n)], dtype=object),
        X_sonic=X,
        X_sonic_start=X,
        X_sonic_mid=X,
        X_sonic_end=X,
        X_genre_raw=np.eye(n, dtype=float),
        X_genre_smoothed=np.eye(n, dtype=float),
        genre_vocab=np.array([f"g{i}" for i in range(n)], dtype=object),
        track_id_to_index={str(tid): i for i, tid in enumerate(track_ids)},
    )


def _close_pier_pair_good_chain_bundle() -> ArtifactBundle:
    # t0 = pier A (0deg), t1/t2/t3 = good interior chain (5/10/15deg), t4 =
    # pier B (20deg). Pool = exactly 3 candidates (t1..t3) == nominal interior
    # length, all evenly spaced with no outlier, so the nominal build's
    # bottleneck is high -- well above variable_bridge_min_edge (0.30) -- and
    # the good-enough short circuit in choose_segment_length fires: exactly
    # ONE build happens, no other length is ever probed.
    degs = [0, 5, 10, 15, 20]
    X = np.array([_vec(d) for d in degs], dtype=float)
    n = X.shape[0]
    track_ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    return ArtifactBundle(
        artifact_path=Path("fake.npz"),
        track_ids=track_ids,
        artist_keys=np.array([f"artist-{i}" for i in range(n)], dtype=object),
        track_artists=np.array([f"Artist {i}" for i in range(n)], dtype=object),
        track_titles=np.array([f"Track {i}" for i in range(n)], dtype=object),
        X_sonic=X,
        X_sonic_start=X,
        X_sonic_mid=X,
        X_sonic_end=X,
        X_genre_raw=np.eye(n, dtype=float),
        X_genre_smoothed=np.eye(n, dtype=float),
        genre_vocab=np.array([f"g{i}" for i in range(n)], dtype=object),
        track_id_to_index={str(tid): i for i, tid in enumerate(track_ids)},
    )


def _build_with_var_bridge(caplog):
    cfg = PierBridgeConfig(
        transition_floor=-1.0,
        bridge_floor=-1.0,
        progress_enabled=False,
        center_transitions=False,
        collapse_segment_pool_by_artist=False,
        genre_steering_enabled=False,
        edge_repair_enabled=False,
        edge_delete_enabled=False,
        variable_bridge_length=True,
    )
    bundle = _close_pier_pair_with_outlier_bundle()
    with caplog.at_level(logging.INFO, logger="src.playlist.pier_bridge_builder"):
        result = build_pier_bridge_playlist(
            seed_track_ids=["t0", "t5"],
            total_tracks=6,  # 2 piers + 4 interior == nominal segment length 4
            bundle=bundle,
            candidate_pool_indices=[1, 2, 3, 4],
            cfg=cfg,
            X_genre_smoothed=bundle.X_genre_smoothed,
        )
    return result, caplog


def _parse_var_bridge_lines(caplog) -> list[tuple[int, int, int]]:
    hits = []
    for record in caplog.records:
        m = _VAR_BRIDGE_LOG_RE.search(record.getMessage())
        if m:
            hits.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return hits


def test_variable_bridge_never_shrinks_below_nominal(caplog):
    result, caplog = _build_with_var_bridge(caplog)
    assert result.success

    hits = _parse_var_bridge_lines(caplog)
    assert hits, "expected at least one 'Var-bridge seg ...' log line"
    for seg_idx, nominal, chosen in hits:
        assert chosen >= nominal, (
            f"segment {seg_idx} shrank below nominal: nominal={nominal} chosen={chosen} "
            "(variable bridge must be ADD-only per the 2026-07-02 cascade reorder)"
        )


def test_variable_bridge_genuine_no_path_skip_logs_stop_probing(caplog):
    """Fix round 2: on this fixture's default (non-zero) corridor width
    percentile, the corridor for this tiny synthetic pool collapses to a
    single candidate, so even the NOMINAL (4) build has no path -- a genuine,
    real no-path failure. Per var_bridge.py's stop_on_no_path contract, a
    non-finite nominal skips the walk-outward entirely (results has only the
    nominal entry), so this is a true built=1/skipped=2 case. That must log
    the 'stopped probing' line with the real failing interior length (4, not
    a '?' placeholder) and a real skip count, exactly once."""
    result, caplog = _build_with_var_bridge(caplog)
    assert result.success

    stop_hits = [
        m.groups() for r in caplog.records
        if (m := _VAR_BRIDGE_STOP_RE.search(r.getMessage()))
    ]
    assert len(stop_hits) == 1, (
        f"expected exactly one 'stopped probing' line, got {len(stop_hits)}: {stop_hits}"
    )
    seg_idx, interior, built, candidates, skipped = (int(x) for x in stop_hits[0])
    assert interior == 4, f"expected the nominal length itself (4) to be the failing build, got interior={interior}"
    assert built == 1, f"expected exactly 1 build (nominal failed, walk-outward never started), got {built}"
    assert candidates == 3, f"expected 3 candidate lengths (4,5,6), got {candidates}"
    assert skipped == candidates - built == 2


def test_variable_bridge_nominal_good_enough_never_logs_stop_probing(caplog):
    """Fix round 2 regression test: when the nominal build is already >=
    variable_bridge_min_edge, choose_segment_length short-circuits after ONE
    build (var_bridge.py:52-53) -- nothing failed and nothing was skipped. The
    'stopped probing' guard must stay silent (the bug this round fixed logged
    a false 'no path' line here because len(_vbl_builds)=1 < _vbl_candidates=3
    was being used, on its own, as the trigger)."""
    cfg = PierBridgeConfig(
        transition_floor=-1.0,
        bridge_floor=-1.0,
        progress_enabled=False,
        center_transitions=False,
        collapse_segment_pool_by_artist=False,
        genre_steering_enabled=False,
        edge_repair_enabled=False,
        edge_delete_enabled=False,
        variable_bridge_length=True,
        # The default width-percentile corridor keeps only the top slice of a
        # pool by min-sim to each pier; on this 3-candidate synthetic pool that
        # collapses to size 1 regardless of chain quality (unrelated to this
        # fix). 0.0 keeps the whole tiny pool so the nominal build actually
        # succeeds -- needed to exercise the good-enough short-circuit at all.
        corridor_width_percentile=0.0,
    )
    bundle = _close_pier_pair_good_chain_bundle()
    with caplog.at_level(logging.INFO, logger="src.playlist.pier_bridge_builder"):
        result = build_pier_bridge_playlist(
            seed_track_ids=["t0", "t4"],
            total_tracks=5,  # 2 piers + 3 interior == nominal segment length 3
            bundle=bundle,
            candidate_pool_indices=[1, 2, 3],
            cfg=cfg,
            X_genre_smoothed=bundle.X_genre_smoothed,
        )
    assert result.success

    hits = _parse_var_bridge_lines(caplog)
    assert hits, "expected at least one 'Var-bridge seg ...' log line"
    seg_idx, nominal, chosen = hits[0]
    assert nominal == 3 and chosen == 3, (
        f"expected the good-enough nominal chain to short-circuit at nominal=3, got {hits[0]}"
    )

    # Substring, not _VAR_BRIDGE_STOP_RE: that regex requires interior=(\d+), so the
    # pre-fix guard's malformed "interior=?" output slipped straight through it and this
    # assertion passed vacuously. Matching on the invariant part of the message makes the
    # test fail if the guard is ever reverted to the count-only form.
    stop_hits = [r.getMessage() for r in caplog.records if "stopped probing" in r.getMessage()]
    assert not stop_hits, (
        f"nominal was good-enough (single build, nothing failed) -- 'stopped probing' must not "
        f"fire, but got: {stop_hits}"
    )


def test_probe_builds_get_reduced_widen_attempts_nominal_does_not(caplog):
    """The nominal build keeps the full corridor_widen_attempts; probe builds get
    variable_bridge_probe_widen_attempts. This is where the ~100s cost lives: a
    no-path build widens unconditionally to its FULL attempt budget, and probes
    pay that for lengths that were never going to contribute.

    Uses the outlier bundle with corridor_width_percentile=0.0 (keep the whole
    4-candidate pool): the nominal (4) build is forced to include the outlier
    and finds a path immediately (bridge_floor=-1.0 means no widening needed at
    nominal at all -- zero CorridorWiden lines for it). The add-only
    walk-outward then probes interior=5, which has no path at all (only 4
    candidates in the pool) -- a genuine probe no-path build, which is exactly
    the expensive case this knob caps."""
    cfg = PierBridgeConfig(
        transition_floor=-1.0,
        bridge_floor=-1.0,
        progress_enabled=False,
        center_transitions=False,
        collapse_segment_pool_by_artist=False,
        genre_steering_enabled=False,
        edge_repair_enabled=False,
        edge_delete_enabled=False,
        variable_bridge_length=True,
        corridor_width_percentile=0.0,
        corridor_widen_attempts=2,
        variable_bridge_probe_widen_attempts=1,
    )
    bundle = _close_pier_pair_with_outlier_bundle()
    with caplog.at_level(logging.INFO, logger="src.playlist.pier_bridge_builder"):
        result = build_pier_bridge_playlist(
            seed_track_ids=["t0", "t5"],
            total_tracks=6,
            bundle=bundle,
            candidate_pool_indices=[1, 2, 3, 4],
            cfg=cfg,
            X_genre_smoothed=bundle.X_genre_smoothed,
        )
    assert result.success
    # The CorridorWiden lines carry the attempt index; a probe must never log a
    # higher attempt number than the probe cap allows.
    widen = [r.getMessage() for r in caplog.records if "CorridorWiden[" in r.getMessage()]
    assert widen, "expected the interior=5 probe to actually widen (and hit no-path)"
    for line in widen:
        if "attempt " in line:
            n = int(line.split("attempt ")[1].split(" ")[0].rstrip(":"))
            assert n <= 1, f"probe attempt {n} exceeds the probe cap (1): {line}"


def test_probe_cap_defaults_leave_skip_log_numbers_unchanged(caplog):
    """Guard against the cap silently changing the no-path skip accounting: this
    knob reduces a probe's COST, it must not suppress probes."""
    def run(probe_attempts):
        caplog.clear()
        cfg = PierBridgeConfig(
            transition_floor=-1.0,
            bridge_floor=-1.0,
            progress_enabled=False,
            center_transitions=False,
            collapse_segment_pool_by_artist=False,
            genre_steering_enabled=False,
            edge_repair_enabled=False,
            edge_delete_enabled=False,
            variable_bridge_length=True,
            corridor_width_percentile=0.0,
            corridor_widen_attempts=2,
            variable_bridge_probe_widen_attempts=probe_attempts,
        )
        bundle = _close_pier_pair_with_outlier_bundle()
        with caplog.at_level(logging.INFO, logger="src.playlist.pier_bridge_builder"):
            build_pier_bridge_playlist(
                seed_track_ids=["t0", "t5"],
                total_tracks=6,
                bundle=bundle,
                candidate_pool_indices=[1, 2, 3, 4],
                cfg=cfg,
                X_genre_smoothed=bundle.X_genre_smoothed,
            )
        return [r.getMessage() for r in caplog.records if "stopped probing" in r.getMessage()]

    hits = run(1)
    assert hits, "expected a genuine 'stopped probing' line for the interior=5 no-path probe"
    assert run(2) == hits, "probe widen cap must not change WHICH probes are skipped"
