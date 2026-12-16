"""Phase 1 Task 9 (spec section 6): permanent crater regressions.

The corridor-pooling design spec's own acceptance section names two cells --
SADE+home and Swirlies+home -- as the "crater" cells the whole corridor body
of work exists to fix (docs/superpowers/specs/2026-07-12-corridor-first-
pooling-design.md section 1: "SADE+home and Swirlies+home craters traced
end-to-end" at T=0.028/T=0.018 under the pre-corridor legacy pool). This test
pins the floor permanently, independent of golden-file churn (spec section 6:
"permanent crater regressions are golden-independent" -- goldens get
re-baselined every phase; this test's bar does not move with them).

Multi-pier seeds via ``generate_like_gui`` (CLAUDE.md session discipline:
"Multi-pier seeds through the gui_fidelity harness -- never hand-built
overrides, never single-seed topology"), never a fabricated single-seed
fixture. The seed track_ids below are 5 real SADE / Swirlies tracks spanning
every studio album in the library (hand-picked from ``tracks`` via
Artist/Title, not derived from the artist-clustering medoid selection the
production Artist-mode corpus captures use) -- a faithful multi-pier proxy
for the corpus's "artist name -> clustered piers" cells, not a byte-identical
replay of them. Consequently this test's own min_T numbers will NOT match the
corpus's SADE/home (currently plateaued at 0.454, see Concerns in
.superpowers/sdd/p1-permode-width-report.md and the known-issues section of
docs/corridor_baseline/phase1_contract_report.md) or Swirlies/home values --
this test only pins the FLOOR (min_T >= transition_floor, below_floor == 0)
for its own hand-picked multi-pier topology, not the corpus's specific
plateau number.

"home" detent axes (sonic_mode=strict, genre_mode=strict, cohesion_mode=
dynamic, pace_mode=dynamic) match scripts/corridor_baseline/runner.py's
``DETENTS["home"]`` exactly -- the same slider combination the corpus/probe
harness uses for every "home" cell.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.gui_fidelity import gui_ui_state, generate_like_gui, resolved_artifact_path

ART = Path(resolved_artifact_path())
_requires_artifact = pytest.mark.skipif(not ART.exists(), reason="live artifact required")

HOME_UI_KWARGS = dict(
    sonic_mode="strict", genre_mode="strict", cohesion_mode="dynamic", pace_mode="dynamic",
)

# 5 real SADE tracks, one per studio album (Diamond Life -> Love Deluxe ->
# Lovers Rock -> Promise -> Stronger Than Pride), spanning the full sonic/era
# range of the artist's catalog -- a faithful multi-pier stand-in for what
# artist-mode medoid clustering would select across clusters.
SADE_SEEDS = [
    "85e1a8a201f3e207a3183add4ef883bc",  # Smooth Operator (Diamond Life)
    "df832f354e8709c1d50db50af3f09598",  # No Ordinary Love (Love Deluxe)
    "045d42de29c67c608e1a5c4d614d31f5",  # King Of Sorrow (Lovers Rock)
    "625542465149f8b807073ef7c30870c2",  # The Sweetest Taboo (Promise)
    "76ba6c587d5863a299d22995dfd9d5ca",  # Love is Stronger Than Pride (Stronger Than Pride)
]

# 5 real Swirlies tracks spanning all 3 studio albums (Blonder Tongue Audio
# Baton x2, They Spent Their Wild Youthful Days... x2, What to Do About Them
# x1) -- the sentinel cell the pool-starvation research (M1-M4,
# docs/POOL_STARVATION_RESEARCH_2026-07-12.md) traced end-to-end.
SWIRLIES_SEEDS = [
    "6ed03ec90deef8e359c87af5f23f2143",  # Bell (Blonder Tongue Audio Baton)
    "61dd49c4f4674caa7bdbcc84be487d42",  # Park the Car by the Side of the Road (Blonder Tongue Audio Baton)
    "229154e1a1c83142e74b11a09ac49ba1",  # San Cristobal de Las Casas (They Spent...)
    "8901900b93b70017d98704054dd08209",  # Sunn (They Spent...)
    "e16a08426b5fa32959160d2ae20f43a4",  # Cousteau (What to Do About Them)
]


def _assert_no_crater(seeds: list[str], label: str) -> None:
    ui = gui_ui_state(**HOME_UI_KWARGS)
    res = generate_like_gui(seeds=seeds, ui=ui, length=20, random_seed=0)
    playlist_stats = res.playlist_stats.get("playlist", {})

    min_t = playlist_stats.get("min_transition")
    below_floor = playlist_stats.get("below_floor_count")
    transition_floor = playlist_stats.get("transition_floor")

    assert min_t is not None, f"{label}: min_transition missing from playlist_stats"
    assert transition_floor is not None, f"{label}: transition_floor missing from playlist_stats"
    assert below_floor is not None, f"{label}: below_floor_count missing from playlist_stats"

    assert min_t >= transition_floor, (
        f"{label}: CRATER — min_T={min_t:.4f} below transition_floor={transition_floor:.4f} "
        f"(track_ids={res.track_ids})"
    )
    assert below_floor == 0, (
        f"{label}: {below_floor} edge(s) below the transition floor "
        f"(min_T={min_t:.4f}, floor={transition_floor:.4f})"
    )


@pytest.mark.integration
@pytest.mark.slow
@_requires_artifact
def test_sade_home_does_not_crater():
    """SADE+home: pre-corridor legacy pooling produced T=0.028 (spec section 1).
    This hand-picked multi-pier proxy currently holds well clear of the floor
    (min_T ~0.40 as of this task's writing) -- the corpus's own clustered-pier
    SADE/home cell plateaus at 0.454 under every tested strict width (KNOWN
    ISSUE, not a regression this test is meant to catch; see
    docs/corridor_baseline/phase1_contract_report.md's known-issues section).
    This test's job is narrower and permanent: never again let SADE/home fall
    BELOW the transition floor, regardless of which phase's width/golden
    churn is in flight."""
    _assert_no_crater(SADE_SEEDS, "SADE+home")


@pytest.mark.integration
@pytest.mark.slow
@_requires_artifact
def test_swirlies_home_does_not_crater():
    """Swirlies+home: pre-corridor legacy pooling produced T=0.018, below_floor=4
    (spec section 1; the M1 "amputated manifold" pool-starvation sentinel).
    Corridor pooling fixed this cell to below_floor=0 by Task 6 and it has
    held at every subsequent gate (Task 8 flip, width re-pin, per-mode
    widths). This test pins that recovery permanently, golden-file-
    independent, per spec section 6."""
    _assert_no_crater(SWIRLIES_SEEDS, "Swirlies+home")


# ─────────────────────────────────────────────────────────────────────────
# Phase 2 Task 2 outcomes (RELATIVE repair triggers, commit fea3e8c and its
# parent 74d8add). The relative-epsilon trigger (`tail_dp.relative_epsilon`
# and `edge_repair.relative_epsilon`, default 0.25) lets tail-DP and edge
# repair act on a weak-but-not-broken edge: one that clears the absolute 0.30
# floor but sits far below the playlist's own level. A fixed minimum_T number
# cannot guard that: scoring changes move every playlist's numbers, and a
# playlist that is already good without the feature passes any such number.
# So each test below generates the SAME seeds twice in one run -- triggers on
# (production default) and off (relative_epsilon 0.0, the absolute-floor-only
# legacy behavior) -- and requires the weakest edge to be clearly better with
# them on. The seed sets are ones where the repair acts under the current
# scoring; if a library or scoring change stops it acting on one, the test
# fails saying so, and the seeds need re-picking.
# ─────────────────────────────────────────────────────────────────────────

# Smallest improvement in the playlist's weakest edge that counts as the
# relative triggers doing their job (measured gains are 0.13 to 0.22).
_MIN_RELATIVE_TRIGGER_GAIN = 0.05

_RELATIVE_TRIGGERS_OFF = {
    "playlists": {"ds_pipeline": {"pier_bridge": {
        "tail_dp": {"relative_epsilon": 0.0},
        "edge_repair": {"relative_epsilon": 0.0},
    }}}
}


def _assert_relative_triggers_lift_weakest_edge(seeds, ui, length: int, label: str):
    """Generate ``seeds`` with the relative triggers on and off; require a clearly better weakest edge with them on."""
    on = generate_like_gui(seeds=seeds, ui=ui, length=length, random_seed=0)
    off = generate_like_gui(
        seeds=seeds, ui=ui, length=length, random_seed=0, config_overrides=_RELATIVE_TRIGGERS_OFF,
    )
    on_stats = on.playlist_stats.get("playlist", {})
    off_stats = off.playlist_stats.get("playlist", {})
    on_min, off_min = on_stats.get("min_transition"), off_stats.get("min_transition")

    assert on_min is not None and off_min is not None, f"{label}: min_transition missing from playlist_stats"
    assert list(on.track_ids) != list(off.track_ids), (
        f"{label}: the relative triggers changed nothing on these seeds (min_T={on_min:.4f} both ways), "
        f"so this test no longer exercises them -- re-pick seeds where tail-DP or edge repair acts"
    )
    assert on_min >= off_min + _MIN_RELATIVE_TRIGGER_GAIN, (
        f"{label}: weakest edge with the relative triggers on is {on_min:.4f}, off is {off_min:.4f}; "
        f"expected a gain of at least {_MIN_RELATIVE_TRIGGER_GAIN} (track_ids on={on.track_ids})"
    )
    return on_stats


# 6 real Parquet Courts tracks -- the exact pier set from the Phase 2 Task 1
# probe (docs/corridor_baseline/phase2_mechanism_probes.md, "Probe 1") and
# its Task 2 deep-dive reproduction (.superpowers/sdd/p2-task-2-report.md),
# recovered from logs/playlists/2026-07-18_174422_Parquet_Courts_b06d13.log
# and re-confirmed identical in the reproduction log
# logs/playlists/2026-07-18_203637_Parquet_Courts_000001.log. This cell is
# NOT one of the 6 artists in the 12-cell docs/corridor_baseline/
# phase2_task2_corpus.json corpus file -- it is the Task 1/2 "deep-dived"
# regression case reported separately in p2-task-2-report.md, run at
# production defaults (cohesion_mode=dynamic, pace_mode=dynamic; no mode
# flags passed in the original `main_app.py --artist "Parquet Courts"
# --anchor-seed-ids ...` reproduction), hence no HOME_UI_KWARGS below.
PARQUET_COURTS_SEEDS = [
    "13e7fd470c7ee9d802e2e05d1205b04f",  # Bodies made of
    "44c065f0f201fb843a8b1a82bfbb9f61",  # Freebird II
    "da6dc06b3bdb2c303eb5fc969b43adac",  # Mardi Gras Beads
    "d83034823de937da82d855995501f60a",  # Borrowed Time
    "7a6d3bae11fa410feb97f5d26cbe02fc",  # Human Performance
    "f86a9b71d2e35855ffc91f0488297915",  # Into the garden
]


@pytest.mark.integration
@pytest.mark.slow
@_requires_artifact
def test_parquet_courts_task2_min_transition():
    """PC segment 4's Human Performance -> ... -> Into the garden landing
    edge was the playlist's global weakest edge pre-Task-2 (T=0.394, Probe 1
    of docs/corridor_baseline/phase2_mechanism_probes.md): it cleared
    ``tail_dp_floor=0.3`` so tail-DP never searched, while a far better
    connector sat unused in the same admitted pool. With the relative trigger
    on, tail-DP re-optimizes the weak landing windows (segments 1 and 4 at
    production defaults), lifting the weakest edge from 0.526 (triggers off)
    to 0.743 on this harness (measured 2026-12-15)."""
    _assert_relative_triggers_lift_weakest_edge(
        PARQUET_COURTS_SEEDS, gui_ui_state(), length=30, label="Parquet Courts",
    )


# SADE_SEEDS without "The Sweetest Taboo". Under the current scoring the full
# five-seed set has no edge weak enough for the relative triggers to improve at
# length 20 (the weakest edge is 0.495 either way); this subset does: tail-DP
# lifts segment 0's landing window and edge repair swaps pos=6, taking the weakest
# edge from 0.338 (triggers off) to 0.478 (measured 2026-12-15).
SADE_TASK2_SEEDS = [s for s in SADE_SEEDS if s != "625542465149f8b807073ef7c30870c2"]


@pytest.mark.integration
@pytest.mark.slow
@_requires_artifact
def test_sade_home_task2_min_transition():
    """SADE+home's weakest edge cleared the absolute repair floors (0.454 at
    the time, Probe 2 of phase2_mechanism_probes.md) while a materially
    better, fully admitted connector sat in the same pool. The relative
    trigger makes tail-DP and edge repair act on such an edge; this guards
    that they still do, by comparing the same SADE seeds with the triggers on
    and off."""
    _assert_relative_triggers_lift_weakest_edge(
        SADE_TASK2_SEEDS, gui_ui_state(**HOME_UI_KWARGS), length=20, label="SADE+home",
    )


@pytest.mark.integration
@pytest.mark.slow
@_requires_artifact
def test_swirlies_home_task2_regression():
    """Swirlies+home (the M1 pool-starvation sentinel, see
    test_swirlies_home_does_not_crater above) also improved under the Task 2
    relative trigger: edge repair swaps pos=18, taking the weakest edge from
    0.610 (triggers off) to 0.741 (measured 2026-12-15), below_floor=0 held."""
    on_stats = _assert_relative_triggers_lift_weakest_edge(
        SWIRLIES_SEEDS, gui_ui_state(**HOME_UI_KWARGS), length=20, label="Swirlies+home",
    )
    assert on_stats.get("below_floor_count") == 0, (
        f"Swirlies+home: {on_stats.get('below_floor_count')} edge(s) below the transition floor"
    )
