"""
PlaylistGenerator smoke golden tests — safety net for Tier-3.2 extraction.

Strategy: bypass __init__ via __new__, monkeypatch _maybe_generate_ds_playlist
to return synthetic tracks, and snapshot the result structure in JSON goldens
under tests/unit/goldens/playlist_generator/.

Any extraction in PR-1 through PR-6 that silently changes the shape or content
of the returned dict will be caught here.

To re-baseline after an INTENTIONAL behaviour change, re-run with
--generate-golden and review the diff. A missing golden fails.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

# Factory helpers live in the top-level tests/ package so they can be reused
# by future Tier-3.2 PRs without going through conftest.py injection.
from tests.conftest_playlist_generator import SYNTHETIC_TRACKS, make_synthetic_generator
from tests.support.golden import load_golden

GOLDEN_DIR = Path(__file__).parent / "goldens" / "playlist_generator"

# ---------------------------------------------------------------------------
# Genre-mode fixture: create_playlist_for_genre now resolves against the real
# genre authority (release_effective_genres) and clusters a real artifact
# bundle *before* the DS pipeline is ever called, so — unlike artist/seed
# mode — mocking _maybe_generate_ds_playlist alone is not enough to isolate
# this scenario. Without a real (if tiny) DB + bundle, config.get('library',
# 'database_path', ...) on the blanket MagicMock falls through
# resolve_database_path's default and silently opens the REAL
# data/metadata.db read-only — never a write risk, but not a hermetic unit
# test. Build a minimal on-disk genre authority DB + an in-memory
# ArtifactBundle instead, matching the schema already proven by
# tests/unit/test_genre_mode_membership.py.
# ---------------------------------------------------------------------------

_GENRE_TRACK_IDS = ["g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"]
_GENRE_ARTISTS = {
    "g0": "Ambient One", "g1": "Ambient One", "g2": "Ambient One",
    "g3": "Ambient Two", "g4": "Ambient Two", "g5": "Ambient Two",
    "g6": "Ambient Three", "g7": "Ambient Three", "g8": "Ambient Three",
}


def _build_genre_smoke_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE genre_graph_canonical_genres "
        "(genre_id TEXT, name TEXT, kind TEXT, specificity_score REAL, "
        " status TEXT, taxonomy_version TEXT)"
    )
    conn.execute(
        "CREATE TABLE genre_graph_aliases "
        "(alias TEXT, canonical_genre_id TEXT, source TEXT, confidence REAL)"
    )
    conn.execute("CREATE TABLE tracks (track_id TEXT, artist TEXT, album TEXT, album_id TEXT)")
    conn.execute(
        "CREATE TABLE release_effective_genres "
        "(album_id TEXT, release_key TEXT, genre_id TEXT, assignment_layer TEXT, "
        " confidence REAL, source TEXT)"
    )
    conn.execute(
        "INSERT INTO genre_graph_canonical_genres VALUES (?,?,?,?,?,?)",
        ("ambient", "ambient", "genre", 0.8, "active", "1"),
    )
    conn.executemany(
        "INSERT INTO tracks VALUES (?,?,?,?)",
        [
            (tid, artist, f"Album {artist}", f"alb_{tid}")
            for tid, artist in _GENRE_ARTISTS.items()
        ],
    )
    conn.executemany(
        "INSERT INTO release_effective_genres VALUES (?,?,?,?,?,?)",
        [
            (f"alb_{tid}", f"k_{tid}", "ambient", "observed_leaf", 0.85, "file")
            for tid in _GENRE_TRACK_IDS
        ],
    )
    conn.commit()
    conn.close()


def _build_genre_smoke_bundle():
    """A tiny real ArtifactBundle: 3 well-separated sonic clusters, one per
    artist, so cluster_artist_tracks (real k-means + pier-bridgeability veto)
    runs its actual logic instead of being mocked away."""
    from src.features.artifacts import ArtifactBundle
    from src.string_utils import normalize_artist_key

    rng = np.random.default_rng(0)
    centers = {
        "g0": [5, 0, 0], "g1": [5, 0, 0], "g2": [5, 0, 0],
        "g3": [0, 5, 0], "g4": [0, 5, 0], "g5": [0, 5, 0],
        "g6": [0, 0, 5], "g7": [0, 0, 5], "g8": [0, 0, 5],
    }
    X = np.zeros((len(_GENRE_TRACK_IDS), 3), dtype=np.float64)
    for i, tid in enumerate(_GENRE_TRACK_IDS):
        X[i] = np.asarray(centers[tid], dtype=np.float64) + rng.normal(scale=0.05, size=3)

    track_ids = np.array(_GENRE_TRACK_IDS)
    artist_names = np.array([_GENRE_ARTISTS[t] for t in _GENRE_TRACK_IDS])
    artist_keys = np.array([normalize_artist_key(a) for a in artist_names])
    titles = np.array([f"Track {t}" for t in _GENRE_TRACK_IDS])
    durations_ms = np.array([180_000] * len(_GENRE_TRACK_IDS))
    genre_vocab = np.array(["placeholder"])
    X_genre = np.zeros((len(_GENRE_TRACK_IDS), 1), dtype=np.float64)

    return ArtifactBundle(
        artifact_path=Path("synthetic-genre-bundle"),
        track_ids=track_ids,
        artist_keys=artist_keys,
        track_artists=artist_names,
        track_titles=titles,
        X_sonic=X,
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        X_genre_raw=X_genre,
        X_genre_smoothed=X_genre,
        genre_vocab=genre_vocab,
        track_id_to_index={str(t): i for i, t in enumerate(track_ids)},
        durations_ms=durations_ms,
    )


# ---------------------------------------------------------------------------
# Synthetic DS result — what _maybe_generate_ds_playlist returns
# ---------------------------------------------------------------------------

SYNTHETIC_DS_TRACKS: List[Dict[str, Any]] = list(SYNTHETIC_TRACKS[:8])


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def smoke_generator(monkeypatch, tmp_path):
    """
    Return a PlaylistGenerator with all I/O stubbed out.

    _maybe_generate_ds_playlist → SYNTHETIC_DS_TRACKS
    _post_order_validate_ds_output → no-op (we trust the golden to catch regressions)
    _compute_edge_scores_from_artifact → [] (no artifact on disk)
    _print_playlist_report → no-op (suppress console output)

    genre_basic additionally needs a real (tiny) genre-authority DB + artifact
    bundle, since create_playlist_for_genre resolves + clusters BEFORE the
    (mocked) DS call. Wired unconditionally here — harmless to artist_basic /
    seed_list_basic, which never reach config.get('library', 'database_path')
    or load_artifact_bundle (DS pipeline is fully mocked out for them too).
    """
    gen = make_synthetic_generator()

    monkeypatch.setattr(
        gen,
        "_maybe_generate_ds_playlist",
        lambda *args, **kwargs: list(SYNTHETIC_DS_TRACKS),
        raising=False,
    )
    monkeypatch.setattr(
        gen,
        "_post_order_validate_ds_output",
        lambda *args, **kwargs: None,
        raising=False,
    )
    monkeypatch.setattr(
        gen,
        "_compute_edge_scores_from_artifact",
        lambda *args, **kwargs: [],
        raising=False,
    )
    monkeypatch.setattr(
        gen,
        "_print_playlist_report",
        lambda *args, **kwargs: None,
        raising=False,
    )

    # --- genre-mode wiring (see module docstring above) ---
    genre_db_path = tmp_path / "genre_smoke.db"
    _build_genre_smoke_db(genre_db_path)

    def _cfg_get(*args, **kwargs):
        if args[:2] == ("library", "database_path"):
            return str(genre_db_path)
        if args[:2] == ("playlists", "ds_pipeline"):
            # random_seed=2 is the value empirically verified (see task-6
            # report) to split this fixture's 9 members into three clean
            # 3-member/one-artist-each clusters under the real k-means.
            return {"artifact_path": "synthetic-genre-bundle", "random_seed": 2}
        if args[:2] == ("playlists", "min_track_duration_seconds"):
            return kwargs.get("default", 46)
        if args[:2] == ("playlists", "max_track_duration_seconds"):
            return kwargs.get("default", 720)
        return {}

    gen.config.get.side_effect = _cfg_get

    genre_bundle = _build_genre_smoke_bundle()
    monkeypatch.setattr(
        "src.playlist_generator.load_artifact_bundle",
        lambda *args, **kwargs: genre_bundle,
    )

    # Real taxonomy steering would load data/layered_genre_taxonomy.yaml from
    # disk; genre_basic's single canonical genre never has a neighbor to
    # score (self-excluded), so a trivial stub keeps this a hermetic unit test.
    class _NullSteering:
        def similarity(self, a, b):
            return 1.0 if a == b else 0.0

    monkeypatch.setattr(
        "src.playlist.pier_bridge.taxonomy_steering.get_taxonomy_steering",
        lambda *args, **kwargs: _NullSteering(),
    )

    by_id = {t["rating_key"]: t for t in SYNTHETIC_TRACKS}
    by_id.update({
        tid: {
            "rating_key": tid,
            "artist": _GENRE_ARTISTS[tid],
            "artist_key": tid,
            "title": f"Track {tid}",
            "album": f"Album {_GENRE_ARTISTS[tid]}",
            "duration": 180_000,
            "file_path": f"/music/{tid}.mp3",
            "mbid": None,
        }
        for tid in _GENRE_TRACK_IDS
    })
    gen.library.get_tracks_by_ids.side_effect = (
        lambda ids: [by_id[str(i)] for i in ids if str(i) in by_id]
    )

    return gen


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


def _call_artist_basic(gen) -> Optional[Dict[str, Any]]:
    """artist_basic: 15 tracks across 3 artists (5 each); Artist 0 owns t0..t4.
    artist_key uses spaces ("artist 0") matching normalize_artist_key("Artist 0"),
    so the filter finds 5 tracks — above the ≥4 threshold — and proceeds to DS.
    """
    return gen.create_playlist_for_artist(
        artist_name="Artist 0",
        track_count=8,
        include_collaborations=False,
    )


def _call_genre_basic(gen) -> Optional[Dict[str, Any]]:
    """genre_basic: library mock returns all 12 SYNTHETIC_TRACKS for genre 'ambient'.
    All 12 have duration=180s which passes is_valid_duration(47s..720s) check.
    """
    return gen.create_playlist_for_genre(
        genre_name="ambient",
        track_count=8,
        genre_strategy="related",
    )


def _call_seed_list_basic(gen) -> Optional[Dict[str, Any]]:
    """seed_list_basic: provide explicit track IDs so the exact-match path is taken."""
    return gen.create_playlist_from_seed_tracks(
        seed_tracks=["Track 0 - Artist 0", "Track 3 - Artist 1"],
        seed_track_ids=["t0", "t3"],
        track_count=8,
    )


SMOKE_SCENARIOS: Dict[str, Any] = {
    "artist_basic": _call_artist_basic,
    "genre_basic": _call_genre_basic,
    "seed_list_basic": _call_seed_list_basic,
}


# ---------------------------------------------------------------------------
# Serializer
# ---------------------------------------------------------------------------


def _serialize_result(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Reduce the orchestrator return value to a JSON-comparable snapshot.

    We capture: whether the result is None, the top-level keys present,
    the track_ids in order, and the track count.  We deliberately omit
    ds_report (internal metrics) and artists tuple (set-ordering is
    non-deterministic) to keep the golden stable.
    """
    if result is None:
        return {"result": None}

    tracks = result.get("tracks") or []
    track_ids = [
        str(t.get("rating_key") or t.get("track_id") or "")
        for t in tracks
    ]
    # Stable key listing (sorted) so golden doesn't depend on dict ordering
    top_keys = sorted(k for k in result if k != "ds_report")

    return {
        "result": "dict",
        "top_keys": top_keys,
        "track_ids": track_ids,
        "track_count": len(tracks),
    }


# ---------------------------------------------------------------------------
# The parametrized smoke golden test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario_name", sorted(SMOKE_SCENARIOS.keys()))
def test_playlist_generator_smoke_golden(scenario_name, smoke_generator, request):
    call_fn = SMOKE_SCENARIOS[scenario_name]

    result = call_fn(smoke_generator)
    snapshot = _serialize_result(result)

    golden_path = GOLDEN_DIR / f"{scenario_name}.json"
    expected = load_golden(request, golden_path, snapshot)

    assert snapshot["result"] == expected["result"], (
        f"[{scenario_name}] result presence changed: "
        f"got {snapshot['result']!r}, expected {expected['result']!r}"
    )

    if expected["result"] is None:
        # Both None — done.
        return

    assert snapshot["top_keys"] == expected["top_keys"], (
        f"[{scenario_name}] returned dict keys changed.\n"
        f"  Got:      {snapshot['top_keys']}\n"
        f"  Expected: {expected['top_keys']}"
    )
    assert snapshot["track_ids"] == expected["track_ids"], (
        f"[{scenario_name}] track ordering or content changed.\n"
        f"  Got:      {snapshot['track_ids']}\n"
        f"  Expected: {expected['track_ids']}"
    )
    assert snapshot["track_count"] == expected["track_count"], (
        f"[{scenario_name}] track_count changed: "
        f"{snapshot['track_count']} vs {expected['track_count']}"
    )


# ---------------------------------------------------------------------------
# Regression: the genre bridge-pool threshold must be computed from the SAME
# effective cohesion mode the beam later runs with — not from the raw
# cohesion_mode_override parameter, which is None on a plain `--genre` CLI
# call with no `--cohesion-mode` flag. Before the fix, a None override made
# _genre_pool_threshold silently default to 'dynamic' (0.35) regardless of
# what playlists.cohesion_mode in config.yaml actually resolved to for the
# beam (e.g. 'strict', 0.50) — a configured knob that couldn't act. Pin it
# with a NON-dynamic configured mode: a dynamic-only test would pass by
# coincidence and reproduce the exact blind spot that let this ship.
# ---------------------------------------------------------------------------


class _CapturedThreshold(Exception):
    """Raised by the resolve_pool_with_relaxation stub once it has recorded
    the threshold it was called with, to short-circuit the rest of
    create_playlist_for_genre (artifact loading, clustering, etc.) — this
    test only needs to observe one call argument, not run a full generation.
    """


def test_artist_mode_finalization_keeps_identity_metrics(smoke_generator, monkeypatch):
    """The reporter fix alone missed create_playlist_for_artist's raw-name overwrite."""
    gen = smoke_generator
    tracks = [
        {"rating_key": "t0", "title": "Track 0", "artist": "Artist 0", "duration": 180000},
        {"rating_key": "t6", "title": "Track 6", "artist": "Cate le Bon", "duration": 180000},
        {"rating_key": "t7", "title": "Track 7", "artist": "Cate Le Bon", "duration": 180000},
    ]

    def ds(*args, **kwargs):
        gen._last_ds_report = {
            "track_ids_ordered": [t["rating_key"] for t in tracks],
            "metrics": {"strategy": "pier_bridge", "artist_counts": {"artist 0": 1, "cate le bon": 2}, "distinct_artists": 2},
            "playlist_stats": {"playlist": {"edge_scores": [{"T": .3}, {"T": .7}]}},
        }
        return list(tracks)

    monkeypatch.setattr(gen, "_maybe_generate_ds_playlist", ds)
    result = gen.create_playlist_for_artist(artist_name="Artist 0", track_count=3)
    metrics = result["ds_report"]["metrics"]
    assert metrics["distinct_artists"] == 2
    assert metrics["artist_counts"] == {"artist 0": 1, "cate le bon": 2}
    from src.playlist_web.schemas import PlaylistOut

    public = PlaylistOut.from_worker({"metrics": metrics}).model_dump(mode="json")
    assert public["metrics"]["distinct_artists"] == 2


@pytest.mark.parametrize(
    "configured_mode, expected_threshold",
    [
        ("strict", 0.50),
        ("narrow", 0.42),
    ],
)
def test_genre_pool_threshold_matches_effective_cohesion_mode(
    monkeypatch, smoke_generator, configured_mode, expected_threshold
):
    gen = smoke_generator
    # cohesion_mode_override is left at its default (None) — the exact CLI
    # shape that hid the bug (main_app.py passes None through with no
    # --cohesion-mode flag). playlists.cohesion_mode is the only place a
    # non-dynamic mode can come from in that case.
    gen.config.config = {"playlists": {"cohesion_mode": configured_mode}}

    captured: Dict[str, float] = {}

    def _fake_resolve_pool_with_relaxation(
        conn, steering, genre_ids, genre_name, *, start_threshold, steps, min_tracks
    ):
        captured["start_threshold"] = start_threshold
        raise _CapturedThreshold

    monkeypatch.setattr(
        "src.playlist.genre_mode.resolve_pool_with_relaxation",
        _fake_resolve_pool_with_relaxation,
    )

    with pytest.raises(_CapturedThreshold):
        gen.create_playlist_for_genre(genre_name="ambient", track_count=8, genre_strategy="related")

    assert captured["start_threshold"] == pytest.approx(expected_threshold), (
        f"pool threshold used {captured['start_threshold']} but the beam's "
        f"effective cohesion_mode is {configured_mode!r} (expected "
        f"{expected_threshold}) — pool and beam disagree on cohesion mode"
    )


# ---------------------------------------------------------------------------
# History-mode (create_playlist_batch -> _create_playlists_from_single_artists)
# pier duration gate. Coordinator review 2026-07-30: this call site was found
# during the duration-gate fix (2026-07-29-multi-artist-blend duration-gate-
# report.md) and initially left unwired -- a third, pre-existing entry into
# cluster_artist_tracks with no test coverage at all. No existing test
# exercises this path (grepped tests/ for create_playlist_batch /
# _create_playlists_from_single_artists: zero hits), so this establishes
# coverage rather than extending it, mirroring the capture-and-inspect style
# already used above for create_playlist_for_genre. It cannot use that same
# exception-propagation trick, though: _create_playlists_from_single_artists
# wraps its whole artist-style clustering section (including the
# cluster_artist_tracks call) in a bare `except Exception`, so a raised
# sentinel would be silently swallowed and misreported as "artist style
# clustering failed" rather than surfacing the captured kwargs. Instead the
# stub records kwargs into a closure and returns a minimally valid result,
# and the outer call is wrapped in try/except here because getting the whole
# method to complete cleanly (real default_ds_config /
# resolve_pier_bridge_tuning / _build_artist_pier_config calls follow) is out
# of scope for what this test needs to prove: the capture happens before any
# of that runs, so it is populated regardless of what happens afterward.
# ---------------------------------------------------------------------------


def test_history_mode_passes_min_pier_duration_seconds_to_cluster_artist_tracks(monkeypatch):
    gen = make_synthetic_generator()

    def _cfg_get(*args, **kwargs):
        if args[:2] == ("playlists", "ds_pipeline"):
            return {
                "artifact_path": "synthetic-history-bundle",
                "artist_style": {"enabled": True},
                "random_seed": 0,
            }
        if args[:2] == ("playlists", "min_track_duration_seconds"):
            return kwargs.get("default", 46)
        if args[:2] == ("playlists", "tracks_per_playlist"):
            return 30
        return {}

    gen.config.get.side_effect = _cfg_get

    class _StubBundle:
        artist_keys = ["artist a"] * 5
        track_ids = [f"t{i}" for i in range(5)]
        track_titles = [f"Track {i}" for i in range(5)]
        track_artists = ["Artist A"] * 5

    monkeypatch.setattr(
        "src.playlist_generator.load_artifact_bundle",
        lambda *a, **k: _StubBundle(),
    )
    monkeypatch.setattr(gen, "_maybe_generate_ds_playlist", lambda **k: [], raising=False)
    monkeypatch.setattr(gen, "_post_order_validate_ds_output", lambda **k: None, raising=False)
    monkeypatch.setattr(gen, "_print_playlist_report", lambda **k: None, raising=False)

    captured: Dict[str, Any] = {}

    def _capture(**kwargs):
        captured.update(kwargs)
        # Minimally valid so the code immediately after the call (order_clusters,
        # reorder_avoiding_low_support_terminal) doesn't blow up before this test's
        # one assertion is even reachable -- see module note above for why the
        # method isn't expected to complete cleanly beyond that.
        import numpy as _np
        X_norm = _np.array([[1.0, 0.0], [0.0, 1.0]])
        return [[0, 1]], [0, 1], [[0, 1]], X_norm, {0: 1.0, 1: 1.0}

    monkeypatch.setattr("src.playlist_generator.cluster_artist_tracks", _capture)

    artist_seeds = {"Artist A": [{"rating_key": "t0", "title": "Track 0", "genres": []}]}
    try:
        gen._create_playlists_from_single_artists(artist_seeds, history=[])
    except Exception:
        pass  # see module note: only the capture below is asserted on

    assert captured, "cluster_artist_tracks was never called on the history-mode path"
    assert captured.get("min_pier_duration_seconds") == 46, (
        "history-mode pier selection must pass the same duration floor as the "
        f"single-artist and multi-artist paths; got kwargs={captured}"
    )
