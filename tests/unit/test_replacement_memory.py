"""Replacement memory (spec 2026-12-16, Part C): the soft lean away from replaced tracks.

The module under test reads the web server's ``replacements`` table READ-ONLY and
turns it into a per-track penalty array scaled by how close this run's seeds are to
the seeds the track was replaced under. These tests build their own tiny stores.
"""
from __future__ import annotations

import logging
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from src.playlist import replacement_memory as rm
from tests.support.replacement_store import make_store, row


def _unit(angle_deg: float, dim: int = 3) -> list[float]:
    a = np.deg2rad(angle_deg)
    v = [float(np.cos(a)), float(np.sin(a))] + [0.0] * (dim - 2)
    return v


def _bundle(angles: list[float]):
    """Tracks laid out on the unit circle; cosine between two tracks = cos(angle gap)."""
    n = len(angles)
    ids = np.array([f"t{i}" for i in range(n)], dtype=object)
    return SimpleNamespace(
        track_ids=ids,
        track_artists=np.array([f"Artist {i}" for i in range(n)], dtype=object),
        track_titles=np.array([f"Song {i}" for i in range(n)], dtype=object),
        X_sonic=np.array([_unit(a) for a in angles], dtype=float),
        track_id_to_index={str(t): i for i, t in enumerate(ids)},
    )


CFG = rm.ReplacementMemoryConfig(enabled=True, weight=0.4, similarity_floor=0.5, similarity_full=0.9)


# --- ramp ---------------------------------------------------------------------

def test_ramp_is_zero_at_floor_one_at_full_and_linear_between():
    assert rm.ramp(0.2, 0.5, 0.9) == 0.0
    assert rm.ramp(0.5, 0.5, 0.9) == 0.0
    assert rm.ramp(0.7, 0.5, 0.9) == pytest.approx(0.5)
    assert rm.ramp(0.9, 0.5, 0.9) == 1.0
    assert rm.ramp(1.0, 0.5, 0.9) == 1.0


# --- config -------------------------------------------------------------------

def test_config_defaults_are_on_and_come_from_the_calibration():
    cfg = rm.ReplacementMemoryConfig.from_overrides(None)
    assert cfg.enabled is True
    assert cfg.weight == rm.DEFAULT_WEIGHT > 0
    assert (cfg.similarity_floor, cfg.similarity_full) == (rm.DEFAULT_SIMILARITY_FLOOR, rm.DEFAULT_SIMILARITY_FULL)


def test_config_reads_the_ds_pipeline_section_and_rejects_nonsense():
    cfg = rm.ReplacementMemoryConfig.from_overrides(
        {"replacement_memory": {"enabled": False, "weight": 0.9, "similarity_floor": 0.1, "similarity_full": 0.2}}
    )
    assert (cfg.enabled, cfg.weight, cfg.similarity_floor, cfg.similarity_full) == (False, 0.9, 0.1, 0.2)
    # A ramp that cannot rise is a startup error, not a silent no-op.
    with pytest.raises(ValueError, match="similarity_floor"):
        rm.ReplacementMemoryConfig.from_overrides({"replacement_memory": {"similarity_floor": 0.9, "similarity_full": 0.5}})
    with pytest.raises(ValueError, match="weight"):
        rm.ReplacementMemoryConfig.from_overrides({"replacement_memory": {"weight": -1}})
    with pytest.raises(ValueError, match="weight"):
        rm.ReplacementMemoryConfig.from_overrides({"replacement_memory": {"weight": "heavy"}})


def test_enabled_with_zero_weight_warns_and_does_nothing(tmp_path, caplog):
    store = make_store(tmp_path / "s.db", [row("t1", ["t0"])])
    cfg = rm.ReplacementMemoryConfig(enabled=True, weight=0.0)
    with caplog.at_level(logging.WARNING, logger=rm.logger.name):
        lean = rm.resolve_replacement_lean(_bundle([0, 0, 90]), [0], cfg=cfg, store_path=store)
    assert not lean.active
    assert "weight" in caplog.text and "does nothing" in caplog.text


# --- store path ---------------------------------------------------------------

def test_default_store_sits_beside_the_metadata_database(tmp_path):
    assert rm.default_store_path(str(tmp_path / "data" / "metadata.db")) == tmp_path / "data" / "saved_playlists.db"


def test_testing_override_beats_everything(tmp_path):
    rm.set_store_path_for_testing(tmp_path / "x.db")
    try:
        assert rm.resolve_store_path(rm.ReplacementMemoryConfig(store_path="elsewhere.db"), "data/metadata.db") == tmp_path / "x.db"
    finally:
        rm.set_store_path_for_testing(None)


def test_configured_store_path_beats_the_default(tmp_path):
    rm.set_store_path_for_testing(None)   # the autouse isolation fixture's override would win
    assert rm.resolve_store_path(rm.ReplacementMemoryConfig(store_path=str(tmp_path / "c.db")), "data/metadata.db") == tmp_path / "c.db"


# --- reading the store --------------------------------------------------------

def test_missing_store_is_zero_rows_at_info_not_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=rm.logger.name):
        result = rm.read_replacement_rows(tmp_path / "nope.db")
    assert result.rows == [] and result.error is None and result.exists is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_unreadable_store_warns_and_never_raises(tmp_path, caplog):
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not a sqlite file at all" * 20)
    with caplog.at_level(logging.WARNING, logger=rm.logger.name):
        result = rm.read_replacement_rows(bad)
    assert result.rows == [] and result.error
    assert "replacement memory" in caplog.text.lower()


def test_store_without_the_table_warns(tmp_path, caplog):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    with caplog.at_level(logging.WARNING, logger=rm.logger.name):
        result = rm.read_replacement_rows(path)
    assert result.rows == [] and result.error


def test_store_is_opened_read_only_and_left_untouched(tmp_path):
    path = make_store(tmp_path / "s.db", [row("t1", ["t0", "t2"], artist="A", title="S")])
    before = path.read_bytes()
    result = rm.read_replacement_rows(path)
    assert [r.old_track_id for r in result.rows] == ["t1"]
    assert result.rows[0].seed_track_ids == ("t0", "t2")
    assert path.read_bytes() == before
    # and the same connection mode really refuses writes
    con = rm._connect_read_only(path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM replacements")
    finally:
        con.close()


def test_malformed_seed_json_is_skipped_not_fatal(tmp_path):
    path = make_store(tmp_path / "s.db", [
        row("t1", ["t0"]),
        {"old_track_id": "t2", "seed_track_ids": "{not json"},
        {"old_track_id": "t3", "seed_track_ids": None},
    ])
    result = rm.read_replacement_rows(path)
    assert {r.old_track_id for r in result.rows} == {"t1", "t2", "t3"}
    assert result.rows[1].seed_track_ids == () and result.rows[2].seed_track_ids == ()


# --- the penalty --------------------------------------------------------------

def test_same_seeds_lean_at_full_weight_and_distant_seeds_not_at_all(tmp_path):
    # tracks: 0,1 = seeds near 0 deg; 2 = replaced track; 3 = a far-away seed pair member
    bundle = _bundle([0, 10, 45, 180, 190])
    store = make_store(tmp_path / "s.db", [row("t2", ["t0", "t1"], artist="Artist 2", title="Song 2")])

    same = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    assert same.active and same.rows_read == 1
    assert same.penalty[2] == pytest.approx(0.4)
    assert same.penalty.sum() == pytest.approx(0.4)          # nothing else touched
    assert list(same.blocked_indices()) == [2]               # full strength

    far = rm.resolve_replacement_lean(bundle, [3, 4], cfg=CFG, store_path=store)
    assert far.penalty is None or float(far.penalty.max()) == 0.0
    assert far.n_leaned == 0


def test_penalty_scales_with_seed_closeness(tmp_path):
    # stored seeds centroid at ~5 deg; this run's seeds 55 deg away -> cos(50 deg)=0.643
    bundle = _bundle([0, 10, 45, 50, 60])
    store = make_store(tmp_path / "s.db", [row("t2", ["t0", "t1"])])
    lean = rm.resolve_replacement_lean(bundle, [3, 4], cfg=CFG, store_path=store)
    closeness = float(np.cos(np.deg2rad(55 - 5)))
    expected = 0.4 * (closeness - 0.5) / 0.4
    assert lean.penalty[2] == pytest.approx(expected, abs=1e-6)
    assert 0.0 < lean.penalty[2] < 0.4
    assert len(lean.blocked_indices()) == 0                  # partial: not full strength


def test_a_seed_or_pier_is_never_penalized(tmp_path):
    bundle = _bundle([0, 10, 5])
    # the replaced track is itself one of this run's seeds
    store = make_store(tmp_path / "s.db", [row("t2", ["t0", "t1"])])
    lean = rm.resolve_replacement_lean(bundle, [0, 1, 2], cfg=CFG, store_path=store)
    assert lean.penalty is None or float(lean.penalty[2]) == 0.0


def test_max_over_rows_wins_not_the_sum(tmp_path):
    bundle = _bundle([0, 10, 45, 100, 110])
    store = make_store(tmp_path / "s.db", [
        row("t2", ["t0", "t1"], job_id="a"),                   # same seeds -> ramp 1
        row("t2", ["t3", "t4"], job_id="b", position=1),       # far seeds -> ramp 0
        row("t2", ["t0"], job_id="c", position=2),             # close seeds -> ramp ~1
    ])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    assert lean.penalty[2] == pytest.approx(0.4)


def test_stored_seed_ids_missing_from_the_artifact_are_skipped_and_empty_rows_counted(tmp_path, caplog):
    bundle = _bundle([0, 10, 45])
    store = make_store(tmp_path / "s.db", [
        row("t2", ["t0", "gone-1", "gone-2"], job_id="a"),     # one usable seed left
        row("t2", ["gone-1", "gone-2"], job_id="b", position=1),   # none left -> ignored
    ])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    assert lean.rows_read == 2 and lean.rows_ignored == 1
    assert lean.penalty[2] > 0.0
    lean.log_summary([0, 2, 1])
    assert "ignored" in " ".join(lean.summary_line([0, 2, 1]).split())


def test_replaced_track_not_in_the_artifact_is_counted_not_fatal(tmp_path):
    bundle = _bundle([0, 10])
    store = make_store(tmp_path / "s.db", [row("not-in-artifact", ["t0"])])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    assert lean.rows_unmatched == 1 and lean.n_leaned == 0


def test_disabled_reads_nothing(tmp_path):
    store = make_store(tmp_path / "s.db", [row("t2", ["t0"])])
    cfg = rm.ReplacementMemoryConfig(enabled=False)
    lean = rm.resolve_replacement_lean(_bundle([0, 10, 45]), [0, 1], cfg=cfg, store_path=store)
    assert not lean.active and lean.penalty is None and lean.reason == "disabled"


def test_no_store_is_an_active_zero_row_state(tmp_path):
    lean = rm.resolve_replacement_lean(_bundle([0, 10]), [0], cfg=CFG, store_path=tmp_path / "nope.db")
    assert lean.penalty is None and lean.rows_read == 0 and not lean.store_exists


def test_zero_norm_seed_vectors_cannot_produce_a_centroid(tmp_path, caplog):
    bundle = _bundle([0, 10, 45])
    bundle.X_sonic[0] = 0.0
    store = make_store(tmp_path / "s.db", [row("t2", ["t1"])])
    with caplog.at_level(logging.WARNING, logger=rm.logger.name):
        lean = rm.resolve_replacement_lean(bundle, [0], cfg=CFG, store_path=store)
    assert lean.penalty is None
    assert "seed" in caplog.text.lower()


# --- the log line -------------------------------------------------------------

def test_summary_line_names_rows_leaned_strongest_and_how_many_survived(tmp_path, caplog):
    bundle = _bundle([0, 10, 45, 47, 180])
    store = make_store(tmp_path / "s.db", [
        row("t2", ["t0", "t1"], artist="Artist 2", title="Song 2"),
        row("t3", ["t0", "t1"], artist="Artist 3", title="Song 3", position=1),
    ])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    with caplog.at_level(logging.INFO, logger=rm.logger.name):
        lean.log_summary([0, 2, 4, 1])      # t2 made it into the playlist, t3 did not
    line = [r.getMessage() for r in caplog.records if "Replacement memory" in r.getMessage()]
    assert len(line) == 1
    text = line[0]
    assert "rows=2" in text and "leaned=2" in text
    assert "Artist 2 - Song 2" in text and "Artist 3 - Song 3" in text
    assert "1 of 2 still in the playlist" in text
    assert caplog.records[-1].levelno == logging.INFO


def test_summary_line_for_a_missing_store_is_info(tmp_path, caplog):
    lean = rm.resolve_replacement_lean(_bundle([0, 10]), [0], cfg=CFG, store_path=tmp_path / "nope.db")
    with caplog.at_level(logging.INFO, logger=rm.logger.name):
        lean.log_summary([0, 1])
    rec = [r for r in caplog.records if "Replacement memory" in r.getMessage()]
    assert len(rec) == 1 and rec[0].levelno == logging.INFO and "rows=0" in rec[0].getMessage()


def test_receipt_reports_counts(tmp_path):
    bundle = _bundle([0, 10, 45])
    store = make_store(tmp_path / "s.db", [row("t2", ["t0"])])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    receipt = lean.receipt([0, 2, 1])
    assert receipt["enabled"] is True and receipt["leaned"] == 1 and receipt["still_in_playlist"] == 1


# --- same song, other versions --------------------------------------------------

def test_same_song_other_versions_share_the_lean_through_the_exact_dedupe_key(tmp_path):
    bundle = _bundle([0, 10, 45, 46, 120])
    store = make_store(tmp_path / "s.db", [row("t2", ["t0", "t1"])])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    # tracks 2 and 3 are the same song by the dedupe key; track 4 is something else
    keys = [("a", "x"), ("a", "x"), ("b", "song"), ("b", "song"), ("c", "other")]
    out = rm.propagate_same_song(
        lean, universe_indices=[0, 1, 2, 3, 4], track_keys=keys,
        key_of=lambda i: keys[i], protected={0, 1},
    )
    assert out[2] == pytest.approx(0.4) and out[3] == pytest.approx(0.4) and out[4] == 0.0
    # the original array is untouched (no hidden mutation shared with the pool)
    assert lean.penalty[3] == 0.0


def test_same_song_never_reaches_a_seed(tmp_path):
    bundle = _bundle([0, 10, 45])
    store = make_store(tmp_path / "s.db", [row("t2", ["t0"])])
    lean = rm.resolve_replacement_lean(bundle, [0, 1], cfg=CFG, store_path=store)
    keys = [("b", "song"), ("a", "x"), ("b", "song")]
    out = rm.propagate_same_song(lean, universe_indices=[0, 1, 2], track_keys=keys,
                                 key_of=lambda i: keys[i], protected={0, 1})
    assert out[0] == 0.0


# --- candidate filtering for the passes that cannot score ----------------------------

def test_drop_full_strength_removes_replaced_tracks_but_keeps_partials():
    penalty = np.array([0.0, 0.4, 0.2, 0.0])
    assert rm.drop_full_strength([0, 1, 2, 3], penalty, weight=0.4) == [0, 2, 3]


def test_drop_full_strength_keeps_the_track_when_nothing_else_exists():
    penalty = np.array([0.0, 0.4])
    assert rm.drop_full_strength([1], penalty, weight=0.4) == [1]


def test_drop_full_strength_is_a_noop_without_a_penalty_array():
    assert rm.drop_full_strength([3, 1, 2], None, weight=0.4) == [3, 1, 2]


# --- excluded tracks ----------------------------------------------------------
# Radio history and Freshness drop tracks from the run's bundle, and the seeds of a recent
# playlist are exactly the tracks they drop. The stored seeds are only a reference point, so
# they are looked up in the whole library.

def test_stored_seeds_excluded_from_this_run_still_count(tmp_path):
    library = _bundle([0, 10, 45, 5])
    run = _bundle([0, 10, 45])          # the same rows without t3: excluded this run
    store = make_store(tmp_path / "s.db", [row("t2", ["t3"])])
    assert rm.resolve_replacement_lean(run, [0, 1], cfg=CFG, store_path=store).rows_ignored == 1
    lean = rm.resolve_replacement_lean(run, [0, 1], cfg=CFG, store_path=store, library=library)
    assert lean.rows_ignored == 0 and lean.penalty[2] == pytest.approx(0.4)
    assert len(lean.penalty) == 3       # still aligned with this run's bundle


def test_pipeline_leans_when_the_old_playlists_seeds_are_excluded(tmp_path, synthetic_artifact, monkeypatch):
    """Through generate_playlist_ds: every stored seed is excluded (aired last week), the lean acts."""
    import src.playlist.pipeline.core as core

    class Captured(Exception):
        pass

    seen: dict = {}

    def capture(*args, **kwargs):
        seen.update(kwargs)
        raise Captured

    monkeypatch.setattr(core, "build_pier_bridge_playlist", capture)
    rm.set_store_path_for_testing(make_store(tmp_path / "s.db", [row("t5", ["t1", "t2"])]))
    path, _ = synthetic_artifact
    with pytest.raises(Captured):
        core.generate_playlist_ds(
            artifact_path=str(path), seed_track_id="t0", num_tracks=8, mode="dynamic", random_seed=0,
            excluded_track_ids={"t1", "t2"},
            # a ramp that is already at 1 for any pair of seeds: only the lookup is under test
            overrides={"replacement_memory": {"similarity_floor": -3.0, "similarity_full": -2.0}},
        )
    lean, bundle = seen["replacement_lean"], seen["bundle"]
    assert "t1" not in bundle.track_id_to_index
    assert lean.rows_ignored == 0 and list(lean.leaned) == [bundle.track_id_to_index["t5"]]
