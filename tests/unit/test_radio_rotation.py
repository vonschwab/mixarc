"""Radio channel programming rules: artist rotation, track cooldown, seed overrides.

Scenario table from the 2026-12-14 "Radio Mode Artist Rotation and Episode
History" request. Everything here is deterministic: a temp ``radio_history.db``,
a temp read-only library DB, and explicit dates.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from src.playlist.artist_aliases import set_artist_link_map_for_testing
from src.radio_history import ArchiveTrack, ChannelRules, RadioArchive
from src.radio_programming import RadioSeedConflictError, build_programming
from tests.conftest_playlist_generator import make_synthetic_generator

TODAY = date(2026, 12, 14)

# (track_id, artist, title)
LIBRARY = [
    ("edm-1", "Early Day Miners", "Comfort/Guilt"),
    ("edm-2", "Early Day Miners", "Into Pines"),
    ("halo-1", "22º Halo", "Bird Sanctuary"),
    ("halo-2", "22º Halo", "Mercury"),
    ("fog-1", "Fog Lake", "monster"),
    ("fog-2", "Fog Lake", "kerosene"),
    ("shy-1", "Shy Boys", "Disconnect"),
    ("cc-1", "C-Clamp", "Meridian"),
    ("cc-2", "C-Clamp", "Longer Waves"),
    ("duster-1", "Duster", "Gold Dust"),
    ("alex-1", "Alex G", "Mary"),
    ("alex-2", "(Sandy) Alex G", "Bobby"),
    ("collab-1", "Duster & Fog Lake", "Split Single"),
]


def _library(tmp_path, rows=LIBRARY, name="metadata.db"):
    path = tmp_path / name
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT, album TEXT, album_id TEXT,"
                   " file_path TEXT, duration_ms INTEGER)")
        db.executemany("INSERT INTO tracks VALUES (?, ?, ?, 'Album', 'album-id', '', 200000)",
                       [(key, title, artist) for key, artist, title in rows])
    return path


def _credits(*ids):
    by_id = {key: (artist, title) for key, artist, title in LIBRARY}
    return [ArchiveTrack(*by_id[key], key) for key in ids]


@pytest.fixture
def radio(tmp_path):
    archive = RadioArchive(tmp_path / "radio_history.db")
    channel = archive.add_channel("Bummer Camp")["id"]
    return SimpleNamespace(archive=archive, channel=channel, library=_library(tmp_path), tmp=tmp_path)


def _air(radio, title, day, *ids, channel=None):
    radio.archive.import_episode(channel or radio.channel, title, day, _credits(*ids))


def _plan(radio, **kwargs):
    kwargs.setdefault("on", TODAY)
    return build_programming(radio.archive, kwargs.pop("channel", radio.channel), radio.library, **kwargs)


# --------------------------------------------------------------------------- rotation


def test_first_episode_of_a_new_channel_has_no_historical_exclusions(radio):
    plan = _plan(radio)
    assert plan.episode_number == 1
    assert plan.rotation_episodes == ()
    assert plan.excluded_track_ids == frozenset()
    assert plan.rotation_artists == {}


def test_second_episode_excludes_every_artist_of_the_previous_episode(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "halo-1", "fog-1", "shy-1")
    plan = _plan(radio)
    assert plan.episode_number == 2
    assert [ref.title for ref in plan.rotation_episodes] == ["Episode 001"]
    assert len(plan.rotation_artists) == 4 and {"early day miners", "fog lake", "shy boys"} <= set(plan.rotation_artists)
    # Every track by those artists, not only the songs that aired -- and a
    # collaboration that credits one of them.
    assert plan.rotation_track_ids == {"edm-1", "edm-2", "halo-1", "halo-2", "fog-1", "fog-2", "shy-1", "collab-1"}
    assert {"cc-1", "cc-2", "duster-1", "alex-1"}.isdisjoint(plan.excluded_track_ids)


def test_third_episode_frees_episode_one_artists_unless_they_played_episode_two(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=14), "edm-1", "halo-1", "fog-1")
    _air(radio, "Episode 002", TODAY - timedelta(days=7), "cc-1", "fog-2")
    plan = _plan(radio)
    assert plan.episode_number == 3
    assert [ref.title for ref in plan.rotation_episodes] == ["Episode 002"]
    assert plan.rotation_track_ids == {"cc-1", "cc-2", "fog-1", "fog-2", "collab-1"}
    # Early Day Miners and 22º Halo are back. Their episode-one SONGS are still
    # inside the 90-day track cooldown, which is a separate rule.
    assert {"edm-2", "halo-2"}.isdisjoint(plan.excluded_track_ids)
    assert {"edm-1", "halo-1"} <= plan.cooldown_track_ids


def test_artist_cooldown_is_configurable_in_episodes(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=21), "edm-1")
    _air(radio, "Episode 002", TODAY - timedelta(days=14), "halo-1")
    _air(radio, "Episode 003", TODAY - timedelta(days=7), "shy-1")
    radio.archive.set_rules(radio.channel, ChannelRules(artist_cooldown_episodes=2))
    plan = _plan(radio)
    assert [ref.number for ref in plan.rotation_episodes] == [3, 2]
    assert {"halo-2"} <= plan.rotation_track_ids and "edm-2" not in plan.excluded_track_ids


def test_aliases_are_one_identity_across_episodes(radio):
    set_artist_link_map_for_testing([{"type": "alias", "members": ["Alex G", "(Sandy) Alex G"]}])
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "alex-2")
    plan = _plan(radio)
    assert {"alex-1", "alex-2"} <= plan.rotation_track_ids


def test_without_an_alias_link_the_two_credits_stay_distinct(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "alex-2")
    assert "alex-1" not in _plan(radio).excluded_track_ids


def test_channels_keep_independent_histories_and_rules(radio):
    other = radio.archive.add_channel("Morning Radio")["id"]
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    radio.archive.set_rules(other, ChannelRules(artist_cooldown_episodes=3, track_cooldown_days=30))
    assert _plan(radio, channel=other).excluded_track_ids == frozenset()
    assert _plan(radio, channel=other).episode_number == 1
    assert radio.archive.rules(radio.channel) == ChannelRules()
    assert radio.archive.rules(other).artist_cooldown_episodes == 3


def test_only_finalized_episodes_rotate_and_candidates_commit_nothing(radio):
    # A pending upload is not finalized: no rotation, no numbering.
    assert radio.archive.record(radio.channel, "upload-1", "Episode 001", _credits("edm-1"), pending=True) == []
    for _ in range(3):  # several candidate plans
        plan = _plan(radio)
    assert plan.episode_number == 1 and plan.rotation_track_ids == frozenset()
    assert radio.archive.finalized(radio.channel) == []
    assert radio.archive.resolve(radio.channel, "upload-1", aired=True, aired_on=TODAY - timedelta(days=1))
    assert _plan(radio).rotation_track_ids == {"edm-1", "edm-2"}


def test_rotation_can_be_disabled_without_touching_the_track_cooldown(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    radio.archive.set_rules(radio.channel, ChannelRules(artist_rotation_enabled=False))
    plan = _plan(radio)
    assert plan.rotation_track_ids == frozenset() and plan.rotation_episodes == ()
    assert plan.excluded_track_ids == {"edm-1"}


# --------------------------------------------------------------------------- track cooldown


def test_track_cooldown_expires_after_its_window(radio):
    radio.archive.set_rules(radio.channel, ChannelRules(artist_rotation_enabled=False))
    _air(radio, "Episode 001", TODAY - timedelta(days=89), "edm-1")
    assert _plan(radio).cooldown_track_ids == {"edm-1"}
    assert _plan(radio, on=TODAY + timedelta(days=1)).cooldown_track_ids == frozenset()
    radio.archive.set_rules(radio.channel, ChannelRules(artist_rotation_enabled=False, track_cooldown_days=30))
    assert _plan(radio).cooldown_track_ids == frozenset()


def test_track_cooldown_can_be_disabled_without_touching_rotation(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    _air(radio, "Episode 002", TODAY - timedelta(days=1), "cc-1")
    radio.archive.set_rules(radio.channel, ChannelRules(track_cooldown_enabled=False))
    plan = _plan(radio)
    assert plan.cooldown_track_ids == frozenset()
    assert plan.excluded_track_ids == {"cc-1", "cc-2"}


# --------------------------------------------------------------------------- settings


def test_rules_default_persist_across_restart_and_reject_nonsense(radio):
    assert radio.archive.rules(radio.channel) == ChannelRules(True, 1, True, 90, True)
    saved = ChannelRules(False, 4, False, 365, False)
    radio.archive.set_rules(radio.channel, saved)
    assert RadioArchive(radio.archive.path).rules(radio.channel) == saved
    for bad in (ChannelRules(artist_cooldown_episodes=0), ChannelRules(artist_cooldown_episodes=999),
                ChannelRules(track_cooldown_days=0), ChannelRules(track_cooldown_days=10**6)):
        with pytest.raises(ValueError):
            radio.archive.set_rules(radio.channel, bad)
    assert radio.archive.rules(radio.channel) == saved
    with pytest.raises(ValueError):
        radio.archive.set_rules("0" * 32, ChannelRules())


def test_a_database_from_before_the_rules_is_migrated_in_place(tmp_path):
    path = tmp_path / "radio_history.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE channels (id TEXT PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE)")
        db.execute("""CREATE TABLE episodes (id TEXT PRIMARY KEY, title TEXT NOT NULL, aired_on TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('aired', 'pending')), url TEXT,
            channel_id TEXT NOT NULL REFERENCES channels(id))""")
        db.execute("""CREATE TABLE episode_tracks (episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
            position INTEGER NOT NULL, track_id TEXT, artist TEXT NOT NULL, title TEXT NOT NULL,
            PRIMARY KEY (episode_id, position))""")
        db.execute("INSERT INTO channels VALUES (?, 'Bummer Camp', 'bummer camp')", ("c" * 32,))
        db.execute("INSERT INTO episodes VALUES ('old', 'Episode 001', ?, 'aired', NULL, ?)",
                   ((TODAY - timedelta(days=7)).isoformat(), "c" * 32))
        db.execute("INSERT INTO episode_tracks VALUES ('old', 0, 'edm-1', 'Early Day Miners', 'Comfort/Guilt')")
    archive = RadioArchive(path)
    # A read is enough to trigger the additive migration (the worker only reads).
    assert archive.rules("c" * 32) == ChannelRules()
    plan = build_programming(archive, "c" * 32, _library(tmp_path), on=TODAY)
    assert plan.episode_number == 2 and plan.rotation_track_ids == {"edm-1", "edm-2"}
    [episode] = archive.finalized("c" * 32)
    assert (episode.number, episode.title, episode.tracks[0].artist_keys) == (1, "Episode 001", ("early day miners",))


# --------------------------------------------------------------------------- history management


def test_finalizing_the_same_episode_twice_keeps_one_record(radio):
    for _ in range(2):
        _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "halo-1")
    [episode] = radio.archive.finalized(radio.channel)
    assert episode.number == 1 and [t.track_id for t in episode.tracks] == ["edm-1", "halo-1"]
    assert _plan(radio).episode_number == 2


def test_history_keeps_final_order_identities_and_metadata(radio):
    tracks = [
        SimpleNamespace(track_id="shy-1", artist="Shy Boys", title="Disconnect", album="Bell House",
                        album_id="al-9", duration_ms=181_000, seed=True, overrides=("artist_rotation",)),
        SimpleNamespace(track_id="collab-1", artist="Duster & Fog Lake", title="Split Single", album="Split",
                        album_id=None, duration_ms=240_000, seed=False, overrides=()),
    ]
    radio.archive.import_episode(radio.channel, "Episode 001", TODAY - timedelta(days=3), tracks)
    [episode] = RadioArchive(radio.archive.path).finalized(radio.channel)
    assert episode.aired_on == (TODAY - timedelta(days=3)).isoformat() and episode.finalized_at
    assert episode.duration_ms == 421_000
    first, second = episode.tracks
    assert (first.track_id, first.album, first.album_id, first.duration_ms, first.seed, first.overrides) == (
        "shy-1", "Bell House", "al-9", 181_000, True, ("artist_rotation",))
    assert first.artist_keys == ("shy boys",)
    assert second.artist_keys == ("duster", "fog lake") and not second.seed


def test_removing_a_finalized_episode_recalculates_rotation(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=14), "edm-1")
    _air(radio, "Episode 002", TODAY - timedelta(days=7), "cc-1")
    [latest, _] = radio.archive.finalized(radio.channel)
    assert latest.title == "Episode 002" and latest.number == 2
    assert radio.archive.remove_episode(radio.channel, latest.id)
    assert not radio.archive.remove_episode(radio.channel, latest.id)
    plan = _plan(radio)
    assert plan.episode_number == 2
    assert plan.rotation_track_ids == {"edm-1", "edm-2"} and "cc-1" not in plan.excluded_track_ids


def test_episode_numbers_follow_air_dates_even_when_backfilled(radio):
    _air(radio, "Newer", TODAY - timedelta(days=7), "cc-1")
    _air(radio, "Older", TODAY - timedelta(days=30), "edm-1")
    assert [(e.number, e.title) for e in radio.archive.finalized(radio.channel)] == [(2, "Newer"), (1, "Older")]
    assert [(row["number"], row["title"]) for row in radio.archive.episodes(radio.channel)] == [(2, "Newer"), (1, "Older")]


def test_history_survives_a_library_refresh_that_reissues_track_ids(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    refreshed = _library(radio.tmp, [(f"new-{key}", artist, title) for key, artist, title in LIBRARY], "rescanned.db")
    plan = build_programming(radio.archive, radio.channel, refreshed, on=TODAY)
    assert plan.rotation_track_ids == {"new-edm-1", "new-edm-2"}
    assert plan.cooldown_track_ids == {"new-edm-1"}
    assert len(radio.archive.finalized(radio.channel)) == 1


# --------------------------------------------------------------------------- seed conflicts


def test_conflicting_seed_is_kept_as_a_recorded_override_and_unlocks_nothing_else(radio, caplog):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "fog-1")
    with caplog.at_level(logging.WARNING, logger="src.radio_programming"):
        plan = _plan(radio, seed_track_ids=["edm-2", "cc-1"])
    [conflict] = plan.seed_conflicts
    assert (conflict.kind, conflict.track_id, conflict.overridden) == ("artist_rotation", "edm-2", True)
    assert (conflict.episode.title, conflict.episode.number) == ("Episode 001", 1)
    assert "Early Day Miners" in conflict.describe() and "Episode 001" in conflict.describe()
    assert plan.override_track_ids == {"edm-2"}
    assert "edm-2" not in plan.excluded_track_ids
    # The override is for that one seed: the artist's other songs stay out.
    assert {"edm-1", "fog-1", "fog-2", "collab-1"} <= plan.excluded_track_ids
    assert any("override" in record.message.lower() for record in caplog.records)


def test_a_seed_inside_the_track_cooldown_is_also_a_named_conflict(radio):
    radio.archive.set_rules(radio.channel, ChannelRules(artist_rotation_enabled=False))
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    plan = _plan(radio, seed_track_ids=["edm-1"])
    [conflict] = plan.seed_conflicts
    assert (conflict.kind, conflict.overridden, conflict.episode.title) == ("track_cooldown", True, "Episode 001")
    assert plan.excluded_track_ids == frozenset()


def test_conflicting_seed_is_refused_by_name_when_overrides_are_off(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    radio.archive.set_rules(radio.channel, ChannelRules(allow_seed_overrides=False))
    with pytest.raises(RadioSeedConflictError) as caught:
        _plan(radio, seed_track_ids=["edm-2"])
    message = str(caught.value)
    assert "Early Day Miners" in message and "Episode 001" in message and "Into Pines" in message
    # The pre-generation preview reports the same conflict instead of raising.
    preview = _plan(radio, seed_track_ids=["edm-2"], enforce=False)
    assert [c.overridden for c in preview.seed_conflicts] == [False]
    assert "edm-2" in preview.excluded_track_ids


def test_artist_mode_seed_artist_in_rotation_is_a_conflict_too(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1")
    plan = _plan(radio, seed_artists=["Early Day Miners", "C-Clamp"])
    [conflict] = plan.seed_conflicts
    assert (conflict.kind, conflict.track_id, conflict.artist) == ("artist_rotation", None, "Early Day Miners")
    # The requested artist is usable again; the song that aired stays in cooldown.
    assert "edm-2" not in plan.excluded_track_ids and "edm-1" in plan.excluded_track_ids


# --------------------------------------------------------------------------- validation + logging


def _final(*ids):
    by_id = {key: (artist, title) for key, artist, title in LIBRARY}
    return [{"rating_key": key, "artist": by_id[key][0], "title": by_id[key][1]} for key in ids]


def test_final_validation_separates_overrides_from_violations(radio, caplog):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "fog-1")
    plan = _plan(radio, seed_track_ids=["edm-2"])
    with caplog.at_level(logging.INFO, logger="src.radio_programming"):
        clean = plan.review(_final("edm-2", "cc-1", "duster-1"))
        broken = plan.review(_final("edm-2", "fog-2", "fog-1"))
    assert clean.violations == [] and clean.warnings == []
    assert [(o.kind, o.track_id) for o in clean.overrides] == [("artist_rotation", "edm-2")]
    assert sorted((v.kind, v.track_id, v.position) for v in broken.violations) == [
        ("artist_rotation", "fog-1", 3), ("artist_rotation", "fog-2", 2), ("track_cooldown", "fog-1", 3)]
    assert all(w.startswith("radio_") and "Episode 001" in w for w in broken.warnings)
    text = caplog.text
    assert "artist_overlap=1 track_overlap=0 intentional_overrides=1 unexpected_violations=0" in text
    assert "unexpected_violations=3" in text


def test_generation_start_lines_report_every_rule_independently(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "fog-1")
    lines = "\n".join(_plan(radio, seed_track_ids=["edm-2"]).describe())
    assert "Bummer Camp" in lines and "Episode 002" in lines
    assert "artist rotation: ENABLED" in lines and "previous 1 episode" in lines and "Episode 001" in lines
    assert "2 artist identities" in lines
    assert "track cooldown: ENABLED" in lines and "90 days" in lines
    assert "seed override" in lines.lower() and "Into Pines" in lines
    radio.archive.set_rules(radio.channel, ChannelRules(artist_rotation_enabled=False, track_cooldown_enabled=False))
    off = "\n".join(_plan(radio).describe())
    assert "artist rotation: DISABLED" in off and "track cooldown: DISABLED" in off


def test_an_impossible_playlist_reports_the_rules_instead_of_relaxing_them(radio):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "fog-1")
    plan = _plan(radio)
    hint = plan.conflict_diagnostic()
    assert "Bummer Camp" in hint and "not relaxed" in hint
    assert "artist rotation" in hint and "Episode 001" in hint and "track cooldown" in hint


# --------------------------------------------------------------------------- generator seam


def _generator_with(plan, monkeypatch, *, freshness_enabled):
    gen = make_synthetic_generator()
    gen.radio_excluded_track_ids = plan.excluded_track_ids
    ids = [key for key, _, _ in LIBRARY]
    gen.config.get.side_effect = lambda *keys, default=None: (
        {"artifact_path": "fake.npz", "candidate_pool": {"exclude_live_albums": False}}
        if keys == ("playlists", "ds_pipeline")
        else {"enabled": freshness_enabled, "lookback_days": 60, "min_playcount_threshold": 1}
        if keys == ("playlists", "recently_played_filter") else default
    )
    monkeypatch.setattr("src.playlist_generator.resolve_database_path", lambda _: "unused.db")
    monkeypatch.setattr("src.playlist_generator.load_artifact_bundle", lambda _: SimpleNamespace(
        track_id_to_index={key: i for i, key in enumerate(ids)}, track_artists=None, track_titles=None,
    ))
    monkeypatch.setattr(gen, "_get_blacklisted_track_ids", lambda: set())
    monkeypatch.setattr(gen, "_build_duration_exclusions_for_ds", lambda **_: set())
    rows = {key: {"rating_key": key, "artist": artist, "title": title, "album": "Album", "duration": 200_000}
            for key, artist, title in LIBRARY}
    gen.library.get_track_by_key.side_effect = rows.get
    gen.library.get_tracks_by_ids.side_effect = lambda keys: [rows[str(key)] for key in keys if str(key) in rows]
    captured = []

    def order(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(track_ids=["cc-1", "duster-1"], playlist_stats={}, metrics={})

    monkeypatch.setattr("src.playlist_generator.run_ds_pipeline", order)
    return gen, ids, captured


@pytest.mark.parametrize("freshness_enabled", [False, True])
def test_rotation_reaches_the_candidate_pool_whatever_freshness_is_set_to(radio, monkeypatch, freshness_enabled):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "fog-1")
    plan = _plan(radio, seed_track_ids=["edm-2"])
    gen, ids, captured = _generator_with(plan, monkeypatch, freshness_enabled=freshness_enabled)
    gen._maybe_generate_ds_playlist("edm-2", 3, allowed_track_ids=list(ids))
    [call] = captured
    blocked = {"edm-1", "fog-1", "fog-2", "collab-1"}
    assert blocked <= set(call["excluded_track_ids"])
    assert blocked.isdisjoint(call["allowed_track_ids"]) and "edm-2" in call["allowed_track_ids"]
    # A seed that conflicts and was NOT overridden never reaches ordering.
    with pytest.raises(ValueError, match="Radio channel"):
        gen._maybe_generate_ds_playlist("fog-2", 3, allowed_track_ids=list(ids))
    assert len(captured) == 1


def test_generation_without_a_channel_ignores_radio_history(radio, monkeypatch):
    _air(radio, "Episode 001", TODAY - timedelta(days=7), "edm-1", "fog-1")
    gen, ids, captured = _generator_with(SimpleNamespace(excluded_track_ids=frozenset()), monkeypatch,
                                         freshness_enabled=False)
    gen._maybe_generate_ds_playlist("edm-1", 3, allowed_track_ids=list(ids))
    assert captured[0]["allowed_track_ids"] == ids
    assert not captured[0]["excluded_track_ids"]
