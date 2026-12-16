"""The saved-playlist store (data/saved_playlists.db) and its replacement memory."""
import json
import sqlite3

import pytest

from src.playlist_web.saved_playlists import (
    PlaylistRejected,
    SavedPlaylistStore,
    edit_problem,
    net_replacements,
)

RETENTION = 200


def _playlist(ids=("k0", "k1", "k2", "k3", "k4"), *, edited=False):
    tracks = [
        {"position": i, "rating_key": tid, "artist": f"Artist {tid}", "title": f"Song {tid}",
         "album": "", "duration_ms": 1000, "file_path": f"/{tid}.flac",
         "transition_score": None if i == 0 else 0.5 + i / 100}
        for i, tid in enumerate(ids)
    ]
    return {"name": "P", "track_count": len(tracks), "tracks": tracks,
            "metrics": {"mean_transition": 0.5}, "edited": edited}


def _swap(playlist, position, new_id, *, tin=0.9, tout=0.8):
    tracks = [dict(t) for t in playlist["tracks"]]
    tracks[position] = {**tracks[position], "rating_key": new_id, "artist": f"Artist {new_id}",
                        "title": f"Song {new_id}", "transition_score": tin}
    tracks[position + 1] = {**tracks[position + 1], "transition_score": tout}
    return {**playlist, "tracks": tracks, "edited": True}


@pytest.fixture()
def store(tmp_path):
    return SavedPlaylistStore(tmp_path / "data" / "saved_playlists.db")


REQUEST = {"mode": "seeds", "seed_track_ids": ["k0", "k4"], "steering_tags": ["slowcore"],
           "radio_channel_id": "a" * 32}


def test_nothing_is_created_until_something_is_saved(tmp_path):
    path = tmp_path / "data" / "saved_playlists.db"
    s = SavedPlaylistStore(path)
    assert s.list_all() == [] and s.get("x") is None and s.replacements() == []
    assert not path.exists()


def test_generation_is_stored_with_original_equal_to_current(store):
    store.save_generated("j1", REQUEST, _playlist(), created_at=100.0)
    rec = store.get("j1")
    assert rec.original == rec.current == _playlist()
    assert rec.edited is False and rec.created_at == 100.0
    assert rec.request == REQUEST


def test_a_second_store_on_the_same_file_sees_it_after_a_restart(tmp_path):
    path = tmp_path / "data" / "saved_playlists.db"
    SavedPlaylistStore(path).save_generated("j1", REQUEST, _playlist(), created_at=1.0)
    assert [r.job_id for r in SavedPlaylistStore(path).list_all()] == ["j1"]


def test_schema_matches_the_contract(store):
    store.save_generated("j1", REQUEST, _playlist(), created_at=1.0)
    with sqlite3.connect(store.path) as db:
        cols = {t: [r[1] for r in db.execute(f"PRAGMA table_info({t})")] for t in ("playlists", "replacements")}
    assert cols["playlists"] == ["job_id", "created_at", "updated_at", "request_json",
                                 "original_json", "current_json", "edited"]
    assert cols["replacements"] == [
        "job_id", "position", "at", "old_track_id", "old_artist", "old_title",
        "new_track_id", "new_artist", "new_title", "prev_track_id", "next_track_id",
        "old_in", "old_out", "new_in", "new_out", "seed_track_ids", "steering_tags", "radio_channel_id"]


def test_listing_is_newest_first(store):
    for i, jid in enumerate(("a", "b", "c")):
        store.save_generated(jid, REQUEST, _playlist(), created_at=float(i))
    assert [r.job_id for r in store.list_all()] == ["c", "b", "a"]


def test_retention_keeps_the_newest_200_unedited_and_every_edited(store):
    base = _playlist()
    store.save_generated("old-edited", REQUEST, base, created_at=0.0)
    store.update_current("old-edited", _swap(base, 2, "kx"))
    for i in range(1, RETENTION + 6):
        store.save_generated(f"j{i}", REQUEST, base, created_at=float(i))
    ids = {r.job_id for r in store.list_all()}
    assert "old-edited" in ids
    unedited = ids - {"old-edited"}
    assert len(unedited) == RETENTION
    assert "j1" not in unedited and f"j{RETENTION + 5}" in unedited


def test_edit_records_the_net_replacement(store):
    base = _playlist()
    store.save_generated("j1", REQUEST, base, created_at=1.0)
    result = store.update_current("j1", _swap(base, 2, "kn", tin=0.91, tout=0.83))
    assert result.edited is True
    row, = store.replacements("j1")
    assert (row["position"], row["old_track_id"], row["new_track_id"]) == (2, "k2", "kn")
    assert (row["old_artist"], row["old_title"]) == ("Artist k2", "Song k2")
    assert (row["new_artist"], row["new_title"]) == ("Artist kn", "Song kn")
    assert (row["prev_track_id"], row["next_track_id"]) == ("k1", "k3")
    assert (row["old_in"], row["old_out"]) == (base["tracks"][2]["transition_score"], base["tracks"][3]["transition_score"])
    assert (row["new_in"], row["new_out"]) == (0.91, 0.83)
    assert json.loads(row["seed_track_ids"]) == ["k0", "k4"]
    assert json.loads(row["steering_tags"]) == ["slowcore"]
    assert row["radio_channel_id"] == "a" * 32
    assert store.get("j1").edited is True and store.get("j1").current["tracks"][2]["rating_key"] == "kn"
    assert store.get("j1").original == base


def test_replacing_twice_keeps_one_net_row_from_the_original_to_the_last(store):
    base = _playlist()
    store.save_generated("j1", REQUEST, base, created_at=1.0)
    store.update_current("j1", _swap(base, 2, "kn"))
    first_at = store.replacements("j1")[0]["at"]
    store.update_current("j1", _swap(_swap(base, 2, "kn"), 2, "km"))
    row, = store.replacements("j1")
    assert (row["old_track_id"], row["new_track_id"]) == ("k2", "km")
    assert row["at"] >= first_at


def test_an_unchanged_replacement_keeps_its_original_time(store):
    base = _playlist(("k0", "k1", "k2", "k3", "k4", "k5"))
    store.save_generated("j1", REQUEST, base, created_at=1.0)
    one = _swap(base, 2, "kn")
    store.update_current("j1", one)
    at = store.replacements("j1")[0]["at"]
    store.update_current("j1", _swap(one, 4, "ko"))
    by_pos = {r["position"]: r for r in store.replacements("j1")}
    assert set(by_pos) == {2, 4} and by_pos[2]["at"] == at


def test_putting_the_original_back_deletes_the_row_and_clears_edited(store):
    base = _playlist()
    store.save_generated("j1", REQUEST, base, created_at=1.0)
    store.update_current("j1", _swap(base, 2, "kn"))
    result = store.update_current("j1", base)
    assert result.edited is False
    assert store.replacements("j1") == []
    assert store.get("j1").edited is False


def test_non_seed_modes_record_first_and_last_track_as_the_context(store):
    base = _playlist()
    store.save_generated("j1", {"mode": "artist", "seed_track_ids": []}, base, created_at=1.0)
    store.update_current("j1", _swap(base, 1, "kn"))
    row, = store.replacements("j1")
    assert json.loads(row["seed_track_ids"]) == ["k0", "k4"]
    assert json.loads(row["steering_tags"]) == [] and row["radio_channel_id"] is None


def test_replacements_outlive_their_playlist(store):
    base = _playlist()
    store.save_generated("j1", REQUEST, base, created_at=1.0)
    store.update_current("j1", _swap(base, 2, "kn"))
    assert store.delete("j1") is True
    assert store.get("j1") is None
    assert len(store.replacements("j1")) == 1
    assert store.delete("j1") is False


def test_delete_unedited_keeps_edited_ones(store):
    base = _playlist()
    for jid in ("a", "b", "c"):
        store.save_generated(jid, REQUEST, base, created_at=1.0)
    store.update_current("b", _swap(base, 2, "kn"))
    assert sorted(store.delete_unedited()) == ["a", "c"]
    assert [r.job_id for r in store.list_all()] == ["b"]
    assert store.edited_ids() == {"b"}


def test_update_of_an_unknown_job_is_none(store):
    assert store.update_current("nope", _playlist()) is None


@pytest.mark.parametrize("mutate,words", [
    (lambda p: {**p, "tracks": p["tracks"][:-1]}, "length"),
    (lambda p: {**p, "tracks": [{**p["tracks"][0], "rating_key": "other"}, *p["tracks"][1:]]}, "first"),
    (lambda p: {**p, "tracks": [*p["tracks"][:-1], {**p["tracks"][-1], "rating_key": "other"}]}, "last"),
    (lambda p: _swap(p, 2, "k1"), "repeat"),
    (lambda p: _swap(p, 2, ""), "track id"),
])
def test_a_displayed_playlist_that_does_not_fit_is_rejected(store, mutate, words):
    base = _playlist()
    store.save_generated("j1", REQUEST, base, created_at=1.0)
    assert words in (edit_problem(base, mutate(base)) or "")
    with pytest.raises(PlaylistRejected, match=words):
        store.update_current("j1", mutate(base))
    assert store.get("j1").current == base and store.replacements("j1") == []


def test_a_reorder_is_an_edit_but_not_a_replacement():
    base = _playlist()
    moved = {**base, "tracks": [base["tracks"][0], base["tracks"][2], base["tracks"][1],
                                *base["tracks"][3:]]}
    assert edit_problem(base, moved) is None
    assert net_replacements(base, moved, REQUEST) == []


def test_store_failures_are_reported_to_the_caller_not_swallowed_silently(tmp_path):
    blocker = tmp_path / "data"
    blocker.write_text("a file where the folder should be")
    s = SavedPlaylistStore(blocker / "saved_playlists.db")
    with pytest.raises(OSError):
        s.save_generated("j1", REQUEST, _playlist(), created_at=1.0)
