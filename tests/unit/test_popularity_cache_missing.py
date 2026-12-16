"""A fresh install has no Last.fm popularity cache. Genre mode must still work.

`canonicity_by_index` used to crash with "no such table: artist_top_tracks_cache",
and merely looking left an empty database file behind.
"""
import sqlite3
from types import SimpleNamespace

import pytest

from src.analyze.popularity_runner import get_artist_top_tracks_cached
from src.playlist.genre_mode import canonicity_by_index

BUNDLE = SimpleNamespace(artist_keys=["slowdive"], track_ids=["t0"], track_titles=["Alison"])


def test_missing_cache_file_reads_as_no_data_and_is_not_created(tmp_path):
    db = tmp_path / "no-data-folder" / "popularity_cache.db"
    assert get_artist_top_tracks_cached(str(db), "slowdive") == []
    assert canonicity_by_index(BUNDLE, [0], str(db)) == {}
    assert not db.exists()


def test_cache_without_its_table_reads_as_no_data(tmp_path):
    db = tmp_path / "popularity_cache.db"
    sqlite3.connect(db).close()
    assert canonicity_by_index(BUNDLE, [0], str(db)) == {}


def test_a_damaged_cache_is_still_an_error(tmp_path):
    db = tmp_path / "popularity_cache.db"
    db.write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        get_artist_top_tracks_cached(str(db), "slowdive")
