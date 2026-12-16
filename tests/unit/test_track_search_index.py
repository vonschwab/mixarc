from contextlib import closing
import sqlite3

import pytest

from src.playlist_web import track_search
from src.playlist_web.track_search import TrackSearchIndex, TrackSearchQuery


@pytest.fixture
def library(tmp_path):
    path = tmp_path / "music & metadata.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE tracks (track_id TEXT PRIMARY KEY, title TEXT, artist TEXT, "
            "album TEXT, duration_ms INTEGER, file_path TEXT)"
        )
        conn.executemany(
            "INSERT INTO tracks VALUES (?, ?, ?, ?, 1000, 'fixture.flac')",
            [
                ("exact", "Beat", "Bowery Electric", "Beat"),
                ("album", "Black Light", "Bowery Electric", "Beat"),
                ("null", "Beat (Live)", "Bowery Electric", None),
                ("quote", 'A "Quoted" Title', "Björk", "Début"),
                ("punctuation", "100% (beat_works)", None, "Odd tracks"),
                ("other", "Different track", "Artist", "Other"),
            ],
        )
    return path


@pytest.fixture
def index():
    with closing(sqlite3.connect(":memory:")) as conn:
        try:
            conn.execute("CREATE VIRTUAL TABLE probe USING fts5(x, tokenize='trigram')")
        except sqlite3.OperationalError:
            pytest.skip("SQLite was built without the trigram tokenizer")
    result = TrackSearchIndex()
    try:
        yield result
    finally:
        result.close()


def _query(text, *, limit=25, offset=0):
    return TrackSearchQuery.from_terms(text.lower().split(), limit=limit, offset=offset)


def test_index_preserves_matching_ranking_and_pagination(index, library):
    index.ensure(library)
    with closing(sqlite3.connect(library)) as baseline:
        for text in (
            "bowery electric beat", "BEAT Bowery Electric", "beat beat", "owery album",
            '"Quoted"', "björk", "ébut", "100", "beat _orks", "(beat_works)", "be", "_%",
            "bowery beat\0ignored", "missing artist",
        ):
            for offset in (0, 1, 2, 10):
                query = _query(text, limit=2, offset=offset)
                expected = query.fetch(baseline)
                actual = index.search(library, query)
                if query.trigrams:
                    assert actual == expected, (text, offset)
                else:
                    assert actual is None


def test_committed_edits_invalidate_the_index(index, library):
    old_query = _query("bowery")
    index.ensure(library)
    assert {row[0] for row in index.search(library, old_query)} == {"exact", "album", "null"}

    with closing(sqlite3.connect(library)) as writer, writer:
        writer.execute("UPDATE tracks SET artist = 'Yesterday' WHERE track_id = 'exact'")
        writer.execute("DELETE FROM tracks WHERE track_id = 'album'")
        writer.execute("INSERT INTO tracks VALUES ('new', 'New song', 'Bowery', NULL, 100, NULL)")

    assert index.search(library, old_query) is None
    index.ensure(library)
    assert {row[0] for row in index.search(library, old_query)} == {"new", "null"}
    assert [row[0] for row in index.search(library, _query("yesterday"))] == ["exact"]


def test_edit_during_indexed_search_falls_back_to_live_results(index, library, monkeypatch):
    index.ensure(library)
    fetch = TrackSearchQuery.fetch

    def commit_during_fetch(self, conn, *, indexed=False):
        rows = fetch(self, conn, indexed=indexed)
        if indexed:
            with closing(sqlite3.connect(library)) as writer, writer:
                writer.execute("INSERT INTO tracks VALUES ('new', 'Track', 'Bowery', NULL, 100, NULL)")
        return rows

    monkeypatch.setattr(TrackSearchQuery, "fetch", commit_during_fetch)
    query = _query("bowery")
    assert index.search(library, query) is None
    with closing(sqlite3.connect(library)) as baseline:
        assert {row[0] for row in query.fetch(baseline)} == {"exact", "album", "null", "new"}


def test_library_without_rowids_uses_live_search(index, tmp_path):
    path = tmp_path / "rowidless.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE tracks (track_id TEXT PRIMARY KEY, title TEXT, artist TEXT, "
            "album TEXT, duration_ms INTEGER, file_path TEXT) WITHOUT ROWID"
        )
        conn.execute("INSERT INTO tracks VALUES ('track', 'Track', 'Bowery', NULL, 100, NULL)")
    index.ensure(path)
    query = _query("bowery")
    assert index.search(path, query) is None
    with closing(sqlite3.connect(path)) as baseline:
        assert [row[0] for row in query.fetch(baseline)] == ["track"]


def test_missing_trigram_support_keeps_live_search(monkeypatch, library):
    monkeypatch.setattr(track_search, "_CREATE_INDEX", "CREATE VIRTUAL TABLE probe USING unavailable_fts")
    index = TrackSearchIndex()
    try:
        index.ensure(library)
        query = _query("bowery beat")
        assert index.search(library, query) is None
        with closing(sqlite3.connect(library)) as baseline:
            assert query.fetch(baseline)[0][0] == "exact"
    finally:
        index.close()
