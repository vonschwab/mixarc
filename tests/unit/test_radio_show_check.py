"""The Radio show check must judge credits as they are written, not as search keys.

Regression (2026-12-15): the Bummer Camp seed "@ - Autosmile" was refused with
"Track 13 needs a title, artist credit, and release" because the check tested a
letters-and-digits key, and "@" has none. Nothing in MixArc could remedy it.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing

from src.playlist_web.radio_playlist import _key, read_tracks


def _library(tmp_path, rows):
    db_path = tmp_path / "library.db"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE tracks (track_id TEXT, title TEXT, artist TEXT, album TEXT, file_path TEXT, duration_ms)")
        for track_id, title, artist, album in rows:
            audio = tmp_path / f"{track_id}.flac"
            audio.write_bytes(b"not audio")
            db.execute("INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?)", (track_id, title, artist, album, str(audio), 240_000))
        db.commit()
    return db_path


def test_a_name_without_letters_or_digits_is_still_a_credit(tmp_path):
    db_path = _library(tmp_path, [
        ("a", "Autosmile", "@", "Are You There God? It's Me, @"),
        ("b", "Hello, Is This On?", "!!!", "( )"),
        ("c", "…", "+/-", "+"),
    ])
    tracks, issues = read_tracks(db_path, ["a", "b", "c"])
    assert issues == []
    assert [track.artist for track in tracks] == ["@", "!!!", "+/-"]


def test_symbol_only_names_keep_distinct_keys():
    assert _key("@") and _key("!!!") and _key("( )") and _key("+")
    assert len({_key("@"), _key("!!!"), _key("+/-")}) == 3
    assert _key("( )") != _key("+")
    # Ordinary names are keyed exactly as before.
    assert _key("  22º Halo ") == "22o halo"
    assert _key("(Sandy) Alex G") == "sandy alex g"


def test_a_missing_credit_names_the_track_the_field_and_the_remedy(tmp_path):
    db_path = _library(tmp_path, [
        ("a", "Comfort/Guilt", "Early Day Miners", ""),
        ("b", "", "", "Some Release"),
    ])
    tracks, issues = read_tracks(db_path, ["a", "b"])
    assert tracks == []
    assert len(issues) == 2
    assert "Track 1 (Early Day Miners – Comfort/Guilt)" in issues[0]
    assert "release" in issues[0] and "artist" not in issues[0].split(")", 1)[1]
    assert "Track 2" in issues[1] and "title" in issues[1] and "artist credit" in issues[1]
    for issue in issues:
        assert "tags" in issue and "replace" in issue
