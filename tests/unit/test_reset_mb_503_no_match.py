"""scripts/reset_mb_503_no_match.py: dry-run finds 503-caused no_match rows; --apply resets exactly those."""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

import scripts.reset_mb_503_no_match as reset

T0 = datetime(2026, 12, 10, 18, 0, 0, tzinfo=timezone.utc)


def _log_line(kind, name, when_utc):
    local = when_utc.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    msg = {
        "artist": f"Error fetching genres for {name}",
        "release": f"MusicBrainz release error for {name}",
        "constituent": f"MusicBrainz error for {name}",
    }[kind]
    return (
        f"{local} | DEBUG | update_genres | fn:312 | run_id=abc | "
        f"{msg}: 503 Server Error: Service Temporarily Unavailable for url: https://musicbrainz.org/x"
    )


def _stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "metadata.db"
    c = sqlite3.connect(db)
    c.executescript(
        """
        CREATE TABLE tracks (track_id TEXT PRIMARY KEY, artist TEXT, album TEXT, album_id TEXT,
                             file_path TEXT, artist_key TEXT);
        CREATE TABLE albums (album_id TEXT PRIMARY KEY, title TEXT, artist TEXT);
        CREATE TABLE artist_genres (artist TEXT, genre TEXT, source TEXT);
        CREATE TABLE album_genres (album_id TEXT, genre TEXT, source TEXT);
        CREATE TABLE enrichment_status (entity_type TEXT, entity_id TEXT, status TEXT,
            attempt_count INTEGER DEFAULT 0, attempted_at TEXT, last_error TEXT,
            PRIMARY KEY (entity_type, entity_id));
        """
    )
    for i, (artist, key) in enumerate(
        [("Hit Solo", "hit solo"), ("Genuine Solo", "genuine solo"), ("Late Solo", "late solo"),
         ("Alpha & Beta", "alpha beta")]
    ):
        c.execute("INSERT INTO tracks VALUES (?,?,?,?,?,?)", (f"t{i}", artist, "x", "al0", "/m/x", key))
    c.execute("INSERT INTO tracks VALUES ('t9','Hit Solo','Rec','al1','/m/rec.flac','hit solo')")
    c.executemany(
        "INSERT INTO albums VALUES (?,?,?)",
        [("al1", "Rec", "Hit Solo"), ("al2", "Other", "Genuine Solo")],
    )
    rows = [
        ("artist", "hit solo", "no_match", T0 + timedelta(seconds=1)),
        ("artist", "genuine solo", "no_match", T0 + timedelta(seconds=5)),   # no 503 logged
        ("artist", "late solo", "no_match", T0 + timedelta(days=3)),        # 503 logged, row is from later run
        ("artist", "alpha beta", "no_match", T0 + timedelta(seconds=6)),    # constituent 503
        ("album", "al1", "no_match", T0 + timedelta(seconds=1)),
        ("album", "al2", "ok", T0 + timedelta(seconds=1)),                  # 503 logged but now ok
    ]
    for kind, eid, status, at in rows:
        c.execute("INSERT INTO enrichment_status VALUES (?,?,?,1,?,NULL)", (kind, eid, status, _stamp(at)))
    c.executemany(
        "INSERT INTO artist_genres VALUES (?,?,?)",
        [("Hit Solo", "__EMPTY__", "musicbrainz_artist"), ("Genuine Solo", "__EMPTY__", "musicbrainz_artist"),
         ("Hit Solo", "shoegaze", "musicbrainz_artist")],
    )
    c.execute("INSERT INTO album_genres VALUES ('al1','__EMPTY__','musicbrainz_release')")
    c.commit()
    c.close()

    logs = tmp_path / "logs"
    logs.mkdir()
    lines = [
        _log_line("artist", "Hit Solo", T0),
        _log_line("artist", "Late Solo", T0),
        _log_line("constituent", "Beta", T0 + timedelta(seconds=3)),
        _log_line("release", "Hit Solo - Rec", T0),
        _log_line("release", "Genuine Solo - Other", T0),
        "2026-12-10 11:00:00 | INFO  | update_genres | fn:1 | run_id=abc | unrelated line",
    ]
    (logs / "2026-12-10_run.log").write_text("\n".join(lines), encoding="utf-8")
    return db, logs


def _state(db):
    c = sqlite3.connect(db)
    try:
        return (
            c.execute("SELECT entity_type, entity_id, status, last_error FROM enrichment_status ORDER BY 1,2").fetchall(),
            c.execute("SELECT * FROM artist_genres ORDER BY 1,2").fetchall(),
            c.execute("SELECT * FROM album_genres").fetchall(),
        )
    finally:
        c.close()


def test_dry_run_reports_counts_and_writes_nothing(env, capsys):
    db, logs = env
    before = (db.read_bytes(), _state(db))
    assert reset.main(["--db", str(db), "--logs", str(logs)]) == 0
    out = capsys.readouterr().out
    assert "artists wrongly no_match:       2" in out   # Hit Solo + Alpha & Beta
    assert "albums wrongly no_match:        1" in out
    assert "uncertain (left alone):         1" in out   # Late Solo
    assert "dry run" in out
    assert (db.read_bytes(), _state(db)) == before
    assert not list(db.parent.glob("metadata.db.mb503_reset.*"))


def test_apply_backs_up_then_resets_exactly_the_matched_rows(env, capsys):
    db, logs = env
    assert reset.main(["--db", str(db), "--logs", str(logs), "--apply"]) == 0
    status, artist_genres, album_genres = _state(db)
    by_id = {(k, i): (s, e) for k, i, s, e in status}
    assert by_id[("artist", "hit solo")][0] == "failed" and "503" in by_id[("artist", "hit solo")][1]
    assert by_id[("artist", "alpha beta")][0] == "failed"
    assert by_id[("album", "al1")][0] == "failed"
    # untouched: no 503 logged / logged but written by a later run / already ok
    assert by_id[("artist", "genuine solo")] == ("no_match", None)
    assert by_id[("artist", "late solo")] == ("no_match", None)
    assert by_id[("album", "al2")] == ("ok", None)
    # only the matched entities' __EMPTY__ markers are gone; real genres and others stay
    assert artist_genres == [("Genuine Solo", "__EMPTY__", "musicbrainz_artist"),
                             ("Hit Solo", "shoegaze", "musicbrainz_artist")]
    assert album_genres == []
    backups = list(db.parent.glob("metadata.db.mb503_reset.*.db"))
    assert len(backups) == 1


def test_updater_retries_reset_rows(env):
    """After the reset the genres updater picks the rows up again."""
    import scripts.update_genres_v3_normalized as upd

    db, logs = env
    reset.main(["--db", str(db), "--logs", str(logs), "--apply"])
    u = upd.NormalizedGenreUpdater.__new__(upd.NormalizedGenreUpdater)
    u.conn = sqlite3.connect(db)
    u.conn.row_factory = sqlite3.Row
    try:
        needing = {a["artist"] for a in u.get_artists_needing_genres()}
        assert "Alpha & Beta" in needing
        assert "Genuine Solo" not in needing and "Late Solo" not in needing
        albums = {a["album_id"] for a in u.get_albums_needing_genres()}
        assert "al1" in albums
    finally:
        u.conn.close()
