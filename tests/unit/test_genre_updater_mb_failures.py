"""MusicBrainz request failures must never be stored as a genuine "no genres" answer."""
import logging
import sqlite3

import pytest
import requests

import scripts.update_genres_v3_normalized as upd
from src import multi_source_genre_fetcher as msgf
from src.multi_source_genre_fetcher import MusicBrainzGenreFetcher, MusicBrainzRequestError


class _Resp:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error", response=self)

    def json(self):
        return self._payload


class _Session:
    """Scripted session: `routes` maps a URL substring to a list of responses/exceptions."""

    def __init__(self, routes):
        self.routes = routes
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, **kwargs):
        self.calls.append((url, dict(params or {})))
        for needle, queue in self.routes.items():
            if needle in url or needle in str((params or {}).get("query", "")):
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return item
        raise AssertionError(f"unscripted request {url} {params}")


class _MemCache:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, source=None):
        self.data[key] = value

    def save(self):
        pass

    def get_stats(self):
        return {"total": len(self.data), "fresh": len(self.data), "stale": 0}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(msgf.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(upd.time, "sleep", lambda s: slept.append(s))
    return slept


def _updater(tmp_path, routes, artists=("Alpha",), albums=()):
    db = sqlite3.connect(tmp_path / "meta.db")
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE tracks (track_id TEXT PRIMARY KEY, artist TEXT, album TEXT,
                             album_id TEXT, file_path TEXT, artist_key TEXT);
        CREATE TABLE albums (album_id TEXT PRIMARY KEY, title TEXT, artist TEXT);
        CREATE TABLE artist_genres (artist TEXT, genre TEXT, source TEXT, UNIQUE(artist, genre, source));
        CREATE TABLE album_genres (album_id TEXT, genre TEXT, source TEXT, UNIQUE(album_id, genre, source));
        """
    )
    for i, name in enumerate(artists):
        db.execute("INSERT INTO tracks VALUES (?,?,?,?,?,NULL)", (f"t{i}", name, "Alb", f"al{i}", f"/m/{i}.flac"))
    for i, (artist, title) in enumerate(albums):
        db.execute("INSERT INTO albums VALUES (?,?,?)", (f"al{i}", title, artist))
        db.execute("INSERT INTO tracks VALUES (?,?,?,?,?,NULL)", (f"a{i}", artist, title, f"al{i}", f"/m/a{i}.flac"))
    db.commit()
    u = upd.NormalizedGenreUpdater.__new__(upd.NormalizedGenreUpdater)
    u.conn = db
    u.db_path = tmp_path / "meta.db"
    u.genre_cache = _MemCache()
    u.musicbrainz = MusicBrainzGenreFetcher()
    u.musicbrainz.session = _Session(routes)
    upd.ensure_enrichment_status_schema(db, logger=upd.logger)
    return u


def _rows(u, sql, *args):
    return [tuple(r) for r in u.conn.execute(sql, args).fetchall()]


_ARTIST_FOUND = {"artists": [{"id": "mbid-1"}]}
_ARTIST_DETAIL = {"genres": [{"name": "Shoegaze"}], "tags": []}


def test_503_on_artist_is_failed_retried_and_never_empty(tmp_path, caplog):
    u = _updater(tmp_path, {"artist/": [_Resp(503)]})
    with caplog.at_level(logging.WARNING, logger="update_genres"):
        stats = u.update_artist_genres(progress=False)

    assert stats["failed"] == 1 and stats["empty"] == 0
    assert _rows(u, "SELECT * FROM artist_genres") == []
    status = _rows(u, "SELECT status, last_error FROM enrichment_status WHERE entity_type='artist'")
    assert status[0][0] == "failed" and "503" in status[0][1]
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1 and "1" in warns[0] and "retried" in warns[0]
    # picked up again on the next run
    assert [a["artist"] for a in u.get_artists_needing_genres()] == ["Alpha"]


def test_genuine_empty_answers_are_still_recorded_as_no_match(tmp_path):
    u = _updater(tmp_path, {"artist/": [_Resp(200, {"artists": []})]})
    stats = u.update_artist_genres(progress=False)
    assert stats["empty"] == 1 and stats["failed"] == 0
    assert _rows(u, "SELECT status FROM enrichment_status") == [("no_match",)]
    assert u.get_artists_needing_genres() == []


def test_transient_503_is_retried_within_the_request_and_honors_retry_after(tmp_path, _no_sleep):
    u = _updater(
        tmp_path,
        {
            'artist:"Alpha"': [_Resp(503, headers={"Retry-After": "7"}), _Resp(200, _ARTIST_FOUND)],
            "artist/mbid-1": [_Resp(200, _ARTIST_DETAIL)],
        },
    )
    stats = u.update_artist_genres(progress=False)
    assert stats["musicbrainz"] == 1 and stats["failed"] == 0
    assert 7.0 in _no_sleep
    assert _rows(u, "SELECT genre FROM artist_genres") == [("shoegaze",)]


def test_retries_are_bounded(tmp_path):
    fetcher = MusicBrainzGenreFetcher()
    fetcher.session = _Session({"artist/": [_Resp(503, headers={"Retry-After": "9999"})]})
    with pytest.raises(MusicBrainzRequestError, match="503"):
        fetcher.get_json("https://musicbrainz.org/ws/2/artist/", {"query": "x"})
    assert len(fetcher.session.calls) == msgf.MAX_ATTEMPTS


def test_retry_after_is_capped(_no_sleep):
    fetcher = MusicBrainzGenreFetcher()
    fetcher.session = _Session({"artist/": [_Resp(503, headers={"Retry-After": "9999"})]})
    with pytest.raises(MusicBrainzRequestError):
        fetcher.get_json("https://musicbrainz.org/ws/2/artist/", {})
    assert max(_no_sleep) <= msgf.MAX_RETRY_AFTER_S


@pytest.mark.parametrize("exc", [requests.ConnectionError("down"), requests.Timeout("slow")])
def test_connection_errors_and_timeouts_are_request_failures(exc):
    fetcher = MusicBrainzGenreFetcher()
    fetcher.session = _Session({"artist/": [exc]})
    with pytest.raises(MusicBrainzRequestError):
        fetcher.get_json("https://musicbrainz.org/ws/2/artist/", {})


def test_client_error_is_failure_without_retry():
    fetcher = MusicBrainzGenreFetcher()
    fetcher.session = _Session({"artist/": [_Resp(400)]})
    with pytest.raises(MusicBrainzRequestError, match="400"):
        fetcher.get_json("https://musicbrainz.org/ws/2/artist/", {})
    assert len(fetcher.session.calls) == 1


def test_album_503_is_failed_and_never_empty(tmp_path):
    u = _updater(tmp_path, {"release-group": [_Resp(503)]}, artists=(), albums=[("Alpha", "Rec")])
    stats = u.update_album_genres(progress=False)
    assert stats["failed"] == 1 and stats["empty"] == 0
    assert _rows(u, "SELECT * FROM album_genres") == []
    assert _rows(u, "SELECT status FROM enrichment_status WHERE entity_type='album'") == [("failed",)]
    assert [a["album_id"] for a in u.get_albums_needing_genres()] == ["al0"]


def test_album_genuine_no_release_is_no_match(tmp_path):
    u = _updater(tmp_path, {"release-group": [_Resp(200, {"release-groups": []})]}, artists=(), albums=[("Alpha", "Rec")])
    stats = u.update_album_genres(progress=False)
    assert stats["empty"] == 1 and stats["failed"] == 0
    assert _rows(u, "SELECT status FROM enrichment_status WHERE entity_type='album'") == [("no_match",)]
    assert u.get_albums_needing_genres() == []


def test_collaboration_with_one_failing_constituent_is_not_permanent_no_genres(tmp_path):
    routes = {
        # whole-name lookup: genuinely nothing
        'artist:"Alpha & Beta"': [_Resp(200, {"artists": []})],
        'artist:"Alpha"': [_Resp(200, _ARTIST_FOUND)],
        "artist/mbid-1": [_Resp(200, _ARTIST_DETAIL)],
        'artist:"Beta"': [_Resp(503)],
    }
    u = _updater(tmp_path, routes, artists=("Alpha & Beta",))
    stats = u.update_artist_genres(progress=False)
    assert stats["failed"] == 1 and stats["inherited"] == 0 and stats["empty"] == 0
    assert _rows(u, "SELECT * FROM artist_genres") == []
    assert _rows(u, "SELECT status FROM enrichment_status") == [("failed",)]


def test_collaboration_with_all_constituents_empty_is_no_match(tmp_path):
    routes = {
        'artist:"Alpha & Beta"': [_Resp(200, {"artists": []})],
        'artist:"Alpha"': [_Resp(200, {"artists": []})],
        'artist:"Beta"': [_Resp(200, {"artists": []})],
    }
    u = _updater(tmp_path, routes, artists=("Alpha & Beta",))
    stats = u.update_artist_genres(progress=False)
    assert stats["empty"] == 1 and stats["failed"] == 0


def test_user_agent_names_app_and_repo_without_placeholder():
    ua = MusicBrainzGenreFetcher().session.headers["User-Agent"]
    assert ua.startswith("mixarc/")
    assert "https://github.com/vonschwab/mixarc" in ua
    assert "yourusername" not in ua


def _analyze_env(tmp_path):
    db_path = tmp_path / "metadata.db"
    c = sqlite3.connect(db_path)
    c.executescript(
        """
        CREATE TABLE tracks (track_id TEXT PRIMARY KEY, artist TEXT, album TEXT,
                             album_id TEXT, file_path TEXT, artist_key TEXT);
        CREATE TABLE albums (album_id TEXT PRIMARY KEY, title TEXT, artist TEXT);
        CREATE TABLE artist_genres (artist TEXT, genre TEXT, source TEXT);
        CREATE TABLE album_genres (album_id TEXT, genre TEXT, source TEXT);
        INSERT INTO tracks VALUES ('t1','Alpha','Rec','al1','/m/1.flac',NULL);
        INSERT INTO albums VALUES ('al1','Rec','Alpha');
        """
    )
    c.commit()
    c.close()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"library:\n  database_path: {db_path}\n  music_directory: {tmp_path / 'music'}\n",
        encoding="utf-8",
    )
    return db_path, config


class _FakeUpdater:
    failed = 2

    def __init__(self, **_kw):
        pass

    def update_artist_genres(self, **_kw):
        return {"total": 3, "failed": self.failed}

    def update_album_genres(self, **_kw):
        return {"total": 3, "failed": 1}

    def close(self):
        pass


def test_genres_stage_reports_request_failures_as_errors_and_is_retried(tmp_path, monkeypatch):
    import json
    import scripts.analyze_library as analyze

    db_path, config = _analyze_env(tmp_path)
    monkeypatch.setattr(analyze, "NormalizedGenreUpdater", _FakeUpdater)
    out = tmp_path / "out"
    argv = ["--config", str(config), "--db-path", str(db_path), "--stages", "genres",
            "--out-dir", str(out), "--no-preflight",
            "--log-file", str(tmp_path / "analyze.log")]

    assert analyze.run_pipeline(analyze.parse_args(argv), console_logging=False) == 0
    report = json.loads((out / "analyze_run_report.json").read_text(encoding="utf-8"))
    assert report["stages"]["genres"]["errors_count"] == 3
    # not recorded as complete, so an unchanged DB still re-runs the stage next time
    assert analyze.run_pipeline(analyze.parse_args(argv), console_logging=False) == 0
    report = json.loads((out / "analyze_run_report.json").read_text(encoding="utf-8"))
    assert report["stages"]["genres"]["decision"] == "ran"

    # a clean run is recorded and then skipped as before
    monkeypatch.setattr(_FakeUpdater, "failed", 0)
    monkeypatch.setattr(_FakeUpdater, "update_album_genres", lambda self, **kw: {"total": 1, "failed": 0})
    assert analyze.run_pipeline(analyze.parse_args(argv), console_logging=False) == 0
    assert analyze.run_pipeline(analyze.parse_args(argv), console_logging=False) == 0
    report = json.loads((out / "analyze_run_report.json").read_text(encoding="utf-8"))
    assert report["stages"]["genres"]["decision"] == "skipped"


def test_quotes_and_backslashes_in_names_are_escaped_in_the_lucene_query(tmp_path):
    u = _updater(
        tmp_path,
        {"artist/": [_Resp(200, {"artists": []})], "release-group": [_Resp(200, {"release-groups": []})]},
    )
    u.musicbrainz.fetch_musicbrainz_release_genres('AC\\DC "Live"', 'Say "Hi"')
    u._fetch_artist_genres_with_cache('Say "Hi" \\ Band')
    u.musicbrainz.fetch_musicbrainz_artist_genres('Say "Hi" \\ Band')
    queries = [params["query"] for _url, params in u.musicbrainz.session.calls]
    assert queries[0] == 'artist:"AC\\\\DC \\"Live\\"" AND releasegroup:"Say \\"Hi\\""'
    assert queries[1] == queries[2] == 'artist:"Say \\"Hi\\" \\\\ Band"'


def test_400_is_recorded_and_counted_but_marked_permanent(tmp_path):
    u = _updater(tmp_path, {"artist/": [_Resp(400)]})
    stats = u.update_artist_genres(progress=False)
    assert stats["failed"] == 1 and stats["rejected"] == 1
    assert _rows(u, "SELECT status FROM enrichment_status") == [("failed",)]
    # a 503 is not permanent
    (tmp_path / "b").mkdir()
    u2 = _updater(tmp_path / "b", {"artist/": [_Resp(503)]})
    assert u2.update_artist_genres(progress=False)["rejected"] == 0


def test_a_400_does_not_make_the_genres_stage_retry(tmp_path, monkeypatch):
    import json
    import scripts.analyze_library as analyze

    class Rejecting(_FakeUpdater):
        def update_artist_genres(self, **_kw):
            return {"total": 3, "failed": 2, "rejected": 2}

        def update_album_genres(self, **_kw):
            return {"total": 3, "failed": 0, "rejected": 0}

    db_path, config = _analyze_env(tmp_path)
    monkeypatch.setattr(analyze, "NormalizedGenreUpdater", Rejecting)
    out = tmp_path / "out"
    argv = ["--config", str(config), "--db-path", str(db_path), "--stages", "genres",
            "--out-dir", str(out), "--no-preflight", "--log-file", str(tmp_path / "analyze.log")]
    assert analyze.run_pipeline(analyze.parse_args(argv), console_logging=False) == 0
    report = json.loads((out / "analyze_run_report.json").read_text(encoding="utf-8"))
    assert report["stages"]["genres"]["errors_count"] == 2
    assert analyze.run_pipeline(analyze.parse_args(argv), console_logging=False) == 0
    report = json.loads((out / "analyze_run_report.json").read_text(encoding="utf-8"))
    assert report["stages"]["genres"]["decision"] == "skipped"


def _many(tmp_path, names, routes):
    return _updater(tmp_path, routes, artists=names)


def test_an_outage_stops_the_pass_after_a_few_consecutive_failures(tmp_path, caplog):
    names = [f"A{i}" for i in range(9)]
    u = _many(tmp_path, names, {f'artist:"{n}"': [_Resp(503)] for n in names})
    with caplog.at_level(logging.WARNING, logger="update_genres"):
        stats = u.update_artist_genres(progress=False)
    limit = upd.MAX_CONSECUTIVE_REQUEST_FAILURES
    assert stats["failed"] == limit and stats["aborted"] is True
    assert len(u.musicbrainz.session.calls) == limit * msgf.MAX_ATTEMPTS
    # the rest were never touched, so the next run picks them up
    assert len(_rows(u, "SELECT * FROM enrichment_status")) == limit
    assert len(u.get_artists_needing_genres()) == 9
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1 and "MusicBrainz" in warns[0] and str(9 - limit) in warns[0]


def test_successes_between_failures_do_not_trip_the_breaker(tmp_path):
    names = [f"A{i}" for i in range(8)]
    routes = {f'artist:"{n}"': [_Resp(503) if i % 2 == 0 else _Resp(200, {"artists": []})] for i, n in enumerate(names)}
    u = _many(tmp_path, names, routes)
    stats = u.update_artist_genres(progress=False)
    assert stats["failed"] == 4 and stats["empty"] == 4 and not stats.get("aborted")


def test_albums_pass_is_skipped_after_an_artist_outage(tmp_path, monkeypatch):
    import scripts.analyze_library as analyze

    calls = []

    class Down(_FakeUpdater):
        def update_artist_genres(self, **_kw):
            return {"total": 9, "failed": 5, "rejected": 0, "aborted": True}

        def update_album_genres(self, **_kw):
            calls.append("albums")
            return {"total": 1, "failed": 0}

    db_path, config = _analyze_env(tmp_path)
    monkeypatch.setattr(analyze, "NormalizedGenreUpdater", Down)
    argv = ["--config", str(config), "--db-path", str(db_path), "--stages", "genres",
            "--out-dir", str(tmp_path / "out"), "--no-preflight", "--log-file", str(tmp_path / "a.log")]
    analyze.run_pipeline(analyze.parse_args(argv), console_logging=False)
    assert calls == []


def test_cancellation_is_checked_between_entities_and_keeps_what_is_done(tmp_path):
    names = [f"A{i}" for i in range(6)]
    u = _many(tmp_path, names, {f'artist:"{n}"': [_Resp(200, {"artists": []})] for n in names})
    saved = []
    u.genre_cache.save = lambda: saved.append(True)
    seen = []

    class Stop(Exception):
        pass

    def check():
        seen.append(1)
        if len(seen) == 3:
            raise Stop()

    with pytest.raises(Stop):
        u.update_artist_genres(progress=False, cancellation_check=check)
    assert len(_rows(u, "SELECT * FROM enrichment_status")) == 2
    assert saved  # cache flushed before unwinding
    u.update_album_genres(progress=False, cancellation_check=check)  # accepts the same hook
