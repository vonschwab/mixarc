"""Normal MixArc API path with a read-only library and a controlled TIDAL account."""
from __future__ import annotations

import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from fastapi.testclient import TestClient

from src.playlist_web.app import create_app
from src.plex_exporter import PlexExportResult
from src.playlist_web.tidal_client import AppendResult, SkippedTrack, TidalError, TidalTokens
from src.playlist_web.tidal_export import RECONCILE_SECONDS, REPLAY_SECONDS
from src.playlist_web.tidal_grants import WindowsTidalGrants
from src.playlist_web.tidal_match import Candidate, CatalogueUnavailable
from src.playlist_web.tidal_routes import CALLBACK, PREFIX, TidalExportService
from tests.fixtures.fake_worker import FAKE_WORKER_CMD

ORIGIN = "http://127.0.0.1:8770"
LAN = "http://192.168.1.120:8770"
PLAYLIST_ID = "550e8400-e29b-41d4-a716-446655440000"
HEADER = {"Origin": ORIGIN}


class ControlledTidal:
    def __init__(self):
        self.account = "42"
        self.create_calls = []
        self.append_calls = []
        self.events = []
        self.items = ()
        self.create_failure = None
        self.append_failure = None
        self.read_failure = None
        self.skip_id = None
        self.replies = {}
        self.ttl = 3600
        self.refresh_failure = False
        self.visibility = "UNLISTED"
        self.exchange_uris = []

    def close(self):
        pass

    def authorization_url(self, state, verifier, *, redirect_uri=None):
        assert len(verifier) >= 43
        return "https://login.tidal.com/authorize?" + urlencode({"state": state, "redirect_uri": redirect_uri})

    def exchange_code(self, code, verifier, *, redirect_uri=None):
        assert code == "controlled-code" and len(verifier) >= 43
        self.exchange_uris.append(redirect_uri)
        return TidalTokens("controlled-access", "controlled-refresh", self.ttl, self.account)

    def refresh_token(self, refresh_token):
        assert refresh_token == "controlled-refresh"
        if self.refresh_failure:
            raise TidalError("auth")
        return TidalTokens("controlled-access", "controlled-refresh", 3600, None)

    def search_tracks(self, title, artist):
        if title == "Lookup outage":
            raise CatalogueUnavailable()
        if title == "Sundown":
            return (
                Candidate("10", "Sundown", (artist,), "Cindy", duration_ms=200000),
                Candidate("11", "Sundown", (artist,), "Cindy", "Live", 200000),
            )
        if title == "Fall Like Rain":
            return (Candidate("90", title, (artist,), "Cindy", duration_ms=200000),)
        if title == "Live only":
            return (Candidate("30", title, (artist,), "Cindy", "Live", 200000),)
        if title == "Only A Fool Would Say That":
            return (
                Candidate("41", title, (artist,), "Can't Buy A Thrill", "Single Edit", 178000),
                Candidate("42", title, (artist,), "Can't Buy A Thrill", "2022 Mix", 178000),
            )
        return ()

    def create_playlist(self, access_token, title, key):
        assert access_token == "controlled-access"
        self.create_calls.append((title, key))
        if self.create_failure:
            self.create_failure()
        return PLAYLIST_ID

    def append_tracks(self, access_token, playlist_id, ids, key):
        assert access_token == "controlled-access" and playlist_id == PLAYLIST_ID
        self.append_calls.append((ids, key))
        self.events.append("append")
        if key not in self.replies:
            if self.append_failure:
                self.append_failure(ids)
            added = tuple(track_id for track_id in ids if track_id != self.skip_id)
            skipped = tuple(SkippedTrack(track_id, "NOT_FOUND") for track_id in ids if track_id == self.skip_id)
            self.replies[key] = AppendResult(added, skipped)
            self.items += added
        return self.replies[key]

    def playlist_items(self, access_token, playlist_id):
        assert access_token == "controlled-access" and playlist_id == PLAYLIST_ID
        self.events.append("verify")
        if self.read_failure:
            self.read_failure()
        return self.items

    def playlist_visibility(self, access_token, playlist_id):
        assert access_token == "controlled-access" and playlist_id == PLAYLIST_ID
        return self.visibility


@pytest.fixture()
def fixture_app(tmp_path):
    db_path = tmp_path / "metadata.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE tracks (track_id TEXT PRIMARY KEY, title TEXT, artist TEXT, album TEXT, duration_ms INT)")
        db.executemany("INSERT INTO tracks VALUES (?, ?, 'Acetone', 'Cindy', 200000)", [
            ("k0", "Sundown"), ("k9", "Fall Like Rain"), ("live", "Live only"),
            ("missing", "No catalogue result"), ("outage", "Lookup outage"),
        ])
        db.execute("INSERT INTO tracks VALUES (?, ?, ?, ?, ?)", (
            "steely", "Only A Fool Would Say That", "Steely Dan", "Can't Buy A Thrill (2023 Analogue Productions SACD)",
            178200,
        ))
    config = tmp_path / "config.yaml"
    config.write_text(
        f'library:\n  music_directory: "{tmp_path.as_posix()}"\n  database_path: "{db_path.as_posix()}"\n',
        encoding="utf-8",
    )
    journal = tmp_path / "tidal_exports.db"
    provider = ControlledTidal()
    now = [1000.0]

    def app(*, phone=False, remember=False):
        service = TidalExportService(
            provider, ORIGIN + CALLBACK, db_path, journal, client_id="controlled-app", now=lambda: now[0],
            lan_redirect_uri=LAN + CALLBACK if phone else None,
            grant_store=WindowsTidalGrants(tmp_path / "tidal_connections.db", "controlled-app") if remember else None,
        )
        origin = LAN if phone else ORIGIN
        return TestClient(
            create_app(
                config_path=str(config), worker_cmd=FAKE_WORKER_CMD, tidal_export=service,
                lan_password="phone-password" if phone else None, lan_origin=LAN if phone else None,
            ),
            base_url=origin, headers={"Origin": origin}, follow_redirects=False,
            client=("192.168.1.25" if phone else "127.0.0.1", 50000),
        )

    return app, provider, now


def _connect(client):
    start = client.post(PREFIX + "/connect")
    assert start.status_code == 200
    assert "httponly" in start.headers["set-cookie"].lower()
    assert "samesite=lax" in start.headers["set-cookie"].lower()
    state = parse_qs(urlsplit(start.json()["authorization_url"]).query)["state"][0]
    callback = client.get(CALLBACK, params={"state": state, "code": "controlled-code"})
    assert callback.status_code == 303
    assert callback.headers["location"] == "/?tidal=connected"
    assert callback.headers["referrer-policy"] == "no-referrer"
    assert client.get(CALLBACK, params={"state": state, "code": "controlled-code"}).headers["location"] == "/?tidal=error"
    assert client.get(PREFIX + "/status").json()["connected"] is True


def _preview(client, track_ids):
    body = {"title": "Edited mix", "track_ids": track_ids}
    response = client.post(PREFIX + "/preview", json=body)
    assert response.status_code == 200, response.text
    return response.json(), {**body, "preview_id": response.json()["preview_id"]}


def _confirm(client, payload):
    response = client.post(PREFIX + "/confirm", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_phone_export_uses_the_registered_callback_and_a_separate_browser_grant(fixture_app):
    app, provider, _ = fixture_app
    with app(phone=True) as phone:
        assert phone.post(PREFIX + "/connect").status_code == 401
        assert phone.post(
            PREFIX + "/connect", auth=("mixarc", "phone-password"), headers={"Origin": "https://other.invalid"},
        ).status_code == 403
        start = phone.post(PREFIX + "/connect", auth=("mixarc", "phone-password"))
        assert start.status_code == 200
        cookies = start.headers.get_list("set-cookie")
        assert any("mixarc_lan_session" in cookie and "SameSite=Strict" in cookie for cookie in cookies)
        assert any("mixarc_tidal_" in cookie and "SameSite=lax" in cookie for cookie in cookies)
        query = parse_qs(urlsplit(start.json()["authorization_url"]).query)
        assert query["redirect_uri"] == [LAN + CALLBACK]

        # Safari omits the Strict LAN cookie when returning from tidal.com.
        lan_session = phone.cookies.pop("mixarc_lan_session")
        assert phone.get(PREFIX + "/status").status_code == 401
        wrong = phone.get(CALLBACK, params={"state": "z" * 43, "code": "controlled-code"})
        assert "/?tidal=error" in wrong.text and not provider.exchange_uris
        callback = {"state": query["state"][0], "code": "controlled-code"}
        returned = phone.get(CALLBACK, params=callback)
        assert returned.status_code == 200 and 'content="0; url=/?tidal=connected"' in returned.text
        assert "controlled-code" not in returned.text
        assert returned.headers["referrer-policy"] == "no-referrer"
        assert "/?tidal=error" in phone.get(CALLBACK, params=callback).text
        assert provider.exchange_uris == [LAN + CALLBACK]
        assert phone.get("/?tidal=connected").status_code == 401
        assert phone.post(CALLBACK, params=callback).status_code == 401
        phone.cookies.set("mixarc_lan_session", lan_session)
        assert phone.get(PREFIX + "/status").json() == {"configured": True, "connected": True}

        desktop = TestClient(phone.app, base_url=ORIGIN, client=("127.0.0.1", 50100))
        try:
            assert desktop.get(PREFIX + "/status").json() == {"configured": True, "connected": False}
            assert desktop.get(PREFIX + "/status", headers={"Host": urlsplit(LAN).netloc},
                               auth=("mixarc", "phone-password")).json()["configured"] is False
        finally:
            desktop.close()

        _, payload = _preview(phone, ["k9", "k0", "k9"])
        assert not provider.create_calls
        assert _confirm(phone, payload)["status"] == "complete"
        assert provider.items == ("90", "10", "90")


def test_generated_edited_playlist_is_previewed_and_written_in_order(fixture_app, monkeypatch):
    app, provider, _ = fixture_app
    plex_calls = []

    def plex(title, tracks, _config):
        plex_calls.append((title, tracks))
        return PlexExportResult(playlist_key="plex-key", matched=len(tracks), unmatched=[])

    monkeypatch.setattr("src.playlist_web.app.run_plex_export", plex)
    with app() as client:
        assert not client.get(PREFIX + "/status").json()["connected"]
        assert client.post(PREFIX + "/connect", headers={"Origin": "https://other.invalid"}).status_code == 403
        gen = client.post("/api/generate", json={"mode": "artist", "artist": "Acetone", "tracks": 2})
        job_id = gen.json()["job_id"]
        for _ in range(100):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] == "success":
                break
            time.sleep(0.02)
        tracks = job["playlist"]["tracks"]
        assert [(row.get("track_id") or row["rating_key"]) for row in tracks] == ["k0", "k1"]
        candidate = client.post("/api/replace_suggestions", json={"job_id": job_id, "position": 1}).json()["candidates"][0]
        assert candidate["track_id"] == "k9"
        assert client.post("/api/export/plex", json={"title": "Existing flow", "tracks": tracks}).json() == {
            "ok": True, "playlist_key": "plex-key", "matched": 2, "total": 2,
            "unmatched": [], "replaced": False, "warnings": [],
        }
        assert plex_calls[0][1][0]["file_path"] == "/0.flac"
        _connect(client)
        selection = [candidate["track_id"], "k0", "live", "missing", "outage", None, "k0"]
        preview, confirmation = _preview(client, selection)
        assert preview["visibility"] == "unlisted"
        assert [row["status"] for row in preview["rows"]] == [
            "matched", "matched", "ambiguous", "missing", "unavailable", "missing", "matched",
        ]
        assert not provider.create_calls
        stale = {**confirmation, "track_ids": list(reversed(selection))}
        assert client.post(PREFIX + "/confirm", json=stale).status_code == 409
        assert client.post(PREFIX + "/confirm", json={**confirmation, "title": "New name"}).status_code == 409
        assert not provider.create_calls
        result = _confirm(client, confirmation)
        assert result["status"] == "complete"
        assert result["playlist_url"].endswith(PLAYLIST_ID)
        assert [row["export_status"] for row in result["rows"]] == [
            "added", "added", "excluded", "excluded", "excluded", "excluded", "added",
        ]
        assert provider.items == ("90", "10", "10")
        assert result == _confirm(client, confirmation)
        assert len(provider.create_calls) == len(provider.append_calls) == 1


def test_manual_versions_are_bound_to_preview_positions_and_the_export_receipt(fixture_app):
    app, provider, _ = fixture_app
    with app() as client:
        _connect(client)
        _, all_ambiguous = _preview(client, ["steely"])
        assert client.post(PREFIX + "/confirm", json=all_ambiguous).status_code == 409
        preview, payload = _preview(client, ["steely", "k0", "steely", "live", "missing"])
        assert preview["can_choose_versions"] is True
        rows = preview["rows"]
        assert rows[0]["status"] == "ambiguous"
        assert rows[0]["local_album"] == "Can't Buy A Thrill (2023 Analogue Productions SACD)"
        assert rows[0]["local_duration_ms"] == 178200
        assert [row["id"] for row in rows[0]["candidates"]] == ["41", "42"]

        studio = {"position": 1, "recording_id": "41"}
        remaster = {"position": 3, "recording_id": "42"}
        for invalid in [
            [studio, studio], [{**studio, "recording_id": "30"}], [{**studio, "position": 6}],
            [{**studio, "position": 2, "recording_id": "10"}], [{**studio, "position": 5}],
        ]:
            response = client.post(PREFIX + "/confirm", json={**payload, "choices": invalid})
            assert response.status_code == 422, response.text
        assert not provider.create_calls

        confirmed = {**payload, "choices": [remaster, studio]}
        result = _confirm(client, confirmed)
        assert provider.items == ("41", "10", "42")
        assert [row["export_status"] for row in result["rows"]] == ["added", "added", "added", "excluded", "excluded"]
        assert result["rows"][0]["chosen_by_user"] is result["rows"][2]["chosen_by_user"] is True
        assert result == _confirm(client, {**payload, "choices": [studio, remaster]})
        for changed in (payload, {**payload, "choices": [studio]}):
            assert client.post(PREFIX + "/confirm", json=changed).status_code == 409
        assert len(provider.create_calls) == len(provider.append_calls) == 1


def test_a_chosen_version_can_be_the_only_track_in_an_export(fixture_app):
    app, provider, _ = fixture_app
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["steely"])
        result = _confirm(client, {**payload, "choices": [{"position": 1, "recording_id": "41"}]})
        assert result["status"] == "complete"
        assert provider.items == ("41",)


def test_account_binding_and_failed_refresh_leave_zero_matches_unwritten(fixture_app):
    app, provider, now = fixture_app
    provider.ttl = 60
    with app() as client:
        _connect(client)
        _, empty = _preview(client, ["missing", "outage", "live"])
        assert client.post(PREFIX + "/confirm", json=empty).status_code == 409
        _, payload = _preview(client, ["k0"])
        now[0] += 65
        provider.refresh_failure = True
        assert client.post(PREFIX + "/confirm", json=payload).status_code == 401
        provider.account = "another-account"
        _connect(client)
        assert client.post(PREFIX + "/confirm", json=payload).status_code == 409
        assert not provider.create_calls


def test_replay_keeps_create_key_across_restart_and_reports_unknown_after_window(fixture_app):
    app, provider, now = fixture_app

    def timeout():
        raise TidalError("unavailable")

    provider.create_failure = timeout
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["k0"])
        assert _confirm(client, payload)["can_retry"]
        cookie = client.cookies
    with app() as client:
        client.cookies.update(cookie)
        _connect(client)
        assert _confirm(client, payload)["can_retry"]
        assert len(provider.create_calls) == 2
        assert provider.create_calls[0] == provider.create_calls[1]
        now[0] += REPLAY_SECONDS + 60
        result = _confirm(client, payload)
        assert result["status"] == "uncertain"
        assert result["rows"][0]["export_status"] == "uncertain"
        assert not result["can_retry"]
        assert len(provider.create_calls) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows Data Protection")
def test_tidal_connection_renews_after_restart_for_the_original_browser(fixture_app, tmp_path, monkeypatch):
    app, provider, _ = fixture_app
    refreshes = []

    def refresh(value):
        refreshes.append(value)
        return TidalTokens("controlled-access", "controlled-rotated", 3600, None)

    monkeypatch.setattr(provider, "refresh_token", refresh)
    with app(remember=True) as client:
        _connect(client)
        cookies = client.cookies
    stored = (tmp_path / "tidal_connections.db").read_bytes()
    assert b"controlled-refresh" not in stored and b"controlled-access" not in stored

    with app(remember=True) as restarted:
        assert not restarted.get(PREFIX + "/status").json()["connected"]
        request = {"title": "Edited mix", "track_ids": ["k0", "k9"]}
        assert restarted.post(PREFIX + "/preview", json=request).status_code == 401
        restarted.cookies.update(cookies)
        assert restarted.get(PREFIX + "/status").json()["connected"]
        assert not refreshes
        _preview(restarted, request["track_ids"])
        assert refreshes == ["controlled-refresh"]

    with app(remember=True) as restarted:
        restarted.cookies.update(cookies)
        _, payload = _preview(restarted, ["k0", "k9"])
        assert refreshes == ["controlled-refresh", "controlled-rotated"]
        assert _confirm(restarted, payload)["status"] == "complete"
        assert provider.items == ("10", "90")
        assert len(provider.exchange_uris) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows Data Protection")
def test_temporary_refresh_failure_preserves_the_saved_grant_and_revocation_removes_it(fixture_app, monkeypatch):
    app, provider, _ = fixture_app
    with app(remember=True) as client:
        _connect(client)
        cookies = client.cookies

    def outage(_):
        raise TidalError("unavailable")

    with app(remember=True) as restarted:
        restarted.cookies.update(cookies)
        request = {"title": "Edited mix", "track_ids": ["k0"]}
        with monkeypatch.context() as patch:
            patch.setattr(provider, "refresh_token", outage)
            assert restarted.post(PREFIX + "/preview", json=request).status_code == 503
        assert restarted.get(PREFIX + "/status").json()["connected"]
        provider.refresh_failure = True
        assert restarted.post(PREFIX + "/preview", json=request).status_code == 401
        assert not restarted.get(PREFIX + "/status").json()["connected"]

    with app(remember=True) as restarted:
        restarted.cookies.update(cookies)
        assert not restarted.get(PREFIX + "/status").json()["connected"]
        assert not provider.create_calls


@pytest.mark.parametrize("remote_prefix", ["none", "full", "partial"])
def test_expired_append_compares_order_before_deciding_whether_to_resume(fixture_app, remote_prefix):
    app, provider, now = fixture_app

    def timeout(ids):
        provider.items = ids if remote_prefix == "full" else ids[:1] if remote_prefix == "partial" else ()
        raise TidalError("unavailable")

    provider.append_failure = timeout
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["k0", "k9", "k0"])
        partial = _confirm(client, payload)
        assert partial["status"] == "partial" and partial["can_retry"]
        assert "playlist_url" in partial
        now[0] += REPLAY_SECONDS + 60
        waiting = _confirm(client, payload)
        assert waiting["can_retry"]
        assert provider.events == ["append"]
        now[0] += RECONCILE_SECONDS - REPLAY_SECONDS
        provider.append_failure = None
        result = _confirm(client, payload)
        assert provider.events[:2] == ["append", "verify"]
        if remote_prefix == "partial":
            assert result["status"] == "partial" and not result["can_retry"]
        else:
            assert result["status"] == "complete"
            assert provider.items == ("10", "90", "10")
        if remote_prefix == "none":
            first, second = provider.append_calls
            assert first == second
        else:
            assert len(provider.append_calls) == 1


def test_provider_skips_are_reported_without_losing_other_rows_across_batches(fixture_app):
    app, provider, _ = fixture_app
    provider.skip_id = "90"
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["k0"] * 49 + ["k9", "k0"])
        result = _confirm(client, payload)
        assert result["status"] == "partial" and not result["can_retry"]
        statuses = [row["export_status"] for row in result["rows"]]
        assert statuses == ["added"] * 49 + ["skipped", "added"]
        assert len(provider.items) == 50
        assert [len(ids) for ids, _ in provider.append_calls] == [50, 1]


def test_resume_stops_if_playlist_is_no_longer_unlisted(fixture_app):
    app, provider, _ = fixture_app

    def timeout(_):
        raise TidalError("unavailable")

    provider.append_failure = timeout
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["k0"])
        assert _confirm(client, payload)["can_retry"]
        provider.visibility = "PUBLIC"
        result = _confirm(client, payload)
        assert result["status"] == "partial"
        assert not result["can_retry"]
        assert len(provider.append_calls) == 1


def test_unavailable_read_of_a_written_batch_retries_only_the_verification(fixture_app):
    app, provider, _ = fixture_app

    def timeout():
        raise TidalError("unavailable")

    provider.read_failure = timeout
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["k0", "k0", "k9"])
        result = _confirm(client, payload)
        assert result["status"] == "partial" and result["can_retry"]
        assert provider.items == ("10", "10", "90")
        assert all(row["export_status"] == "uncertain" for row in result["rows"])
        provider.read_failure = None
        assert _confirm(client, payload)["status"] == "complete"
        assert provider.events == ["append", "verify", "verify"]


def test_mid_export_account_expiry_retains_the_playlist_and_append_key(fixture_app):
    app, provider, _ = fixture_app

    def expired(_):
        raise TidalError("auth")

    provider.append_failure = expired
    with app() as client:
        _connect(client)
        _, payload = _preview(client, ["k0", "k9"])
        result = _confirm(client, payload)
        assert result["playlist_url"].endswith(PLAYLIST_ID)
        assert result["can_retry"]
        assert not client.get(PREFIX + "/status").json()["connected"]
        assert client.post(PREFIX + "/confirm", json=payload).status_code == 401
        _connect(client)
        provider.append_failure = None
        assert _confirm(client, payload)["status"] == "complete"
        assert len(provider.create_calls) == 1
        assert provider.append_calls[0] == provider.append_calls[1]


def test_duplicate_while_append_is_in_flight_never_starts_a_second_write(fixture_app):
    app, provider, _ = fixture_app
    entered, release = Event(), Event()

    def pause(_):
        entered.set()
        assert release.wait(5)

    provider.append_failure = pause
    with app() as client, ThreadPoolExecutor(max_workers=1) as pool:
        _connect(client)
        _, payload = _preview(client, ["k0", "k9"])
        first = pool.submit(_confirm, client, payload)
        try:
            assert entered.wait(5)
            assert _confirm(client, payload)["status"] == "in_progress"
        finally:
            release.set()
        assert first.result(timeout=5)["status"] == "complete"
        assert len(provider.create_calls) == len(provider.append_calls) == 1
