"""Exercise TIDAL's published wire contract with an in-process HTTP adapter."""

import json
from collections.abc import Callable
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from src.playlist_web.tidal_client import (
    API_BASE,
    TOKEN_URL,
    AppendResult,
    SkippedTrack,
    TidalClient,
    TidalError,
    TidalTokens,
)
from src.playlist_web.tidal_match import Candidate, CatalogueRateLimited, CatalogueUnavailable

_CALLBACK = "http://127.0.0.1:8770/api/export/tidal/callback"
_PLAYLIST_ID = "mock-playlist-01"
_ITEMS_PATH = f"/v2/playlists/{_PLAYLIST_ID}/relationships/items"
_JSON_API = "application/vnd.api+json"


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> TidalClient:
    return TidalClient(
        "app", _CALLBACK, client_secret="test-secret", country_code="DK",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _token(**extras: object) -> httpx.Response:
    return httpx.Response(200, json={
        "access_token": "app-token", "expires_in": 3600, "token_type": "Bearer", **extras,
    })


def _identifier(kind: str, identifier: str) -> dict:
    return {"type": kind, "id": identifier}


def _track(identifier: str, *, version: str = "") -> dict:
    return {
        **_identifier("tracks", identifier),
        "attributes": {
            "title": "Bass / Space",
            "isrc": "QMJMT1701237",
            "duration": "PT3M40.519S",
            "version": version,
        },
        "relationships": {
            "artists": {"data": [_identifier("artists", "a"), _identifier("artists", "b")]},
            "albums": {"data": [_identifier("albums", "c")]},
        },
    }


_CREDITS = [
    {**_identifier("artists", "b"), "attributes": {"name": "B"}},
    {**_identifier("artists", "a"), "attributes": {"name": "A"}},
    {**_identifier("albums", "c"), "attributes": {"title": "An Album"}},
]


def test_pkce_connect_and_refresh_use_only_playlist_scope():
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    requests: list[dict[str, list[str]]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == TOKEN_URL
        assert request.method == "POST"
        form = parse_qs(request.content.decode())
        assert form["client_id"] == ["app"]
        assert form["client_secret"] == ["test-secret"]
        assert form["scope"] == ["playlists.write"]
        requests.append(form)
        if form["grant_type"] == ["authorization_code"]:
            return _token(access_token="first-bearer", refresh_token="first-refresh", user_id=42)
        return _token(access_token="renewed-bearer", scope="playlists.write")

    client = _client(handle)
    url = urlsplit(client.authorization_url("state", verifier))
    assert (url.scheme, url.netloc, url.path) == ("https", "login.tidal.com", "/authorize")
    assert parse_qs(url.query) == {
        "client_id": ["app"],
        "code_challenge": ["E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"],
        "code_challenge_method": ["S256"],
        "redirect_uri": [_CALLBACK],
        "response_type": ["code"],
        "scope": ["playlists.write"],
        "state": ["state"],
    }
    grant = client.exchange_code("temporary-code", verifier)
    renewed = client.refresh_token(grant.refresh_token)
    assert grant == TidalTokens("first-bearer", "first-refresh", 3600, "42")
    assert renewed == TidalTokens("renewed-bearer", "first-refresh", 3600, None)
    assert "first-bearer" not in repr(grant) and "first-refresh" not in repr(grant)
    assert requests[0]["code"] == ["temporary-code"]
    assert requests[0]["redirect_uri"] == [_CALLBACK]
    assert requests[0]["code_verifier"] == [verifier]
    assert requests[1]["grant_type"] == ["refresh_token"]
    assert requests[1]["refresh_token"] == ["first-refresh"]


def test_phone_redirect_is_used_for_both_pkce_requests():
    redirect_uri = "http://192.168.1.120:8770/api/export/tidal/callback"

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == TOKEN_URL
        assert parse_qs(request.content.decode())["redirect_uri"] == [redirect_uri]
        return _token(refresh_token="refresh", user_id=42)

    client = _client(handle)
    url = client.authorization_url("state", "verifier", redirect_uri=redirect_uri)
    assert parse_qs(urlsplit(url).query)["redirect_uri"] == [redirect_uri]
    assert client.exchange_code("code", "verifier", redirect_uri=redirect_uri).user_id == "42"


@pytest.mark.parametrize("extras", [
    {"scope": "playlists.write user.read", "user_id": 42},
    {"scope": "search.read", "user_id": 42},
    {"scope": "playlists.write"},
])
def test_connect_rejects_wrong_scope_or_missing_identity(extras):
    client = _client(lambda _: _token(refresh_token="refresh", **extras))
    with pytest.raises(TidalError) as failure:
        client.exchange_code("code", "verifier")
    assert failure.value.kind == "auth"


def test_create_requires_unlisted_and_preserves_returned_id_on_visibility_error():
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and str(request.url) == f"{API_BASE}/playlists"
        assert request.headers["Authorization"] == "Bearer write-token"
        assert request.headers["Accept"] == request.headers["Content-Type"] == _JSON_API
        assert request.headers["Idempotency-Key"] == "create-key"
        assert json.loads(request.content) == {"data": {
            "type": "playlists", "attributes": {"name": "Late night", "accessType": "UNLISTED"},
        }}
        return httpx.Response(201, json={"data": {
            **_identifier("playlists", _PLAYLIST_ID),
            "attributes": {"accessType": visibility},
        }})

    client = _client(handle)
    visibility = "UNLISTED"
    assert client.create_playlist("write-token", "Late night", "create-key") == _PLAYLIST_ID
    visibility = "PUBLIC"
    with pytest.raises(TidalError) as failure:
        client.create_playlist("write-token", "Late night", "create-key")
    assert failure.value.kind == "rejected" and failure.value.playlist_id == _PLAYLIST_ID


@pytest.mark.parametrize(("returned_id", "visibility", "expected"), [
    (_PLAYLIST_ID, "UNLISTED", "UNLISTED"),
    (_PLAYLIST_ID, "PUBLIC", "PUBLIC"),
    ("different-playlist", "UNLISTED", None),
    (_PLAYLIST_ID, None, None),
])
def test_playlist_visibility_reads_only_the_requested_playlist(returned_id, visibility, expected):
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == f"{API_BASE}/playlists/{_PLAYLIST_ID}"
        assert request.headers["Authorization"] == "Bearer write-token"
        return httpx.Response(200, json={"data": {
            **_identifier("playlists", returned_id), "attributes": {"accessType": visibility},
        }})

    client = _client(handle)
    if expected is None:
        with pytest.raises(TidalError) as failure:
            client.playlist_visibility("write-token", _PLAYLIST_ID)
        assert failure.value.kind == "unavailable"
    else:
        assert client.playlist_visibility("write-token", _PLAYLIST_ID) == expected


def test_append_replays_identical_occurrences_and_reads_stored_order_across_pages():
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == _ITEMS_PATH
        assert request.headers["Authorization"] == "Bearer write-token"
        if request.method == "POST":
            assert request.headers["Idempotency-Key"] == "append-key"
            sent.append(request.content)
            assert json.loads(request.content) == {
                "data": [_identifier("tracks", tid) for tid in ("1", "2", "1")],
                "meta": {"onDuplicates": "ADD"},
            }
            if len(sent) == 1:
                raise httpx.ReadTimeout("Provider response lost", request=request)
            return httpx.Response(200, json={
                "data": [_identifier("tracks", "1"), _identifier("tracks", "1")],
                "meta": {"skipped": [{**_identifier("tracks", "2"), "reason": "NOT_FOUND"}]},
            })
        assert request.url.params["sort"] == "itemIndex"
        assert "replaceMedia" not in request.url.params
        doc: dict = {"data": [_identifier("tracks", "1")]}
        if "page[cursor]" not in request.url.params:
            doc["links"] = {"next": {"href": f"{_ITEMS_PATH}?page%5Bcursor%5D=a%2Bb"}}
        else:
            assert request.url.params["page[cursor]"] == "a+b"
        return httpx.Response(200, json=doc)

    client = _client(handle)
    with pytest.raises(TidalError) as failure:
        client.append_tracks("write-token", _PLAYLIST_ID, ("1", "2", "1"), "append-key")
    assert failure.value.kind == "unavailable"
    assert len(sent) == 1
    result = client.append_tracks("write-token", _PLAYLIST_ID, ("1", "2", "1"), "append-key")
    assert result == AppendResult(("1", "1"), (SkippedTrack("2", "NOT_FOUND"),))
    assert sent[0] == sent[1]
    assert client.playlist_items("write-token", _PLAYLIST_ID) == ("1", "1")


@pytest.mark.parametrize(("status", "body", "kind"), [
    (401, {"errors": []}, "auth"),
    (403, {"errors": []}, "rejected"),
    (404, {"errors": []}, "missing"),
    (409, {"errors": [{"code": "IDEMPOTENT_REQUEST_IN_PROGRESS"}]}, "unavailable"),
    (409, {"errors": [{"code": "TOO_MANY_ITEMS_IN_PLAYLIST"}]}, "rejected"),
    (429, {"errors": []}, "unavailable"),
    (500, {"errors": []}, "unavailable"),
    (200, {"data": []}, "unavailable"),
])
def test_append_classifies_provider_failures(status, body, kind):
    client = _client(lambda _: httpx.Response(status, json=body))
    with pytest.raises(TidalError) as failure:
        client.append_tracks("write-token", _PLAYLIST_ID, ("1",), "append-key")
    assert failure.value.kind == kind


def test_ordered_read_rejects_off_host_pagination_without_exposing_bearer():
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.host)
        return httpx.Response(200, json={
            "data": [],
            "links": {"next": "https://outside.test/items?page%5Bcursor%5D=token"},
        })

    with pytest.raises(TidalError) as failure:
        _client(handle).playlist_items("write-token", _PLAYLIST_ID)
    assert failure.value.kind == "unavailable"
    assert requests == ["openapi.tidal.com"]


def test_catalogue_fetches_candidate_editions_with_app_credentials_and_full_credits():
    app_grants = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal app_grants
        if str(request.url) == TOKEN_URL:
            assert parse_qs(request.content.decode()) == {
                "client_id": ["app"], "client_secret": ["test-secret"],
                "grant_type": ["client_credentials"],
            }
            app_grants += 1
            return _token()

        assert request.headers["Authorization"] == "Bearer app-token"
        assert request.url.params["countryCode"] == "DK"
        if request.url.path == "/v2/tracks":
            assert request.url.params["filter[isrc]"] == "QMJMT1701237"
            assert request.url.params["include"] == "artists,albums"
            if "page[cursor]" in request.url.params:
                return httpx.Response(200, json={"data": [_track("2")], "included": _CREDITS})
            return httpx.Response(200, json={
                "data": [_track("1", version="Live")], "included": _CREDITS,
                "links": {"next": f"{API_BASE}/tracks?page%5Bcursor%5D=editions"},
            })

        assert request.url.path == "/v2/searchResults"
        assert request.url.params["filter[query]"] == "Bass / Space A"
        assert request.url.params["include"] == "tracks.artists,tracks.albums"
        return httpx.Response(200, json={
            "data": [{
                **_identifier("searchResults", "query-opaque-id"),
                "relationships": {"tracks": {
                    "data": [_identifier("tracks", "2"), _identifier("tracks", "3")],
                    "links": {"next": "relationships/tracks?page%5Bcursor%5D=unrelated"},
                }},
            }],
            "included": [*_CREDITS, _track("2"), _track("3", version="Live")],
        })

    client = _client(handle)
    assert client.tracks_by_isrc("QMJMT1701237") == (
        Candidate("1", "Bass / Space", ("A", "B"), "An Album", "Live", 220519, "QMJMT1701237", ("An Album",)),
        Candidate("2", "Bass / Space", ("A", "B"), "An Album", "", 220519, "QMJMT1701237", ("An Album",)),
    )
    assert [record.id for record in client.search_tracks("Bass / Space", "A")] == ["2", "3"]
    assert app_grants == 1


def test_catalogue_keeps_all_album_titles_and_labelled_release_editions():
    def handle(request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return _token()
        track = _track("1")
        track["relationships"]["albums"]["data"].extend([
            _identifier("albums", "d"), _identifier("albums", "e"),
        ])
        return httpx.Response(200, json={
            "data": [track],
            "included": [
                *_CREDITS,
                {**_identifier("albums", "d"), "attributes": {"title": "Another", "version": "2024 Remaster"}},
                {**_identifier("albums", "e"), "attributes": {"title": "Another - Live", "version": "Live"}},
            ],
        })

    (candidate,) = _client(handle).tracks_by_isrc("QMJMT1701237")
    assert candidate.albums == ("An Album", "Another (2024 Remaster)", "Another - Live")
    assert not candidate.version


@pytest.mark.parametrize("incomplete_title", ["Alone Too Long", "Winterer Two (Live)"])
def test_one_incomplete_search_hit_does_not_discard_the_complete_ones(incomplete_title):
    def handle(request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return _token()
        target = _track("97872687")
        target["attributes"]["title"] = "Winterer Two"
        incomplete = _track("99674502")
        incomplete["attributes"]["title"] = incomplete_title
        incomplete["relationships"]["artists"]["data"].append(_identifier("artists", "omitted"))
        return httpx.Response(200, json={
            "data": [{**_identifier("searchResults", "search"), "relationships": {"tracks": {
                "data": [_identifier("tracks", identifier) for identifier in listed],
            }}}],
            "included": [*_CREDITS, target, incomplete],
        })

    client = _client(handle)
    listed = ["99674502", "97872687"]
    assert [candidate.id for candidate in client.search_tracks("Winterer Two", "Julian Lynch")] == ["97872687"]
    # With only the incomplete hit left, a possible match is unknown rather than missing.
    listed = ["99674502"]
    if incomplete_title == "Alone Too Long":
        assert client.search_tracks("Winterer Two", "Julian Lynch") == ()
    else:
        with pytest.raises(CatalogueUnavailable):
            client.search_tracks("Winterer Two", "Julian Lynch")


def test_catalogue_distinguishes_empty_results_from_temporary_failure():
    def handle(request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return _token()
        if unavailable:
            return httpx.Response(503, json={"errors": [{}]})
        return httpx.Response(200, json={"data": []})

    client = _client(handle)
    unavailable = False
    assert client.tracks_by_isrc("QMJMT1701237") == ()
    unavailable = True
    with pytest.raises(CatalogueUnavailable):
        client.tracks_by_isrc("QMJMT1701237")


def test_catalogue_paces_queries_and_retries_throttled_reads(monkeypatch):
    now = 0.0
    calls = []

    def wait(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr("src.playlist_web.tidal_client.monotonic", lambda: now)
    monkeypatch.setattr("src.playlist_web.tidal_client.sleep", wait)

    def handle(request):
        if str(request.url) == TOKEN_URL:
            return _token()
        calls.append((request.url.params["filter[isrc]"], now))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json={"data": []})

    client = _client(handle)
    assert client.tracks_by_isrc("first") == ()
    assert client.tracks_by_isrc("second") == ()
    assert calls[:2] == [("first", 0), ("first", 3)]
    assert calls[2][0] == "second" and calls[2][1] > 3


def test_catalogue_pauses_future_queries_if_tidal_asks_for_a_long_wait(monkeypatch):
    calls = []
    monkeypatch.setattr("src.playlist_web.tidal_client.monotonic", lambda: 10)

    def handle(request):
        if str(request.url) == TOKEN_URL:
            return _token()
        calls.append(request.url.params["filter[query]"])
        return httpx.Response(429, headers={"Retry-After": "60"})

    client = _client(handle)
    with pytest.raises(CatalogueRateLimited):
        client.search_tracks("First", "Artist")
    with pytest.raises(CatalogueRateLimited):
        client.search_tracks("Second", "Artist")
    assert calls == ["First Artist"]
