"""Official TIDAL OAuth and JSON:API transport for browser playlist export."""

from __future__ import annotations

import json
import logging
import re
from base64 import urlsafe_b64encode
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from hashlib import sha256
from math import isfinite
from threading import Lock
from time import monotonic, sleep, time
from typing import Any, Literal
from urllib.parse import parse_qs, quote, urlencode, urlsplit

import httpx

from .tidal_match import Candidate, CatalogueRateLimited, CatalogueUnavailable, recording_title_key

AUTHORIZE_URL = "https://login.tidal.com/authorize"
TOKEN_URL = "https://auth.tidal.com/v1/oauth2/token"
API_BASE = "https://openapi.tidal.com/v2"
EXPORT_SCOPE = "playlists.write"
APPEND_LIMIT = 50
REPLAY_SECONDS = 3600
_JSON_API = "application/vnd.api+json"
_DURATION = re.compile(r"PT(?:(\d{1,4})H)?(?:(\d{1,4})M)?(?:(\d{1,4})(?:\.(\d{1,9}))?S)?")
_TIDAL_ERROR_KINDS = Literal["auth", "unavailable", "rejected", "missing"]
_JsonObject = dict[str, Any]
_MAX_PAGES = 100
_MAX_CATALOGUE_PAGES = 10
_CATALOGUE_SPACING = 0.45
_CATALOGUE_BACKOFF = (1.0, 2.0, 4.0)
_CATALOGUE_WAIT_LIMIT = 8.0
logger = logging.getLogger(__name__)


class TidalError(RuntimeError):
    """A failure safe to surface without upstream bodies, URLs, or credentials."""

    def __init__(
        self,
        kind: _TIDAL_ERROR_KINDS,
        status: int | None = None,
        *,
        message: str | None = None,
        playlist_id: str | None = None,
        retry_after: float = 0,
    ) -> None:
        self.kind = kind
        self.status = status
        self.playlist_id = playlist_id
        self.retry_after = retry_after
        messages = {
            "auth": "TIDAL authorization has expired or was refused.",
            "unavailable": "TIDAL could not confirm this request.",
            "rejected": "TIDAL rejected this request.",
            "missing": "TIDAL could not find the requested resource.",
        }
        super().__init__(message or messages[kind])


@dataclass(frozen=True, slots=True)
class TidalTokens:
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_in: int
    user_id: str | None = field(repr=False)


@dataclass(frozen=True, slots=True)
class SkippedTrack:
    id: str
    reason: str


@dataclass(frozen=True, slots=True)
class AppendResult:
    added: tuple[str, ...]
    skipped: tuple[SkippedTrack, ...]


def _object(value: object) -> _JsonObject:
    if not isinstance(value, dict):
        raise TidalError("unavailable")
    return value


def _objects(value: object) -> list[_JsonObject]:
    if not isinstance(value, list):
        raise TidalError("unavailable")
    return [_object(item) for item in value]


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _id(resource: _JsonObject, expected_type: str) -> str:
    value = resource.get("id")
    if resource.get("type") != expected_type or not isinstance(value, str) or not value:
        raise TidalError("unavailable")
    return value


def _path_id(value: str) -> str:
    # Path separators are escaped and dot segments are rejected before URL normalization.
    if not value or value in {".", ".."}:
        raise TidalError("rejected")
    return quote(value, safe="")


def playlist_url(playlist_id: str) -> str:
    return f"https://tidal.com/browse/playlist/{_path_id(playlist_id)}"


def _document(response: httpx.Response) -> _JsonObject:
    try:
        return _object(response.json())
    except (ValueError, UnicodeError):
        raise TidalError("unavailable", response.status_code) from None


def _retry_delay(header: str) -> float:
    try:
        seconds = float(header)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(header).timestamp() - time()
        except (TypeError, ValueError, OverflowError, OSError):
            return 0
    return max(0, seconds) if isfinite(seconds) else 0


def _next_cursor(document: _JsonObject) -> str | None:
    link = _object(document.get("links", {})).get("next")
    if link is None:
        return None
    href = link if isinstance(link, str) else _object(link).get("href")
    if not isinstance(href, str):
        raise TidalError("unavailable")
    # Use only the cursor, never send a bearer token to a URL received in a response.
    try:
        parts = urlsplit(href)
    except ValueError:
        raise TidalError("unavailable") from None
    if (parts.scheme or parts.netloc) and (parts.scheme, parts.netloc) != (
        "https", "openapi.tidal.com"
    ):
        raise TidalError("unavailable")
    cursors = parse_qs(parts.query).get("page[cursor]", [])
    if len(cursors) != 1:
        raise TidalError("unavailable")
    return cursors[0]


def _duration_ms(value: object) -> int | None:
    match = _DURATION.fullmatch(_text(value))
    if match is None or not any(match.groups()):
        return None
    hours, minutes, seconds, fractions = match.groups(default="")
    return (
        (int(hours or 0) * 3600 + int(minutes or 0) * 60 + int(seconds or 0)) * 1000
        + int(fractions[:3].ljust(3, "0"))
    )


def _included(document: _JsonObject) -> dict[tuple[str, str], _JsonObject]:
    return {
        (_text(item.get("type")), _text(item.get("id"))): item
        for item in _objects(document.get("included", []))
    }


def _related_names(
    relationships: _JsonObject,
    relation: str,
    attribute: str,
    included: dict[tuple[str, str], _JsonObject],
) -> tuple[str, ...]:
    linkage = _object(relationships.get(relation, {}))
    if _next_cursor(linkage):
        raise TidalError("unavailable")
    names = []
    for ref in _objects(linkage.get("data", [])):
        related = included.get((relation, _id(ref, relation)), {})
        attributes = _object(related.get("attributes", {}))
        name = _text(attributes.get(attribute))
        if not name:
            raise TidalError("unavailable")
        if relation == "albums":
            version = _text(attributes.get("version"))
            suffixes = (f"({version})", f"[{version}]", f" - {version}")
            if version and not name.casefold().endswith(tuple(suffix.casefold() for suffix in suffixes)):
                name = f"{name} ({version})"
        names.append(name)
    return tuple(names)


def _candidate(
    track: _JsonObject, included: dict[tuple[str, str], _JsonObject]
) -> Candidate:
    track_id = _id(track, "tracks")
    attributes = _object(track.get("attributes"))
    relationships = _object(track.get("relationships", {}))
    title = _text(attributes.get("title"))
    artists = _related_names(relationships, "artists", "name", included)
    if not title or not artists:
        raise TidalError("unavailable")
    albums = _related_names(relationships, "albums", "title", included)
    return Candidate(
        id=track_id,
        title=title,
        artists=artists,
        album=albums[0] if len(albums) == 1 else "",
        version=_text(attributes.get("version")),
        duration_ms=_duration_ms(attributes.get("duration")),
        isrc=_text(attributes.get("isrc")) or None,
        albums=albums,
        explicit=attributes.get("explicit") is True,
    )


class TidalClient:
    """Server-only adapter. Mutations are replayed exclusively by the export service."""

    def __init__(
        self,
        client_id: str,
        redirect_uri: str,
        *,
        client_secret: str = "",
        country_code: str = "US",
        http: httpx.Client | None = None,
    ) -> None:
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self._client_secret = client_secret
        self.country_code = country_code
        self._http = http if http is not None else httpx.Client(timeout=10.0, trust_env=False)
        self._catalogue_lock = Lock()
        self._catalogue_token = ""
        self._catalogue_expiry = 0.0
        self._catalogue_reads = Lock()
        self._next_catalogue_read = 0.0

    def close(self) -> None:
        self._http.close()

    def authorization_url(self, state: str, verifier: str, *, redirect_uri: str | None = None) -> str:
        digest = sha256(verifier.encode("ascii")).digest()
        query = urlencode({
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": redirect_uri or self.redirect_uri,
            "scope": EXPORT_SCOPE,
            "state": state,
            "code_challenge_method": "S256",
            "code_challenge": urlsafe_b64encode(digest).rstrip(b"=").decode("ascii"),
        })
        return f"{AUTHORIZE_URL}?{query}"

    def exchange_code(self, code: str, verifier: str, *, redirect_uri: str | None = None) -> TidalTokens:
        return self._user_tokens({
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri or self.redirect_uri,
        })

    def refresh_token(self, refresh_token: str) -> TidalTokens:
        return self._user_tokens({"grant_type": "refresh_token", "refresh_token": refresh_token})

    def _user_tokens(self, form: dict[str, str]) -> TidalTokens:
        doc = self._token_request({**form, "scope": EXPORT_SCOPE})
        scope = doc.get("scope", EXPORT_SCOPE)
        if not isinstance(scope, str) or set(scope.replace(",", " ").split()) != {EXPORT_SCOPE}:
            raise TidalError("auth", message="TIDAL did not grant the requested playlist access.")
        access, expires = self._bearer_token(doc)
        refresh = _text(doc.get("refresh_token", form.get("refresh_token")))
        user = doc.get("user_id")
        user_id = str(user) if type(user) is int and user > 0 else _text(user) or None
        if not refresh or (form["grant_type"] == "authorization_code" and user_id is None):
            raise TidalError("auth", message="TIDAL did not return a usable account grant.")
        return TidalTokens(access, refresh, expires, user_id)

    def _token_request(self, form: dict[str, str]) -> _JsonObject:
        data = {**form, "client_id": self.client_id}
        if self._client_secret:
            data["client_secret"] = self._client_secret
        try:
            response = self._http.post(
                TOKEN_URL, data=data, headers={"Accept": "application/json"}, follow_redirects=False,
            )
        except httpx.RequestError:
            raise TidalError("unavailable") from None
        if response.status_code in (400, 401, 403):
            raise TidalError("auth", response.status_code)
        if response.status_code != 200:
            raise TidalError("unavailable", response.status_code)
        return _document(response)

    @staticmethod
    def _bearer_token(document: _JsonObject) -> tuple[str, int]:
        token, expiry = _text(document.get("access_token")), document.get("expires_in")
        if (not token or not re.fullmatch(r"[!-~]+", token)
                or _text(document.get("token_type")).lower() != "bearer"
                or type(expiry) is not int or expiry <= 0):
            raise TidalError("unavailable")
        return token, expiry

    def _api(
        self,
        path: str,
        access_token: str,
        *,
        params: dict[str, str] | None = None,
        payload: _JsonObject | None = None,
        key: str = "",
    ) -> _JsonObject:
        headers = {"Accept": _JSON_API, "Authorization": f"Bearer {access_token}"}
        content = None
        if payload is not None:
            if not key:
                raise ValueError("TIDAL write requires an idempotency key.")
            headers.update({"Content-Type": _JSON_API, "Idempotency-Key": key})
            content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            response = self._http.request(
                "POST" if payload is not None else "GET",
                f"{API_BASE}{path}",
                params=params,
                content=content,
                headers=headers,
                follow_redirects=False,
            )
        except httpx.RequestError:
            raise TidalError("unavailable") from None

        status = response.status_code
        if 200 <= status < 300:
            return _document(response)
        if status == 401:
            raise TidalError("auth", status)
        if status == 404:
            raise TidalError("missing", status)
        if status == 409:
            codes = {
                error.get("code") for error in _objects(_document(response).get("errors", []))
                if isinstance(error.get("code"), str)
            }
            if codes & {"DUPLICATE_ITEMS_IN_PLAYLIST", "TOO_MANY_ITEMS_IN_PLAYLIST"}:
                raise TidalError("rejected", status)
        if status == 429:
            raise TidalError("unavailable", status, retry_after=_retry_delay(response.headers.get("Retry-After", "")))
        if status in (408, 409) or status < 400 or status >= 500:
            raise TidalError("unavailable", status)
        raise TidalError("rejected", status)

    def _pages(
        self,
        path: str,
        access_token: str,
        params: dict[str, str],
        *,
        cursor: str | None = None,
        limit: int = _MAX_PAGES,
        read: Callable[[str, str, dict[str, str]], _JsonObject] | None = None,
    ) -> Iterator[_JsonObject]:
        visited: set[str] = set()
        for _ in range(limit):
            if cursor is not None:
                if cursor in visited:
                    break
                visited.add(cursor)
                params = {**params, "page[cursor]": cursor}
            doc = self._api(path, access_token, params=params) if read is None else read(path, access_token, params)
            yield doc
            cursor = _next_cursor(doc)
            if cursor is None:
                return
        raise TidalError("unavailable")

    def create_playlist(self, access_token: str, name: str, key: str) -> str:
        doc = self._api("/playlists", access_token, key=key, payload={"data": {
            "type": "playlists", "attributes": {"name": name, "accessType": "UNLISTED"},
        }})
        data = _object(doc.get("data"))
        playlist_id = _id(data, "playlists")
        # The ID is already known. Surface it and stop even if visibility wasn't confirmed.
        attributes = data.get("attributes")
        if not isinstance(attributes, dict) or attributes.get("accessType") != "UNLISTED":
            raise TidalError(
                "rejected",
                message="TIDAL returned a playlist without the confirmed unlisted visibility.",
                playlist_id=playlist_id,
            )
        return playlist_id

    def playlist_visibility(self, access_token: str, playlist_id: str) -> str:
        doc = self._api(f"/playlists/{_path_id(playlist_id)}", access_token)
        resource = _object(doc.get("data"))
        visibility = _object(resource.get("attributes")).get("accessType")
        if _id(resource, "playlists") != playlist_id or not isinstance(visibility, str) or not visibility:
            raise TidalError("unavailable")
        return visibility

    def append_tracks(
        self, access_token: str, playlist_id: str, track_ids: tuple[str, ...], key: str,
    ) -> AppendResult:
        if not 0 < len(track_ids) <= APPEND_LIMIT or not all(track_ids):
            raise ValueError("TIDAL writes require 1 to 50 track IDs.")
        path = f"/playlists/{_path_id(playlist_id)}/relationships/items"
        doc = self._api(path, access_token, key=key, payload={
            "data": [{"type": "tracks", "id": track_id} for track_id in track_ids],
            "meta": {"onDuplicates": "ADD"},
        })
        added = tuple(_id(item, "tracks") for item in _objects(doc.get("data")))
        skipped = tuple(
            SkippedTrack(_id(item, "tracks"), _text(item.get("reason")) or "UNKNOWN")
            for item in _objects(_object(doc.get("meta", {})).get("skipped", []))
        )
        if Counter(added) + Counter(item.id for item in skipped) != Counter(track_ids):
            raise TidalError("unavailable")
        return AppendResult(added, skipped)

    def playlist_items(self, access_token: str, playlist_id: str) -> tuple[str, ...]:
        path = f"/playlists/{_path_id(playlist_id)}/relationships/items"
        ids = []
        for page in self._pages(path, access_token, {"sort": "itemIndex"}):
            for item in _objects(page.get("data")):
                if item.get("type") != "tracks":
                    raise TidalError("rejected", message="The TIDAL playlist contains other items.")
                ids.append(_id(item, "tracks"))
        return tuple(ids)

    def _catalogue_access(self, expired: str = "") -> str:
        with self._catalogue_lock:
            if not self._client_secret:
                raise TidalError("unavailable")
            if (self._catalogue_token and self._catalogue_token != expired
                    and monotonic() < self._catalogue_expiry):
                return self._catalogue_token
            started = monotonic()
            doc = self._token_request({"grant_type": "client_credentials"})
            self._catalogue_token, expires = self._bearer_token(doc)
            self._catalogue_expiry = started + max(0, expires - 30)
            return self._catalogue_token

    def _catalogue_lookup(self, path: str, params: dict[str, str], *, title: str = "") -> tuple[Candidate, ...]:
        # A stale app token may be refreshed once. User credentials never enter catalogue lookups.
        token = ""
        try:
            token = self._catalogue_access()
            return self._catalogue_results(path, params, token, title)
        except TidalError as error:
            if error.kind == "auth" and token:
                try:
                    return self._catalogue_results(path, params, self._catalogue_access(token), title)
                except TidalError as retry_error:
                    error = retry_error
            if error.status == 429:
                raise CatalogueRateLimited() from None
            raise CatalogueUnavailable() from None

    def _read_catalogue(self, path: str, token: str, params: dict[str, str]) -> _JsonObject:
        with self._catalogue_reads:
            deadline = monotonic() + _CATALOGUE_WAIT_LIMIT
            for attempt, backoff in enumerate(_CATALOGUE_BACKOFF, 1):
                if self._next_catalogue_read > deadline:
                    raise TidalError("unavailable", 429)
                wait = self._next_catalogue_read - monotonic()
                if wait > 0:
                    sleep(wait)
                self._next_catalogue_read = monotonic() + _CATALOGUE_SPACING
                try:
                    return self._api(path, token, params=params)
                except TidalError as error:
                    if error.status != 429:
                        raise
                    delay = max(backoff, error.retry_after)
                    self._next_catalogue_read = monotonic() + delay
                    logger.info("TIDAL catalogue rate limit, waiting %.1f seconds before the next request", delay)
                    if attempt == len(_CATALOGUE_BACKOFF):
                        raise
        raise AssertionError("Catalogue backoff requires at least one attempt")

    def _catalogue_results(
        self, path: str, params: dict[str, str], token: str, title: str,
    ) -> tuple[Candidate, ...]:
        if path == "/tracks":
            pages = self._pages(path, token, params, limit=_MAX_CATALOGUE_PAGES, read=self._read_catalogue)
            candidates = []
            for page in pages:
                included = _included(page)
                candidates.extend(_candidate(track, included) for track in _objects(page.get("data")))
            return tuple(candidates)

        # Text search ranks the likely recordings first. A query can have
        # hundreds of unrelated hits. Compare the provider's first page for
        # every row so one broad search cannot exhaust a playlist's quota.
        result = self._read_catalogue(path, token, params)
        results = _objects(result.get("data"))
        if len(results) != 1:
            raise TidalError("unavailable")
        _id(results[0], "searchResults")
        linkage = _object(_object(results[0].get("relationships")).get("tracks"))
        return tuple(self._search_page(linkage, _included(result), recording_title_key(title)))

    @staticmethod
    def _search_page(
        page: _JsonObject, included: dict[tuple[str, str], _JsonObject], title_key: str,
    ) -> Iterator[Candidate]:
        incomplete = None
        found = False
        for ref in _objects(page.get("data")):
            track = _object(included.get(("tracks", _id(ref, "tracks"))))
            title = _text(_object(track.get("attributes", {})).get("title"))
            if title_key and title and recording_title_key(title) != title_key:
                continue
            try:
                candidate = _candidate(track, included)
            except TidalError as error:
                # TIDAL can omit a credited name from the compound response.
                # That hit can't be compared, but the complete ones still can.
                incomplete = error
                continue
            found = True
            yield candidate
        if incomplete is not None and not found:
            raise incomplete

    def search_tracks(self, title: str, artist: str) -> tuple[Candidate, ...]:
        return self._catalogue_lookup("/searchResults", {
            "countryCode": self.country_code,
            "filter[query]": f"{title} {artist}".strip()[:256],
            "include": "tracks.artists,tracks.albums",
        }, title=title)

    def tracks_by_isrc(self, isrc: str) -> tuple[Candidate, ...]:
        return self._catalogue_lookup("/tracks", {
            "countryCode": self.country_code,
            "filter[isrc]": isrc,
            "include": "artists,albums",
        })
