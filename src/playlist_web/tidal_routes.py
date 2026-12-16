"""Browser-local TIDAL connection, match preview, and explicit confirmation."""
from __future__ import annotations

import logging
import re
import sqlite3
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from hmac import compare_digest
from ipaddress import ip_address
from os import environ
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from typing import Annotated, Protocol
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError
from starlette.types import ASGIApp, Receive, Scope, Send

from .lan_access import LAN_AUTHENTICATED
from .tidal_client import Candidate, TidalClient, TidalError, TidalTokens
from .tidal_export import ExportJournal, ExportReceipt, Preview, TidalWriter, export_to_tidal, failed_export
from .tidal_grants import RememberedGrant, WindowsTidalGrants
from .tidal_match import preview_matches

PREFIX = "/api/export/tidal"
CALLBACK = PREFIX + "/callback"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:8770" + CALLBACK
_PREVIEW_SECONDS = 20 * 60
_COOKIE_SECONDS = 7 * 24 * 60 * 60
_STATE_SECONDS = 10 * 60
_CACHE_SIZE = 32
_OPAQUE = re.compile(r"[a-zA-Z0-9_-]{43}")
logger = logging.getLogger(__name__)


class TidalProvider(TidalWriter, Protocol):
    def close(self) -> None: ...

    def authorization_url(self, state: str, verifier: str, *, redirect_uri: str | None = None) -> str: ...

    def exchange_code(self, code: str, verifier: str, *, redirect_uri: str | None = None) -> TidalTokens: ...

    def refresh_token(self, refresh_token: str) -> TidalTokens: ...

    def search_tracks(self, title: str, artist: str) -> Sequence[Candidate]: ...


class PlaylistInput(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]
    track_ids: list[Annotated[str, StringConstraints(min_length=1, max_length=512)] | None] = Field(
        min_length=1, max_length=500,
    )


class VersionChoice(BaseModel):
    position: int = Field(ge=1, le=500, strict=True)
    recording_id: Annotated[str, StringConstraints(min_length=1, max_length=512)]


class ConfirmationInput(PlaylistInput):
    preview_id: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{43}$")]
    choices: list[VersionChoice] = Field(default_factory=list, max_length=500)


def _resolve_choices(preview: Preview, choices: dict[int, str]) -> Preview:
    if not choices:
        return preview
    rows = list(preview.rows)
    for position, recording_id in choices.items():
        if position > len(rows):
            raise HTTPException(422, "Choose only versions offered for that playlist position.")
        row = rows[position - 1]
        recording = next((candidate for candidate in row["candidates"] if candidate["id"] == recording_id), None)
        if row["status"] != "ambiguous" or recording is None:
            raise HTTPException(422, "Choose only versions offered for that playlist position.")
        rows[position - 1] = {
            **row, "status": "matched", "match": recording, "candidates": (),
            "chosen_by_user": True, "reason": None,
        }
    return preview.model_copy(update={"rows": rows})


@dataclass
class Connection:
    tokens: TidalTokens = field(repr=False)
    account: str
    expires_at: float
    remember_until: float


@dataclass
class Authorization:
    verifier: str = field(repr=False)
    state: str = field(repr=False)
    expires_at: float
    redirect_uri: str


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _callback_origin(redirect_uri: str) -> str:
    uri = urlsplit(redirect_uri)
    origin = f"{uri.scheme}://{uri.netloc}"
    if (
        uri.scheme not in {"http", "https"} or not uri.hostname or not uri.port
        or uri.username is not None or uri.password is not None or redirect_uri != origin + CALLBACK
    ):
        raise ValueError("TIDAL callback must use the MixArc host and port and end in " + CALLBACK)
    return origin


class _RedactCallbackQuery:
    """Uvicorn includes the incoming query in its access log on response start."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].rstrip("/") == CALLBACK:
            scope.setdefault("state", {})["tidal_callback_query"] = scope["query_string"]
            scope["query_string"] = b""
        await self.app(scope, receive, send)


class TidalExportService:
    def __init__(
        self, provider: TidalProvider, redirect_uri: str, db_path: Path, journal_path: Path,
        *, client_id: str, lan_redirect_uri: str | None = None, now: Callable[[], float] = time.time,
        grant_store: WindowsTidalGrants | None = None,
    ) -> None:
        self.origin = _callback_origin(redirect_uri)
        if urlsplit(self.origin).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("The desktop TIDAL callback must be a loopback URL.")
        self.lan_origin = _callback_origin(lan_redirect_uri) if lan_redirect_uri else None
        self.lan_redirect_uri = lan_redirect_uri
        self.lan_listener = None
        if self.lan_origin:
            lan = urlsplit(self.lan_origin)
            address = ip_address(lan.hostname or "")
            if address.version != 4 or not address.is_private or address.is_loopback or address.is_unspecified:
                raise ValueError("The phone TIDAL callback must use the configured private IPv4 address.")
            self.lan_listener = (str(address), lan.port)
        self.client_id = client_id
        self.db_path, self.provider, self.now = db_path, provider, now
        self.journal = ExportJournal(journal_path, now)
        self.grant_store = grant_store
        self._auth_lock = Lock()
        self._grants: OrderedDict[str, Connection] = OrderedDict()
        self._authorizations: OrderedDict[str, Authorization] = OrderedDict()
        self._preview_lock = Lock()
        self._previews: OrderedDict[str, Preview] = OrderedDict()

    def close(self) -> None:
        self.provider.close()

    def owner(self, origin: str, cookie: str) -> str:
        return _digest(cookie if origin == self.origin else f"{origin}:{cookie}")

    def _remember(self, owner: str, grant: RememberedGrant) -> bool:
        if self.grant_store is not None:
            try:
                self.grant_store.save(owner, grant, self.now())
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Could not save the Windows TIDAL connection (%s).", type(exc).__name__)
                return False
        return True

    def _remembered(self, owner: str) -> RememberedGrant | None:
        if self.grant_store is not None:
            try:
                return self.grant_store.load(owner, self.now())
            except (OSError, sqlite3.Error, ValidationError) as exc:
                logger.warning("Could not load the Windows TIDAL connection (%s).", type(exc).__name__)
        return None

    def _forget(self, owner: str) -> None:
        self._grants.pop(owner, None)
        if self.grant_store is not None:
            try:
                self.grant_store.forget(owner)
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Could not remove the Windows TIDAL connection (%s).", type(exc).__name__)

    def _cache_connection(self, owner: str, tokens: TidalTokens, remembered: RememberedGrant) -> Connection:
        grant = Connection(tokens, remembered.account, self.now() + tokens.expires_in, remembered.expires_at)
        self._grants[owner] = grant
        self._grants.move_to_end(owner)
        if len(self._grants) > _CACHE_SIZE:
            self._grants.popitem(last=False)
        return grant

    def start_authorization(self, owner: str, origin: str) -> str:
        auth = Authorization(token_urlsafe(48), token_urlsafe(32), self.now() + _STATE_SECONDS, origin + CALLBACK)
        with self._auth_lock:
            self._authorizations.pop(owner, None)
            self._authorizations[owner] = auth
            if len(self._authorizations) > _CACHE_SIZE:
                self._authorizations.popitem(last=False)
        return self.provider.authorization_url(auth.state, auth.verifier, redirect_uri=auth.redirect_uri)

    def finish_authorization(self, owner: str, state: str, code: str | None) -> bool:
        with self._auth_lock:
            auth = self._authorizations.get(owner)
            if (
                auth is None or auth.expires_at <= self.now()
                or not _OPAQUE.fullmatch(state) or not compare_digest(auth.state, state)
            ):
                return False
            del self._authorizations[owner]
            if not code:
                return False
            try:
                tokens = self.provider.exchange_code(code, auth.verifier, redirect_uri=auth.redirect_uri)
            except TidalError:
                return False
            if tokens.user_id is None:
                return False
            account = _digest(f"{self.client_id}:{tokens.user_id}")
            remembered = RememberedGrant(
                refresh_token=tokens.refresh_token, account=account, expires_at=self.now() + _COOKIE_SECONDS,
            )
            if not self._remember(owner, remembered):
                return False
            self._cache_connection(owner, tokens, remembered)
            return True

    def connected(self, owner: str) -> bool:
        with self._auth_lock:
            grant = self._grants.get(owner)
            return bool(grant and grant.remember_until > self.now()) or self._remembered(owner) is not None

    def _connection(self, owner: str) -> Connection:
        with self._auth_lock:
            now = self.now()
            grant = self._grants.get(owner)
            if grant is not None and grant.remember_until <= now:
                self._forget(owner)
                grant = None
            if grant is None:
                remembered = self._remembered(owner)
                if remembered is None:
                    raise HTTPException(401, "Connect your TIDAL account to continue.")
            else:
                if grant.expires_at > now + 30:
                    self._grants.move_to_end(owner)
                    return grant
                remembered = RememberedGrant(
                    refresh_token=grant.tokens.refresh_token, account=grant.account, expires_at=grant.remember_until,
                )
            try:
                tokens = self.provider.refresh_token(remembered.refresh_token)
            except TidalError as exc:
                if exc.kind == "auth":
                    self._forget(owner)
                    raise HTTPException(401, "TIDAL authorization expired. Reconnect to continue.") from None
                raise HTTPException(503, "TIDAL authorization is temporarily unavailable.") from None
            if tokens.user_id is not None and _digest(f"{self.client_id}:{tokens.user_id}") != remembered.account:
                self._forget(owner)
                raise HTTPException(401, "Reconnect the original TIDAL account to continue.")
            remembered = remembered.model_copy(update={"refresh_token": tokens.refresh_token})
            self._remember(owner, remembered)
            return self._cache_connection(owner, tokens, remembered)

    def preview(self, owner: str, body: PlaylistInput) -> dict:
        grant = self._connection(owner)
        rows = preview_matches(self.db_path, body.track_ids, self.provider.search_tracks)
        preview = Preview(
            preview_id=token_urlsafe(32), title=body.title, track_ids=body.track_ids,
            owner=owner, account=grant.account, rows=[asdict(row) for row in rows],
            expires_at=self.now() + _PREVIEW_SECONDS,
        )
        with self._preview_lock:
            self._previews[preview.preview_id] = preview
            if len(self._previews) > _CACHE_SIZE:
                self._previews.popitem(last=False)
        return {
            "preview_id": preview.preview_id, "title": preview.title, "visibility": "unlisted",
            "can_choose_versions": True, "rows": preview.rows,
        }

    def confirm(self, owner: str, body: ConfirmationInput) -> dict:
        grant = self._connection(owner)
        with self.journal.acquire() as acquired:
            export = self.journal.load(body.preview_id)
            with self._preview_lock:
                preview = export.preview if export else self._previews.get(body.preview_id)
            if preview is None or preview.owner != owner or (not export and preview.expires_at <= self.now()):
                raise HTTPException(410, "This TIDAL preview or receipt is unavailable. Check TIDAL before exporting again.")
            if preview.account != grant.account:
                raise HTTPException(409, "Reconnect the TIDAL account that made this preview.")
            if body.title != preview.title or body.track_ids != preview.track_ids:
                raise HTTPException(409, "The playlist changed. Preview the current order again.")
            choices = {choice.position: choice.recording_id for choice in body.choices}
            if len(choices) != len(body.choices):
                raise HTTPException(422, "Choose at most one TIDAL version for each playlist position.")
            if export is None:
                preview = _resolve_choices(preview, choices)
                if not any(row["status"] == "matched" for row in preview.rows):
                    raise HTTPException(409, "This preview has no confirmed tracks to export.")
                export = ExportReceipt(preview=preview, create_started_at=self.now(), choices=choices)
                if acquired:
                    self.journal.save(export)
            elif choices != export.choices:
                raise HTTPException(409, "This export already has confirmed versions. Resume with the original choices.")
            if export.terminal:
                return export.result()
            if not acquired:
                return export.result(status="in_progress", can_retry=True,
                                     message="A TIDAL export is running. Check this export again when it finishes.")
            try:
                return export_to_tidal(export, self.journal, self.provider, grant.tokens.access_token)
            except TidalError as exc:
                if exc.kind == "auth":
                    with self._auth_lock:
                        if self._grants.get(owner) is grant:
                            self._forget(owner)
                return failed_export(export, self.journal, exc)


def configured_tidal_export(
    db_path: Path, data_dir: Path, *, lan_origin: str | None = None,
) -> TidalExportService | None:
    client_id = environ.get("MIXARC_TIDAL_CLIENT_ID", "").strip()
    client_secret = environ.get("MIXARC_TIDAL_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        return None
    uri = environ.get("MIXARC_TIDAL_REDIRECT_URI", DEFAULT_REDIRECT_URI)
    country = environ.get("MIXARC_TIDAL_COUNTRY_CODE", "US").strip().upper()
    if not re.fullmatch(r"[A-Z]{2}", country):
        raise ValueError("MIXARC_TIDAL_COUNTRY_CODE must be a two-letter country code.")
    lan_redirect_uri = environ.get("MIXARC_TIDAL_LAN_REDIRECT_URI", "").strip() or None
    if lan_redirect_uri and (not lan_origin or lan_redirect_uri != lan_origin + CALLBACK):
        logger.warning("MIXARC_TIDAL_LAN_REDIRECT_URI must match the password-protected MixArc LAN listener.")
        lan_redirect_uri = None
    provider = TidalClient(client_id, uri, client_secret=client_secret, country_code=country)
    grant_store = WindowsTidalGrants(data_dir / "tidal_connections.db", client_id) if sys.platform == "win32" else None
    return TidalExportService(
        provider, uri, db_path, data_dir / "tidal_exports.db", client_id=client_id, lan_redirect_uri=lan_redirect_uri,
        grant_store=grant_store,
    )


def install_tidal_routes(
    app: FastAPI, service: TidalExportService | None, message: str | None = None,
    *, authenticated_lan_origin: str | None = None,
) -> None:
    router = APIRouter(prefix=PREFIX)
    app.add_middleware(_RedactCallbackQuery)
    unavailable = message or "Set the MixArc TIDAL developer app client ID and secret in the server environment."

    def allowed_origin(
        request: Request, active: TidalExportService, *, callback: bool = False,
    ) -> str | None:
        origin = str(request.base_url).rstrip("/")
        if request.client is None:
            return None
        try:
            peer = ip_address(request.client.host)
        except ValueError:
            return None
        if origin == active.origin and peer.is_loopback:
            return origin
        server = request.scope.get("server")
        if (
            origin == active.lan_origin == authenticated_lan_origin and server and tuple(server) == active.lan_listener
            and peer.is_private and (callback or getattr(request.state, LAN_AUTHENTICATED, False))
        ):
            return origin
        return None

    def checked(request: Request, *, mutation: bool = False, callback: bool = False) -> tuple[TidalExportService, str]:
        if service is None:
            raise HTTPException(503, unavailable)
        origin = allowed_origin(request, service, callback=callback)
        if origin is None:
            raise HTTPException(403, "Open MixArc at the registered TIDAL callback origin.")
        if mutation and request.headers.get("origin") != origin:
            raise HTTPException(403, "TIDAL export requires a request from this MixArc browser.")
        return service, origin

    def cookie_name(origin: str) -> str:
        return "mixarc_tidal_" + _digest(origin)[:12]

    def session(request: Request, origin: str) -> str:
        value = request.cookies.get(cookie_name(origin), "")
        return value if _OPAQUE.fullmatch(value) else ""

    @router.get("/status")
    def status(request: Request, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        if service is None:
            return {"configured": False, "connected": False, "message": unavailable}
        origin = allowed_origin(request, service)
        if origin is None:
            return {"configured": False, "connected": False,
                    "message": f"Open MixArc at {service.origin} to connect TIDAL."}
        value = session(request, origin)
        return {"configured": True, "connected": bool(value and service.connected(service.owner(origin, value)))}

    @router.post("/connect")
    def connect(request: Request, response: Response) -> dict:
        active, origin = checked(request, mutation=True)
        value = session(request, origin) or token_urlsafe(32)
        response.set_cookie(
            cookie_name(origin), value, max_age=_COOKIE_SECONDS, path=PREFIX,
            httponly=True, samesite="lax", secure=origin.startswith("https://"),
        )
        response.headers["Cache-Control"] = "no-store"
        return {"authorization_url": active.start_authorization(active.owner(origin, value), origin)}

    @router.get("/callback", include_in_schema=False)
    def callback(request: Request) -> Response:
        active, origin = checked(request, callback=True)
        value = session(request, origin)
        raw = request.state.tidal_callback_query
        connected = False
        if value and len(raw) <= 8192:
            try:
                args = parse_qs(raw.decode("ascii"), max_num_fields=10)
            except (ValueError, UnicodeError):
                args = {}
            states = args.get("state", [])
            codes = args.get("code", [])
            if len(states) == 1:
                code = codes[0] if len(codes) == 1 and not args.get("error") else None
                connected = active.finish_authorization(active.owner(origin, value), states[0], code)
        destination = "/?tidal=" + ("connected" if connected else "error")
        headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
        if origin == active.lan_origin:
            # A new same-site navigation restores the existing Strict LAN
            # session cookie after the cross-site OAuth return.
            headers["Content-Security-Policy"] = "default-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            return HTMLResponse(
                f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Returning to MixArc</title>'
                f'<meta http-equiv="refresh" content="0; url={destination}">'
                f'<a href="{destination}">Return to MixArc</a></html>',
                headers=headers,
            )
        return RedirectResponse(destination, status_code=303, headers=headers)

    @router.post("/preview")
    def preview(request: Request, response: Response, body: PlaylistInput) -> dict:
        active, origin = checked(request, mutation=True)
        response.headers["Cache-Control"] = "no-store"
        try:
            return active.preview(active.owner(origin, session(request, origin)), body)
        except (OSError, sqlite3.Error):
            raise HTTPException(503, "MixArc could not read playlist metadata. Check the library database.") from None

    @router.post("/confirm")
    def confirm(request: Request, response: Response, body: ConfirmationInput) -> dict:
        active, origin = checked(request, mutation=True)
        response.headers["Cache-Control"] = "no-store"
        try:
            return active.confirm(active.owner(origin, session(request, origin)), body)
        except (OSError, sqlite3.Error, ValidationError):
            raise HTTPException(503, "MixArc could not save this export receipt. Retry the same preview.") from None

    app.include_router(router)
