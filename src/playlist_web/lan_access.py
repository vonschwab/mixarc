"""Optional browser access control for MixArc on a private network."""
from __future__ import annotations

from base64 import b64decode
from binascii import Error as Base64Error
from hmac import compare_digest
from ipaddress import ip_address
from secrets import token_urlsafe

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import cookie_parser
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


_COOKIE = "mixarc_lan_session"
LAN_AUTHENTICATED = "mixarc_lan_authenticated"


def _expected_origin(scope: Scope, headers: Headers) -> str:
    secure = scope["scheme"] in ("https", "wss")
    return f"{'https' if secure else 'http'}://{headers.get('host', '')}"


def _is_cross_origin(scope: Scope, headers: Headers) -> bool:
    """A browser-sent Origin that is not the page's own host, on a mutating request or WebSocket."""
    origin = headers.get("origin")
    checks_origin = scope["type"] == "websocket" or scope.get("method") not in ("GET", "HEAD", "OPTIONS")
    return checks_origin and origin is not None and origin != _expected_origin(scope, headers)


def _host_name(host: str) -> str:
    if host.startswith("["):
        return host[1:].partition("]")[0].lower()
    return host.partition(":")[0].lower().rstrip(".")


def _is_loopback_host(host: str) -> bool:
    """Loopback names only: a rebinding page reaches this app under its own domain name."""
    name = _host_name(host)
    if not name or name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        return ip_address(name).is_loopback
    except ValueError:
        return False


class LoopbackGuardMiddleware:
    """Without LAN mode: refuse cross-site requests and DNS-rebinding Hosts.

    Applies the same Origin rule as LanAccessMiddleware to HTTP and WebSocket, plus a
    Host allowlist (loopback names and addresses, any port).
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        bad_host = not _is_loopback_host(headers.get("host", ""))
        if bad_host or _is_cross_origin(scope, headers):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            message = "Host is not allowed." if bad_host else "Request origin is not allowed."
            await PlainTextResponse(message, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)


class LanAccessMiddleware:
    def __init__(
        self, app: ASGIApp, *, password: str, allow_desktop: bool = False,
        tidal_callback_uri: str | None = None,
    ):
        self.app = app
        self._credentials = f"mixarc:{password}".encode()
        self._session = token_urlsafe(32)
        self._allow_desktop = allow_desktop
        self._tidal_callback_uri = tidal_callback_uri

    def _valid_credentials(self, authorization: str) -> bool:
        scheme, _, encoded = authorization.partition(" ")
        if scheme.lower() != "basic" or not encoded:
            return False
        try:
            return compare_digest(b64decode(encoded, validate=True), self._credentials)
        except (Base64Error, ValueError):
            return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        websocket = scope["type"] == "websocket"
        secure = scope["scheme"] in ("https", "wss")
        host = headers.get("host", "")
        expected_origin = _expected_origin(scope, headers)
        cross_origin = _is_cross_origin(scope, headers)
        client, server = scope.get("client"), scope.get("server")
        if (
            self._allow_desktop and not cross_origin and client and server
            and client[0] == server[0] == "127.0.0.1"
            and host.partition(":")[0].lower() in {"localhost", "127.0.0.1"}
        ):
            await self.app(scope, receive, send)
            return
        if (
            self._tidal_callback_uri and not websocket and scope.get("method") == "GET"
            and f"{expected_origin}{scope['path']}" == self._tidal_callback_uri
        ):
            # TIDAL returns by cross-site navigation. The callback validates
            # its own browser cookie and one-time PKCE state.
            await self.app(scope, receive, send)
            return
        cookie = cookie_parser(headers.get("cookie", "")).get(_COOKIE, "")
        signed_in = compare_digest(cookie.encode(), self._session.encode())
        basic_login = self._valid_credentials(headers.get("authorization", ""))

        if cross_origin or not (signed_in or basic_login):
            if websocket:
                await send({"type": "websocket.close", "code": 1008})
                return
            if cross_origin:
                response = PlainTextResponse("Request origin is not allowed.", status_code=403)
            else:
                response = PlainTextResponse(
                    "Sign in to MixArc.", status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="MixArc", charset="UTF-8"'},
                )
            await response(scope, receive, send)
            return

        scope.setdefault("state", {})[LAN_AUTHENTICATED] = True

        async def send_with_session(message: Message) -> None:
            if message["type"] == "http.response.start":
                cookie_value = f"{_COOKIE}={self._session}; HttpOnly; SameSite=Strict; Path=/"
                if secure:
                    cookie_value += "; Secure"
                MutableHeaders(scope=message).append("Set-Cookie", cookie_value)
            await send(message)

        await self.app(scope, receive, send_with_session if not websocket and not signed_in else send)
