"""Coordinate a browser-requested restart or quit with in-flight MixArc work."""
from __future__ import annotations

from collections.abc import Callable
from ipaddress import ip_address
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from starlette.background import BackgroundTask
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

RESTART_PATH = "/api/system/restart"
QUIT_PATH = "/api/system/quit"
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_NO_CACHE = {"Cache-Control": "no-store"}


class RestartState:
    def __init__(self) -> None:
        self.instance_id = uuid4().hex
        # "restart" or "quit" once the server has been asked to stop; it never goes back.
        self.requested: str | None = None
        self.writes = 0

    @property
    def stopping(self) -> str:
        return "MixArc is shutting down." if self.requested == "quit" else "MixArc is restarting."


class _AllowWritesUntilRestart:
    def __init__(self, app: ASGIApp, *, state: RestartState) -> None:
        self.app = app
        self.state = state

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not scope["path"].startswith("/api/")
            or scope["path"] in (RESTART_PATH, QUIT_PATH)
            or scope["method"] in _SAFE_METHODS
        ):
            await self.app(scope, receive, send)
            return
        if self.state.requested:
            await JSONResponse({"detail": self.state.stopping}, status_code=503)(scope, receive, send)
            return
        self.state.writes += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.state.writes -= 1


def _is_loopback(address: str | None) -> bool:
    try:
        return address is not None and ip_address(address).is_loopback
    except ValueError:
        return False


def install_restart_routes(
    app: FastAPI, *, worker_busy: Callable[[], bool],
    shutdown: Callable[[], None] | None, authenticated_lan: bool,
    quit: Callable[[], None] | None = None,
) -> None:
    """``shutdown`` stops the server so its launcher starts it again; ``quit`` stops it for good."""
    state = RestartState()
    if shutdown is not None or quit is not None:
        app.add_middleware(_AllowWritesUntilRestart, state=state)

    def same_origin(request: Request, action: str) -> None:
        origin = f"{request.url.scheme}://{request.headers.get('host', '')}"
        if request.headers.get("origin") != origin:
            raise HTTPException(403, f"{action} MixArc from its own browser tab.")

    def on_host(request: Request) -> bool:
        hostname = request.url.hostname
        peer = request.client.host if request.client else None
        return _is_loopback(peer) and (hostname == "localhost" or _is_loopback(hostname))

    @app.get(RESTART_PATH)
    async def restart_status() -> JSONResponse:
        return JSONResponse({"instance_id": state.instance_id}, headers=_NO_CACHE)

    @app.post(RESTART_PATH, status_code=202)
    async def restart(request: Request) -> JSONResponse:
        same_origin(request, "Restart")
        if not authenticated_lan and not on_host(request):
            raise HTTPException(403, "Restart MixArc from the host computer or sign in through MixArc LAN access.")
        if shutdown is None:
            raise HTTPException(503, "Start MixArc with its launcher to use in-app restart.")
        receipt = {"instance_id": state.instance_id}
        if state.requested == "quit":
            raise HTTPException(409, state.stopping)
        if state.requested:
            return JSONResponse(receipt, status_code=202, headers=_NO_CACHE)
        if worker_busy() or state.writes:
            raise HTTPException(409, "Wait for the current MixArc operation to finish, then restart.")
        state.requested = "restart"

        async def after_response() -> None:
            shutdown()

        return JSONResponse(receipt, status_code=202, headers=_NO_CACHE, background=BackgroundTask(after_response))

    @app.post(QUIT_PATH, status_code=202)
    async def quit_mixarc(request: Request) -> JSONResponse:
        """Stop the server and its worker for good; nothing starts it again."""
        same_origin(request, "Quit")
        # A phone signed in over the LAN may restart MixArc but could not start it again.
        if not on_host(request):
            raise HTTPException(403, "Quit MixArc from the host computer.")
        if quit is None:
            raise HTTPException(503, "Start MixArc with its launcher to use in-app quit.")
        receipt = {"instance_id": state.instance_id}
        if state.requested == "restart":
            raise HTTPException(409, state.stopping)
        if state.requested:
            return JSONResponse(receipt, status_code=202, headers=_NO_CACHE)
        if worker_busy() or state.writes:
            raise HTTPException(409, "Wait for the current MixArc operation to finish, then quit.")
        state.requested = "quit"

        async def after_response() -> None:
            quit()

        return JSONResponse(receipt, status_code=202, headers=_NO_CACHE, background=BackgroundTask(after_response))
