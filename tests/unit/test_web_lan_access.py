from base64 import b64encode

import pytest

from src.playlist_web.lan_access import LanAccessMiddleware


async def _exercise(app, *, kind="http", method="GET", authorization=None, cookie=None, origin=None,
                    host=b"mixarc.test", client=None, server=None):
    headers = [(b"host", host)]
    for name, value in ((b"authorization", authorization), (b"cookie", cookie), (b"origin", origin)):
        if value is not None:
            headers.append((name, value))
    scope = {
        "type": kind, "method": method, "scheme": "ws" if kind == "websocket" else "http",
        "headers": headers, "client": client, "server": server,
    }
    messages = []

    async def receive():
        raise AssertionError("unexpected receive")

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    return messages


def test_lan_password_covers_http_and_websocket():
    async def upstream(scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.accept"})
        else:
            await send({"type": "http.response.start", "status": 200, "headers": []})

    async def scenario():
        app = LanAccessMiddleware(upstream, password="fixture-only")
        denied = await _exercise(app)
        assert denied[0]["status"] == 401
        assert await _exercise(app, kind="websocket") == [{"type": "websocket.close", "code": 1008}]
        login = await _exercise(app, authorization=b"Basic " + b64encode(b"mixarc:fixture-only"))
        assert login[0]["status"] == 200
        session = dict(login[0]["headers"])[b"set-cookie"]
        assert b"HttpOnly" in session
        assert b"SameSite=Strict" in session
        cookie = session.split(b";", 1)[0]
        assert await _exercise(app, kind="websocket", cookie=cookie, origin=b"http://mixarc.test") == [
            {"type": "websocket.accept"}
        ]
        denied = await _exercise(app, method="POST", cookie=cookie, origin=b"http://other.test")
        assert denied[0]["status"] == 403

    # All ASGI I/O is a synchronous test double.
    with pytest.raises(StopIteration):
        scenario().send(None)


def test_separate_desktop_listener_reuses_shortcut_without_bypassing_lan_password():
    async def upstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def scenario():
        app = LanAccessMiddleware(upstream, password="fixture-only", allow_desktop=True)
        loopback = ("127.0.0.1", 8770)
        phone = ("192.168.1.20", 46257)
        home = ("192.168.1.12", 8770)
        desktop = await _exercise(app, host=b"127.0.0.1:8770", client=loopback, server=loopback)
        assert desktop == [{"type": "http.response.start", "status": 200, "headers": []}]
        masquerading_phone = await _exercise(app, host=b"127.0.0.1:8770", client=phone, server=home)
        assert masquerading_phone[0]["status"] == 401
        other_host = await _exercise(app, client=loopback, server=loopback)
        assert other_host[0]["status"] == 401
        cross_origin = await _exercise(
            app, method="POST", host=b"127.0.0.1:8770", origin=b"http://foreign.example",
            client=loopback, server=loopback,
        )
        assert cross_origin[0]["status"] == 403

    with pytest.raises(StopIteration):
        scenario().send(None)
