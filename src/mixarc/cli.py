"""`mixarc` console entry point: start the web app, open the browser.

The repo dev launcher (tools/serve_web.py) delegates here so both paths share
one server-start implementation; only the frontend-build default differs.
"""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import ExitStack
from ipaddress import IPv4Address, ip_address
from pathlib import Path

_REPO_WEB = Path(__file__).resolve().parents[2] / "web"
_RESTART_CHILD = "MIXARC_RESTART_CHILD"
_RESTART_EXIT = 75


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mixarc", description="MixArc — playlist generator for your own library")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--config", default=None, help="explicit path to config.yaml (overrides MIXARC_HOME and defaults)")
    ap.add_argument("--dev", action="store_true",
                    help="repo checkouts only: rebuild web/dist via npm before serving")
    return ap


def _relaunch(command: list[str]) -> None:
    """Keep the original launcher and its console/log pipes alive across restarts."""
    env = {**os.environ, _RESTART_CHILD: "1"}
    while True:
        with subprocess.Popen(command, env=env) as child:
            previous_term = signal.signal(signal.SIGTERM, lambda *_: child.terminate())
            try:
                try:
                    exit_code = child.wait()
                except KeyboardInterrupt:
                    # Windows shares Ctrl+C with the child through its console.
                    if os.name != "nt" and child.poll() is None:
                        child.send_signal(signal.SIGINT)
                    child.wait()
                    return
            finally:
                signal.signal(signal.SIGTERM, previous_term)
        if exit_code != _RESTART_EXIT:
            if exit_code:
                raise SystemExit(exit_code)
            return


def _lan_address(host: str, password: str | None) -> str | None:
    setting = os.environ.get("MIXARC_LAN_ADDRESS", "").strip()
    if not setting or host != "127.0.0.1":
        return None
    try:
        address = IPv4Address(setting)
    except ValueError:
        raise SystemExit("MIXARC_LAN_ADDRESS must be a private IPv4 address.") from None
    if not address.is_private or address.is_loopback or address.is_unspecified or address.is_link_local:
        raise SystemExit("MIXARC_LAN_ADDRESS must be a private IPv4 address.")
    if not password:
        raise SystemExit("Set MIXARC_LAN_PASSWORD before enabling MIXARC_LAN_ADDRESS.")
    return str(address)


def _require_password_off_loopback(host: str, password: str | None) -> None:
    if password:
        return
    try:
        loopback = host == "localhost" or ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise SystemExit(
            f"Refusing to listen on {host} without a password: set MIXARC_LAN_PASSWORD, "
            "or use --host 127.0.0.1."
        )


def _bind_socket(stack: ExitStack, address: str, port: int) -> socket.socket:
    listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    if os.name != "nt":
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((address, port))
    return listener


def run_server(host: str, port: int, open_browser: bool,
               worker_cmd: list[str] | None, config_path: str | None,
               restart_command: list[str] | None = None) -> None:
    import uvicorn
    from src.playlist_web.app import create_app

    restarted_child = os.environ.get(_RESTART_CHILD) == "1"
    lan_password = os.environ.get("MIXARC_LAN_PASSWORD")
    _require_password_off_loopback(host, lan_password)
    lan_address = _lan_address(host, lan_password)
    url = f"http://{host}:{port}/"
    if open_browser and not restarted_child:
        def _open():
            time.sleep(1.0)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    print(f"MixArc: {url}")
    restarting = False

    def request_restart() -> None:
        nonlocal restarting
        restarting = True
        server.should_exit = True

    def request_quit() -> None:
        # A clean exit (code 0): a launcher's relaunch loop ends and nothing starts MixArc again.
        server.should_exit = True

    app = create_app(
        worker_cmd=worker_cmd, config_path=config_path,
        restart_server=request_restart if restart_command else None,
        quit_server=request_quit,
        lan_password=lan_password,
        lan_origin=f"http://{lan_address}:{port}" if lan_address else None,
    )
    # timeout_graceful_shutdown: bound uvicorn's wait on the persistent /ws
    # WebSocket so lifespan shutdown always runs and the worker never orphans
    # (worker-orphan incident 2026-06-12).
    server = uvicorn.Server(uvicorn.Config(
        app,
        host=host, port=port, log_level="info", timeout_graceful_shutdown=5,
    ))
    with ExitStack() as listeners:
        sockets = None
        if lan_address:
            try:
                lan_socket = _bind_socket(listeners, lan_address, port)
            except OSError:
                print(f"MixArc could not listen on {lan_address}:{port}. Check MIXARC_LAN_ADDRESS.", file=sys.stderr)
            else:
                sockets = [_bind_socket(listeners, host, port), lan_socket]
                print(f"MixArc phone access: http://{lan_address}:{port}/")
        server.run(sockets=sockets)
    if not server.started:
        raise SystemExit(1)
    if restarting and restart_command:
        if restarted_child:
            raise SystemExit(_RESTART_EXIT)
        _relaunch(restart_command)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.dev and _REPO_WEB.exists():
        from tools.serve_web import ensure_frontend_built  # repo checkout only
        ensure_frontend_built()

    worker_cmd_env = os.environ.get("PG_WEB_WORKER_CMD", "").strip()
    worker_cmd = shlex.split(worker_cmd_env) if worker_cmd_env else None
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser,
               worker_cmd=worker_cmd, config_path=args.config,
               restart_command=[sys.executable, "-m", "src.mixarc.cli", *argv])


if __name__ == "__main__":
    main()
