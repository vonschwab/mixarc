"""mixarc CLI: arg parsing and server delegation (no real server started)."""
from unittest.mock import patch

import pytest

from src.mixarc.cli import _lan_address, build_parser


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert args.port == 8770
    assert args.host == "127.0.0.1"
    assert args.no_browser is False
    assert args.dev is False
    assert args.config is None


def test_parser_config_flag():
    args = build_parser().parse_args(["--config", "/tmp/x.yaml", "--no-browser"])
    assert args.config == "/tmp/x.yaml"
    assert args.no_browser is True


def test_main_delegates_to_run_server():
    with patch("src.mixarc.cli.run_server") as rs:
        from src.mixarc.cli import main
        main(["--port", "9999", "--no-browser"])
    rs.assert_called_once()
    kw = rs.call_args.kwargs
    assert kw["port"] == 9999 and kw["open_browser"] is False


def test_extra_lan_address_requires_a_password_and_respects_explicit_host(monkeypatch):
    monkeypatch.setenv("MIXARC_LAN_ADDRESS", "192.168.1.12")
    with pytest.raises(SystemExit, match="MIXARC_LAN_PASSWORD"):
        _lan_address("127.0.0.1", None)
    assert _lan_address("127.0.0.1", "fixture-password") == "192.168.1.12"
    assert _lan_address("0.0.0.0", "fixture-password") is None
    monkeypatch.setenv("MIXARC_LAN_ADDRESS", "0.0.0.0")
    with pytest.raises(SystemExit, match="private IPv4"):
        _lan_address("127.0.0.1", "fixture-password")


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.12", "::"])
def test_non_loopback_host_without_a_lan_password_refuses_to_start(monkeypatch, host):
    from src.mixarc.cli import run_server

    def never_serve(*args, **kwargs):
        raise AssertionError("the server must not be built for a non-loopback host without a password")

    monkeypatch.delenv("MIXARC_LAN_PASSWORD", raising=False)
    monkeypatch.setattr("src.playlist_web.app.create_app", never_serve)
    monkeypatch.setattr("uvicorn.Server", never_serve)
    with pytest.raises(SystemExit, match="MIXARC_LAN_PASSWORD"):
        run_server(host, 8770, False, None, None)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_need_no_password(host):
    from src.mixarc.cli import _require_password_off_loopback

    _require_password_off_loopback(host, None)
    _require_password_off_loopback("0.0.0.0", "fixture-password")
