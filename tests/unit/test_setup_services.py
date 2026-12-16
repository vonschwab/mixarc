"""Service probes: not-configured→pass, configured+ok→pass, configured+broken→fail; never throw.

Every probe is exercised without touching the network — either the
config is deliberately absent (the probe returns before any I/O) or the
`_no_real_network` autouse fixture below replaces `requests.get` with a
stub, so `test_all_services_dispatch` (which calls every SERVICES id,
including the keyless `musicbrainz` probe) can't escape to a real host.
"""
import pytest
import requests
from unittest.mock import MagicMock, Mock

from src.setup.result import CheckResult
from src.setup import services


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Block any probe that falls through to a real `requests.get` call."""
    def _blocked_get(*a, **k):
        raise RuntimeError("network access blocked in tests")
    monkeypatch.setattr(requests, "get", _blocked_get)


def test_lastfm_not_configured_is_pass():
    r = services.test_connection("lastfm", {"lastfm": {}})
    assert r.status == "pass" and "not configured" in r.summary.lower()


def _response(status=200, data=None):
    response = MagicMock(status_code=status)
    response.__enter__.return_value = response
    response.json.return_value = {"user": {"name": "dylan"}} if data is None else data
    return response


def test_lastfm_ok(monkeypatch):
    get = Mock(return_value=_response())
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "k", "username": "dylan"}})
    assert r.status == "pass"
    get.assert_called_once()
    assert get.call_args.args[0].startswith("https://")
    assert get.call_args.kwargs["params"]["method"] == "user.getinfo"


def test_lastfm_bad_key_is_fail(monkeypatch):
    get = Mock(return_value=_response(data={"error": 10, "message": "Invalid API key"}))
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "bad", "username": "x"}})
    assert r.status == "fail" and r.fix_hint is not None
    get.assert_called_once()


def test_openai_key_presence(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert services.test_connection("openai", {}).status == "fail"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    assert services.test_connection("openai", {}).status == "pass"


def test_probe_never_throws(monkeypatch):
    """A probe that raises unexpectedly becomes a fail result, not an exception."""
    def boom(*a, **k): raise ValueError("kaboom")
    monkeypatch.setattr(services, "_probe_discogs", boom, raising=False)
    r = services.test_connection("discogs", {"discogs": {"token": "t"}})
    assert isinstance(r, CheckResult) and r.status == "fail"


def test_all_services_dispatch():
    for s in services.SERVICES:
        r = services.test_connection(s, {})  # all not-configured → pass/warn, never raise
        assert isinstance(r, CheckResult)


def test_lastfm_timeout_is_bounded(monkeypatch):
    """The outer deadline still bounds unexpected hangs, including DNS."""
    import time

    def hanging_probe(config):
        time.sleep(1.0)
        return CheckResult("lastfm", "pass", "late")

    monkeypatch.setattr(services, "_probe_lastfm", hanging_probe)

    start = time.monotonic()
    r = services.test_connection("lastfm", {"lastfm": {
        "api_key": "k", "username": "dylan", "preflight_timeout_s": 0.2,
    }})
    elapsed = time.monotonic() - start

    assert isinstance(r, CheckResult)  # never raises
    assert r.status == "fail"
    assert "timed out" in r.summary.lower()
    assert elapsed < 0.9, f"wrapper should return near the 0.2s budget, took {elapsed:.2f}s"


@pytest.mark.parametrize("first", [requests.Timeout("secret URL"), requests.ConnectionError("secret URL"),
                                   _response(503), _response(429)])
def test_lastfm_retries_transient_failure(monkeypatch, first):
    get = Mock(side_effect=[first, _response()])
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "k", "username": "dylan"}})
    assert r.status == "pass" and "after retry" in r.summary
    assert get.call_count == 2


def test_lastfm_retry_can_recover_after_old_five_second_deadline(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(services.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(services.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    calls = []

    def get(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            clock[0] += 6
            raise requests.Timeout()
        return _response()

    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "k", "username": "dylan"}})
    assert r.status == "pass"
    assert len(calls) == 2
    assert 2 * calls[0]["timeout"] <= 7.5
    assert 2 * calls[1]["timeout"] <= 15 - clock[0]


def test_lastfm_persistent_timeout_has_only_two_attempts_and_hides_key(monkeypatch):
    get = Mock(side_effect=requests.Timeout("https://example/?api_key=synthetic-secret"))
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "synthetic-secret", "username": "x"}})
    assert r.status == "fail" and get.call_count == 2
    assert "synthetic-secret" not in repr(r)
    assert "preflight_timeout_s" in r.fix_hint


@pytest.mark.parametrize("status, attempts", [(403, 1), (503, 2)])
def test_lastfm_persistent_http_failure_still_fails(monkeypatch, status, attempts):
    response = _response(status)
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "k", "username": "x"}})
    assert r.status == "fail" and get.call_count == attempts
    assert f"HTTP {status}" in r.summary
    assert response.__exit__.call_count == attempts


def test_lastfm_invalid_json_hides_response_and_does_not_retry(monkeypatch, caplog):
    response = _response()
    response.json.side_effect = ValueError("body includes synthetic-secret")
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "synthetic-secret", "username": "x"}})
    assert r.status == "fail" and "invalid JSON" in r.summary
    assert "synthetic-secret" not in repr(r) + caplog.text
    get.assert_called_once()


def test_lastfm_does_not_retry_after_deadline(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(services.time, "monotonic", lambda: clock[0])

    def get(*args, **kwargs):
        clock[0] += 16
        raise requests.Timeout()

    get_mock = Mock(side_effect=get)
    monkeypatch.setattr(requests, "get", get_mock)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "k", "username": "x"}})
    assert r.status == "fail"
    get_mock.assert_called_once()


@pytest.mark.parametrize("data", [{}, [], {"user": None}, {"user": {"name": ""}}])
def test_lastfm_invalid_response_does_not_pass_or_retry(monkeypatch, data):
    get = Mock(return_value=_response(data=data))
    monkeypatch.setattr(requests, "get", get)
    r = services.test_connection("lastfm", {"lastfm": {"api_key": "k", "username": "x"}})
    assert r.status == "fail"
    get.assert_called_once()


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf"), "bad", None])
def test_lastfm_invalid_budget_is_actionable_failure(budget):
    r = services.test_connection("lastfm", {"lastfm": {
        "api_key": "k", "username": "x", "preflight_timeout_s": budget,
    }})
    assert r.status == "fail" and "preflight_timeout_s" in r.summary


def test_lastfm_probe_accepts_config_object(monkeypatch):
    class Config:
        def get(self, section, key, default=None):
            return {"api_key": "k", "username": "dylan", "preflight_timeout_s": 10}.get(key, default)

    get = Mock(return_value=_response())
    monkeypatch.setattr(requests, "get", get)
    assert services.test_connection("lastfm", Config()).status == "pass"
    assert get.call_args.kwargs["timeout"] <= 2.5
