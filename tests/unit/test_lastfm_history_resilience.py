import logging
from unittest.mock import Mock

import pytest
import requests

from src.cancellation import OperationCancelled, set_cancellation_hook
from src.lastfm_client import LastFMClient


NOW = 2_000_000_000


def _track(timestamp, title="song"):
    return {"artist": "Artist", "title": title, "album": "", "timestamp": timestamp}


def _page(tracks, pages=1):
    return {"recenttracks": {"@attr": {"totalPages": str(pages)}, "track": [
        {"artist": t["artist"], "name": t["title"], "album": "", "date": {"uts": str(t["timestamp"])}}
        for t in tracks
    ]}}


@pytest.fixture
def client(monkeypatch, tmp_path):
    c = LastFMClient("synthetic-secret", "audit", db_path=str(tmp_path / "unused.db"))
    monkeypatch.setattr("src.lastfm_client.time.time", lambda: NOW)
    c._load_cache = Mock(return_value=[_track(NOW - 7 * 86400, "old")])
    c._save_cache = Mock()
    c._make_request = Mock()
    return c


def test_partial_page_does_not_advance_checkpoint_and_next_refresh_retries(client):
    client._make_request.side_effect = [
        _page([_track(NOW, "newest")], 3), None,
    ]
    first = client.get_recent_tracks()
    assert len(first) == 2
    client._save_cache.assert_not_called()
    assert client.history_status["stale"] is True
    first_from = client._make_request.call_args_list[0].args[1]["from"]
    assert all(call.args[1]["to"] == NOW for call in client._make_request.call_args_list)
    client._make_request.reset_mock(side_effect=True)
    client._make_request.side_effect = [
        _page([_track(NOW - 7200, "recovered")]), _page([_track(NOW - 14400, "tail")]),
    ]
    second = client.get_recent_tracks()
    assert client._make_request.call_args.args[1]["from"] == first_from
    assert any(t["title"] == "recovered" for t in second)
    client._save_cache.assert_called_once()


def test_cold_history_backfill_resumes_across_clients_without_skipping_window(client, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("src.lastfm_client.time.monotonic", lambda: clock[0])
    client._load_cache.return_value = None

    def fetch(method, params):
        clock[0] += .2
        return _page([_track(NOW - params["page"] * 100)], pages=3)

    client._make_request.side_effect = fetch
    first = client.get_recent_tracks(refresh_budget_s=.3)
    assert len(first) == 2
    client._save_cache.assert_not_called()
    second_client = LastFMClient("synthetic-secret", "audit", db_path=client.db_path)
    second_client._load_cache = Mock(return_value=None)
    second_client._save_cache = Mock()
    second_client._make_request = Mock(side_effect=fetch)
    monkeypatch.setattr("src.lastfm_client.time.time", lambda: NOW + 7200)
    completed = second_client.get_recent_tracks(refresh_budget_s=.3)
    assert len(completed) == 3
    assert second_client._make_request.call_args.args[1]["page"] == 3
    assert second_client._make_request.call_args.args[1]["to"] == NOW
    assert second_client._save_cache.call_args.kwargs["fetched_at"] == NOW
    assert second_client.history_status["complete"]
    assert second_client.history_status["stale"]  # completed original window, still needs catch-up


def test_foreground_refresh_with_zero_ttl_and_no_budget_rechecks_current_window(client, monkeypatch):
    client.history_cache_ttl_s = 0
    client.history_refresh_budget_s = 0
    cached_track = _track(NOW - 10, "cached")

    def load_recent_cache(days):
        client._cache_fetched_at = NOW - 1
        return [cached_track]

    newest_track = _track(NOW + 1, "newest")
    client._load_cache.side_effect = load_recent_cache
    client._make_request.side_effect = [_page([_track(NOW)], 2), None, _page([newest_track])]

    client.get_recent_tracks()
    client._save_cache.assert_not_called()

    monkeypatch.setattr("src.lastfm_client.time.time", lambda: NOW + 1)
    result = client.get_recent_tracks()

    requests_made = [
        (call.args[0], call.args[1]["page"], call.args[1]["to"])
        for call in client._make_request.call_args_list
    ]
    assert requests_made == [
        ("user.getrecenttracks", 1, NOW),
        ("user.getrecenttracks", 2, NOW),
        ("user.getrecenttracks", 1, NOW + 1),
    ]
    assert [track["title"] for track in result] == [newest_track["title"], cached_track["title"]]
    assert client.history_status == {"source": "refresh", "complete": True, "stale": False}


def test_fresh_empty_cache_does_not_fetch_but_inadequate_cache_does(client):
    def fresh(days):
        client._cache_fetched_at = NOW - 1
        return []
    client._load_cache.side_effect = fresh
    assert client.get_recent_tracks() == []
    client._make_request.assert_not_called()
    def inadequate(days):
        client._cache_fetched_at = NOW - 1
        return None
    client._load_cache.side_effect = inadequate
    client._make_request.return_value = _page([])
    client.get_recent_tracks()
    client._make_request.assert_called_once()


@pytest.mark.parametrize("response", [None, {}, {"recenttracks": {"@attr": {"totalPages": "bad"}}},
                                      {"recenttracks": {"@attr": {"totalPages": "-1"}, "track": []}},
                                      {"recenttracks": {}},
                                      {"recenttracks": {"track": [{"name": "undated"}]}}])
def test_bad_response_preserves_cache(client, response):
    client._make_request.return_value = response
    assert client.get_recent_tracks() == [_track(NOW - 7 * 86400, "old")]
    client._save_cache.assert_not_called()
    assert not client.history_status["complete"]


def test_partial_full_fetch_is_not_cached(client):
    client._load_cache.return_value = None
    client._make_request.side_effect = [_page([_track(NOW)], 2), None]
    assert client.get_recent_tracks()
    client._save_cache.assert_not_called()


def test_success_prunes_old_cache_and_deduplicates(client):
    client._load_cache.return_value = [_track(NOW - 100 * 86400), _track(NOW - 3600)]
    client._make_request.return_value = _page([_track(NOW - 3600)])
    result = client.get_recent_tracks()
    assert len(result) == 1
    assert result[0]["timestamp"] == NOW - 3600
    assert client._save_cache.call_args.args[1] == result


def test_http_failures_are_bounded_and_do_not_log_secret_urls(monkeypatch, tmp_path, caplog):
    c = LastFMClient("synthetic-secret", "audit", db_path=str(tmp_path / "unused.db"))
    c._load_cache = Mock(return_value=[_track(NOW - 3600)])
    c._save_cache = Mock()
    clock = [0.0]
    monkeypatch.setattr("src.lastfm_client.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("src.lastfm_client.time.time", lambda: NOW)
    monkeypatch.setattr("src.lastfm_client.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    c.rate_limiter.wait = Mock()
    c.session.get = Mock(side_effect=requests.ConnectionError("https://example/?api_key=synthetic-secret"))
    with caplog.at_level(logging.WARNING):
        assert c.get_recent_tracks(refresh_budget_s=.3) == [_track(NOW - 3600)]
    assert clock[0] < .5
    assert c.session.get.call_count == 1
    assert c.session.get.call_args.args[0].startswith("https://")
    assert c.session.get.call_args.kwargs["timeout"] <= .15
    assert "synthetic-secret" not in caplog.text
    assert c.history_status["stale"]


def test_history_fetch_honors_cancellation(client):
    set_cancellation_hook(lambda: True)
    try:
        with pytest.raises(OperationCancelled):
            client.get_recent_tracks()
        client._make_request.assert_not_called()
    finally:
        set_cancellation_hook(None)


def test_legacy_cache_round_trip_and_missing_read_is_noncreating(monkeypatch, tmp_path):
    monkeypatch.setattr("src.lastfm_client.time.time", lambda: NOW)
    path = tmp_path / "cache.db"
    c = LastFMClient("synthetic-secret", "audit", db_path=str(path))
    assert c._load_cache(90) is None
    assert not path.exists()
    records = [_track(NOW - 60)]
    c._save_cache(90, records, fetched_at=NOW)
    assert c._load_cache(90) == records
    c._make_request = Mock(side_effect=AssertionError("fresh cache must not contact network"))
    assert c.get_recent_tracks() == records
    assert c._load_cache(180) is None


def test_browser_history_returns_legacy_cache_and_refreshes_only_the_sidecar(monkeypatch, tmp_path):
    monkeypatch.setattr("src.lastfm_client.time.time", lambda: NOW)
    metadata = str(tmp_path / "metadata.fixture.db")
    history = tmp_path / "lastfm_history.db"
    old = _track(NOW - 3600, "older")
    fresh = _track(NOW, "new")
    legacy = LastFMClient("synthetic-secret", "audit", db_path=metadata)
    legacy._save_cache(90, [old], fetched_at=NOW - 3600)
    client = LastFMClient(
        "synthetic-secret", "audit", db_path=metadata,
        history_cache_path=str(history), defer_history_refresh=True,
    )
    schedule = Mock()
    monkeypatch.setattr("src.lastfm_client.refresh_history_in_background", schedule)
    request = Mock(return_value=_page([fresh]))
    monkeypatch.setattr(LastFMClient, "_make_request", request)

    assert client.get_recent_tracks() == [old]
    request.assert_not_called()
    assert client.history_status["stale"]
    assert not history.exists()
    schedule.call_args.args[1]()

    assert [track["title"] for track in client.get_recent_tracks()] == [fresh["title"], old["title"]]
    assert not client.history_status["stale"]
    assert legacy._load_cache(90) == [old]
    request.assert_called_once()
