"""Complete, fixed-window history pagination; cache checkpoints advance only on success."""
from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Callable

from src.cancellation import independent_operation, raise_if_cancelled

logger = logging.getLogger(__name__)


@dataclass
class HistoryResume:
    start: int
    end: int
    next_page: int
    total_pages: int
    tracks: list[dict]


_pending: OrderedDict[tuple, HistoryResume] = OrderedDict()
_pending_lock = threading.Lock()
_refresh_in_flight: set[tuple] = set()
_refresh_lock = threading.Lock()


def refresh_history_in_background(key: tuple, refresh: Callable[[], None]) -> None:
    """Coalesce refreshes for one cache and user without sharing HTTP sessions."""
    with _refresh_lock:
        if key in _refresh_in_flight:
            return
        _refresh_in_flight.add(key)

    def run() -> None:
        try:
            with independent_operation():
                refresh()
        except Exception:
            logger.debug("Last.FM background history refresh failed", exc_info=True)
        finally:
            with _refresh_lock:
                _refresh_in_flight.discard(key)

    try:
        threading.Thread(target=run, name="lastfm-history", daemon=True).start()
    except RuntimeError:
        with _refresh_lock:
            _refresh_in_flight.discard(key)
        logger.debug("Could not start Last.FM background history refresh", exc_info=True)


def take_history_resume(key):
    with _pending_lock:
        return _pending.pop(key, None)


def keep_history_resume(key, resume):
    # Pending coverage is process-local, never a persistent cache checkpoint.
    # This allows a cold 90-day fetch to make progress over bounded requests.
    with _pending_lock:
        _pending[key] = resume
        _pending.move_to_end(key)
        while len(_pending) > 4:
            _pending.popitem(last=False)


def parse_recent_page(data, parse_track):
    """Return parsed tracks and page count, or None for an incomplete response."""
    try:
        recent = data["recenttracks"]
        pages = int(recent["@attr"].get("totalPages", 1))
        if pages < 0:
            return None
        pages = max(1, pages)
        tracks = recent["track"]
        tracks = tracks if isinstance(tracks, list) else [tracks]
        parsed = []
        for track in tracks:
            if track.get("@attr", {}).get("nowplaying") == "true":
                continue
            item = parse_track(track)
            if item is None or int(item.get("timestamp", 0)) <= 0:
                return None
            parsed.append(item)
        return parsed, pages
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return None


def fetch_recent_window(client, from_timestamp: int, to_timestamp: int, limit: int, resume=None):
    if resume is None:
        first = client._make_request("user.getrecenttracks", {
            "from": from_timestamp, "to": to_timestamp,
            "limit": limit, "page": 1, "extended": 1,
        })
        parsed = parse_recent_page(first, client._parse_track)
        if parsed is None:
            return [], False, None
        tracks, total_pages = parsed
        first_page = 2
    else:
        from_timestamp, to_timestamp = resume.start, resume.end
        tracks, total_pages, first_page = list(resume.tracks), resume.total_pages, resume.next_page
    logger.info("Last.FM history window: from=%d to=%d pages=%d", from_timestamp, to_timestamp, total_pages)
    for page in range(first_page, total_pages + 1):
        raise_if_cancelled()
        if client._history_budget_expired():
            return tracks, False, HistoryResume(from_timestamp, to_timestamp, page, total_pages, tracks)
        page_tracks = client._fetch_page(from_timestamp, limit, page, to_timestamp=to_timestamp)
        # A failed/empty advertised page must not advance the persistent cache.
        if not page_tracks:
            logger.warning("Last.FM history page %d/%d unavailable; preserving previous cache checkpoint", page, total_pages)
            return tracks, False, HistoryResume(from_timestamp, to_timestamp, page, total_pages, tracks)
        else:
            tracks.extend(page_tracks)
    return tracks, True, None


def merge_recent_tracks(tracks, window_start: int, window_end: int):
    unique = {}
    for track in tracks:
        try:
            timestamp = int(track.get("timestamp", 0))
            if not window_start <= timestamp <= window_end:
                continue
            key = tuple((track.get(k) or "").strip().casefold() for k in ("artist", "title", "album")) + (timestamp,)
            unique.setdefault(key, track)
        except (TypeError, ValueError, OverflowError, AttributeError):
            continue
    return sorted(unique.values(), key=lambda t: int(t["timestamp"]), reverse=True)
