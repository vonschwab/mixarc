"""
Last.FM API Client - Fetches listening history and user data
"""
import requests
from typing import List, Dict, Any, Optional
import logging
import math
import time
import sqlite3
import json
from contextvars import ContextVar
from contextlib import closing
from pathlib import Path
from .rate_limiter import RateLimiter
from src.config_loader import resolve_database_path
from src.cancellation import raise_if_cancelled
from src.lastfm_history import (
    fetch_recent_window, keep_history_resume, merge_recent_tracks,
    parse_recent_page, refresh_history_in_background, take_history_resume,
)

logger = logging.getLogger(__name__)
_history_deadline: ContextVar[Optional[float]] = ContextVar("lastfm_history_deadline", default=None)


class LastFMClient:
    """Client for interacting with Last.FM API"""

    BASE_URL = "https://ws.audioscrobbler.com/2.0/"

    def __init__(
        self, api_key: str, username: str, db_path: Optional[str] = None,
        *, history_refresh_budget_s: float = 5.0, history_cache_ttl_s: float = 60.0,
        history_cache_path: Optional[str] = None, defer_history_refresh: bool = False,
    ):
        """
        Initialize Last.FM client

        Args:
            api_key: Last.FM API key
            username: Last.FM username
            db_path: Absolute path to metadata.db (for the recent-tracks cache
                table). Defaults to the resolved repo-root database when the
                caller doesn't have a config-derived path handy.
        """
        self.api_key = api_key
        self.username = username
        self.db_path = db_path or resolve_database_path(None)
        self.history_cache_path = history_cache_path or self.db_path
        self.defer_history_refresh = defer_history_refresh
        self.session = requests.Session()
        self.history_refresh_budget_s = float(history_refresh_budget_s)
        self.history_cache_ttl_s = float(history_cache_ttl_s)

        # Rate limiter for Last.FM API (5 requests per second max per Last.FM ToS)
        self.rate_limiter = RateLimiter(calls_per_second=5.0)

        logger.info(f"Initialized Last.FM client for user: {username}")

    def _history_budget_expired(self) -> bool:
        deadline = _history_deadline.get()
        return deadline is not None and time.monotonic() >= deadline

    def _retry_wait(self, seconds: float) -> bool:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            raise_if_cancelled()
            if self._history_budget_expired():
                return False
            time.sleep(min(0.1, max(0.0, until - time.monotonic())))
        return not self._history_budget_expired()

    def _make_request(self, method: str, params: Dict[str, Any]) -> Optional[Dict]:
        """
        Make a request to Last.FM API with intelligent retry logic

        Args:
            method: API method name
            params: Additional parameters

        Returns:
            JSON response or None on error
        """
        request_params = {
            'method': method,
            'api_key': self.api_key,
            'format': 'json',
            'user': self.username,
            **params
        }

        # Custom retry logic with longer delays for 5xx errors
        max_retries = 5
        initial_delay = 1.0

        for attempt in range(max_retries):
            raise_if_cancelled()
            if self._history_budget_expired():
                return None
            self.rate_limiter.wait()  # Enforce rate limit
            try:
                deadline = _history_deadline.get()
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                timeout = 10 if remaining is None else min(10, max(0.001, remaining / 2))
                response = self.session.get(self.BASE_URL, params=request_params, timeout=timeout)
                raise_if_cancelled()
                if 400 <= response.status_code < 500 and response.status_code != 429:
                    logger.error("Last.FM API returned HTTP %d; not retrying a permanent request error", response.status_code)
                    return None

                # Special handling for 500+ errors
                if response.status_code >= 500:
                    if attempt < max_retries - 1:
                        delay = initial_delay * (2 ** attempt)  # Exponential backoff: 1, 2, 4, 8, 16 seconds
                        logger.warning(
                            f"Last.FM returned {response.status_code} (attempt {attempt + 1}/{max_retries}), "
                            f"retrying in {delay:.1f}s for page {params.get('page', 'N/A')}"
                        )
                        if not self._retry_wait(delay):
                            return None
                        continue
                    else:
                        logger.error(f"Last.FM API returned {response.status_code} after {max_retries} retries (page {params.get('page', 'N/A')})")
                        return None

                response.raise_for_status()
                return response.json()

            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    delay = initial_delay * (2 ** attempt)
                    logger.warning(f"Last.FM request timeout (attempt {attempt + 1}/{max_retries}), retrying in {delay:.1f}s")
                    if not self._retry_wait(delay):
                        return None
                    continue
                else:
                    logger.error(f"Last.FM request timeout after {max_retries} retries")
                    return None

            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    delay = initial_delay * (2 ** attempt)
                    logger.warning("Last.FM API request failed (%s, attempt %d/%d); retrying in %.1fs", type(e).__name__, attempt + 1, max_retries, delay)
                    if not self._retry_wait(delay):
                        return None
                    continue
                else:
                    logger.error("Last.FM API request failed after %d retries (%s)", max_retries, type(e).__name__)
                    return None

        return None

    def _load_cache(self, days: int) -> Optional[List[Dict[str, Any]]]:
        """Prefer the history sidecar, with read-only fallback to the legacy cache."""
        for path in dict.fromkeys((self.history_cache_path, self.db_path)):
            tracks = self._load_cache_from(path, days)
            if tracks is not None:
                return tracks
        return None

    def _load_cache_from(self, path: str, days: int) -> Optional[List[Dict[str, Any]]]:
        try:
            uri = Path(path).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                row = conn.execute(
                    "SELECT fetched_at, days, payload FROM lastfm_cache WHERE username=?",
                    (self.username,),
                ).fetchone()
            if not row:
                return None
            fetched_at, cached_days, payload = row
            age_seconds = time.time() - fetched_at
            if cached_days >= days and age_seconds <= days * 86400:
                tracks = json.loads(payload)
                if not isinstance(tracks, list) or any(
                    not isinstance(t, dict) or int(t.get("timestamp", 0)) <= 0 for t in tracks
                ):
                    return None
                self._cache_fetched_at = int(fetched_at)
                logger.info("Last.FM cache hit (age=%.1f days, cached_days=%d)", age_seconds / 86400, cached_days)
                return tracks
            return None
        except Exception:
            logger.debug("Last.FM history cache unavailable", exc_info=True)
            return None

    def _save_cache(self, days: int, tracks: List[Dict[str, Any]], *, fetched_at: Optional[int] = None) -> None:
        """Persist only a complete history window, retaining the legacy table format."""
        try:
            with closing(sqlite3.connect(self.history_cache_path)) as conn:
                with conn:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS lastfm_cache ("
                        "username TEXT PRIMARY KEY, fetched_at INTEGER, days INTEGER, payload TEXT)"
                    )
                    conn.execute(
                        "REPLACE INTO lastfm_cache (username, fetched_at, days, payload) VALUES (?, ?, ?, ?)",
                        (self.username, int(time.time()) if fetched_at is None else int(fetched_at), days, json.dumps(tracks)),
                    )
        except Exception:
            logger.debug("Failed to save Last.FM cache", exc_info=True)

    def get_recent_tracks(
        self, days: int = 90, limit: int = 200, use_cache: bool = True,
        *, refresh_budget_s: Optional[float] = None, cache_ttl_s: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Read a bounded history window, retaining the checkpoint on partial fetches.

        A fresh cache avoids network I/O. A stale cache gets a bounded refresh;
        zero refresh budget explicitly selects the legacy unlimited policy.
        ``history_status`` records freshness separately from playlist invariants.
        """
        if days <= 0 or not 1 <= limit <= 200:
            raise ValueError("Last.FM history requires days > 0 and limit between 1 and 200")
        refresh_budget_s = self.history_refresh_budget_s if refresh_budget_s is None else float(refresh_budget_s)
        cache_ttl_s = self.history_cache_ttl_s if cache_ttl_s is None else float(cache_ttl_s)
        if not math.isfinite(refresh_budget_s) or not math.isfinite(cache_ttl_s):
            raise ValueError("Last.FM history budget and cache TTL must be finite")
        raise_if_cancelled()
        window_end = int(time.time())
        window_start = window_end - int(days * 86400)
        self._cache_fetched_at = 0
        cached_raw = self._load_cache(days) if use_cache else None
        cached = merge_recent_tracks(cached_raw or [], window_start, window_end)
        fetched_at = self._cache_fetched_at if cached_raw is not None else 0
        if use_cache and fetched_at and 0 <= window_end - fetched_at < max(0, cache_ttl_s):
            self.history_status = {"source": "cache", "complete": True, "stale": False}
            logger.info("Last.FM history: using fresh cache (%d tracks)", len(cached))
            return cached
        if use_cache and cached_raw is not None and self.defer_history_refresh:
            def refresh() -> None:
                client = LastFMClient(
                    self.api_key, self.username, db_path=self.db_path,
                    history_cache_path=self.history_cache_path,
                    history_refresh_budget_s=refresh_budget_s, history_cache_ttl_s=cache_ttl_s,
                )
                with client.session:
                    client.get_recent_tracks(days=days, limit=limit)

            refresh_history_in_background(
                (self.history_cache_path, self.username), refresh
            )
            self.history_status = {"source": "cache_refreshing", "complete": False, "stale": True}
            logger.info("Last.FM history refresh queued; using %d cached tracks", len(cached))
            return cached
        from_timestamp = window_start
        if cached:
            checkpoint = max(int(cached[0]["timestamp"]), fetched_at)
            from_timestamp = max(window_start, min(window_end, checkpoint) - 3600)
        deadline = None if refresh_budget_s <= 0 else time.monotonic() + refresh_budget_s
        resume_key = (str(self.history_cache_path), self.username, days, limit, fetched_at,
                      int(cached[0]["timestamp"]) if cached else 0)
        resume = take_history_resume(resume_key) if use_cache else None
        # A foreground refresh with no cache TTL or budget must cover the current window.
        earliest_resume_end = window_end if cache_ttl_s <= 0 and deadline is None else window_start
        if resume is not None and resume.end < earliest_resume_end:
            resume = None
        coverage_end = resume.end if resume is not None else window_end
        token = _history_deadline.set(deadline)
        try:
            fresh, complete, pending = fetch_recent_window(self, from_timestamp, window_end, limit, resume=resume)
        finally:
            _history_deadline.reset(token)
        if use_cache and pending is not None:
            pending.tracks = [dict(t) for t in pending.tracks]
            keep_history_resume(resume_key, pending)
        merged = merge_recent_tracks(fresh + cached, window_start, window_end)
        self.history_status = {
            "source": "refresh" if complete else ("cache_partial" if cached else "partial"),
            "complete": complete, "stale": not complete or window_end - coverage_end > max(0, cache_ttl_s),
        }
        if complete:
            if use_cache:
                self._save_cache(days, merged, fetched_at=coverage_end)
            logger.info("Last.FM history refresh complete: %d tracks", len(merged))
            if self.history_status["stale"]:
                logger.warning("Last.FM history backfill completed through %d; a later refresh will catch up", coverage_end)
        else:
            logger.warning(
                "Last.FM recency history incomplete or refresh budget exhausted; "
                "using %d available tracks, preserving previous cache checkpoint",
                len(merged),
            )
        return merged

    def _fetch_page(
        self, from_timestamp: int, limit: int, page: int,
        *, to_timestamp: Optional[int] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        params = {"from": from_timestamp, "limit": limit, "page": page, "extended": 1}
        if to_timestamp is not None:
            params["to"] = to_timestamp
        data = self._make_request('user.getrecenttracks', params)
        parsed = parse_recent_page(data, self._parse_track)
        return None if parsed is None else parsed[0]

    def _parse_track(self, track_data: Dict) -> Optional[Dict[str, Any]]:
        """
        Parse track data from Last.FM API response

        Args:
            track_data: Raw track data from API

        Returns:
            Normalized track dictionary
        """
        try:
            # Extract artist name (can be string or dict)
            artist = track_data.get('artist', {})
            if isinstance(artist, dict):
                artist_name = artist.get('#text', artist.get('name', 'Unknown'))
            else:
                artist_name = str(artist)

            # Extract album name
            album = track_data.get('album', {})
            if isinstance(album, dict):
                album_name = album.get('#text', '')
            else:
                album_name = str(album) if album else ''

            # Get timestamp
            date_info = track_data.get('date', {})
            if isinstance(date_info, dict):
                timestamp = int(date_info.get('uts', 0))
            else:
                timestamp = 0

            return {
                'artist': artist_name.strip(),
                'title': track_data.get('name', '').strip(),
                'album': album_name.strip(),
                'timestamp': timestamp,
                'mbid': track_data.get('mbid', ''),  # MusicBrainz ID
                'url': track_data.get('url', '')
            }
        except Exception as e:
            logger.warning(f"Failed to parse track: {e}")
            return None

    def get_top_tracks(self, period: str = '3month', limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get user's top tracks for a time period

        Args:
            period: Time period (overall, 7day, 1month, 3month, 6month, 12month)
            limit: Number of tracks to return

        Returns:
            List of top tracks with play counts
        """
        logger.info(f"Fetching top {limit} tracks for period: {period}")

        data = self._make_request('user.gettoptracks', {
            'period': period,
            'limit': limit
        })

        if not data or 'toptracks' not in data:
            logger.warning("No top tracks data returned")
            return []

        tracks = data['toptracks'].get('track', [])
        if not isinstance(tracks, list):
            tracks = [tracks]

        top_tracks = []
        for track in tracks:
            artist = track.get('artist', {})
            artist_name = artist.get('name', 'Unknown') if isinstance(artist, dict) else str(artist)

            top_tracks.append({
                'artist': artist_name.strip(),
                'title': track.get('name', '').strip(),
                'play_count': int(track.get('playcount', 0)),
                'mbid': track.get('mbid', ''),
                'url': track.get('url', '')
            })

        logger.info(f"Retrieved {len(top_tracks)} top tracks")
        return top_tracks

    def get_top_artists(self, period: str = '3month', limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get user's top artists for a time period

        Args:
            period: Time period (overall, 7day, 1month, 3month, 6month, 12month)
            limit: Number of artists to return

        Returns:
            List of top artists with play counts
        """
        logger.info(f"Fetching top {limit} artists for period: {period}")

        data = self._make_request('user.gettopartists', {
            'period': period,
            'limit': limit
        })

        if not data or 'topartists' not in data:
            logger.warning("No top artists data returned")
            return []

        artists = data['topartists'].get('artist', [])
        if not isinstance(artists, list):
            artists = [artists]

        top_artists = []
        for artist in artists:
            top_artists.append({
                'name': artist.get('name', '').strip(),
                'play_count': int(artist.get('playcount', 0)),
                'mbid': artist.get('mbid', ''),
                'url': artist.get('url', '')
            })

        logger.info(f"Retrieved {len(top_artists)} top artists")
        return top_artists

    def get_user_info(self) -> Optional[Dict[str, Any]]:
        """
        Get user profile information

        Returns:
            User info dictionary or None
        """
        logger.info(f"Fetching user info for: {self.username}")

        data = self._make_request('user.getinfo', {})

        if not data or 'user' not in data:
            logger.warning("No user info returned")
            return None

        user = data['user']
        return {
            'username': user.get('name', ''),
            'real_name': user.get('realname', ''),
            'play_count': int(user.get('playcount', 0)),
            'registered': int(user.get('registered', {}).get('unixtime', 0)),
            'url': user.get('url', '')
        }

    def get_artist_tags(self, artist_name: str) -> List[str]:
        """
        Get genre tags for an artist

        Args:
            artist_name: Name of the artist

        Returns:
            List of genre/tag strings (e.g., ["indie rock", "post-punk"])
        """
        data = self._make_request('artist.gettoptags', {
            'artist': artist_name,
            'autocorrect': 1
        })

        if not data or 'toptags' not in data:
            return []

        tags = data['toptags'].get('tag', [])
        if not isinstance(tags, list):
            tags = [tags]

        # Extract tag names, filter out non-genre tags
        genre_tags = []
        excluded = {'seen live', 'favorite', 'favorites', 'favourites', 'albums i own',
                   'love', 'loved', 'beautiful', 'awesome', 'great', 'amazing'}

        for tag in tags[:10]:  # Top 10 tags
            tag_name = tag.get('name', '').lower().strip()
            if tag_name and tag_name not in excluded and len(tag_name) > 2:
                genre_tags.append(tag_name)

        return genre_tags[:5]  # Return top 5 genre tags

    def get_track_tags(self, artist_name: str, track_name: str) -> List[str]:
        """
        Get genre tags for a specific track

        Args:
            artist_name: Name of the artist
            track_name: Name of the track

        Returns:
            List of genre/tag strings
        """
        data = self._make_request('track.gettoptags', {
            'artist': artist_name,
            'track': track_name,
            'autocorrect': 1
        })

        if not data or 'toptags' not in data:
            return []

        tags = data['toptags'].get('tag', [])
        if not isinstance(tags, list):
            tags = [tags]

        # Extract tag names, filter out non-genre tags
        genre_tags = []
        excluded = {'seen live', 'favorite', 'favorites', 'favourites', 'albums i own',
                   'love', 'loved', 'beautiful', 'awesome', 'great', 'amazing'}

        for tag in tags[:10]:  # Top 10 tags
            tag_name = tag.get('name', '').lower().strip()
            if tag_name and tag_name not in excluded and len(tag_name) > 2:
                genre_tags.append(tag_name)

        return genre_tags[:5]  # Return top 5 genre tags

    def get_album_tags(self, artist_name: str, album_name: str) -> List[str]:
        """
        Get genre tags for an album

        Args:
            artist_name: Name of the artist
            album_name: Name of the album

        Returns:
            List of genre/tag strings
        """
        data = self._make_request('album.gettoptags', {
            'artist': artist_name,
            'album': album_name,
            'autocorrect': 1
        })

        if not data or 'toptags' not in data:
            return []

        tags = data['toptags'].get('tag', [])
        if not isinstance(tags, list):
            tags = [tags]

        # Extract tag names, filter out non-genre tags
        genre_tags = []
        excluded = {'seen live', 'favorite', 'favorites', 'favourites', 'albums i own',
                   'love', 'loved', 'beautiful', 'awesome', 'great', 'amazing'}

        for tag in tags[:10]:  # Top 10 tags
            tag_name = tag.get('name', '').lower().strip()
            if tag_name and tag_name not in excluded and len(tag_name) > 2:
                genre_tags.append(tag_name)

        return genre_tags[:5]  # Return top 5 genre tags

    def get_similar_tags(self, tag_name: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get similar genres/tags to a given tag

        Args:
            tag_name: Name of the genre/tag
            limit: Number of similar tags to return

        Returns:
            List of similar tag dictionaries with name and similarity score
        """
        data = self._make_request('tag.getsimilar', {
            'tag': tag_name,
            'limit': limit
        })

        if not data or 'similartags' not in data:
            return []

        tags = data['similartags'].get('tag', [])
        if not isinstance(tags, list):
            tags = [tags]

        similar_tags = []
        for tag in tags:
            # Last.FM doesn't provide explicit similarity scores in this endpoint
            # But tags are returned in order of similarity
            similar_tags.append({
                'name': tag.get('name', '').lower().strip(),
                'url': tag.get('url', '')
            })

        return similar_tags

    def get_similar_artists(self, artist_name: str, limit: int = 30) -> List[Dict[str, Any]]:
        """
        Get similar artists to a given artist

        Args:
            artist_name: Name of the artist
            limit: Number of similar artists to return

        Returns:
            List of similar artist dictionaries with name and match score
        """
        data = self._make_request('artist.getsimilar', {
            'artist': artist_name,
            'limit': limit
        })

        if not data or 'similarartists' not in data:
            return []

        artists = data['similarartists'].get('artist', [])
        if not isinstance(artists, list):
            artists = [artists]

        similar_artists = []
        for artist in artists:
            similar_artists.append({
                'name': artist.get('name', '').strip(),
                'match': float(artist.get('match', 0.0)),  # Similarity score from Last.FM
                'mbid': artist.get('mbid', '')
            })

        return similar_artists

    def get_artist_top_tracks(self, artist_name: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Fetch an artist's most-popular tracks (artist.gettoptracks), ranked.

        Returns a list of {name, playcount, listeners, mbid, rank}; rank is the
        contiguous 0-based position in the returned list (0 = most popular),
        not the index in the raw API response. [] on missing/empty response.
        """
        data = self._make_request('artist.gettoptracks', {
            'artist': artist_name,
            'limit': limit,
            'autocorrect': 1,
        })
        if not data or 'toptracks' not in data:
            return []
        tracks = data['toptracks'].get('track', [])
        if not isinstance(tracks, list):
            tracks = [tracks]
        out: List[Dict[str, Any]] = []
        for t in tracks:
            name = str(t.get('name', '')).strip()
            if not name:
                continue
            out.append({
                'name': name,
                'playcount': int(t.get('playcount', 0) or 0),
                'listeners': int(t.get('listeners', 0) or 0),
                'mbid': str(t.get('mbid', '') or ''),
                'rank': len(out),
            })
        return out


# Example usage
if __name__ == "__main__":
    logger.info("Last.FM Client module loaded")
