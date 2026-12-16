"""
MusicBrainz Genre Fetcher
==========================
Fetches genre data from MusicBrainz for all artists.
MusicBrainz provides high-quality, community-curated genre tags.

A genuine "MusicBrainz has nothing" answer returns an empty list. A failed request
(503, timeout, connection error, bad response) raises :class:`MusicBrainzRequestError`,
so callers can never mistake an outage for "no genres".
"""
import requests
import time
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_S = 30.0
MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 2.0
MAX_RETRY_AFTER_S = 30.0
_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


class MusicBrainzRequestError(RuntimeError):
    """A MusicBrainz request failed; the answer is unknown, not empty.

    ``permanent`` is True when MusicBrainz rejected the request itself (HTTP 400), so
    repeating it can never succeed.
    """

    def __init__(self, message: str, *, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


def lucene_phrase(value: str) -> str:
    """``value`` as a quoted Lucene phrase, with backslashes and quotes escaped."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _user_agent() -> str:
    try:
        from importlib.metadata import version
        v = version("mixarc")
    except Exception:
        v = "dev"
    return f"mixarc/{v} (+https://github.com/vonschwab/mixarc)"


def _retry_after_seconds(response: Any) -> Optional[float]:
    raw = (getattr(response, "headers", None) or {}).get("Retry-After")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None  # absent or an HTTP-date: use the backoff schedule


class MusicBrainzGenreFetcher:
    """Fetches genres from MusicBrainz"""

    def __init__(self):
        """Initialize fetcher"""
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': _user_agent()})

    def get_json(self, url: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """GET ``url`` and return the decoded JSON, retrying transient failures.

        Retries 429/502/503/504, timeouts and connection errors up to ``MAX_ATTEMPTS``,
        sleeping ``Retry-After`` (capped at ``MAX_RETRY_AFTER_S``) or an exponential
        backoff between attempts. Any failure left after that, and any other HTTP error,
        raises :class:`MusicBrainzRequestError`.
        """
        reason = "no attempt made"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            delay: Optional[float] = None
            try:
                response = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
            except (requests.Timeout, requests.ConnectionError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code in _RETRYABLE_STATUSES:
                    reason = f"{response.status_code} from MusicBrainz"
                    delay = _retry_after_seconds(response)
                else:
                    try:
                        response.raise_for_status()
                        return response.json()
                    except (requests.RequestException, ValueError) as exc:
                        raise MusicBrainzRequestError(
                            f"{url}: {exc}", permanent=response.status_code == 400
                        ) from exc
            if attempt < MAX_ATTEMPTS:
                if delay is None:
                    delay = BACKOFF_BASE_S * 2 ** (attempt - 1)
                time.sleep(min(delay, MAX_RETRY_AFTER_S))
        raise MusicBrainzRequestError(f"{url}: {reason} after {MAX_ATTEMPTS} attempts")

    def fetch_musicbrainz_artist_genres(self, artist: str) -> List[str]:
        """
        Fetch artist-level genres from MusicBrainz

        Args:
            artist: Artist name

        Returns:
            List of genre tags (empty when MusicBrainz genuinely has none)

        Raises:
            MusicBrainzRequestError: a request failed, so the answer is unknown
        """
        # Search for artist
        data = self.get_json(
            "https://musicbrainz.org/ws/2/artist/",
            {'query': f'artist:{lucene_phrase(artist)}', 'fmt': 'json', 'limit': 1},
        )
        time.sleep(1.1)  # MusicBrainz rate limit: 1 request per second

        if not data.get('artists'):
            logger.debug(f"MusicBrainz: No results for {artist}")
            return []

        artist_mbid = data['artists'][0]['id']

        # Get artist details including tags
        artist_data = self.get_json(
            f"https://musicbrainz.org/ws/2/artist/{artist_mbid}",
            {'fmt': 'json', 'inc': 'tags+genres'},
        )
        time.sleep(1.1)

        # Extract genres and tags
        genres = []

        # Get genres
        for genre in artist_data.get('genres', []):
            if genre.get('name'):
                genres.append(genre['name'].lower())

        # Get tags (user-submitted)
        for tag in artist_data.get('tags', []):
            if tag.get('name') and tag.get('count', 0) >= 3:  # Only tags with 3+ votes
                tag_name = tag['name'].lower()
                if tag_name not in genres:
                    genres.append(tag_name)

        if genres:
            logger.info(f"MusicBrainz Artist: Found {len(genres)} genres for {artist}")

        return genres[:10]  # Limit to top 10

    def fetch_musicbrainz_release_genres(self, artist: str, album: str) -> List[str]:
        """
        Fetch release (album) level genres from MusicBrainz

        Args:
            artist: Artist name
            album: Album name

        Returns:
            List of genre tags (empty when MusicBrainz genuinely has none)

        Raises:
            MusicBrainzRequestError: a request failed, so the answer is unknown
        """
        # Search for release-group (album)
        data = self.get_json(
            "https://musicbrainz.org/ws/2/release-group/",
            {
                'query': f'artist:{lucene_phrase(artist)} AND releasegroup:{lucene_phrase(album)}',
                'fmt': 'json',
                'limit': 1,
            },
        )
        time.sleep(1.1)

        if not data.get('release-groups'):
            logger.debug(f"MusicBrainz: No release found for {artist} - {album}")
            return []

        release_mbid = data['release-groups'][0]['id']

        # Get release-group details including tags
        release_data = self.get_json(
            f"https://musicbrainz.org/ws/2/release-group/{release_mbid}",
            {'fmt': 'json', 'inc': 'tags+genres'},
        )
        time.sleep(1.1)

        # Extract genres and tags
        genres = []

        # Get genres
        for genre in release_data.get('genres', []):
            if genre.get('name'):
                genres.append(genre['name'].lower())

        # Get tags
        for tag in release_data.get('tags', []):
            if tag.get('name') and tag.get('count', 0) >= 2:  # Lower threshold for albums
                tag_name = tag['name'].lower()
                if tag_name not in genres:
                    genres.append(tag_name)

        if genres:
            logger.info(f"MusicBrainz Release: Found {len(genres)} genres for {artist} - {album}")

        return genres[:10]

    # Legacy method for backward compatibility
    def fetch_musicbrainz_genres(self, artist: str, album: Optional[str] = None) -> List[str]:
        """
        Fetch genres from MusicBrainz (legacy method)

        Args:
            artist: Artist name
            album: Album name (optional)

        Returns:
            List of genre tags
        """
        if album:
            return self.fetch_musicbrainz_release_genres(artist, album)
        return self.fetch_musicbrainz_artist_genres(artist)

    def fetch_all_sources(self, artist: str, album: Optional[str] = None) -> Dict[str, List[str]]:
        """
        Fetch genres from MusicBrainz

        Args:
            artist: Artist name
            album: Album name (optional)

        Returns:
            Dictionary mapping source to genre list
        """
        results = {}

        # Fetch from MusicBrainz
        mb_genres = self.fetch_musicbrainz_genres(artist, album)
        if mb_genres:
            results['musicbrainz'] = mb_genres

        return results

    def get_combined_genres(self, artist: str, album: Optional[str] = None,
                          max_genres: int = 10) -> List[str]:
        """
        Get genres from MusicBrainz

        Args:
            artist: Artist name
            album: Album name (optional)
            max_genres: Maximum number of genres to return

        Returns:
            List of genres from MusicBrainz
        """
        return self.fetch_musicbrainz_genres(artist, album)[:max_genres]


# Example usage
if __name__ == "__main__":
    fetcher = MusicBrainzGenreFetcher()

    # Test with an artist
    test_artist = "Minyo Delivery Service"
    logger.info(f"Fetching genres for: {test_artist}")
    logger.info("=" * 60)

    genres = fetcher.fetch_musicbrainz_genres(test_artist)
    logger.info("MUSICBRAINZ:")
    logger.info(f"  {', '.join(genres)}")
