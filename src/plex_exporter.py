"""
Plex Playlist Exporter - Creates Plex playlists from generated tracks.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import requests

logger = logging.getLogger(__name__)


class PlexNoMatches(RuntimeError):
    """None of the playlist's tracks could be found in the Plex library."""

    def __init__(self, total: int, unmatched: List[Dict[str, str]]) -> None:
        self.total = total
        self.unmatched = unmatched
        super().__init__(
            f"None of the {total} tracks were found in Plex, so nothing was exported."
            if total else "The playlist has no tracks to export."
        )


@dataclass
class PlexExportResult:
    playlist_key: str
    matched: int
    unmatched: List[Dict[str, str]]
    replaced: bool = False
    warnings: List[str] = field(default_factory=list)


class PlexExporter:
    """Exports playlists to a Plex server using its HTTP API."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        music_section: Optional[str] = None,
        verify_ssl: bool = True,
        timeout: int = 15,
        replace_existing: bool = True,
        path_map: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.music_section = music_section
        self.verify_ssl = verify_ssl
        self.timeout = timeout
        self.replace_existing = replace_existing
        self.path_map = self._normalize_path_map(path_map)

        self.session = requests.Session()
        self._section_key: Optional[str] = None
        self._machine_id: Optional[str] = None
        self._path_cache: Dict[str, Optional[str]] = {}
        self._title_cache: Dict[Tuple[str, str], Optional[str]] = {}
        self._path_index: Optional[Dict[str, str]] = None

    def _normcase_path(self, path: str) -> str:
        return os.path.normcase(os.path.normpath(path))

    def _normalize_path_map(self, path_map: Optional[List[Dict[str, str]]]) -> List[Tuple[str, str]]:
        if not path_map:
            return []
        normalized = []
        for entry in path_map:
            src = entry.get("from")
            dst = entry.get("to")
            if src and dst:
                normalized.append((self._normcase_path(src), dst))
        return normalized

    def _join_mapped_path(self, dst: str, suffix: str) -> str:
        if not suffix:
            return dst
        sep = "\\" if ("\\" in dst and "/" not in dst) else "/"
        dst_clean = dst.rstrip("\\/")
        suffix_clean = suffix.lstrip("\\/")
        suffix_clean = suffix_clean.replace("\\", sep).replace("/", sep)
        return f"{dst_clean}{sep}{suffix_clean}"

    def _apply_path_map(self, path: str) -> str:
        if not self.path_map:
            return path
        norm = self._normcase_path(path)
        for src_norm, dst in self.path_map:
            if norm.startswith(src_norm):
                suffix = norm[len(src_norm):]
                return self._join_mapped_path(dst, suffix)
        return path

    def _normalize_local_path(self, path: str) -> str:
        mapped = self._apply_path_map(path)
        return self._normcase_path(mapped)

    def _normalize_plex_path(self, path: str) -> str:
        return self._normcase_path(path)

    def _paths_match(self, local_path: str, plex_path: str) -> bool:
        return self._normalize_local_path(local_path) == self._normalize_plex_path(plex_path)

    def _build_path_index(self) -> None:
        if self._path_index is not None:
            return
        index: Dict[str, str] = {}
        section_key = self._get_music_section_key()
        start = 0
        page_size = 1000
        total: Optional[int] = None
        while True:
            root = self._request(
                "GET",
                f"/library/sections/{section_key}/all",
                params={
                    "type": 10,
                    "X-Plex-Container-Start": start,
                    "X-Plex-Container-Size": page_size,
                },
            )
            tracks = list(root.findall(".//Track"))
            for track in tracks:
                rating_key = track.get("ratingKey")
                if not rating_key:
                    continue
                for part in track.findall(".//Part"):
                    part_path = part.get("file")
                    if not part_path:
                        continue
                    norm = self._normalize_plex_path(part_path)
                    if norm not in index:
                        index[norm] = rating_key

            if total is None:
                raw_total = root.get("totalSize") or root.get("total") or root.get("size")
                try:
                    total = int(raw_total) if raw_total is not None else None
                except (TypeError, ValueError):
                    total = None

            start += page_size
            if total is not None and start >= total:
                break
            if len(tracks) < page_size:
                break
        self._path_index = index
        logger.info("Plex path index ready (%d tracks)", len(index))

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        allow_empty: bool = False,
    ) -> Optional[ET.Element]:
        url = f"{self.base_url}{path}"
        headers = {"X-Plex-Token": self.token}
        resp = self.session.request(
            method,
            url,
            headers=headers,
            params=params,
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Plex API request failed ({resp.status_code}) for {path}")
        # Handle empty responses (common for DELETE operations)
        if not resp.text or not resp.text.strip():
            if allow_empty:
                return None
            raise RuntimeError(f"Empty response from Plex API for {path}")
        try:
            return ET.fromstring(resp.text)
        except ET.ParseError as exc:
            # Log response content for debugging
            logger.debug("Plex response that failed to parse: %s", resp.text[:500])
            if allow_empty:
                return None
            raise RuntimeError(f"Failed to parse Plex XML response for {path}") from exc

    def _get_machine_id(self) -> str:
        if self._machine_id:
            return self._machine_id
        root = self._request("GET", "/")
        machine_id = root.get("machineIdentifier")
        if not machine_id:
            raise RuntimeError("Plex machineIdentifier not found")
        self._machine_id = machine_id
        return machine_id

    def test_connection(self) -> str:
        """Return the server machineIdentifier — a cheap auth+reachability probe."""
        return self._get_machine_id()

    def _get_music_section_key(self) -> str:
        if self._section_key:
            return self._section_key
        root = self._request("GET", "/library/sections")
        section_key = None
        for directory in root.findall(".//Directory"):
            if directory.get("type") != "artist":
                continue
            title = directory.get("title") or ""
            key = directory.get("key")
            if self.music_section and title.lower() == self.music_section.lower():
                section_key = key
                break
            if not self.music_section and key:
                section_key = key
                break
        if not section_key:
            raise RuntimeError("Plex music library section not found")
        self._section_key = section_key
        return section_key

    def _search_tracks(self, query: str) -> List[ET.Element]:
        section_key = self._get_music_section_key()
        root = self._request(
            "GET",
            f"/library/sections/{section_key}/search",
            params={"type": 10, "query": query},
        )
        return list(root.findall(".//Track"))

    def _track_key_by_path(self, file_path: str) -> Optional[str]:
        normalized = self._normalize_local_path(file_path)
        if normalized in self._path_cache:
            return self._path_cache[normalized]

        try:
            self._build_path_index()
            if self._path_index:
                key = self._path_index.get(normalized)
                if key:
                    self._path_cache[normalized] = key
                    return key
        except Exception:
            logger.warning("Plex path index unavailable; falling back to search")

        query = Path(file_path).stem
        matches = self._search_tracks(query)
        for track in matches:
            for part in track.findall(".//Part"):
                part_path = part.get("file")
                if not part_path:
                    continue
                if self._paths_match(file_path, part_path):
                    key = track.get("ratingKey")
                    self._path_cache[normalized] = key
                    return key

        self._path_cache[normalized] = None
        return None

    def _track_key_by_title(self, artist: str, title: str) -> Optional[str]:
        key = (artist.casefold(), title.casefold())
        if key in self._title_cache:
            return self._title_cache[key]

        query = f"{artist} {title}".strip()
        matches = self._search_tracks(query)
        for track in matches:
            track_title = (track.get("title") or "").casefold()
            track_artist = (track.get("grandparentTitle") or "").casefold()
            if track_title == title.casefold() and track_artist == artist.casefold():
                rating_key = track.get("ratingKey")
                self._title_cache[key] = rating_key
                return rating_key

        self._title_cache[key] = None
        return None

    def _lookup_track_key(self, track: Dict[str, Any]) -> Optional[str]:
        file_path = track.get("file_path")
        if file_path:
            key = self._track_key_by_path(file_path)
            if key:
                return key
        artist = track.get("artist")
        title = track.get("title")
        if artist and title:
            return self._track_key_by_title(artist, title)
        return None

    def _find_playlist_key(self, title: str) -> Optional[str]:
        root = self._request("GET", "/playlists")
        for playlist in root.findall(".//Playlist"):
            if playlist.get("playlistType") not in (None, "audio"):
                continue
            if (playlist.get("title") or "") == title:
                return playlist.get("ratingKey")
        return None

    def _delete_playlist(self, playlist_key: str) -> None:
        self._request("DELETE", f"/playlists/{playlist_key}", allow_empty=True)
        logger.debug("Deleted existing Plex playlist: %s", playlist_key)

    def _confirm_playlist(self, playlist_key: str, rating_keys: List[str]) -> Optional[str]:
        """Re-read a freshly created playlist; return a problem description, or None if it checks out.

        Two tracks can match the same Plex item, and Plex may keep that item once
        or twice, so any count from the distinct items up to every key sent is complete.
        """
        try:
            root = self._request("GET", f"/playlists/{playlist_key}")
        except RuntimeError as exc:
            return f"the new playlist could not be read back ({exc})"
        playlist = root.find(".//Playlist") if root is not None else None
        if playlist is None:
            return "Plex did not return the new playlist when it was read back"
        count = playlist.get("leafCount")
        distinct = len(set(rating_keys))
        if count is not None and count.isdigit() and not distinct <= int(count) <= len(rating_keys):
            expected = f"{distinct}" if distinct == len(rating_keys) else f"{distinct} to {len(rating_keys)}"
            return f"the new playlist holds {count} tracks, but {expected} were expected from the matches"
        return None

    def export(self, title: str, tracks: List[Dict[str, Any]]) -> PlexExportResult:
        """Create the playlist in Plex and report what matched.

        Raises PlexNoMatches when nothing matched (nothing is created or
        deleted). A same-titled playlist is replaced only after the new one has
        been created and read back, so a failed export never loses the old one.
        """
        rating_keys: List[str] = []
        unmatched: List[Dict[str, str]] = []
        for track in tracks:
            key = self._lookup_track_key(track)
            if key:
                rating_keys.append(key)
            else:
                unmatched.append(
                    {"artist": str(track.get("artist") or ""), "title": str(track.get("title") or "")}
                )

        if not rating_keys:
            logger.warning("Skipping Plex export (no tracks matched in Plex library)")
            raise PlexNoMatches(len(tracks), unmatched)
        if unmatched:
            logger.warning("Plex export skipped %d tracks with no match", len(unmatched))

        existing_key = self._find_playlist_key(title) if self.replace_existing else None

        machine_id = self._get_machine_id()
        uri = f"server://{machine_id}/com.plexapp.plugins.library/library/metadata/{','.join(rating_keys)}"
        params = {
            "type": "audio",
            "title": title,
            "smart": 0,
            "uri": uri,
        }
        root = self._request("POST", "/playlists", params=params)
        playlist = root.find(".//Playlist")
        new_key = playlist.get("ratingKey") if playlist is not None else None
        if not new_key:
            raise RuntimeError("Plex did not return a key for the new playlist")

        result = PlexExportResult(playlist_key=str(new_key), matched=len(rating_keys), unmatched=unmatched)
        if existing_key and existing_key != new_key:
            problem = self._confirm_playlist(new_key, rating_keys)
            if problem:
                warning = f"Kept the existing '{title}' playlist: {problem}."
                logger.warning(warning)
                result.warnings.append(warning)
            else:
                logger.info("Replacing existing Plex playlist '%s' (key=%s)", title, existing_key)
                try:
                    self._delete_playlist(existing_key)
                    result.replaced = True
                except RuntimeError as exc:
                    warning = f"The new playlist was created, but the old '{title}' playlist could not be deleted: {exc}"
                    logger.warning(warning)
                    result.warnings.append(warning)
        return result

    def export_playlist(self, title: str, tracks: List[Dict[str, Any]]) -> Optional[str]:
        """Key-only wrapper for callers that just log the outcome (the CLI)."""
        try:
            return self.export(title, tracks).playlist_key
        except PlexNoMatches:
            return None
