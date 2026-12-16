"""PlexExporter against an in-memory fake Plex session (no network)."""
from __future__ import annotations

from urllib.parse import urlparse

import pytest

from src.plex_exporter import PlexExporter, PlexNoMatches


class _Resp:
    def __init__(self, status: int = 200, text: str = ""):
        self.status_code = status
        self.text = text


class FakePlex:
    """Just enough of the Plex HTTP API: library index, playlists, create, delete."""

    def __init__(self, files: dict[str, str], playlists: list[tuple[str, str, str]] | None = None):
        self.files = files  # file path -> ratingKey
        self.playlists = {k: {"title": t, "type": ptype} for k, t, ptype in (playlists or [])}
        self.calls: list[tuple[str, str]] = []
        self.fail_create = False
        self.fail_delete = False
        self.created_leaf_count: int | None = None  # override the stored leafCount
        self._next = 900

    def request(self, method, url, headers=None, params=None, timeout=None, verify=None):
        path = urlparse(url).path
        self.calls.append((method, path))
        if method == "GET" and path == "/":
            return _Resp(text='<MediaContainer machineIdentifier="m1"/>')
        if method == "GET" and path == "/library/sections":
            return _Resp(text='<MediaContainer><Directory type="artist" key="1" title="Music"/></MediaContainer>')
        if method == "GET" and path == "/library/sections/1/all":
            tracks = "".join(
                f'<Track ratingKey="{k}"><Media><Part file="{f}"/></Media></Track>' for f, k in self.files.items()
            )
            return _Resp(text=f'<MediaContainer totalSize="{len(self.files)}">{tracks}</MediaContainer>')
        if method == "GET" and path == "/library/sections/1/search":
            return _Resp(text="<MediaContainer/>")
        if method == "GET" and path == "/playlists":
            items = "".join(
                f'<Playlist ratingKey="{k}" title="{v["title"]}" playlistType="{v["type"]}"/>'
                for k, v in self.playlists.items()
            )
            return _Resp(text=f"<MediaContainer>{items}</MediaContainer>")
        if method == "GET" and path.startswith("/playlists/"):
            key = path.rsplit("/", 1)[1]
            if key not in self.playlists:
                return _Resp(404)
            leaf = self.playlists[key].get("leaf", 0)
            return _Resp(text=f'<MediaContainer><Playlist ratingKey="{key}" leafCount="{leaf}"/></MediaContainer>')
        if method == "POST" and path == "/playlists":
            if self.fail_create:
                return _Resp(500)
            self._next += 1
            key = str(self._next)
            leaf = len(params["uri"].rsplit("/", 1)[1].split(","))
            self.playlists[key] = {
                "title": params["title"], "type": "audio",
                "leaf": self.created_leaf_count if self.created_leaf_count is not None else leaf,
            }
            return _Resp(text=f'<MediaContainer><Playlist ratingKey="{key}" title="{params["title"]}"/></MediaContainer>')
        if method == "DELETE" and path.startswith("/playlists/"):
            if self.fail_delete:
                return _Resp(500)
            self.playlists.pop(path.rsplit("/", 1)[1], None)
            return _Resp(text="")
        raise AssertionError(f"unexpected Plex call {method} {path}")


def _exporter(fake: FakePlex) -> PlexExporter:
    exporter = PlexExporter("http://plex.test:32400", "fixture-token")
    exporter.session = fake
    return exporter


TRACKS = [
    {"file_path": "/m/a.flac", "artist": "A", "title": "One"},
    {"file_path": "/m/b.flac", "artist": "B", "title": "Two"},
    {"file_path": "/m/c.flac", "artist": "C", "title": "Three"},
]


def test_partial_match_reports_counts_and_unmatched_titles():
    fake = FakePlex({"/m/a.flac": "11", "/m/c.flac": "13"})
    result = _exporter(fake).export("Mix", TRACKS)
    assert result.matched == 2
    assert result.unmatched == [{"artist": "B", "title": "Two"}]
    assert result.playlist_key in fake.playlists
    assert result.replaced is False


def test_new_playlist_is_created_before_the_old_one_is_deleted():
    fake = FakePlex({"/m/a.flac": "11"}, playlists=[("5", "Mix", "audio")])
    result = _exporter(fake).export("Mix", TRACKS[:1])
    writes = [call for call in fake.calls if call[0] in ("POST", "DELETE")]
    assert writes == [("POST", "/playlists"), ("DELETE", "/playlists/5")]
    assert result.replaced is True
    assert set(fake.playlists) == {result.playlist_key}


def test_failed_create_keeps_the_existing_playlist():
    fake = FakePlex({"/m/a.flac": "11"}, playlists=[("5", "Mix", "audio")])
    fake.fail_create = True
    with pytest.raises(RuntimeError):
        _exporter(fake).export("Mix", TRACKS[:1])
    assert "5" in fake.playlists
    assert not [call for call in fake.calls if call[0] == "DELETE"]


def test_unconfirmed_new_playlist_keeps_the_old_one_and_warns():
    fake = FakePlex({"/m/a.flac": "11", "/m/c.flac": "13"}, playlists=[("5", "Mix", "audio")])
    fake.created_leaf_count = 1
    result = _exporter(fake).export("Mix", [TRACKS[0], TRACKS[2]])
    assert result.replaced is False
    assert "5" in fake.playlists and result.playlist_key in fake.playlists
    assert result.warnings and "Kept the existing 'Mix' playlist" in result.warnings[0]
    assert not [call for call in fake.calls if call[0] == "DELETE"]


_TWO_FILES_ONE_ITEM = {"/m/a.flac": "11", "/m/b.flac": "11", "/m/c.flac": "13"}


@pytest.mark.parametrize("plex_leaf_count", [3, 2])  # Plex keeps the repeat, or folds it into one item
def test_two_tracks_matching_one_plex_item_still_replace_the_old_playlist(plex_leaf_count):
    fake = FakePlex(_TWO_FILES_ONE_ITEM, playlists=[("5", "Mix", "audio")])
    fake.created_leaf_count = plex_leaf_count
    result = _exporter(fake).export("Mix", TRACKS)
    assert result.matched == 3
    assert result.replaced is True and not result.warnings
    assert set(fake.playlists) == {result.playlist_key}


def test_a_playlist_missing_a_distinct_item_is_still_caught_when_tracks_repeat():
    fake = FakePlex(_TWO_FILES_ONE_ITEM, playlists=[("5", "Mix", "audio")])
    fake.created_leaf_count = 1  # 2 distinct Plex items were sent
    result = _exporter(fake).export("Mix", TRACKS)
    assert result.replaced is False
    assert "5" in fake.playlists and result.playlist_key in fake.playlists
    assert "Kept the existing 'Mix' playlist" in result.warnings[0]


def test_failed_delete_of_the_old_playlist_is_a_warning_not_a_failure():
    fake = FakePlex({"/m/a.flac": "11"}, playlists=[("5", "Mix", "audio")])
    fake.fail_delete = True
    result = _exporter(fake).export("Mix", TRACKS[:1])
    assert result.replaced is False
    assert any("could not be deleted" in w for w in result.warnings)


def test_a_same_titled_video_playlist_is_never_replaced():
    fake = FakePlex({"/m/a.flac": "11"}, playlists=[("5", "Mix", "video")])
    result = _exporter(fake).export("Mix", TRACKS[:1])
    assert result.replaced is False
    assert "5" in fake.playlists


def test_nothing_matched_raises_and_changes_nothing():
    fake = FakePlex({}, playlists=[("5", "Mix", "audio")])
    with pytest.raises(PlexNoMatches) as caught:
        _exporter(fake).export("Mix", TRACKS)
    assert len(caught.value.unmatched) == 3
    assert "None of the 3 tracks" in str(caught.value)
    assert not [call for call in fake.calls if call[0] in ("POST", "DELETE")]
    assert "5" in fake.playlists


def test_cli_wrapper_returns_the_key_or_none():
    fake = FakePlex({"/m/a.flac": "11"})
    exporter = _exporter(fake)
    assert exporter.export_playlist("Mix", TRACKS[:1]) in fake.playlists
    assert _exporter(FakePlex({})).export_playlist("Mix", TRACKS) is None
