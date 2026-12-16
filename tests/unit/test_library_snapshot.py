import sqlite3
from unittest.mock import Mock

import pytest

from src.library_snapshot import clear_library_snapshots, get_library_snapshot
from src.local_library_client import LocalLibraryClient


@pytest.fixture(autouse=True)
def reset_snapshots():
    clear_library_snapshots()
    yield
    clear_library_snapshots()


@pytest.fixture
def clients(tmp_path):
    path = tmp_path / "library.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE tracks (
        track_id TEXT, artist TEXT, artist_key TEXT, title TEXT, album TEXT,
        duration_ms INTEGER, file_path TEXT, musicbrainz_id TEXT, is_blacklisted INTEGER
    )""")
    conn.executemany("INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
        ("b", "Beta", "beta", "second", "album", 1000, "b.flac", "", 0),
        ("a", "Alpha", "alpha", "first", "album", 1000, "a.flac", "", 0),
    ])
    conn.commit()
    conn.close()
    objects = []
    for _ in range(2):
        client = LocalLibraryClient.__new__(LocalLibraryClient)
        client.db_path = str(path)
        client.conn = sqlite3.connect(path)
        client.conn.row_factory = sqlite3.Row
        client._load_all_tracks = Mock(wraps=client._load_all_tracks)
        objects.append(client)
    yield objects
    clear_library_snapshots()
    for client in objects:
        client.conn.close()


def test_snapshot_reused_across_clients_and_caller_mutation_isolated(clients):
    a, b = clients
    first = a.get_all_tracks()
    assert [t["rating_key"] for t in first] == ["a", "b"]
    first[0]["artist"] = "caller annotation"
    first.pop()
    assert [t["artist"] for t in b.get_all_tracks()] == ["Alpha", "Beta"]
    a._load_all_tracks.assert_called_once()
    b._load_all_tracks.assert_not_called()


def test_blacklist_and_scan_commits_from_either_client_invalidate(clients):
    a, b = clients
    assert len(a.get_all_tracks()) == 2
    a.conn.execute("UPDATE tracks SET is_blacklisted=1 WHERE track_id='a'")
    a.conn.commit()
    assert [t["rating_key"] for t in b.get_all_tracks()] == ["b"]
    b.conn.execute("UPDATE tracks SET artist='Changed' WHERE track_id='b'")
    b.conn.commit()
    assert a.get_all_tracks()[0]["artist"] == "Changed"
    assert a._load_all_tracks.call_count == 2
    b._load_all_tracks.assert_called_once()


def test_missing_monitor_does_not_create_database(tmp_path):
    path = tmp_path / "absent.db"
    load = Mock(return_value=[])
    assert get_library_snapshot(str(path), load) == []
    assert not path.exists()
    load.assert_called_once()
