"""Test configuration and fixtures."""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

# Add repo root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.artifacts import load_artifact_bundle


def pytest_addoption(parser):
    parser.addoption(
        "--generate-golden",
        action="store_true",
        default=False,
        help="Generate golden reference files before comparing against them",
    )


@pytest.fixture(autouse=True)
def _reset_sonic_variant_override():
    """Keep the process-wide ``artifacts.sonic_variant_override`` global from leaking
    across tests. Any test that loads the live ``config.yaml`` (via the worker /
    gui_fidelity chain) sets it to the configured variant (e.g. ``muq``) as a side
    effect; without this reset a later test that builds a muq-less synthetic artifact
    inherits it and the loader raises. Reset to None around every test."""
    from src.features.artifacts import set_sonic_variant_override

    set_sonic_variant_override(None)
    yield
    set_sonic_variant_override(None)


@pytest.fixture(autouse=True)
def _isolate_mixarc_home(request, tmp_path_factory, monkeypatch):
    """Point MixArc's home at a scratch directory for every test.

    ``resolve_home()`` falls back to the repo checkout, so a bare ``create_app()``
    would open the live ``data/radio_history.db`` and write episodes under
    ``exports/radio``. With ``MIXARC_HOME`` set, anything that resolves its paths
    through MixArc's home lands in a throwaway directory instead. The scratch home
    looks configured (a config.yaml, a music folder, a one-track library database)
    so the app starts its worker, exactly as it would for a real install.

    A test that must read the real checkout opts out with
    ``@pytest.mark.live_mixarc_home``; a test that passes its own config path is
    unaffected.
    """
    if request.node.get_closest_marker("live_mixarc_home"):
        yield
        return
    home = tmp_path_factory.mktemp("mixarc_home")
    (home / "music").mkdir()
    (home / "data").mkdir()
    (home / "config.yaml").write_text(
        "library:\n"
        f"  music_directory: {(home / 'music').as_posix()}\n"
        f"  database_path: {(home / 'data' / 'metadata.db').as_posix()}\n",
        encoding="utf-8",
    )
    con = sqlite3.connect(home / "data" / "metadata.db")
    con.execute("CREATE TABLE tracks (track_id TEXT PRIMARY KEY, artist TEXT, title TEXT, album TEXT)")
    con.execute("INSERT INTO tracks VALUES ('t0', 'Scratch Artist', 'Scratch Title', 'Scratch Album')")
    con.commit()
    con.close()
    monkeypatch.setenv("MIXARC_HOME", str(home))
    yield


@pytest.fixture(autouse=True)
def _testclient_loopback_host(monkeypatch):
    """Give Starlette's TestClient an allowed Host (``localhost``) instead of its
    ``testserver`` default, which the app's loopback guard refuses. A test that
    names its own ``base_url`` or ``Host`` header is unaffected."""
    from urllib.parse import urlparse

    from starlette.testclient import TestClient

    init = TestClient.__init__
    websocket_connect = TestClient.websocket_connect

    def patched_init(self, app, base_url="http://localhost", *args, **kwargs):
        init(self, app, base_url, *args, **kwargs)

    def patched_websocket_connect(self, url, subprotocols=None, **kwargs):
        headers = dict(kwargs.pop("headers", None) or {})
        if not any(name.lower() == "host" for name in headers):
            headers["host"] = urlparse(str(self.base_url)).netloc
        return websocket_connect(self, url, subprotocols, headers=headers, **kwargs)

    monkeypatch.setattr(TestClient, "__init__", patched_init)
    monkeypatch.setattr(TestClient, "websocket_connect", patched_websocket_connect)


@pytest.fixture(autouse=True)
def _reset_artist_link_map(tmp_path, monkeypatch):
    """Isolate every test from the real ``data/artist_aliases.yaml`` (which the user
    can populate via the GUI) and from a leaked test override / cached map.

    Point the on-disk default at a non-existent path so ``get_active_map`` resolves to
    the empty map unless a test explicitly sets one via ``set_artist_link_map_for_testing``.
    Without this, once the real file has groups, any test that reaches the loader picks
    them up and becomes non-deterministic. Also clear the lru-cached load around each
    test so a prior test's on-disk map can't leak."""
    import src.playlist.artist_aliases as aa

    monkeypatch.setattr(aa, "_DEFAULT_ALIAS_PATH", tmp_path / "no_artist_aliases.yaml")
    aa.set_artist_link_map_for_testing(None)
    aa.clear_cache()
    yield
    aa.set_artist_link_map_for_testing(None)
    aa.clear_cache()


@pytest.fixture(autouse=True)
def _isolate_replacement_memory_store(tmp_path):
    """Never let a test read the listener's real ``saved_playlists.db``.

    Replacement memory leans generations away from tracks the listener replaced by hand; the
    store it reads lives beside the metadata DB. Point it at a file that does not exist
    (0 rows, the normal first-run state) unless a test sets its own fixture store with
    ``set_store_path_for_testing``. This also keeps the golden / determinism tests
    independent of whatever the listener has replaced."""
    import src.playlist.replacement_memory as rm

    rm.set_store_path_for_testing(tmp_path / "no_saved_playlists.db")
    yield
    rm.set_store_path_for_testing(None)


def _build_artifact(tmp_path, seed: int = 0, include_segments: bool = True):
    """Build a synthetic artifact for testing."""
    rng = np.random.default_rng(seed)
    N = 50
    G = 18
    track_ids = np.array([f"t{i}" for i in range(N)])
    artist_keys = np.array([f"a{i % 10}" for i in range(N)])
    track_artists = np.array([f"Artist {i % 10}" for i in range(N)])
    track_titles = np.array([f"Song {i}" for i in range(N)])
    X_sonic = rng.normal(size=(N, 12))
    X_sonic_start = X_sonic + rng.normal(scale=0.05, size=X_sonic.shape) if include_segments else None
    X_sonic_mid = X_sonic + rng.normal(scale=0.05, size=X_sonic.shape) if include_segments else None
    X_sonic_end = X_sonic + rng.normal(scale=0.05, size=X_sonic.shape) if include_segments else None
    X_genre_raw = rng.random(size=(N, G))
    X_genre_raw[X_genre_raw < 0.7] = 0.0  # sparse-ish
    X_genre_smoothed = X_genre_raw + rng.normal(scale=0.02, size=X_genre_raw.shape)
    genre_vocab = np.array([f"genre_{i}" for i in range(G)])

    path = tmp_path / "artifact.npz"
    np.savez(
        path,
        track_ids=track_ids,
        artist_keys=artist_keys,
        track_artists=track_artists,
        track_titles=track_titles,
        X_sonic=X_sonic,
        X_sonic_start=X_sonic_start,
        X_sonic_mid=X_sonic_mid,
        X_sonic_end=X_sonic_end,
        X_genre_raw=X_genre_raw,
        X_genre_smoothed=X_genre_smoothed,
        genre_vocab=genre_vocab,
    )
    return path


@pytest.fixture()
def synthetic_artifact(tmp_path):
    """Create a synthetic artifact for testing."""
    path = _build_artifact(tmp_path, seed=123)
    bundle = load_artifact_bundle(path)
    return path, bundle


# Note: the PySide6 desktop GUI and its tests were removed 2026-06-10
# (docs/DEAD_CODE_AUDIT_2026-06-10.md). No Qt fixtures remain; the browser
# GUI under src/playlist_web is the maintained front-end.
