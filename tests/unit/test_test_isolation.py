"""Tests must not be able to reach the checkout's live data by default.

``tests/conftest.py`` points ``MIXARC_HOME`` at a scratch directory for every test, so
a bare ``create_app()`` (no config path) builds its radio history database and episode
folders there instead of in the repo's ``data/`` and ``exports/``.
"""
import os
from pathlib import Path

import pytest

import src.playlist_web.app as web_app
from src.mixarc.paths import _REPO_ROOT, resolve_home
from tests.fixtures.fake_worker import FAKE_WORKER_CMD


def _inside(path: Path, root: Path) -> bool:
    return root.resolve() in path.resolve().parents or path.resolve() == root.resolve()


def test_mixarc_home_is_scratch_by_default():
    home = resolve_home()
    assert home.source == "env"
    assert not _inside(home.anchor_dir, _REPO_ROOT)
    assert "mixarc_home" in home.anchor_dir.name


def test_create_app_without_a_config_never_opens_the_live_radio_paths(monkeypatch):
    seen = {}

    class _Archive:
        def __init__(self, path, folders):
            seen["history"] = Path(path)

    class _Folders:
        def __init__(self, root):
            seen["episodes"] = Path(root)

    monkeypatch.setattr(web_app, "RadioArchive", _Archive)
    monkeypatch.setattr(web_app, "EpisodeFolders", _Folders)
    monkeypatch.setattr(web_app, "install_radio_routes", lambda *a, **k: None)

    web_app.create_app(worker_cmd=FAKE_WORKER_CMD)

    for key in ("history", "episodes"):
        assert not _inside(seen[key], _REPO_ROOT), f"{key} resolved inside the live checkout: {seen[key]}"
    assert not _inside(web_app.DB_PATH, _REPO_ROOT)


def test_saved_playlists_and_replacement_context_stay_in_the_scratch_home():
    """The web server's saved-playlist store and the folder it tells the worker to use."""
    app = web_app.create_app(worker_cmd=FAKE_WORKER_CMD)
    store = app.state.saved_playlists.store.path
    assert not _inside(store, _REPO_ROOT), f"saved playlists would open {store}"
    assert store.parent == resolve_home().anchor_dir / "data"


@pytest.mark.live_mixarc_home
def test_opt_in_marker_skips_the_scratch_home():
    # The marker is the only way back to the real checkout's paths.
    assert "mixarc_home" not in os.environ.get("MIXARC_HOME", "")
