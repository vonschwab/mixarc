# tests/unit/test_config_writer.py
"""Config writer: copies the commented template, patches user keys, atomic, never-clobber."""
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from src.mixarc.paths import MixarcHome
from src.setup.config_writer import ConfigExistsError, write_config


def _home(tmp_path):
    return MixarcHome(config_path=tmp_path / "config.yaml", anchor_dir=tmp_path, source="platformdirs")


def _load(path):
    y = YAML()
    return y.load(Path(path).read_text(encoding="utf-8"))


def test_writes_music_dir_and_provider(tmp_path):
    home = _home(tmp_path)
    p = write_config(home, {"music_directory": "/music", "ai_genre_provider": "zero_touch"})
    data = _load(p)
    assert data["library"]["music_directory"] == "/music"
    assert data["ai_genre"]["provider"] == "zero_touch"


def test_preserves_template_comments(tmp_path):
    """A comment from config.example.yaml must survive into the written config."""
    home = _home(tmp_path)
    p = write_config(home, {"music_directory": "/music"})
    text = Path(p).read_text(encoding="utf-8")
    assert "#" in text  # comments preserved (dump would strip them)


def test_optional_services_patched_only_when_present(tmp_path):
    home = _home(tmp_path)
    p = write_config(home, {"music_directory": "/m", "lastfm": {"api_key": "k", "username": "u"}})
    data = _load(p)
    assert data["lastfm"]["api_key"] == "k" and data["lastfm"]["username"] == "u"


def test_refuses_clobber_without_reconfigure(tmp_path):
    home = _home(tmp_path)
    write_config(home, {"music_directory": "/m"})
    with pytest.raises(ConfigExistsError):
        write_config(home, {"music_directory": "/other"})


def test_reconfigure_overwrites(tmp_path):
    home = _home(tmp_path)
    write_config(home, {"music_directory": "/m"})
    p = write_config(home, {"music_directory": "/new"}, reconfigure=True)
    assert _load(p)["library"]["music_directory"] == "/new"


def test_raises_on_missing_music_directory(tmp_path):
    """C1: a rail-jump can reach Review with no music_directory in the draft
    at all — write_config must refuse rather than write an empty config."""
    home = _home(tmp_path)
    with pytest.raises(ValueError, match="music_directory is required"):
        write_config(home, {"ai_genre_provider": "zero_touch"})


def test_raises_on_empty_music_directory(tmp_path):
    home = _home(tmp_path)
    with pytest.raises(ValueError, match="music_directory is required"):
        write_config(home, {"music_directory": ""})


def test_raises_on_whitespace_music_directory(tmp_path):
    home = _home(tmp_path)
    with pytest.raises(ValueError, match="music_directory is required"):
        write_config(home, {"music_directory": "   "})


_EXISTING = (
    "# my own notes\n"
    "library:\n  music_directory: /old\n  database_path: D:/custom/metadata.db\n"
    "lastfm:\n  api_key: FAKE-KEY\n  username: old_user\n  session_key: FAKE-SESSION\n"
    "plex:\n  enabled: true\n  base_url: http://plex.test:32400\n  token: FAKE-TOKEN\n  path_map:\n    - {from: /a, to: /b}\n"
    "playlists:\n  cohesion_mode: narrow\n"
)


def _backups(tmp_path):
    return sorted(p for p in tmp_path.iterdir() if p.name.startswith("config.yaml.bak-"))


def test_reconfigure_keeps_keys_the_form_does_not_manage(tmp_path):
    home = _home(tmp_path)
    (tmp_path / "config.yaml").write_text(_EXISTING, encoding="utf-8")
    p = write_config(home, {"music_directory": "/new", "lastfm": {"api_key": "NEW", "username": "u2"}}, reconfigure=True)
    data = _load(p)
    assert data["library"]["music_directory"] == "/new"
    assert data["library"]["database_path"] == "D:/custom/metadata.db"
    assert data["lastfm"]["api_key"] == "NEW" and data["lastfm"]["username"] == "u2"
    assert data["lastfm"]["session_key"] == "FAKE-SESSION"
    assert data["plex"]["token"] == "FAKE-TOKEN" and data["plex"]["path_map"][0]["to"] == "/b"
    assert data["playlists"]["cohesion_mode"] == "narrow"
    assert "# my own notes" in Path(p).read_text(encoding="utf-8")


def test_reconfigure_leaves_a_timestamped_backup_of_the_old_file(tmp_path):
    home = _home(tmp_path)
    (tmp_path / "config.yaml").write_text(_EXISTING, encoding="utf-8")
    write_config(home, {"music_directory": "/new"}, reconfigure=True)
    write_config(home, {"music_directory": "/newer"}, reconfigure=True)
    backups = _backups(tmp_path)
    assert len(backups) == 2
    assert backups[0].read_text(encoding="utf-8") == _EXISTING
    assert not list(tmp_path.glob("*.tmp"))


def test_first_write_makes_no_backup(tmp_path):
    write_config(_home(tmp_path), {"music_directory": "/m"})
    assert _backups(tmp_path) == []


def test_reconfigure_over_unparseable_config_backs_it_up_and_starts_from_the_template(tmp_path):
    home = _home(tmp_path)
    (tmp_path / "config.yaml").write_text('lastfm:\n  api_key: "FAKE-KEY\n', encoding="utf-8")
    p = write_config(home, {"music_directory": "/new"}, reconfigure=True)
    assert _load(p)["library"]["music_directory"] == "/new"
    assert "FAKE-KEY" in _backups(tmp_path)[0].read_text(encoding="utf-8")


def test_reconfigure_survives_a_null_section(tmp_path):
    home = _home(tmp_path)
    (tmp_path / "config.yaml").write_text("library:\nlastfm:\n", encoding="utf-8")
    p = write_config(home, {"music_directory": "/new", "lastfm": {"api_key": "k"}}, reconfigure=True)
    data = _load(p)
    assert data["library"]["music_directory"] == "/new" and data["lastfm"]["api_key"] == "k"
