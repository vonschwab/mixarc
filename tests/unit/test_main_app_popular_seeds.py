"""CLI reach for Popular Seeds: the flag beats config, config beats the default."""
import pytest

from main_app import _resolve_cli_popular_seeds


class _FakeConfig:
    def __init__(self, mode=None):
        self._mode = mode

    def get(self, section, key, default=None):
        if (section, key) != ("playlists", "ds_pipeline"):
            return default
        if self._mode is None:
            return {}
        return {"artist_style": {"popular_seeds_mode": self._mode}}


def test_defaults_to_off_when_neither_flag_nor_config():
    assert _resolve_cli_popular_seeds(_FakeConfig(), None) == "off"


def test_config_used_when_flag_absent():
    assert _resolve_cli_popular_seeds(_FakeConfig("fire"), None) == "fire"


def test_flag_overrides_config():
    assert _resolve_cli_popular_seeds(_FakeConfig("fire"), "off") == "off"


def test_config_value_is_normalised_and_validated():
    assert _resolve_cli_popular_seeds(_FakeConfig("FIRE"), None) == "fire"
    assert _resolve_cli_popular_seeds(_FakeConfig("nonsense"), None) == "off"


@pytest.mark.parametrize("mode", ["off", "on", "fire"])
def test_all_three_modes_round_trip(mode):
    assert _resolve_cli_popular_seeds(_FakeConfig(mode), None) == mode
