"""Fast guards on the GUI-fidelity harness itself.

These pin the property that prevented a whole class of wasted debugging this
session: the harness must surface PRODUCTION config defaults (from config.yaml /
config.example.yaml), not the dataclass defaults that a hand-built overrides dict
silently falls back to. If build_ds_overrides or the policy chain ever stops
carrying these keys, these tests fail loudly.

No live artifact needed — config resolution only, so these run in the fast suite.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.gui_fidelity import gui_ui_state, resolve_gui_overrides

# config.yaml is gitignored; config.example.yaml is committed and carries the same
# production-shaped defaults, so use it for deterministic CI-stable assertions.
EXAMPLE_CONFIG = "config.example.yaml"
_requires_example = pytest.mark.skipif(
    not Path(EXAMPLE_CONFIG).exists(), reason="config.example.yaml not found"
)


@_requires_example
def test_harness_forwards_artist_flags_and_preorder_exclusions(monkeypatch):
    from tests.support import gui_fidelity

    captured = {}
    monkeypatch.setattr(gui_fidelity, "generate_playlist_ds", lambda **kwargs: captured.update(kwargs))
    gui_fidelity.generate_like_gui(
        seeds=["a", "b"], config_path=EXAMPLE_CONFIG,
        ui=gui_ui_state(mode="artist", artist_spacing="strong"),
        excluded_track_ids={"recent"}, artist_style_enabled=True, artist_playlist=True,
    )
    assert captured["excluded_track_ids"] == {"recent"}
    assert captured["artist_style_enabled"] is True
    assert captured["artist_playlist"] is True
    assert captured["overrides"]["constraints"]["min_gap"] == 9


@_requires_example
def test_harness_surfaces_production_config_defaults():
    """The two keys that hand-built overrides kept dropping must resolve True."""
    ui = gui_ui_state(cohesion_mode="narrow", genre_mode="narrow", sonic_mode="narrow")
    ov = resolve_gui_overrides(ui, config_path=EXAMPLE_CONFIG)

    pier = ov.get("pier_bridge", {})
    constraints = ov.get("constraints", {})

    assert pier.get("disallow_pier_artists_in_interiors") is True, (
        "harness lost config.yaml's disallow_pier_artists_in_interiors=true — "
        "tests built on it would silently allow pier-artist repeats"
    )
    assert constraints.get("artist_identity", {}).get("enabled") is True, (
        "harness lost config.yaml's artist_identity.enabled=true — "
        "tests built on it would mis-resolve same-artist identity"
    )
    assert "candidate_pool" in ov, "ds overrides must carry candidate_pool config"


@_requires_example
@pytest.mark.parametrize(
    "spacing,expected_min_gap",
    [("loose", 3), ("normal", 6), ("strong", 9), ("very_strong", 12)],
)
def test_artist_spacing_slider_maps_to_min_gap(spacing, expected_min_gap):
    """The 'Artist Gap' slider must reach constraints.min_gap (this was the bug:
    min_gap=9 was resolved but never carried into the pier-bridge)."""
    ui = gui_ui_state(cohesion_mode="narrow", artist_spacing=spacing)
    ov = resolve_gui_overrides(ui, config_path=EXAMPLE_CONFIG)
    assert ov.get("constraints", {}).get("min_gap") == expected_min_gap


def test_steering_tags_flow_into_pier_bridge_overrides():
    """Tag steering rides the policy->config channel (never hand-carried)."""
    ui = gui_ui_state(steering_tags=["jazz-funk", "soul jazz"])
    overrides = resolve_gui_overrides(ui)
    assert overrides["pier_bridge"]["tag_steering_tags"] == ["jazz-funk", "soul jazz"]


def test_no_steering_tags_leaves_config_untouched():
    overrides = resolve_gui_overrides(gui_ui_state())
    assert "tag_steering_tags" not in overrides["pier_bridge"]


def test_steering_tags_capped_at_three():
    ui = gui_ui_state(steering_tags=["a", "b", "c", "d"])
    overrides = resolve_gui_overrides(ui)
    assert overrides["pier_bridge"]["tag_steering_tags"] == ["a", "b", "c"]


def test_instrumental_flag_reaches_pier_bridge_overrides():
    """The 'instrumental' toggle rides the policy->config channel (Task 9 wiring).
    Guards the inert-knob trap: a mode that bypasses derive_runtime_config/
    build_ds_overrides would silently never reach the beam search."""
    ov_on = resolve_gui_overrides(gui_ui_state(instrumental=True))
    ov_off = resolve_gui_overrides(gui_ui_state(instrumental=False))
    assert ov_on["pier_bridge"]["instrumental_enabled"] is True
    assert ov_off["pier_bridge"].get("instrumental_enabled") in (False, None)


@_requires_example
def test_replacement_memory_reaches_ds_overrides():
    """Replacement memory is read straight off the ds overrides (no PierBridgeConfig field),
    so build_ds_overrides' whitelist must carry it or the knob is silently inert."""
    ov = resolve_gui_overrides(gui_ui_state(), config_path=EXAMPLE_CONFIG)
    section = ov["replacement_memory"]
    assert section["enabled"] is True
    assert 0.0 < section["weight"] and section["similarity_floor"] < section["similarity_full"]
    tuned = resolve_gui_overrides(
        gui_ui_state(), config_path=EXAMPLE_CONFIG,
        config_overrides={"playlists": {"ds_pipeline": {"replacement_memory": {"weight": 0.42}}}},
    )
    assert tuned["replacement_memory"]["weight"] == 0.42
