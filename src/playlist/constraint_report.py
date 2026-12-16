"""Plain-language report of the hard constraints a generation will run under.

Logged once at generation start (principle 20: diagnostic logging is part of
the feature). Every line separates what is CONFIGURED from what is ACTIVE at
runtime, because the recurring failure mode in this codebase is a setting that
looks wired and is not:

  * Bummer Camp run 284c768a (2026-12-14) ran with Freshness unticked and still
    excluded 1,412 tracks from Last.fm history; nothing in the log said whether
    the filter was on.
  * The same run had "One Each" on and a duplicated seed artist; nothing said
    whether seed artists counted toward the limit.

Pure and side-effect free: it reads values, it decides nothing. The builder
(`Artist diversity policy: ...`) and the validators (`post_order_validation:
artists | ...`) report what was actually enforced and what actually came out.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from src.playlist.pier_bridge.artist_cap import resolve_artist_cap


def _dig(config: Mapping[str, Any], *path: str, default: Any = None) -> Any:
    node: Any = config
    for key in path:
        if not isinstance(node, Mapping):
            return default
        node = node.get(key)
        if node is None:
            return default
    return node


def describe_effective_constraints(
    config: Mapping[str, Any],
    *,
    mode: str,
    lastfm_available: bool,
    skip_recent_seeds: bool = False,
    radio_channel_name: Optional[str] = None,
    radio_excluded_count: int = 0,
    radio_programming_lines: Sequence[str] = (),
    seed_locks: Optional[Mapping[str, int]] = None,
) -> List[str]:
    """One log line per constraint, for the run described by ``config``.

    ``config`` is the merged runtime config dict (config.yaml + the GUI/CLI
    overrides for this request) -- the same dict the generator reads.
    """
    playlists = _dig(config, "playlists", default={}) or {}
    pier_bridge = _dig(playlists, "ds_pipeline", "pier_bridge", default={}) or {}
    lines: List[str] = []

    # ── Artist diversity ────────────────────────────────────────────────────
    raw_cap = pier_bridge.get("max_non_seed_tracks_per_artist")
    cap = resolve_artist_cap(raw_cap)
    if cap is None:
        lines.append(
            "artist diversity: weighted | configured: no per-artist cap | active: soft "
            "diversity only -- an artist may repeat; a seed/pier artist is kept out of its "
            "own two adjacent bridges and out of the artist-gap window, nothing more"
        )
    else:
        label = "One Each" if cap == 1 else f"max {cap} per artist"
        lines.append(
            f"artist diversity: {label} | configured: "
            f"pier_bridge.max_non_seed_tracks_per_artist={cap} | active: playlist-wide, "
            "canonical identities (aliases merged, collaborations count for every "
            "participant) | explicit seed artists COUNT toward the limit: yes | repeated "
            "explicit seeds are kept, the generator adds no further track by that artist"
        )

    # ── Artist gap ──────────────────────────────────────────────────────────
    min_gap = _dig(playlists, "ds_pipeline", "constraints", "min_gap")
    if min_gap is None:
        lines.append("artist gap: configured: (mode default) | active: resolved by the pipeline")
    else:
        lines.append(
            f"artist gap: configured: min_gap={int(min_gap)} | active: same artist at least "
            f"{int(min_gap)} tracks apart (seed-vs-seed positions are exempt)"
        )

    # ── Freshness (personal listening history) ──────────────────────────────
    recency = playlists.get("recently_played_filter") or {}
    enabled = bool(recency.get("enabled", True))
    lookback = int(recency.get("lookback_days", 0) or 0)
    plays = max(1, int(recency.get("min_playcount_threshold", 0) or 0))
    stored = f"window={lookback}d plays>={plays}"
    if not enabled:
        lines.append(
            f"freshness: DISABLED | configured: off (stored, inactive: {stored}) | active: "
            "no personal listening-history exclusions"
        )
    elif lookback <= 0:
        lines.append(
            f"freshness: ENABLED but INACTIVE | configured: on, {stored} | active: none -- "
            "a lookback window of 0 days excludes nothing"
        )
    elif not lastfm_available:
        lines.append(
            f"freshness: ENABLED but INACTIVE for Last.fm | configured: on, {stored} | "
            "active: no Last.fm client is available, so no scrobble exclusions are applied "
            "(local play history is used only where the mode supports it)"
        )
    else:
        lines.append(
            f"freshness: ENABLED | configured: on, {stored} | active: tracks with >= {plays} "
            f"Last.fm play(s) in the last {lookback} days are excluded before ordering "
            "(explicit seeds exempt)"
        )

    # ── Skip recent seeds ───────────────────────────────────────────────────
    if not skip_recent_seeds:
        lines.append("skip recent seeds: off")
    elif not enabled:
        lines.append(
            "skip recent seeds: configured: on | active: no -- it is a sub-option of "
            "Freshness, which is disabled"
        )
    elif str(mode) != "artist":
        lines.append(
            f"skip recent seeds: configured: on | active: no -- it only applies to "
            f"automatically chosen artist-mode seeds (mode={mode}); explicit seeds are "
            "never skipped"
        )
    else:
        lines.append(
            "skip recent seeds: configured: on | active: recently played tracks are not "
            "chosen as automatic seeds"
        )

    # ── Radio channel history ───────────────────────────────────────────────
    if radio_channel_name:
        lines.append(
            f"radio history: channel={radio_channel_name} | active: {int(radio_excluded_count)} "
            "library track(s) excluded by the channel's programming history "
            "(artist rotation + track cooldown), independent of Freshness"
        )
        # One line per channel rule (src/radio_programming.py::RadioProgramming.describe).
        lines.extend(str(line) for line in radio_programming_lines)
    else:
        lines.append("radio history: no channel selected | active: no radio exclusions")

    # ── Seed locks (seeds mode) ─────────────────────────────────────────────
    if seed_locks is not None:
        if seed_locks:
            pinned = ", ".join(
                f"{label} -> {'first' if pos == 0 else 'last' if pos == -1 else f'position {pos}'}"
                for label, pos in seed_locks.items()
            )
            lines.append(
                f"seed locks: {pinned} | active: pinned seeds keep their slot in the seed "
                "order; the other seeds are ordered for the smoothest sequence around them"
            )
        else:
            lines.append("seed locks: none | active: all seeds float to the best order")

    return lines
