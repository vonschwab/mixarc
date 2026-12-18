"""Shared, generation-local identity keys for automatic placement and recovery."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

from src.playlist.artist_aliases import resolve_alias, sibling_group_of, sibling_links_configured
from src.playlist.artist_identity_resolver import ArtistIdentityConfig, resolve_artist_identity_keys
from src.playlist.identity_keys import identity_keys_for_index


def spacing_keys_for_index(bundle, idx: int, cfg: ArtistIdentityConfig | None = None) -> frozenset[str]:
    """One track's spacing keys: alias-resolved artist identity keys plus ``sibling:<group>`` tokens.

    Every credited artist of a collaboration participates (when identity is enabled),
    and the raw artist string is also tried against the sibling map.
    """
    raw = ""
    if bundle.track_artists is not None:
        raw = str(bundle.track_artists[int(idx)] or "")
    keys = (
        set(resolve_artist_identity_keys(raw, cfg))
        if raw and cfg is not None and cfg.enabled
        else {identity_keys_for_index(bundle, int(idx)).artist_key}
    )
    keys = {resolve_alias(k) for k in keys}
    groups = {sibling_group_of(k) for k in keys}
    if raw:
        groups.add(sibling_group_of(raw))
    return frozenset(keys | {f"sibling:{g}" for g in groups if g})


def sibling_tokens_for_index(bundle, idx: int, cfg: ArtistIdentityConfig | None = None) -> frozenset[str]:
    """Only the ``sibling:<group>`` tokens of ``spacing_keys_for_index``.

    Empty (and free) when no sibling links are configured.
    """
    if not sibling_links_configured():
        return frozenset()
    return frozenset(k for k in spacing_keys_for_index(bundle, idx, cfg) if k.startswith("sibling:"))


def make_spacing_key_getter(bundle, cfg: ArtistIdentityConfig | None = None) -> Callable[[int], frozenset[str]]:
    """Cache identity participants and sibling groups for one generation only.

    Keep sibling tokens separate from artist keys: these groups constrain spacing,
    but do not merge the independent artists for caps or artist-count reporting.
    """
    @lru_cache(maxsize=None)
    def keys_for_index(idx: int) -> frozenset[str]:
        return spacing_keys_for_index(bundle, idx, cfg)

    return keys_for_index
