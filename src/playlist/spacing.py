"""Shared, generation-local identity keys for automatic placement and recovery."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

from src.playlist.artist_aliases import resolve_alias, sibling_group_of
from src.playlist.artist_identity_resolver import ArtistIdentityConfig, resolve_artist_identity_keys
from src.playlist.identity_keys import identity_keys_for_index


def make_spacing_key_getter(bundle, cfg: ArtistIdentityConfig | None = None) -> Callable[[int], frozenset[str]]:
    """Cache identity participants and sibling groups for one generation only.

    Keep sibling tokens separate from artist keys: these groups constrain spacing,
    but do not merge the independent artists for caps or artist-count reporting.
    """
    @lru_cache(maxsize=None)
    def keys_for_index(idx: int) -> frozenset[str]:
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

    return keys_for_index
