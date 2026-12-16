# src/setup/config_writer.py
"""Write a user's config.yaml by patching the shipped commented template.

Comment-preserving (ruamel round-trip) so the user gets a complete, tunable,
documented config — not opaque dumped YAML. Atomic + never-clobber; a
reconfigure patches the existing file (keeping keys the form does not manage)
after saving a timestamped backup beside it.
"""
from __future__ import annotations

import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_THIS_REPO_ROOT = Path(__file__).resolve().parents[2]
_TEMPLATE = _THIS_REPO_ROOT / "config.example.yaml"


class ConfigExistsError(Exception):
    """Raised when config.yaml exists and reconfigure was not requested."""


def _yaml():
    from ruamel.yaml import YAML  # lazy — only the [web] extra ships ruamel
    y = YAML()
    y.preserve_quotes = True
    return y


def write_config(home, draft: dict, *, reconfigure: bool = False) -> str:
    # C1: the rail lets a user reach Review without ever visiting the Music
    # step (goTo has no order gate — only Next is gated on
    # computeCanNext). Without this guard an empty/missing music_directory
    # writes a "successful" config.yaml that derive_setup_state then flags
    # as needs_setup again, with no diagnostic pointing at the real cause.
    # This is the authoritative guard — client-side disabling in Review.tsx
    # is defense in depth, not a substitute.
    music_directory = draft.get("music_directory")
    if not music_directory or not str(music_directory).strip():
        raise ValueError("music_directory is required")

    target = Path(home.config_path)
    if target.exists() and not reconfigure:
        raise ConfigExistsError(str(target))

    y = _yaml()
    data = None
    if target.exists():
        # Reconfigure patches the user's own file so settings the form does not
        # manage survive; the old file is kept beside it either way.
        backup = _backup(target)
        logger.info("Backed up %s to %s before reconfiguring", target.name, backup.name)
        try:
            data = y.load(target.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a broken file cannot be patched, only replaced
            logger.warning(
                "Existing %s is not valid YAML (%s); rewriting it from the template. The old file is %s.",
                target.name, type(exc).__name__, backup.name,
            )
        if data is not None and not isinstance(data, dict):
            data = None
    if data is None:
        data = y.load(_TEMPLATE.read_text(encoding="utf-8"))

    lib = _section(data, "library")
    lib["music_directory"] = draft["music_directory"]

    if draft.get("lastfm"):
        lf = _section(data, "lastfm")
        lf["api_key"] = draft["lastfm"].get("api_key", "")
        lf["username"] = draft["lastfm"].get("username", "")
    if draft.get("discogs"):
        _section(data, "discogs")["token"] = draft["discogs"].get("token", "")
    if draft.get("plex"):
        plex = _section(data, "plex")
        for k, v in draft["plex"].items():
            plex[k] = v
    if draft.get("ai_genre_provider"):
        _section(data, "ai_genre")["provider"] = draft["ai_genre_provider"]

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".yaml.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        y.dump(data, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return str(target)


def _section(data, key: str):
    """The mapping at ``data[key]``, created when absent or null."""
    section = data.get(key)
    if not isinstance(section, dict):
        section = data[key] = {}
    return section


def _backup(target: Path) -> Path:
    """Copy ``target`` to ``<name>.bak-<local timestamp>`` beside it and return the copy."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = target.with_name(f"{target.name}.bak-{stamp}")
    n = 1
    while backup.exists():
        n += 1
        backup = target.with_name(f"{target.name}.bak-{stamp}-{n}")
    shutil.copy2(target, backup)
    return backup
