"""Fixture builder for the replacement-memory store (``saved_playlists.db``).

The web server owns the real store; generation only ever READS its ``replacements``
table. Tests that need rows build their own small database with the same schema (the
columns come from docs/superpowers/specs/2026-12-16-saved-playlists-replacement-memory-
design.md, Part B) and point generation at it with
``src.playlist.replacement_memory.set_store_path_for_testing``. Nothing here may ever
touch the real ``data/`` folder.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Optional, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS playlists(
    job_id TEXT PRIMARY KEY, created_at REAL, updated_at REAL, request_json TEXT,
    original_json TEXT, current_json TEXT, edited INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS replacements(
    job_id TEXT, position INTEGER, at REAL,
    old_track_id TEXT, old_artist TEXT, old_title TEXT,
    new_track_id TEXT, new_artist TEXT, new_title TEXT,
    prev_track_id TEXT, next_track_id TEXT,
    old_in REAL, old_out REAL, new_in REAL, new_out REAL,
    seed_track_ids TEXT, steering_tags TEXT, radio_channel_id TEXT,
    PRIMARY KEY(job_id, position));
"""


def make_store(
    path: Path,
    rows: Iterable[dict],
) -> Path:
    """Create ``path`` with the store schema and one ``replacements`` row per dict.

    Each dict needs ``old_track_id`` and ``seed_track_ids`` (a list, stored as JSON);
    ``old_artist``/``old_title``/``job_id``/``position`` are optional.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        for n, row in enumerate(rows):
            seeds = row.get("seed_track_ids")
            con.execute(
                "INSERT INTO replacements(job_id, position, at, old_track_id, old_artist, old_title,"
                " new_track_id, seed_track_ids, steering_tags) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    row.get("job_id", f"job{n}"),
                    int(row.get("position", n)),
                    0.0,
                    row["old_track_id"],
                    row.get("old_artist", ""),
                    row.get("old_title", ""),
                    row.get("new_track_id", "new"),
                    seeds if isinstance(seeds, str) else json.dumps(list(seeds or [])),
                    "[]",
                ),
            )
        con.commit()
    finally:
        con.close()
    return path


def row(old_track_id: str, seeds: Sequence[str], *, artist: str = "", title: str = "",
        job_id: Optional[str] = None, position: Optional[int] = None) -> dict:
    out: dict = {"old_track_id": old_track_id, "seed_track_ids": list(seeds),
                 "old_artist": artist, "old_title": title}
    if job_id is not None:
        out["job_id"] = job_id
    if position is not None:
        out["position"] = position
    return out
