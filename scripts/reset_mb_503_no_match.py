#!/usr/bin/env python3
"""Find artists/albums wrongly stored as "no_match" because MusicBrainz answered 503.

Before MusicBrainz request failures were told apart from empty answers, a 503 during the
genres stage was written as `enrichment_status = no_match` (plus, historically, an
`__EMPTY__` marker row) and never retried. The 503s were logged at DEBUG in
logs/analyze/*.log. This tool matches those log lines to rows that are *currently*
`no_match` and, with --apply, resets exactly those rows so the next genres run retries
them:

  * enrichment_status.status -> 'failed' (last_error says why), attempt_count unchanged
  * the `__EMPTY__` marker row for that artist (musicbrainz_artist) / album
    (musicbrainz_release), because the updater skips anything that has such a row

A row is only reset when BOTH hold: a logged 503 names the entity, and the row's
attempted_at falls just after that log line (a no_match written by a different run is
reported as "uncertain" and left alone).

Dry-run by default and read-only (the DB is opened with mode=ro). --apply first takes an
atomic, integrity-checked backup (src.db_backup.rotating_backup, keeping the newest 3), then
resets everything in one transaction.

Usage:
    python scripts/reset_mb_503_no_match.py                 # dry run: print counts + samples
    python scripts/reset_mb_503_no_match.py --apply         # back up, then reset
    python scripts/reset_mb_503_no_match.py --db X --logs Y
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.artist_utils import parse_collaboration  # noqa: E402
from src.string_utils import normalize_artist_key  # noqa: E402

BACKUP_TAG = "mb503_reset"
BACKUP_KEEP = 3
# attempted_at is written right after the lookup; a collaboration also fetches each
# constituent (~2 s apiece) first, so allow some slack after the log line.
WINDOW_BEFORE = timedelta(seconds=2)
WINDOW_AFTER = timedelta(seconds=180)
RESET_ERROR = "MusicBrainzRequestError: 503 (reset from analyze log)"

_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| DEBUG \| [^|]*\| [^|]*\|[^|]*\| "
    r"(?:Error fetching genres for (?P<artist>.+?)"
    r"|MusicBrainz release error for (?P<release>.+?)"
    r"|MusicBrainz error for (?P<constituent>.+?)): 503 Server Error"
)


@dataclass(frozen=True)
class Logged503:
    kind: str  # "artist" | "release" | "constituent"
    name: str  # artist name, "artist - album", or constituent artist name
    when: datetime  # timezone-aware


@dataclass
class Plan:
    artists: List[Tuple[str, str]] = field(default_factory=list)  # (artist_key, display name)
    albums: List[Tuple[str, str]] = field(default_factory=list)  # (album_id, "artist - title")
    uncertain: List[str] = field(default_factory=list)  # entities no_match for another reason
    unmatched: int = 0  # logged 503s whose entity is not currently no_match (retried/ok since)

    @property
    def total(self) -> int:
        return len(self.artists) + len(self.albums)


def parse_503_lines(paths: Iterable[Path]) -> List[Logged503]:
    """503 failures recorded by the genres stage, with local log times made timezone-aware."""
    found: List[Logged503] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if "503 Server Error" not in line:
                continue
            m = _LINE_RE.match(line)
            if not m:
                continue
            when = datetime.strptime(m["ts"], "%Y-%m-%d %H:%M:%S").astimezone()
            if m["artist"] is not None:
                found.append(Logged503("artist", m["artist"], when))
            elif m["release"] is not None:
                found.append(Logged503("release", m["release"], when))
            else:
                found.append(Logged503("constituent", m["constituent"], when))
    return found


def _attempted_at(raw: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.strptime(raw or "", "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _in_window(logged: datetime, attempted: Optional[datetime]) -> bool:
    return attempted is not None and -WINDOW_BEFORE <= attempted - logged <= WINDOW_AFTER


def build_plan(conn: sqlite3.Connection, failures: List[Logged503]) -> Plan:
    """Match logged 503s to rows that are currently no_match (read-only)."""
    no_match: Dict[Tuple[str, str], Optional[datetime]] = {
        (r[0], r[1]): _attempted_at(r[2])
        for r in conn.execute(
            "SELECT entity_type, entity_id, attempted_at FROM enrichment_status WHERE status='no_match'"
        )
    }

    # display artist name -> artist_key (as the updater keys status rows)
    artist_key_of: Dict[str, str] = {}
    for name, key in conn.execute(
        "SELECT artist, MAX(artist_key) FROM tracks "
        "WHERE artist IS NOT NULL AND TRIM(artist) != '' GROUP BY artist"
    ):
        artist_key_of[name] = key or normalize_artist_key(name)
    # constituent name -> collaboration artists that contain it
    parents_of: Dict[str, List[str]] = {}
    for name in artist_key_of:
        parts = parse_collaboration(name)
        if len(parts) > 1:
            for part in parts:
                parents_of.setdefault(part, []).append(name)
    # "artist - title" -> album_ids
    albums_of: Dict[str, List[str]] = {}
    for album_id, artist, title in conn.execute("SELECT album_id, artist, title FROM albums"):
        albums_of.setdefault(f"{artist} - {title}", []).append(album_id)

    plan = Plan()
    seen_artists: set = set()
    seen_albums: set = set()
    doubtful: Dict[Tuple[str, str], str] = {}  # entity -> note; dropped if another line confirms it
    for f in failures:
        hit = False
        if f.kind in ("artist", "constituent"):
            names = [f.name] if f.kind == "artist" else parents_of.get(f.name, [])
            for name in names:
                key = artist_key_of.get(name)
                if key is None or ("artist", key) not in no_match:
                    continue
                hit = True
                if _in_window(f.when, no_match[("artist", key)]):
                    if key not in seen_artists:
                        seen_artists.add(key)
                        plan.artists.append((key, name))
                else:
                    doubtful[("artist", key)] = f"artist {name!r}: no_match written outside the 503's time window"
        else:
            for album_id in albums_of.get(f.name, []):
                if ("album", album_id) not in no_match:
                    continue
                hit = True
                if _in_window(f.when, no_match[("album", album_id)]):
                    if album_id not in seen_albums:
                        seen_albums.add(album_id)
                        plan.albums.append((album_id, f.name))
                else:
                    doubtful[("album", album_id)] = f"album {f.name!r}: no_match written outside the 503's time window"
        if not hit:
            plan.unmatched += 1
    confirmed = {("artist", k) for k in seen_artists} | {("album", a) for a in seen_albums}
    plan.uncertain = [note for entity, note in doubtful.items() if entity not in confirmed]
    return plan


def apply_plan(conn: sqlite3.Connection, plan: Plan) -> Dict[str, int]:
    """Reset the planned rows in one transaction. `conn` must be writable."""
    counts = {"artists_reset": 0, "albums_reset": 0, "markers_removed": 0}
    with conn:
        for key, name in plan.artists:
            cur = conn.execute(
                "UPDATE enrichment_status SET status='failed', last_error=? "
                "WHERE entity_type='artist' AND entity_id=? AND status='no_match'",
                (RESET_ERROR, key),
            )
            counts["artists_reset"] += cur.rowcount
            counts["markers_removed"] += conn.execute(
                "DELETE FROM artist_genres WHERE artist=? AND genre='__EMPTY__' "
                "AND source='musicbrainz_artist'",
                (name,),
            ).rowcount
        for album_id, _label in plan.albums:
            cur = conn.execute(
                "UPDATE enrichment_status SET status='failed', last_error=? "
                "WHERE entity_type='album' AND entity_id=? AND status='no_match'",
                (RESET_ERROR, album_id),
            )
            counts["albums_reset"] += cur.rowcount
            counts["markers_removed"] += conn.execute(
                "DELETE FROM album_genres WHERE album_id=? AND genre='__EMPTY__' "
                "AND source='musicbrainz_release'",
                (album_id,),
            ).rowcount
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT_DIR / "data" / "metadata.db"))
    ap.add_argument("--logs", default=str(ROOT_DIR / "logs" / "analyze"))
    ap.add_argument("--apply", action="store_true", help="back up, then reset (default: dry run)")
    ap.add_argument("--samples", type=int, default=10, help="sample rows to print")
    args = ap.parse_args(argv)

    db = Path(args.db)
    if not db.is_file():
        print(f"database not found: {db}", file=sys.stderr)
        return 2
    failures = parse_503_lines(sorted(Path(args.logs).glob("*.log")))

    ro = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        plan = build_plan(ro, failures)
    finally:
        ro.close()

    print(f"logged 503 failures:            {len(failures)}")
    print(f"artists wrongly no_match:       {len(plan.artists)}")
    print(f"albums wrongly no_match:        {len(plan.albums)}")
    print(f"uncertain (left alone):         {len(plan.uncertain)}")
    print(f"503s with no no_match row now:  {plan.unmatched}")
    for _key, name in plan.artists[: args.samples]:
        print(f"  artist  {name}")
    for _id, label in plan.albums[: args.samples]:
        print(f"  album   {label}")
    for note in plan.uncertain[: args.samples]:
        print(f"  uncertain: {note}")

    if not args.apply:
        print("dry run: nothing written (use --apply to back up and reset)")
        return 0
    if plan.total == 0:
        print("nothing to reset")
        return 0

    from src.db_backup import DatabaseBackupError, rotating_backup

    try:
        backup = rotating_backup(db, tag=BACKUP_TAG, keep=BACKUP_KEEP)
    except DatabaseBackupError as exc:
        print(f"backup failed, nothing written: {exc}", file=sys.stderr)
        return 1
    print(f"backup (integrity ok): {backup.dest}")
    rw = sqlite3.connect(str(db), timeout=30.0)
    try:
        counts = apply_plan(rw, plan)
    finally:
        rw.close()
    print(
        f"reset {counts['artists_reset']} artists and {counts['albums_reset']} albums; "
        f"removed {counts['markers_removed']} __EMPTY__ markers. Re-run the genres stage to retry them."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
