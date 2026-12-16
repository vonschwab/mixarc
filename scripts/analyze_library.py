#!/usr/bin/env python3
"""
Unified Analyze Library pipeline:
- Genres (normalized)
- Discogs genres (optional)
- Sonic analysis
- Genre similarity matrix
- DS artifact build
- Verification
"""
import argparse
import contextlib
import json
import logging
import os
import shutil
import sys
import time
import uuid
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any, Tuple

import numpy as np

# Ensure project root on path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import sqlite3

from src.config_loader import Config
from src.analyze.genre_similarity import build_genre_similarity_matrix
from src.features.artifacts import load_artifact_bundle
from src.genre.artifact_identity import dense_sidecar_mismatch_reason_from_paths
from src.setup.services import test_connection
from scripts.update_genres_v3_normalized import NormalizedGenreUpdater
from scripts.update_sonic import SonicFeaturePipeline
from scripts.scan_library import LibraryScanner
from scripts.update_discogs_genres import DiscogsClient, iter_albums, upsert_album_genres, best_match, fetch_genres, normalize_tag, discogs_status, load_config_token
from src.logging_utils import ProgressLogger
from src.ai_genre_enrichment.storage import SidecarStore
from src.ai_genre_enrichment.discovery import discover_releases
from src.ai_genre_enrichment.lastfm_enrichment import fetch_lastfm_tags
from src.ai_genre_enrichment.tag_adjudicator import adjudicate_tags
from src.ai_genre_enrichment.provider import resolve_enrichment_model, get_enrichment_provider
from src.ai_genre_enrichment.adjudication_store import AdjudicationStore
from src.ai_genre_enrichment.adjudication_runner import build_todo, run_adjudication
from src.ai_genre_enrichment.adjudication_apply import (
    apply_adjudications,
    prune_orphaned_adjudications,
)
from src.ai_genre_enrichment.escalation_queue import EscalationQueue
from src.ai_genre_enrichment.album_adjudicator import (
    ADJUDICATOR_INSTRUCTIONS,
    ADJUDICATOR_INSTRUCTIONS_THOROUGH,
    ADJUDICATOR_PROMPT_VERSION,
    ADJUDICATOR_PROMPT_VERSION_THOROUGH,
)
from src.ai_genre_enrichment.claude_client import ClaudeCodeEnrichmentClient
from src.ai_genre_enrichment.layered_taxonomy import load_default_layered_taxonomy
from src.genre.graph_adapter import load_graph_adapter
from src.playlist.request_models import ANALYZE_LIBRARY_STAGE_ORDER

DEFAULT_OUT_DIR = ROOT_DIR / "data" / "artifacts" / "beat3tower_32k"
ENRICHMENT_DB_PATH = ROOT_DIR / "data" / "ai_genre_enrichment.db"
# Single source of truth for the default stage order, shared with the GUI/web
# worker via request_models. `enrich` stays runnable via `--stages enrich` but is
# not in the default run (the Sonnet `adjudicate`+`apply` path replaced it).
STAGE_ORDER_DEFAULT = list(ANALYZE_LIBRARY_STAGE_ORDER)
# Every runnable stage in dependency order: the default stages plus the two
# opt-in ones (`mbid` after scan, `enrich` after apply). `--stages` is sorted to
# this order whatever order it was typed in.
STAGE_RUN_ORDER = list(STAGE_ORDER_DEFAULT)
STAGE_RUN_ORDER.insert(STAGE_RUN_ORDER.index("scan") + 1, "mbid")
STAGE_RUN_ORDER.insert(STAGE_RUN_ORDER.index("apply") + 1, "enrich")

# Substrings that identify a TRANSIENT Claude failure (rate limit / usage window).
# These are resumable: the cache already persists whatever was adjudicated before
# the error, so a re-run will pick up where it left off.
# Hard config errors (SDK not installed, unauthenticated, bad model name) do NOT
# match these patterns and must still propagate loudly.
_TRANSIENT_CLAUDE_PATTERNS: tuple[str, ...] = (
    "Claude Code returned an error result: success",
    "Claude Code request failed after retries",
)

logger = logging.getLogger("analyze_library")


def effective_prompt_version(thorough: bool = False) -> str:
    instructions = ADJUDICATOR_INSTRUCTIONS_THOROUGH if thorough else ADJUDICATOR_INSTRUCTIONS
    base = ADJUDICATOR_PROMPT_VERSION_THOROUGH if thorough else ADJUDICATOR_PROMPT_VERSION
    h = hashlib.sha256(instructions.encode("utf-8")).hexdigest()[:8]
    return f"{base}+{h}"


# ─────────────────────────────────────────────────────────────────────────────
# Fingerprint and state helpers
# ─────────────────────────────────────────────────────────────────────────────


def _hash_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def _safe_count(conn: sqlite3.Connection, query: str, params: tuple = ()) -> int:
    try:
        row = conn.execute(query, params).fetchone()
        if row is None:
            return 0
        try:
            return int(row[0])
        except Exception:
            return int(row["c"])
    except Exception:
        return 0


def _configured_genre_source(ctx: Dict) -> str:
    """playlists.ds_pipeline.genre_source from config ('legacy' default).

    Reads the YAML directly rather than via Config — Config validates whole
    required sections, which is irrelevant (and fragile) for reading one key.
    """
    import yaml

    try:
        with open(ctx["config_path"], "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return "legacy"
    value = ((cfg.get("playlists") or {}).get("ds_pipeline") or {}).get("genre_source")
    return str(value or "legacy").strip().lower()


def _sonic_fold_settings(config_path: str) -> Tuple[bool, str]:
    """(fold_enabled, active_variant) for the post-artifact sonic fold.

    - ``analyze.muq.fold_into_artifact`` (default True) toggles the auto-fold at
      the end of the artifacts stage.
    - ``artifacts.sonic_variant_override`` (default 'muq') names the active variant.
    """
    import yaml

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}
    muq_cfg = (cfg.get("analyze") or {}).get("muq") or {}
    enabled = bool(muq_cfg.get("fold_into_artifact", True))
    override = ((cfg.get("artifacts") or {}).get("sonic_variant_override") or "muq")
    return enabled, str(override).strip() or "muq"


# Recognized artifacts.sonic_variant_override values. muq is the sole baked
# variant (SP-B removed MERT and the tower/transform variants).
_KNOWN_SONIC_VARIANTS = frozenset({"muq"})


def _variant_gate(config_path: str, stage_variant: str) -> Optional[str]:
    """Approach-1 gate: return a skip-reason if the ACTIVE sonic variant
    (artifacts.sonic_variant_override) is not this stage's variant, else None. Only the
    active variant's extraction runs in a default rebuild; the other is reached by
    switching the variant. Warns loudly if the override is an unrecognized variant (a typo
    would otherwise make the stage silently no-op).

    To add a future embedding: add an extraction stage writing `<name>_sidecar.npz`, a
    fold writing `X_sonic_<name>*`, a `TRANSITION_CALIB_BY_VARIANT` entry, register
    `<name>` in `_KNOWN_SONIC_VARIANTS` + the stage registries, then flip
    `artifacts.sonic_variant_override`. Both variants coexist in the artifact during A/B.
    """
    _, active = _sonic_fold_settings(config_path)
    if active not in _KNOWN_SONIC_VARIANTS:
        logger.warning(
            "sonic_variant_override=%r is not a recognized sonic variant (known: %s) — the "
            "extraction stage will not run for it; check for a typo.",
            active, ", ".join(sorted(_KNOWN_SONIC_VARIANTS)))
    if active != stage_variant:
        return f"active sonic variant is {active!r}; skipping {stage_variant} extraction"
    return None


def _assert_dbs_not_aliased(*db_paths: str) -> None:
    """Refuse to run if a SQLite DB (or its parent dir) is reached via a symlink/junction.

    Opening ONE SQLite DB through two different path strings (e.g. the real path AND a
    worktree symlink) creates two independent WAL/SHM sets that checkpoint over each
    other and corrupt the B-tree. This corrupted the genre sidecar on 2026-06-22. The
    pipeline hardcodes its data paths to ROOT_DIR, so a symlinked DB only happens when
    someone aliased it to run from a git worktree — fail loudly here instead of silently
    corrupting. Run analyze from the MAIN checkout. See the project memory
    `feedback_worktree_sqlite_wal_aliasing`.
    """
    import stat as _stat

    def _is_reparse(p: Path) -> bool:
        try:
            st = os.lstat(p)
        except OSError:
            return False
        if _stat.S_ISLNK(st.st_mode):
            return True
        attrs = getattr(st, "st_file_attributes", 0)  # Windows junction / dir-symlink
        return bool(attrs & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT

    offenders: List[str] = []
    for raw in db_paths:
        p = Path(raw)
        if _is_reparse(p):
            offenders.append(str(p))
        elif _is_reparse(p.parent):
            offenders.append(f"{p}  (via symlinked dir {p.parent})")
    if offenders:
        raise RuntimeError(
            "Refusing to run analyze: SQLite DB reached through a symlink/junction -> "
            f"{'; '.join(offenders)}. This causes WAL-aliasing corruption (two -wal files "
            "for one DB). Run the analyze pipeline from the MAIN checkout, not a git "
            "worktree. See memory feedback_worktree_sqlite_wal_aliasing."
        )


def _sidecar_count(query: str, params: tuple = (), db_path: Optional[Path] = None) -> int:
    """COUNT(*) against the enrichment sidecar (or ``db_path`` if given), 0 if absent/unreadable."""
    target = db_path if db_path is not None else ENRICHMENT_DB_PATH
    try:
        if not target.exists():
            return 0
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
        try:
            row = conn.execute(query, params).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()
    except Exception:
        return 0


def ensure_analyze_state_schema(conn: sqlite3.Connection) -> None:
    """Create a small table to persist last-success fingerprints per stage."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyze_state (
            stage_name TEXT PRIMARY KEY,
            last_success_fingerprint TEXT,
            last_success_at TEXT
        )
        """
    )
    conn.commit()


def get_last_fingerprint(conn: sqlite3.Connection, stage: str) -> Optional[str]:
    try:
        row = conn.execute(
            "SELECT last_success_fingerprint FROM analyze_state WHERE stage_name=?",
            (stage,),
        ).fetchone()
        if not row:
            return None
        try:
            return row["last_success_fingerprint"]
        except Exception:
            return row[0]
    except Exception:
        return None


def set_last_fingerprint(conn: sqlite3.Connection, stage: str, fingerprint: str) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO analyze_state(stage_name, last_success_fingerprint, last_success_at)
        VALUES (?, ?, ?)
        ON CONFLICT(stage_name) DO UPDATE SET
            last_success_fingerprint=excluded.last_success_fingerprint,
            last_success_at=excluded.last_success_at
        """,
        (stage, fingerprint, now),
    )
    conn.commit()


def clear_last_fingerprint(conn: sqlite3.Connection, stage: str) -> None:
    conn.execute("DELETE FROM analyze_state WHERE stage_name=?", (stage,))
    conn.commit()


def compute_config_hash(cfg: Config, args: argparse.Namespace) -> str:
    config_data = getattr(cfg, "config", {}) or {}
    relevant = {
        "library": config_data.get("library", {}),
        "artifacts": config_data.get("artifacts", {}),
        "cli": {
            "stages": args.stages,
            "max_tracks": args.max_tracks,
            "limit": args.limit,
            "out_dir": args.out_dir,
        },
    }
    return _hash_obj(relevant)


def _table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.OperationalError:
        return []
    cols = []
    for row in rows:
        try:
            cols.append(row["name"])
        except Exception:
            cols.append(row[1])
    cols.sort()
    return cols


def _taxonomy_version(ctx: Dict) -> str:
    """Current taxonomy YAML version, memoized per run (the YAML parses once).

    Stages that consume the taxonomy graph (apply/publish/genre-sim/artifacts)
    fold this into their fingerprint so a taxonomy growth invalidates the skip
    gate — otherwise a grown YAML with unchanged row counts fingerprint-same-skips
    (2026-07-02 incident: publish skipped after a GUI growth)."""
    v = ctx.get("_taxonomy_version")
    if v is None:
        from src.ai_genre_enrichment.layered_taxonomy import load_default_layered_taxonomy
        v = load_default_layered_taxonomy().version
        ctx["_taxonomy_version"] = v
    return v


def compute_stage_fingerprint(ctx: Dict, stage: str) -> str:
    """
    Build a small stable fingerprint for the inputs a stage depends on.
    Does not read files outside the DB/config.
    """
    conn = ctx["conn"]
    cfg_hash = ctx.get("config_hash", "")
    if stage == "scan":
        total_tracks = _safe_count(conn, "SELECT COUNT(*) FROM tracks WHERE file_path IS NOT NULL")
        max_mtime = _safe_count(conn, "SELECT MAX(COALESCE(file_mtime_ns, file_modified)) FROM tracks")
        key = {
            "stage": stage,
            "library_root": ctx.get("library_root"),
            "total_tracks": total_tracks,
            "max_mtime": max_mtime,
            "cols": _table_columns(conn, "tracks"),
        }
        return _hash_obj(key)

    if stage == "mbid":
        unknown = _safe_count(
            conn,
            "SELECT COUNT(*) FROM tracks WHERE COALESCE(mbid_status,'unknown') IN ('unknown','failed')"
        )
        markers = _safe_count(
            conn,
            "SELECT COUNT(*) FROM tracks WHERE musicbrainz_id IN ('__NO_MATCH__','__ERROR__','__REJECT__')"
        )
        key = {"stage": stage, "pending": unknown, "markers": markers, "cols": _table_columns(conn, "tracks")}
        return _hash_obj(key)

    if stage == "genres":
        missing_artists = _safe_count(
            conn,
            """
            SELECT COUNT(DISTINCT t.artist)
            FROM tracks t
            LEFT JOIN artist_genres g
              ON t.artist = g.artist
             AND g.source IN ('musicbrainz_artist', 'musicbrainz_artist_inherited')
            WHERE t.artist IS NOT NULL AND TRIM(t.artist) != ''
              AND t.file_path IS NOT NULL AND t.file_path != ''
              AND g.artist IS NULL
            """,
        )
        missing_albums = _safe_count(
            conn,
            """
            SELECT COUNT(*)
            FROM albums a
            LEFT JOIN (
                SELECT DISTINCT album_id FROM album_genres WHERE source = 'musicbrainz_release'
            ) g ON a.album_id = g.album_id
            WHERE g.album_id IS NULL
              AND a.album_id IN (
                  SELECT DISTINCT album_id
                  FROM tracks
                  WHERE file_path IS NOT NULL AND file_path != ''
                    AND album_id IS NOT NULL AND album != ''
              )
            """,
        )
        key = {
            "stage": stage,
            "missing_artists": missing_artists,
            "missing_albums": missing_albums,
            "artist_cols": _table_columns(conn, "artist_genres"),
            "album_cols": _table_columns(conn, "album_genres"),
        }
        return _hash_obj(key)

    if stage == "discogs":
        pending = _safe_count(
            conn,
            """
            SELECT COUNT(DISTINCT t.album_id)
            FROM tracks t
            LEFT JOIN albums a ON a.album_id = t.album_id
            WHERE t.album IS NOT NULL AND t.album != ''
              AND t.file_path IS NOT NULL AND t.file_path != ''
              AND COALESCE(a.discogs_status,'unknown') IN ('unknown','failed','no_match')
            """,
        )
        key = {
            "stage": stage,
            "pending": pending,
            "album_cols": _table_columns(conn, "albums"),
            "album_genre_cols": _table_columns(conn, "album_genres"),
        }
        return _hash_obj(key)

    if stage == "lastfm":
        total_albums = _safe_count(conn, "SELECT COUNT(DISTINCT album_id) FROM albums "
                                         "WHERE album_id IS NOT NULL AND album_id != ''")
        lastfm_pages = _sidecar_count(
            "SELECT COUNT(*) FROM ai_genre_source_pages WHERE source_type='lastfm_tags'")
        key = {"stage": stage, "total_albums": total_albums, "lastfm_pages": lastfm_pages}
        return _hash_obj(key)

    if stage == "sonic":
        pending = _safe_count(
            conn,
            "SELECT COUNT(*) FROM tracks WHERE file_path IS NOT NULL AND sonic_features IS NULL AND COALESCE(sonic_failed_at,0)=0"
        )
        has_features = _safe_count(
            conn,
            "SELECT COUNT(*) FROM tracks WHERE sonic_features IS NOT NULL"
        )
        key = {
            "stage": stage,
            "pending": pending,
            "has_features": has_features,
            "cols": _table_columns(conn, "tracks"),
        }
        return _hash_obj(key)

    if stage == "muq":
        # Universe = DB tracks with a file_path (what stage_muq actually embeds).
        # Keyed off the DB, not the artifact, so a freshly-scanned track flips this
        # fingerprint and the orchestrator re-runs muq in the same pass — before
        # the artifact rebuild that would otherwise hide the new track.
        #
        # ``config`` folds in artifacts.sonic_variant_override (via cfg_hash) so a
        # variant flip busts the cache too — otherwise stage_muq's variant gate
        # (skip unless active variant is 'muq') can cache-skip, then the
        # orchestrator never calls the stage again after flipping back to 'muq'
        # with the same track set, and the gate that would have let it run is
        # never reached.
        try:
            track_ids = sorted(
                str(r[0]) for r in conn.execute(
                    "SELECT track_id FROM tracks "
                    "WHERE file_path IS NOT NULL AND file_path != ''"
                ).fetchall()
            )
        except Exception:
            track_ids = []
        return _hash_obj({"stage": stage, "track_ids": track_ids, "config": cfg_hash})

    if stage in ("energy", "voice"):
        from src.analyze.energy_runner import load_energy_config
        pending, total = (_energy_pending if stage == "energy" else _voice_pending)(Path(ctx["out_dir"]))
        cfg = load_energy_config(ctx["config_path"])
        key = {"stage": stage, "pending": pending, "total": total,
               "workers": cfg.workers, "distro": cfg.distro, "python": cfg.python}
        return _hash_obj(key)

    if stage == "enrich":
        source_pages = _sidecar_count("SELECT COUNT(*) FROM ai_genre_source_pages")
        signatures = _sidecar_count("SELECT COUNT(*) FROM enriched_genre_signatures")
        assignments = _sidecar_count(
            "SELECT COUNT(*) FROM genre_graph_release_genre_assignments")
        key = {"stage": stage, "source_pages": source_pages,
               "signatures": signatures, "assignments": assignments}
        return _hash_obj(key)

    if stage == "adjudicate":
        total_albums = _safe_count(conn, "SELECT COUNT(*) FROM albums")
        done = _sidecar_count(
            "SELECT COUNT(DISTINCT album_id) FROM adjudications WHERE status='complete'")
        return _hash_obj({"stage": stage, "total_albums": total_albums, "done": done})
    if stage == "apply":
        complete = _sidecar_count(
            "SELECT COUNT(*) FROM adjudications WHERE status='complete'")
        return _hash_obj({"stage": stage, "complete": complete,
                          "taxonomy": _taxonomy_version(ctx)})

    if stage == "publish":
        side_assignments = _sidecar_count(
            "SELECT COUNT(*) FROM genre_graph_release_genre_assignments")
        published_rows = _safe_count(conn, "SELECT COUNT(*) FROM release_effective_genres")
        # taxonomy version: a GUI growth re-resolves ids at unchanged row counts,
        # so without this publish fingerprint-same-skips the re-publish.
        key = {"stage": stage, "side_assignments": side_assignments,
               "published_rows": published_rows,
               "taxonomy": _taxonomy_version(ctx)}
        return _hash_obj(key)

    if stage == "genre-sim":
        genre_rows = _safe_count(conn, "SELECT COUNT(*) FROM track_genres WHERE genre != '__EMPTY__'")
        artist_rows = _safe_count(conn, "SELECT COUNT(*) FROM artist_genres WHERE genre != '__EMPTY__'")
        album_rows = _safe_count(conn, "SELECT COUNT(*) FROM album_genres WHERE genre != '__EMPTY__'")
        out_path = Path(ctx["out_dir"]) / "genre_similarity_matrix.npz"
        out_mtime = int(out_path.stat().st_mtime) if out_path.exists() else 0
        key = {
            "stage": stage,
            "track_genres": genre_rows,
            "artist_genres": artist_rows,
            "album_genres": album_rows,
            "config": cfg_hash,
            "artifact_exists": out_path.exists(),
            "artifact_mtime": out_mtime,
            # graph similarity is built from the taxonomy — a growth must rebuild it
            "taxonomy": _taxonomy_version(ctx),
        }
        return _hash_obj(key)

    if stage == "artifacts":
        tracks_with_features = _safe_count(conn, "SELECT COUNT(*) FROM tracks WHERE sonic_features IS NOT NULL")
        genre_rows = _safe_count(conn, "SELECT COUNT(*) FROM track_genres WHERE genre != '__EMPTY__'")
        # When artifacts consume the published graph genres, a re-publish must
        # change this fingerprint (legacy artifacts never read that table).
        effective_genre_rows = None
        if _configured_genre_source(ctx) == "graph":
            effective_genre_rows = _safe_count(
                conn, "SELECT COUNT(*) FROM release_effective_genres"
            )
        out_path = Path(ctx["out_dir"]) / "data_matrices_step1.npz"
        out_mtime = int(out_path.stat().st_mtime) if out_path.exists() else 0
        key = {
            "stage": stage,
            "tracks_with_features": tracks_with_features,
            "track_genres": genre_rows,
            "effective_genre_rows": effective_genre_rows,
            "config": cfg_hash,
            "artifact_exists": out_path.exists(),
            "artifact_mtime": out_mtime,
            # a taxonomy growth re-bakes canonical names into the genre matrices
            # even when effective_genre_rows counts are unchanged
            "taxonomy": _taxonomy_version(ctx),
            # NOTE: manifest_mtime is deliberately NOT folded in. The manifest is
            # written AFTER this fingerprint is computed and stores the fingerprint
            # itself — folding its mtime made the fingerprint self-invalidating:
            # verify's manifest-vs-recomputed check could never match after a
            # rebuild, and the artifacts stage could never fingerprint_same-skip.
            # (Pre-existing since v3.2.0; surfaced by SP-B Task 10's acceptance gate.)
        }
        return _hash_obj(key)

    if stage == "genre-embedding":
        art = Path(ctx["out_dir"]) / "data_matrices_step1.npz"
        sc = Path(ctx["out_dir"]) / "data_matrices_step1_genre_emb_dim64.npz"
        key = {
            "stage": stage,
            "artifact_exists": art.exists(),
            "artifact_mtime": int(art.stat().st_mtime) if art.exists() else 0,
            "sidecar_exists": sc.exists(),
            "sidecar_mtime": int(sc.stat().st_mtime) if sc.exists() else 0,
            "config": cfg_hash,
        }
        return _hash_obj(key)

    if stage == "popularity":
        # Re-run when the qualifying-artist set or the Last.fm cache changes;
        # skip when the sidecar is already current. The stage's own pending-list
        # keeps the fetching incremental (only uncached artists are hit).
        qualifying = _safe_count(
            conn,
            "SELECT COUNT(*) FROM (SELECT artist_key FROM tracks "
            "WHERE artist_key IS NOT NULL AND artist_key <> '' "
            "GROUP BY artist_key HAVING COUNT(*) >= 8)",
        )
        # artist_top_tracks_cache now lives in its own popularity_cache.db, not
        # the genre-enrichment sidecar — count against that DB explicitly.
        from src.analyze.popularity_runner import popularity_cache_db_path
        cached = _sidecar_count(
            "SELECT COUNT(*) FROM artist_top_tracks_cache",
            db_path=Path(popularity_cache_db_path()),
        )
        sc = Path(ctx["out_dir"]) / "popularity" / "popularity_sidecar.npz"
        key = {
            "stage": stage,
            "qualifying_artists": qualifying,
            "cached_artists": cached,
            "sidecar_exists": sc.exists(),
            "sidecar_mtime": int(sc.stat().st_mtime) if sc.exists() else 0,
            "config": cfg_hash,
        }
        return _hash_obj(key)

    if stage == "verify":
        artifact_mtime = 0
        try:
            artifact_path = ctx["out_dir"] / "data_matrices_step1.npz"
            if artifact_path.exists():
                artifact_mtime = int(artifact_path.stat().st_mtime)
        except Exception:
            artifact_mtime = 0
        key = {"stage": stage, "artifact_mtime": artifact_mtime}
        return _hash_obj(key)

    return _hash_obj({"stage": stage})


def estimate_stage_units(ctx: Dict, stage: str) -> Tuple[Optional[int], Optional[str]]:
    """
    Estimate how many work items a stage will process for progress/ETA reporting.
    Returns (count, label) where count may be None if unknown.
    """
    conn = ctx["conn"]
    try:
        if stage == "scan":
            count = _safe_count(conn, "SELECT COUNT(*) FROM tracks WHERE file_path IS NOT NULL AND file_path != ''")
            return count, "tracks (existing footprint; filesystem discovery may differ)"
        if stage == "mbid":
            pending = _safe_count(
                conn,
                "SELECT COUNT(*) FROM tracks WHERE COALESCE(mbid_status,'unknown') IN ('unknown','failed')",
            )
            return pending, "tracks needing MBID"
        if stage == "genres":
            missing_artists = _safe_count(
                conn,
                """
                SELECT COUNT(DISTINCT t.artist)
                FROM tracks t
                LEFT JOIN artist_genres g
                  ON t.artist = g.artist
                 AND g.source IN ('musicbrainz_artist', 'musicbrainz_artist_inherited')
                WHERE t.artist IS NOT NULL AND TRIM(t.artist) != ''
                  AND t.file_path IS NOT NULL AND t.file_path != ''
                  AND g.artist IS NULL
                """,
            )
            missing_albums = _safe_count(
                conn,
                """
                SELECT COUNT(*)
                FROM albums a
                LEFT JOIN (
                    SELECT DISTINCT album_id FROM album_genres WHERE source = 'musicbrainz_release'
                ) g ON a.album_id = g.album_id
                WHERE g.album_id IS NULL
                  AND a.album_id IN (
                      SELECT DISTINCT album_id
                      FROM tracks
                      WHERE file_path IS NOT NULL AND file_path != ''
                        AND album_id IS NOT NULL AND album != ''
                  )
                """,
            )
            return missing_artists + missing_albums, "artist/album genre lookups"
        if stage == "discogs":
            pending = _safe_count(
                conn,
                """
                SELECT COUNT(DISTINCT t.album_id)
                FROM tracks t
                LEFT JOIN albums a ON a.album_id = t.album_id
                WHERE t.album IS NOT NULL AND t.album != ''
                  AND t.file_path IS NOT NULL AND t.file_path != ''
                  AND COALESCE(a.discogs_status,'unknown') IN ('unknown','failed','no_match')
                """,
            )
            return pending, "albums needing Discogs genres"
        if stage == "lastfm":
            # Count exactly what the stage would fetch: discover the releases and
            # subtract the same skip set the gate uses (pages + misses within TTL).
            # Earlier this compared album_id counts to source-page counts — wrong
            # granularity, so it could read 0 while the stage went on to fetch 500+.
            store = SidecarStore(str(ENRICHMENT_DB_PATH))
            store.initialize()
            skip = _lastfm_skip_keys(store, _lastfm_recheck_miss_days(ctx))
            releases = discover_releases(ctx["db_path"])
            pending = sum(1 for r in releases if r.release_key not in skip)
            return pending, "releases needing Last.fm tags"
        if stage == "enrich":
            source_pages = _sidecar_count("SELECT COUNT(DISTINCT release_key) "
                                          "FROM ai_genre_source_pages")
            return source_pages, "releases with source pages to enrich"
        if stage == "adjudicate":
            total = _safe_count(conn, "SELECT COUNT(*) FROM albums")
            done = _sidecar_count(
                "SELECT COUNT(DISTINCT album_id) FROM adjudications WHERE status='complete'")
            return max(0, total - done), "albums to adjudicate"
        if stage == "apply":
            complete = _sidecar_count("SELECT COUNT(*) FROM adjudications WHERE status='complete'")
            return complete, "adjudications to apply"
        if stage == "publish":
            total_albums = _safe_count(conn, "SELECT COUNT(*) FROM albums "
                                            "WHERE album_id IS NOT NULL AND album_id != ''")
            return total_albums, "albums to resolve into release_effective_genres"
        if stage == "sonic":
            pending = _safe_count(
                conn,
                "SELECT COUNT(*) FROM tracks WHERE file_path IS NOT NULL AND sonic_features IS NULL AND COALESCE(sonic_failed_at,0)=0",
            )
            return pending, "tracks needing sonic features"
        if stage == "genre-sim":
            rows = _safe_count(conn, "SELECT COUNT(*) FROM track_genres WHERE genre != '__EMPTY__'")
            return rows, "genre rows feeding similarity"
        if stage == "artifacts":
            tracks_with_features = _safe_count(
                conn, "SELECT COUNT(*) FROM tracks WHERE sonic_features IS NOT NULL"
            )
            return tracks_with_features, "tracks with sonic features for artifacts"
        if stage == "energy":
            from src.analyze.energy_runner import pending_energy
            pending, _total = pending_energy(Path(ctx["out_dir"]))
            return pending, "tracks needing energy descriptors"
        if stage == "voice":
            pending, _total = _voice_pending(Path(ctx["out_dir"]))
            return pending, "tracks needing a vocal scan"
    except Exception:
        return None, None
    return None, None


def summarize_items(result: Any) -> Optional[str]:
    """Render a human-friendly item count from a stage result."""
    if not isinstance(result, dict):
        return None
    preferred_keys = [
        "total",
        "scan_total",
        "total_tracks",
        "total_albums",
        "pending",
        "updated",
        "hits",
        "tracks",
    ]
    for key in preferred_keys:
        if key in result and result.get(key) is not None:
            try:
                return f"{int(result.get(key)):,}"
            except Exception:
                return str(result.get(key))
    return None


def _extract_processed_and_errors(stage: str, result: Any) -> Tuple[Optional[int], int, Optional[str]]:
    processed = None
    errors = 0
    top_err = None
    if isinstance(result, dict):
        if stage == "muq":
            endpoints = result.get("endpoints") or {}
            errors = int(result.get("failed", 0)) + int(endpoints.get("failed", 0))
            return int(result.get("pending", 0)) + int(endpoints.get("scanned", 0)), errors, "audio_errors" if errors else None
        if stage in ("energy", "voice"):
            # energy's total describes the persisted sidecar, including earlier scans.
            errors = int(result.get("error") or 0)
            return result.get("processed"), errors, "sidecar_track_errors" if errors else None
        for key in ("total", "scan_total", "pending", "hits", "updated"):
            if result.get(key) is not None:
                try:
                    processed = int(result.get(key))
                    break
                except Exception:
                    processed = None
        if stage == "verify":
            issues = result.get("issues") or []
            errors = len(issues)
            if issues:
                top_err = ",".join(issues[:3])
        elif "errors" in result and result.get("errors") is not None:
            try:
                errors = int(result.get("errors"))
            except Exception:
                errors = 0
        elif "misses" in result and result.get("misses") is not None:
            try:
                errors = len(result.get("misses") or [])
                top_err = "misses"
            except Exception:
                errors = 0
    return processed, errors, top_err


def _get_git_commit() -> Optional[str]:
    head = ROOT_DIR / ".git" / "HEAD"
    try:
        if not head.exists():
            return None
        content = head.read_text().strip()
        if content.startswith("ref:"):
            ref_path = content.split(" ", 1)[1].strip()
            ref_file = ROOT_DIR / ".git" / ref_path
            if ref_file.exists():
                return ref_file.read_text().strip()
        return content
    except Exception:
        return None

# ─────────────────────────────────────────────────────────────────────────────
# MusicBrainz MBID enrichment (optional)
# ─────────────────────────────────────────────────────────────────────────────

def stage_mbid(ctx: Dict) -> Dict:
    """
    Optional stage: fetch MusicBrainz recording MBIDs into metadata.db.
    Uses scripts/fetch_mbids_musicbrainz.py logic in-process to avoid file writes.
    Respects limit/force flags; default limit=200 to avoid hammering MB.
    """
    args = ctx["args"]
    db_path = ctx["db_path"]
    limit = args.limit if args.limit and args.limit > 0 else 200
    force = args.force
    force_no_match = getattr(args, "force_no_match", False)
    force_error = getattr(args, "force_error", False)
    force_reject = getattr(args, "force_reject", False)
    force_all = getattr(args, "force_all", False)

    # Import fetcher utilities
    from scripts.fetch_mbids_musicbrainz import (
        get_session,
        load_candidates,
        search_recording_relaxed,
        best_artist_similarity,
        similarity,
        NO_MATCH_MARKER,
        ERROR_MARKER,
        REJECT_MARKER,
    )

    conn = ctx["conn"]
    candidates = load_candidates(
        conn,
        limit,
        force,
        force_no_match,
        force_error,
        force_reject,
        force_all,
        artist_like=None,
    )
    logger.info("MBID stage: loaded %d candidates (force=%s)", len(candidates), force)

    prog = (
        ProgressLogger(
            logger,
            total=len(candidates),
            label="mbid",
            unit="tracks",
            interval_s=getattr(args, "progress_interval", 15.0),
            every_n=getattr(args, "progress_every", 500),
            verbose_each=bool(getattr(args, "verbose", False)),
        )
        if getattr(args, "progress", True)
        else None
    )
    session = get_session(timeout=10.0, max_retries=3)
    cur = conn.cursor()
    updated = 0
    skipped = 0
    errors = 0
    processed = 0

    last_call = 0.0
    for track_id, title, artist, duration_ms in candidates:
        processed += 1
        if prog:
            prog.update(detail=f"{artist} - {title}")
        elapsed = time.perf_counter() - last_call
        if elapsed < 1.1:
            time.sleep(1.1 - elapsed)
        try:
            rec = search_recording_relaxed(session, artist, title, duration_ms, tolerance_ms=4000)
            last_call = time.perf_counter()
            if rec:
                mbid = rec.get("id")
                mb_title = rec.get("title", "")
                mb_score = rec.get("score", 0)
                artist_credit = rec.get("artist-credit") or []
                credit_names = [ac.get("name") for ac in artist_credit if isinstance(ac, dict) and ac.get("name")]
                mb_artist = " & ".join(credit_names)
                mb_len = rec.get("length")
                dur_diff = None
                if duration_ms is not None and mb_len is not None:
                    dur_diff = abs(int(mb_len) - int(duration_ms))
                title_sim = similarity(title, mb_title)
                artist_sim = best_artist_similarity(artist, mb_artist or "")

                if artist_sim < 0.40 or title_sim < 0.55:
                    skipped += 1
                    cur.execute("UPDATE tracks SET musicbrainz_id = ? WHERE track_id = ?", (REJECT_MARKER, track_id))
                    continue
                if duration_ms is not None and mb_len is not None and dur_diff is not None and dur_diff > 4000:
                    skipped += 1
                    cur.execute("UPDATE tracks SET musicbrainz_id = ? WHERE track_id = ?", (REJECT_MARKER, track_id))
                    continue
                elif mb_len is None and not (mb_score >= 80 and artist_sim >= 0.7 and title_sim >= 0.7):
                    skipped += 1
                    cur.execute("UPDATE tracks SET musicbrainz_id = ? WHERE track_id = ?", (REJECT_MARKER, track_id))
                    continue

                cur.execute("UPDATE tracks SET musicbrainz_id = ? WHERE track_id = ?", (mbid, track_id))
                updated += cur.rowcount
            else:
                skipped += 1
                cur.execute("UPDATE tracks SET musicbrainz_id = ? WHERE track_id = ?", (NO_MATCH_MARKER, track_id))
        except Exception as exc:
            errors += 1
            logger.debug("MBID error for %s - %s: %s", artist, title, exc)
            cur.execute("UPDATE tracks SET musicbrainz_id = ? WHERE track_id = ?", (ERROR_MARKER, track_id))
            last_call = time.perf_counter()

        if processed % 200 == 0:
            conn.commit()

    conn.commit()
    if prog:
        prog.finish(detail=f"MBID stage processed {processed:,} tracks")
    logger.info("MBID stage: updated=%d skipped=%d errors=%d", updated, skipped, errors)
    return {"updated": updated, "skipped": skipped, "errors": errors, "total": len(candidates)}


def stage_scan(ctx: Dict) -> Dict:
    """
    Run filesystem scan (incremental by default) and report counts.
    Uses LibraryScanner to pull new/modified files into the DB.
    """
    args = ctx["args"]
    quick = not args.force  # default: incremental; --force triggers full scan
    limit = args.limit if args.limit and args.limit > 0 else None

    cur = ctx["conn"].cursor()
    file_genres_before = None
    try:
        cur.execute("SELECT COUNT(*) AS c FROM track_genres WHERE source = 'file'")
        file_genres_before = cur.fetchone()["c"]
    except sqlite3.OperationalError:
        file_genres_before = None

    # Honor the orchestrator's resolved db_path (from --db-path / config) instead of
    # letting LibraryScanner fall back to its ROOT_DIR/data/metadata.db default —
    # that default ignored --db-path entirely (a silent "looks-wired-but-isn't" gap).
    scanner = LibraryScanner(config_path=ctx["config_path"], db_path=ctx["db_path"])
    scan_stats = scanner.run(
        quick=quick,
        limit=limit,
        cleanup=True,  # Always cleanup missing files during analyze pipeline
        progress=getattr(args, "progress", True),
        progress_interval=getattr(args, "progress_interval", 15.0),
        progress_every=getattr(args, "progress_every", 500),
        verbose_each=bool(getattr(args, "verbose", False)),
    ) or {"total": 0, "new": 0, "updated": 0, "failed": 0}
    scanner.close()

    cur.execute("SELECT COUNT(*) AS c FROM tracks WHERE file_path IS NOT NULL")
    total = cur.fetchone()["c"]
    cur.execute("SELECT COUNT(*) AS c FROM tracks WHERE sonic_features IS NULL AND file_path IS NOT NULL")
    pending_sonic = cur.fetchone()["c"]
    total_artists = None
    artists_with = None
    try:
        cur.execute("SELECT COUNT(DISTINCT artist) AS c FROM tracks WHERE artist IS NOT NULL")
        total_artists = cur.fetchone()["c"]
        cur.execute("SELECT COUNT(DISTINCT artist) AS c FROM artist_genres")
        artists_with = cur.fetchone()["c"]
    except sqlite3.OperationalError:
        logger.warning("Normalized genre tables missing; scan will report sonic stats only.")
    file_genres_after = None
    file_genres_delta = None
    if file_genres_before is not None:
        try:
            cur.execute("SELECT COUNT(*) AS c FROM track_genres WHERE source = 'file'")
            file_genres_after = cur.fetchone()["c"]
            file_genres_delta = file_genres_after - file_genres_before
        except sqlite3.OperationalError:
            file_genres_after = None
            file_genres_delta = None

    return {
        "total_tracks": total,
        "pending_sonic": pending_sonic,
        "artists_with_genres": artists_with,
        "total_artists": total_artists,
        "scan_total": scan_stats.get("total", 0),
        "scan_new": scan_stats.get("new", 0),
        "scan_updated": scan_stats.get("updated", 0),
        "scan_failed": scan_stats.get("failed", 0),
        "file_genres_before": file_genres_before,
        "file_genres_after": file_genres_after,
        "file_genres_delta": file_genres_delta,
        "orphaned": scan_stats.get("orphaned", {}),
        "skipped": False,
    }


def stage_genres(ctx: Dict) -> Dict:
    db_path = ctx["db_path"]
    args = ctx["args"]
    limit = args.limit
    force = args.force

    conn = ctx["conn"]
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT COUNT(DISTINCT t.artist) AS c
            FROM tracks t
            LEFT JOIN artist_genres g
              ON t.artist = g.artist
             AND g.source IN ('musicbrainz_artist', 'musicbrainz_artist_inherited')
            WHERE t.artist IS NOT NULL AND TRIM(t.artist) != ''
              AND t.file_path IS NOT NULL AND t.file_path != ''
              AND g.artist IS NULL
            """
        )
        missing_artists = cur.fetchone()["c"]
        cur.execute(
            """
            SELECT COUNT(*) AS c
            FROM albums a
            LEFT JOIN (
                SELECT DISTINCT album_id FROM album_genres WHERE source = 'musicbrainz_release'
            ) g ON a.album_id = g.album_id
            WHERE g.album_id IS NULL
              AND a.album_id IN (
                  SELECT DISTINCT album_id
                  FROM tracks
                  WHERE file_path IS NOT NULL AND file_path != ''
                    AND album_id IS NOT NULL AND album != ''
              )
            """
        )
        missing_albums = cur.fetchone()["c"]
        cur.execute(
            """
            SELECT COUNT(*) AS c
            FROM artist_genres
            WHERE source IN ('musicbrainz_artist', 'musicbrainz_artist_inherited')
              AND genre != '__EMPTY__'
            """
        )
        artist_genres_before = cur.fetchone()["c"]
        cur.execute(
            """
            SELECT COUNT(*) AS c
            FROM album_genres
            WHERE source = 'musicbrainz_release'
              AND genre != '__EMPTY__'
            """
        )
        album_genres_before = cur.fetchone()["c"]
    except sqlite3.OperationalError:
        logger.warning("Normalized genre tables missing; skipping genres stage.")
        return {"skipped": True, "reason": "missing_normalized_tables"}

    if not force and missing_artists == 0 and missing_albums == 0:
        logger.info("Skipping genres stage (no missing artists/albums; use --force to re-run)")
        return {
            "missing_artists": missing_artists,
            "missing_albums": missing_albums,
            "added_artist_genres": 0,
            "added_album_genres": 0,
            "skipped": True,
        }

    updater = NormalizedGenreUpdater(config_path=ctx["config_path"], db_path=db_path)
    pass_kwargs = dict(
        limit=limit,
        progress=getattr(args, "progress", True),
        progress_interval=getattr(args, "progress_interval", 15.0),
        progress_every=getattr(args, "progress_every", 500),
        verbose_each=bool(getattr(args, "verbose", False)),
        cancellation_check=ctx.get("cancellation_check"),
    )
    try:
        artist_stats = updater.update_artist_genres(**pass_kwargs)
        if artist_stats.get("aborted"):
            logger.warning("Skipping the album genre pass: MusicBrainz is unavailable.")
            album_stats = {"total": 0, "failed": 0, "rejected": 0, "aborted": True}
        else:
            album_stats = updater.update_album_genres(**pass_kwargs)
    finally:
        updater.close()
    request_failures = artist_stats["failed"] + album_stats["failed"]
    # A request MusicBrainz refused outright (HTTP 400) cannot succeed on a retry.
    retryable_failures = request_failures - artist_stats.get("rejected", 0) - album_stats.get("rejected", 0)

    cur = conn.cursor()
    cur.execute(
        """
        SELECT COUNT(*) AS c
        FROM artist_genres
        WHERE source IN ('musicbrainz_artist', 'musicbrainz_artist_inherited')
          AND genre != '__EMPTY__'
        """
    )
    artist_genres_after = cur.fetchone()["c"]
    cur.execute(
        """
        SELECT COUNT(*) AS c
        FROM album_genres
        WHERE source = 'musicbrainz_release'
          AND genre != '__EMPTY__'
        """
    )
    album_genres_after = cur.fetchone()["c"]
    cur.execute(
        """
        SELECT COUNT(DISTINCT t.artist) AS c
        FROM tracks t
        LEFT JOIN artist_genres g
          ON t.artist = g.artist
         AND g.source IN ('musicbrainz_artist', 'musicbrainz_artist_inherited')
        WHERE t.artist IS NOT NULL AND TRIM(t.artist) != ''
          AND t.file_path IS NOT NULL AND t.file_path != ''
          AND g.artist IS NULL
        """
    )
    missing_artists_after = cur.fetchone()["c"]
    cur.execute(
        """
        SELECT COUNT(*) AS c
        FROM albums a
        LEFT JOIN (
            SELECT DISTINCT album_id FROM album_genres WHERE source = 'musicbrainz_release'
        ) g ON a.album_id = g.album_id
        WHERE g.album_id IS NULL
          AND a.album_id IN (
              SELECT DISTINCT album_id
              FROM tracks
              WHERE file_path IS NOT NULL AND file_path != ''
                AND album_id IS NOT NULL AND album != ''
          )
        """
    )
    missing_albums_after = cur.fetchone()["c"]

    return {
        "missing_artists": missing_artists_after,
        "missing_albums": missing_albums_after,
        "added_artist_genres": max(0, artist_genres_after - artist_genres_before),
        "added_album_genres": max(0, album_genres_after - album_genres_before),
        "skipped": False,
        "errors": request_failures,
        # Failed lookups were not recorded as "no genres"; leave the stage unrecorded so the
        # next run tries them again instead of skipping on an unchanged fingerprint.
        "retry_next_run": retryable_failures > 0,
    }


def stage_discogs(ctx: Dict) -> Dict:
    """
    Fetch Discogs genres/styles for library albums. Complements MusicBrainz
    data with additional genre sources.

    Optional: DISCOGS_TOKEN environment variable or discogs.token in config.yaml.
    Missing token skips loudly ({"skipped": True, "reason": ...}) instead of
    raising — a fresh install without a token must not abort analysis. A
    configured-but-broken client (bad token, unreachable API) still raises.
    Get token from: https://www.discogs.com/settings/developers (personal user token)
    """
    db_path = ctx["db_path"]
    config_path = ctx["config_path"]
    args = ctx["args"]

    conn = ctx["conn"]
    discogs_before = None
    try:
        discogs_before = conn.execute(
            """
            SELECT COUNT(*) FROM album_genres
            WHERE source IN ('discogs_release', 'discogs_master')
              AND genre != '__EMPTY__'
            """
        ).fetchone()[0]
    except sqlite3.OperationalError:
        discogs_before = None

    # Check if Discogs token is available - REQUIRED for production
    token = os.getenv("DISCOGS_TOKEN") or load_config_token(Path(config_path) if config_path else None)
    if not token:
        reason = ("Discogs not configured — discogs genre/style tags unavailable "
                   "(set discogs.token in config.yaml to enable; get one from "
                   "https://www.discogs.com/settings/developers)")
        logger.info(reason)
        return {"skipped": True, "reason": reason}

    # Try to create Discogs client
    try:
        client = DiscogsClient(token)
    except Exception as exc:
        msg = f"Failed to initialize Discogs client: {exc}"
        logger.error(msg)
        raise RuntimeError(msg)

    # Check album_genres table exists
    try:
        already_processed = conn.execute(
            "SELECT COUNT(DISTINCT album_id) FROM album_genres WHERE source IN ('discogs_release', 'discogs_master')"
        ).fetchone()[0]
    except sqlite3.OperationalError as exc:
        msg = f"album_genres table missing or inaccessible: {exc}"
        logger.error(msg)
        raise RuntimeError(msg)

    # Check how many albums need Discogs processing
    try:
        total_albums_count = conn.execute(
            """
            SELECT COUNT(DISTINCT album_id)
            FROM tracks
            WHERE album IS NOT NULL AND album != ''
              AND file_path IS NOT NULL AND file_path != ''
            """
        ).fetchone()[0]

        # Count albums that DON'T have Discogs data yet
        albums_needing_discogs = conn.execute(
            """
            SELECT COUNT(DISTINCT t.album_id)
            FROM tracks t
            WHERE t.album IS NOT NULL AND t.album != ''
              AND t.file_path IS NOT NULL AND t.file_path != ''
            AND t.album_id NOT IN (
                SELECT DISTINCT album_id FROM album_genres
                WHERE source IN ('discogs_release','discogs_master')
            )
            """
        ).fetchone()[0]
    except sqlite3.OperationalError:
        total_albums_count = 0
        albums_needing_discogs = 0

    # If all albums already processed and not forcing, skip this stage
    if albums_needing_discogs == 0 and not args.force:
        logger.info(
            "Skipping Discogs stage: all %d albums already have Discogs data (use --force to recheck)",
            total_albums_count
        )
        return {
            "skipped": False,
            "total_albums": total_albums_count,
            "hits": already_processed,
            "misses": 0,
            "added_discogs_genres": 0,
            "reason": "all_processed",
        }

    logger.info("Starting Discogs genre fetcher (already processed: %d/%d albums)...", already_processed, total_albums_count)

    misses = []
    total_hits = 0
    total_albums = 0

    try:
        # Get ALL albums, but we'll filter in the loop
        albums_list = list(iter_albums(conn, None, args.limit, None))
        total_to_process = len(albums_list)

        if total_to_process == 0:
            logger.info("No albums found in library to process")
            return {
                "skipped": False,
                "total_albums": 0,
                "hits": 0,
                "misses": 0,
                "added_discogs_genres": 0,
                "reason": "no_albums",
            }

        # Only process albums that need Discogs data
        albums_to_fetch = []
        for album in albums_list:
            has_data, has_empty = discogs_status(conn, album.album_id)

            # Process if: no data and (not empty marker OR force)
            if not has_data and (not has_empty or args.force):
                albums_to_fetch.append(album)
            # Also process empty markers if forced
            elif has_empty and args.force:
                albums_to_fetch.append(album)

        if len(albums_to_fetch) == 0:
            logger.info("No new albums to fetch from Discogs (all %d have data or are marked empty)", total_to_process)
            return {
                "skipped": False,
                "total_albums": total_to_process,
                "hits": 0,
                "misses": 0,
                "added_discogs_genres": 0,
                "reason": "none_to_process",
            }

        logger.info("Processing %d albums needing Discogs data (of %d total)...", len(albums_to_fetch), total_to_process)

        prog = (
            ProgressLogger(
                logger,
                total=len(albums_to_fetch),
                label="discogs",
                unit="albums",
                interval_s=getattr(args, "progress_interval", 15.0),
                every_n=getattr(args, "progress_every", 500),
                verbose_each=bool(getattr(args, "verbose", False)),
            )
            if getattr(args, "progress", True)
            else None
        )

        for idx, album in enumerate(albums_to_fetch, start=1):
            total_albums += 1
            if prog:
                prog.update(detail=f"{album.artist} - {album.title}")

            try:
                match = best_match(client, album, threshold=0.55, strict_artist=False)
            except Exception as exc:
                logger.debug("Discogs search failed for %s - %s: %s", album.artist, album.title, exc)
                misses.append((album, "search_error", str(exc)))
                continue

            if not match:
                logger.debug("Discogs no match for %s - %s", album.artist, album.title)
                upsert_album_genres(conn, album.album_id, ["__EMPTY__"], "discogs_release", args.dry_run)
                misses.append((album, "no_match", ""))
                continue

            release_id = match.get("id")
            master_id = match.get("master_id")

            try:
                genres, styles = fetch_genres(client, release_id, master_id)
            except Exception as exc:
                logger.debug("Discogs fetch failed for %s - %s: %s", album.artist, album.title, exc)
                misses.append((album, "fetch_error", str(exc)))
                continue

            norm_genres = [normalize_tag(g) for g in genres if g]
            norm_styles = [normalize_tag(s) for s in styles if s]

            # Write to database
            upsert_album_genres(conn, album.album_id, norm_genres, "discogs_release", args.dry_run)
            if master_id and norm_styles:
                upsert_album_genres(conn, album.album_id, norm_styles, "discogs_master", args.dry_run)

            total_hits += 1

    except Exception as exc:
        logger.error("Discogs stage failed: %s", exc)
        raise RuntimeError(f"Discogs stage failed: {exc}") from exc

    if prog:
        prog.finish(detail=f"Discogs processed {total_albums:,} albums")

    logger.info("Discogs stage complete: %d albums processed, %d hits, %d misses", total_albums, total_hits, len(misses))

    discogs_after = None
    added_discogs_genres = 0
    if discogs_before is not None:
        try:
            discogs_after = conn.execute(
                """
                SELECT COUNT(*) FROM album_genres
                WHERE source IN ('discogs_release', 'discogs_master')
                  AND genre != '__EMPTY__'
                """
            ).fetchone()[0]
            added_discogs_genres = max(0, discogs_after - discogs_before)
        except sqlite3.OperationalError:
            added_discogs_genres = 0

    return {
        "skipped": False,
        "total_albums": total_albums,
        "hits": total_hits,
        "misses": len(misses),
        "added_discogs_genres": added_discogs_genres,
    }


def _resolve_lastfm_api_key(ctx: Dict) -> Optional[str]:
    """Resolve the Last.fm API key from args, env, or config (in that order)."""
    args = ctx["args"]
    key = getattr(args, "lastfm_api_key", None) or os.environ.get("LASTFM_API_KEY")
    if key:
        return key
    try:
        return Config(ctx["config_path"]).lastfm_api_key or None
    except Exception:
        return None


def _lastfm_recheck_miss_days(ctx: Dict) -> int:
    """Days a Last.fm 'miss' is skipped before a retry (config lastfm.recheck_miss_days)."""
    try:
        return int(Config(ctx["config_path"]).lastfm_recheck_miss_days)
    except Exception:
        return 30


def _lastfm_skip_keys(store: SidecarStore, recheck_days: int) -> set:
    """release_keys the lastfm stage skips: stored pages (hits) + misses within TTL.

    Single source of truth for both the actual stage gate and the up-front
    pending estimate, so the two can't drift apart. Misses older than
    ``recheck_days`` are intentionally NOT skipped (they age out and get retried).
    """
    skip = store.release_keys_with_source_type("lastfm_tags")
    if recheck_days > 0:
        cutoff_iso = (
            datetime.now(timezone.utc) - timedelta(days=recheck_days)
        ).replace(microsecond=0).isoformat()
        skip = skip | store.release_keys_attempted(
            "lastfm_tags", status="miss", newer_than_iso=cutoff_iso
        )
    return skip


def stage_lastfm(ctx: Dict) -> Dict:
    """Fetch Last.fm top tags into the sidecar for releases that lack them.

    No LLM. Deterministic classification only (adjudicate=False); the `enrich`
    stage owns AI adjudication. Missing API key skips loudly
    ({"skipped": True, "reason": ...}) instead of raising — like discogs, a
    fresh install without a key must not abort analysis. A configured-but-broken
    client (bad key, unreachable API) still raises.
    """
    import time

    args = ctx["args"]
    api_key = _resolve_lastfm_api_key(ctx)
    if not api_key:
        return {"skipped": True,
                "reason": "Last.fm not configured — lastfm tags and popularity features unavailable "
                          "(set lastfm.api_key in config.yaml to enable)"}

    store = SidecarStore(str(ENRICHMENT_DB_PATH))
    store.initialize()

    limit = args.limit if args.limit and args.limit > 0 else None
    releases = discover_releases(ctx["db_path"], limit=limit)
    if not releases:
        return {"skipped": True, "reason": "no_releases", "extracted": 0}

    # Skip releases we've already handled: those with a stored page (a hit) and
    # those that returned no tags within the recheck window (a recent miss).
    # Without the miss-cache, every empty release was re-fetched on every run —
    # the same ~500 albums, forever. Misses age out after recheck_miss_days so a
    # release that gets tagged later is still picked up. The estimate uses the
    # same _lastfm_skip_keys helper, so "pending=N" up front matches what runs.
    have_pages = store.release_keys_with_source_type("lastfm_tags")
    recheck_days = _lastfm_recheck_miss_days(ctx)
    skip = _lastfm_skip_keys(store, recheck_days)
    pending = [r for r in releases if args.force or r.release_key not in skip]
    skipped_keys = {r.release_key for r in releases} - {r.release_key for r in pending}
    skipped_existing = len(skipped_keys & have_pages)
    skipped_recent_miss = len(skipped_keys - have_pages)
    if not pending:
        logger.info(
            "Skipping lastfm stage (all %d releases handled: %d scraped, %d recent miss)",
            len(releases), skipped_existing, skipped_recent_miss,
        )
        return {"skipped": True, "reason": "all_scraped", "extracted": 0,
                "skipped_existing": skipped_existing,
                "skipped_recent_miss": skipped_recent_miss}

    prog = (
        ProgressLogger(
            logger, total=len(pending), label="lastfm", unit="releases",
            interval_s=getattr(args, "progress_interval", 15.0),
            every_n=getattr(args, "progress_every", 500),
            verbose_each=bool(getattr(args, "verbose", False)),
        )
        if getattr(args, "progress", True) else None
    )

    extracted = empty = failed = 0
    for release in pending:
        if prog:
            prog.update(detail=release.release_key)
        try:
            tags = fetch_lastfm_tags(
                artist=release.normalized_artist,
                album=release.normalized_album or None,
                api_key=api_key,
                limit=20,
            )
            if not tags:
                # Record the miss so reruns skip it for recheck_miss_days instead
                # of re-fetching it every time. (Exceptions below are NOT recorded
                # — a network blip should retry, only a real "no tags" answer skips.)
                store.record_source_attempt(release.release_key, "lastfm_tags", "miss")
                empty += 1
                time.sleep(0.25)
                continue
            album_segment = f"/album/{release.normalized_album}" if release.normalized_album else ""
            source_url = f"lastfm://artist/{release.normalized_artist}{album_segment}"
            page_id = store.upsert_source_page(
                release_key=release.release_key,
                normalized_artist=release.normalized_artist,
                normalized_album=release.normalized_album,
                album_id=release.album_id,
                source_url=source_url,
                source_type="lastfm_tags",
                identity_status="confirmed",
                identity_confidence=0.9,
                evidence_summary="Last.fm top tags via API.",
            )
            store.replace_source_tags(page_id, tags)
            store.classify_source_tags(page_id, adjudicate=False, model=None)
            store.record_source_attempt(release.release_key, "lastfm_tags", "hit", source_url)
            extracted += 1
        except Exception as exc:  # network blip / API error — log and continue
            failed += 1
            logger.warning("Last.fm failed for %s: %s", release.release_key, exc)
        time.sleep(0.25)  # ~5 req/s courtesy limit

    if prog:
        prog.finish(detail=f"lastfm extracted {extracted:,} of {len(pending):,}")
    logger.info(
        "lastfm stage: extracted=%d empty=%d failed=%d skipped_existing=%d "
        "skipped_recent_miss=%d (recheck_miss_days=%d)",
        extracted, empty, failed, skipped_existing, skipped_recent_miss, recheck_days,
    )
    return {"skipped": False, "extracted": extracted, "empty": empty,
            "failed": failed, "skipped_existing": skipped_existing,
            "skipped_recent_miss": skipped_recent_miss,
            "total": len(pending), "errors": failed}


def _pending_pages_for_releases(store: SidecarStore, release_keys: list[str]) -> List[Tuple[str, int]]:
    """[(release_key, source_page_id)] for all source pages of the given releases."""
    if not release_keys:
        return []
    pairs: List[Tuple[str, int]] = []
    with store.connect() as conn:
        placeholders = ",".join("?" for _ in release_keys)
        rows = conn.execute(
            f"SELECT release_key, source_page_id FROM ai_genre_source_pages "
            f"WHERE release_key IN ({placeholders}) ORDER BY source_page_id",
            release_keys,
        ).fetchall()
    for row in rows:
        pairs.append((row[0], int(row[1])))
    return pairs


def _uncached_review_only_tags(store: SidecarStore, page_ids: List[int]) -> List[Tuple[str, str]]:
    """Distinct (raw_tag, normalized_tag) review_only tags not yet in the adjudication cache.

    Re-derives classification from the raw tag via the canonical classifier (the
    same classify_source_tag that classify_source_tags uses), so this depends
    only on ai_genre_source_tags (columns: source_tag_id, raw_tag, source_page_id).
    """
    from src.ai_genre_enrichment.tag_classification import classify_source_tag

    if not page_ids:
        return []
    seen: dict[str, str] = {}
    with store.connect() as conn:
        placeholders = ",".join("?" for _ in page_ids)
        rows = conn.execute(
            f"SELECT raw_tag FROM ai_genre_source_tags "
            f"WHERE source_page_id IN ({placeholders})",
            page_ids,
        ).fetchall()
    for (raw_tag,) in rows:
        c = classify_source_tag(raw_tag)
        norm = c.normalized_tag
        if (
            c.classification == "review_only"
            and norm
            and norm not in seen
            and store.lookup_cached_adjudication(norm) is None
        ):
            seen[norm] = raw_tag
    return [(raw, norm) for norm, raw in seen.items()]


def _enrich_materialization_action(
    *, force: bool, has_assignments: bool, stored_fp: Optional[str], current_fp: str
) -> str:
    """Decide whether to (re)materialize a release in the incremental enrich.

    Returns "materialize" | "adopt" | "skip":
      - force                       -> materialize (deliberate full re-derive)
      - no existing assignments     -> materialize (new music; new fusion applies)
      - assignments, no stored fp   -> adopt (first incremental run: keep the
                                       existing/surgical state, record baseline)
      - stored fp == current fp     -> skip (evidence unchanged)
      - stored fp != current fp     -> materialize (evidence genuinely changed)
    """
    if force or not has_assignments:
        return "materialize"
    if stored_fp is None:
        return "adopt"
    return "skip" if stored_fp == current_fp else "materialize"


def _release_evidence_fingerprint(store: Any, release: Any) -> str:
    """Stable hash of everything that feeds fuse_release_evidence for a release.

    Covers sidecar source tags + their classification/domain, accepted enriched
    genres, model-prior terms, and the release payload's existing file/MB/Discogs
    genres. Unchanged inputs -> unchanged hash -> enrich skips the release; any
    real evidence change flips the hash and triggers re-materialization through
    the current fusion policy.
    """
    rk = release.release_key
    terms = sorted(
        (
            str(r.get("source_type")),
            str(r.get("source_domain") or ""),
            str(r.get("term")),
            str(r.get("mapping_status") or ""),
            round(float(r.get("confidence") or 0.0), 4),
            str(r.get("classifier") or ""),
        )
        for r in store.hybrid_source_terms_for_release(rk)
    )
    enriched = sorted(
        str(r.get("genre")) for r in store.accepted_enriched_genres_for_release(rk)
    )
    priors = sorted(
        (
            str(r.get("normalized_term")),
            str(r.get("mapping_status") or ""),
            round(float(r.get("confidence") or 0.0), 4),
        )
        for r in store.latest_model_prior_terms_for_release(rk)
    )
    existing = {
        k: sorted(v)
        for k, v in sorted((getattr(release, "existing_genres_by_source", {}) or {}).items())
    }
    payload = json.dumps(
        {"terms": terms, "enriched": enriched, "priors": priors, "existing": existing},
        sort_keys=True,
        default=str,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def stage_enrich(ctx: Dict) -> Dict:
    """Adjudicate unknown tags (chunked Claude calls) and materialize graph genres.

    Writes only to the enrichment sidecar. De-duplicates unknown tags library-wide:
    a tag is sent to Claude once, cached, then reused across every release.
    Raises if the LLM backend fails (explicitly-requested work that cannot run is
    an error, not a silent skip).
    """
    args = ctx["args"]
    store = SidecarStore(str(ENRICHMENT_DB_PATH))
    store.initialize()

    limit = args.limit if args.limit and args.limit > 0 else None
    releases = discover_releases(ctx["db_path"], limit=limit)
    by_key = {r.release_key: r for r in releases}
    page_pairs = _pending_pages_for_releases(store, list(by_key.keys()))
    if not page_pairs:
        logger.info("Skipping enrich stage (no source pages to enrich)")
        return {"skipped": True, "reason": "no_source_pages", "releases_enriched": 0}

    page_ids = [pid for _, pid in page_pairs]
    pending_keys = sorted({rk for rk, _ in page_pairs})

    # Pre-pass: deterministic classification populates known tags + cache hits.
    for _, page_id in page_pairs:
        store.classify_source_tags(page_id, adjudicate=False, model=None)

    # Collect distinct uncached review_only tags across ALL pending pages, adjudicate
    # in chunks, and cache definitive results so per-release classification is cache-only.
    unknown = _uncached_review_only_tags(store, page_ids)
    model = getattr(args, "model", None) or resolve_enrichment_model(None)
    chunk_size = max(1, int(getattr(args, "enrich_chunk_size", 50)))
    injected_client = getattr(args, "enrich_client", None)
    tags_adjudicated = 0
    chunks_used = 0
    enriched = 0
    skipped = 0
    assignments = 0
    provider = get_enrichment_provider(ctx.get("config_path"))
    if provider in ("zero_touch", "skip"):
        # SP-1 (ship-approved 2026-07-06): zero-touch/skip gate only the LLM
        # adjudication of leftover unknown tags. The deterministic pre-pass
        # above still ran; leftover unknowns are treated as permanently
        # unmapped ("whiff honestly") instead of paying for a Claude call.
        logger.info(
            "enrich stage: provider=%s — skipping Claude adjudication of %d "
            "leftover unknown tag(s); treated as permanently unmapped.",
            provider, len(unknown),
        )
    else:
        for i in range(0, len(unknown), chunk_size):
            chunk = unknown[i:i + chunk_size]
            try:
                results = adjudicate_tags(chunk, model=model, client=injected_client)
            except RuntimeError as exc:
                exc_str = str(exc)
                if any(pat in exc_str for pat in _TRANSIENT_CLAUDE_PATTERNS):
                    logger.warning(
                        "enrich stage: transient Claude failure — pausing cleanly "
                        "(cache preserved, re-run will resume). Reason: %s", exc_str,
                    )
                    return {
                        "skipped": False,
                        "paused": True,
                        "pause_reason": exc_str,
                        "releases_enriched": enriched,
                        "releases_skipped_unchanged": skipped,
                        "tags_adjudicated": tags_adjudicated,
                        "chunks_used": chunks_used,
                        "genre_assignments": assignments,
                        "total": enriched,
                    }
                raise
            chunks_used += 1
            for norm, decision in results.items():
                classification = decision.get("classification")
                if classification and classification != "review_only":
                    store.cache_adjudication(
                        normalized_tag=norm,
                        classification=classification,
                        confidence=float(decision.get("confidence", 0.0)),
                        classifier="ai",
                    )
                    tags_adjudicated += 1

    # Per-release: re-classify (cache hits now), rebuild signatures, fuse, materialize.
    from src.ai_genre_enrichment.layered_taxonomy import load_default_layered_taxonomy
    from src.ai_genre_enrichment.layered_assignment import materialize_layered_assignments
    from src.ai_genre_enrichment.hybrid_evidence import fuse_release_evidence

    taxonomy = load_default_layered_taxonomy()
    store.upsert_layered_taxonomy(taxonomy)

    pages_by_release: dict[str, List[int]] = {}
    for rk, pid in page_pairs:
        pages_by_release.setdefault(rk, []).append(pid)

    prog = (
        ProgressLogger(
            logger, total=len(pending_keys), label="enrich", unit="releases",
            interval_s=getattr(args, "progress_interval", 15.0),
            every_n=getattr(args, "progress_every", 500),
            verbose_each=bool(getattr(args, "verbose", False)),
        )
        if getattr(args, "progress", True) else None
    )

    # Incremental: only (re)materialize NEW music or releases whose evidence
    # actually changed. Existing releases are left exactly as they are (the
    # surgical/published state) unless --force. This stops a routine analyze
    # run from wholesale re-deriving the library and undoing targeted genre
    # fixes (2026-06-13 incident). The current fusion policy still applies to
    # every release that IS materialized — new music gets the better rules.
    force = bool(getattr(args, "force", False))
    for rk in pending_keys:
        release = by_key.get(rk)
        if release is None:
            continue
        if prog:
            prog.update(detail=rk)
        for pid in pages_by_release.get(rk, []):
            store.classify_source_tags(pid, adjudicate=False, model=None)
        store.rebuild_enriched_genres_for_release(rk)
        current_fp = _release_evidence_fingerprint(store, release)
        action = _enrich_materialization_action(
            force=force,
            has_assignments=store.has_genre_assignments(rk),
            stored_fp=store.materialization_fingerprint(rk),
            current_fp=current_fp,
        )
        if action != "materialize":
            if action == "adopt":
                store.set_materialization_fingerprint(rk, current_fp)
            skipped += 1
            continue
        fused = fuse_release_evidence(store, release)
        summary = materialize_layered_assignments(
            store, release_id=rk, artist=release.normalized_artist,
            album=release.normalized_album, report=fused, taxonomy=taxonomy,
        )
        store.set_materialization_fingerprint(rk, current_fp)
        assignments += summary.genre_assignment_count
        enriched += 1

    if prog:
        prog.finish(detail=f"materialized {enriched:,} releases ({skipped:,} unchanged)")
    logger.info(
        "enrich stage: materialized=%d skipped_unchanged=%d tags_adjudicated=%d chunks=%d assignments=%d",
        enriched, skipped, tags_adjudicated, chunks_used, assignments,
    )
    return {"skipped": False, "releases_enriched": enriched,
            "releases_skipped_unchanged": skipped,
            "tags_adjudicated": tags_adjudicated, "chunks_used": chunks_used,
            "genre_assignments": assignments, "total": enriched}


def stage_adjudicate(ctx: Dict) -> Dict:
    """Album-grain Sonnet adjudication. One call per new album -> sidecar checkpoint.

    Scan-each-release-once: skips albums already complete under the current prompt_version
    (NOT keyed on input_hash — apply/publish drift the evidence and would otherwise re-run
    the whole backlog every cycle). A prompt-contract change bumps prompt_version and re-runs;
    `--force` re-adjudicates everything. Returns a `paused` result on the rate wall
    (resumable). Writes only the sidecar `adjudications` table.
    """
    provider = get_enrichment_provider(ctx.get("config_path"))
    if provider in ("skip", "zero_touch"):
        reason = ("adjudication skipped (ai_genre.provider=skip)" if provider == "skip"
                  else "zero-touch deterministic fusion handles genres — LLM adjudication skipped")
        return {"skipped": True, "reason": reason}
    args = ctx["args"]
    conn = sqlite3.connect(ctx["db_path"])
    store = AdjudicationStore(str(ENRICHMENT_DB_PATH))
    pv = effective_prompt_version(thorough=False)
    try:
        id2name = {r[0]: r[1] for r in conn.execute(
            "SELECT genre_id, name FROM genre_graph_canonical_genres")}
        album_ids = [r[0] for r in conn.execute("SELECT album_id FROM albums ORDER BY album_id")]
        limit = getattr(args, "limit", None)
        if limit and limit > 0:
            album_ids = album_ids[:limit]
        todo = build_todo(store, conn, id2name, album_ids, prompt_version=pv,
                          force=bool(getattr(args, "force", False)))
        if not todo:
            logger.info("Skipping adjudicate stage (no new/changed albums)")
            return {"skipped": True, "reason": "nothing_pending", "adjudicated": 0}
        model = getattr(args, "adjudicate_model", None) or "sonnet"
        client = getattr(args, "adjudicate_client", None) or ClaudeCodeEnrichmentClient(model=model)
        adapter = load_graph_adapter()
        logger.info("stage_adjudicate: adjudicating %d album(s) via %s (one Claude call each)...",
                    len(todo), model)
        prog = ProgressLogger(
            logger, total=len(todo), label="adjudicate", unit="albums",
            interval_s=float(getattr(args, "progress_interval", 15.0)),
            every_n=int(getattr(args, "progress_every", 500)),
            verbose_each=bool(getattr(args, "verbose", False)),
        ) if getattr(args, "progress", True) else None
        summary = run_adjudication(
            store, todo, model=model, instructions=ADJUDICATOR_INSTRUCTIONS,
            prompt_version=pv, adapter=adapter, client=client, progress=prog)
    finally:
        conn.close()
        store.close()
    if summary.paused:
        return {"paused": True, "pause_reason": summary.pause_reason,
                "adjudicated": summary.adjudicated, "failed": summary.failed}
    return {"adjudicated": summary.adjudicated, "failed": summary.failed,
            "total": summary.adjudicated}


def stage_apply(ctx: Dict) -> Dict:
    """Deterministic apply of checkpointed adjudications: materialize non-escalated, queue escalated."""
    provider = get_enrichment_provider(ctx.get("config_path"))
    if provider in ("skip", "zero_touch"):
        reason = ("adjudication skipped (ai_genre.provider=skip)" if provider == "skip"
                  else "zero-touch deterministic fusion handles genres — LLM adjudication skipped")
        return {"skipped": True, "reason": reason}
    args = ctx["args"]
    std_pv = effective_prompt_version(thorough=False)
    tho_pv = effective_prompt_version(thorough=True)
    conn = sqlite3.connect(ctx["db_path"])
    rows = []
    with contextlib.closing(sqlite3.connect(str(ENRICHMENT_DB_PATH))) as side:
        # Cascade album deletion into the adjudication cache: an album pruned by scan
        # orphan-cleanup after it was adjudicated leaves a dead adjudications row that
        # would otherwise crash the apply below (NULL artist -> NOT NULL insert). Drop
        # those before reading, so the stage is self-healing every run.
        pruned = prune_orphaned_adjudications(side, conn)
        if pruned:
            logger.info("apply: pruned %d orphaned adjudication album(s) (album deleted "
                        "since adjudication)", pruned)
        for album_id, pv, rj, ih in side.execute(
            "SELECT album_id, prompt_version, response_json, input_hash "
            "FROM adjudications WHERE status='complete'"
        ):
            resp = json.loads(rj) if rj else None
            if resp is None:
                continue
            resp["input_hash"] = ih
            rows.append((album_id, pv, resp))
    if not rows:
        conn.close()
        logger.info("Skipping apply stage (no complete adjudications)")
        return {"skipped": True, "reason": "no_adjudications", "materialized": 0, "escalated": 0}
    # SidecarStore has no close() — it opens a fresh connection per operation
    # (context-managed) and closes it automatically after each call.
    store = SidecarStore(str(ENRICHMENT_DB_PATH))
    store.initialize()
    queue = EscalationQueue(ENRICHMENT_DB_PATH)
    try:
        id2name = {r[0]: r[1] for r in conn.execute(
            "SELECT genre_id, name FROM genre_graph_canonical_genres")}
        taxonomy = load_default_layered_taxonomy()
        adapter = load_graph_adapter()
        summary = apply_adjudications(
            rows=rows, thorough_pv=tho_pv, std_pv=std_pv, meta_conn=conn, id2name=id2name,
            taxonomy=taxonomy, adapter=adapter, sidecar_store=store, queue=queue,
            model=getattr(args, "adjudicate_model", None) or "sonnet")
    finally:
        conn.close()
        queue.close()
    logger.info(
        "apply stage: materialized=%d escalated=%d provisional=%d skipped_orphan=%d "
        "(escalated albums with proposed genres get a reduced-confidence fallback, still "
        "queued for review)",
        summary.materialized, summary.escalated, summary.provisional, summary.skipped_orphan,
    )
    return {"materialized": summary.materialized, "escalated": summary.escalated,
            "provisional": summary.provisional, "skipped_orphan": summary.skipped_orphan,
            "pruned_orphan_adjudications": pruned, "total": summary.materialized}


def stage_publish(ctx: Dict) -> Dict:
    """Publish authoritative genres into metadata.db (release_effective_genres).

    The run-level pre-write backup (see `_backup_before_first_write`) has already
    been taken before this stage runs. Publish is atomic + idempotent and scoped
    to derived genre tables — it never touches tracks/sonic/track_genres.
    Dry-run rolls back.
    """
    from src.genre.genre_publish import publish as publish_genres
    from scripts.validate_published_genres import validate as validate_published

    args = ctx["args"]
    db_path = ctx["db_path"]
    sidecar = str(ENRICHMENT_DB_PATH)
    if not ENRICHMENT_DB_PATH.exists():
        logger.info("Skipping publish stage (no enrichment sidecar at %s)", sidecar)
        return {"skipped": True, "reason": "no_sidecar"}

    dry_run = bool(getattr(args, "dry_run", False))
    stats = publish_genres(db_path, sidecar, dry_run=dry_run)
    stats_dict = stats.as_dict()

    validation_ok = True
    if not dry_run:
        rc = validate_published(db_path)
        validation_ok = (rc == 0)
        if not validation_ok:
            logger.warning("publish stage: validation reported problems (rc=%d)", rc)

    logger.info(
        "publish stage: graph_albums=%d legacy_albums=%d total=%d dry_run=%s",
        stats_dict.get("graph_albums", 0), stats_dict.get("legacy_albums", 0),
        stats_dict.get("total_albums", 0), dry_run,
    )
    # SP4: when the artifact builder consumes the published graph genres
    # (genre_source=graph), a real publish dirties the genre inputs so the
    # artifacts stage rebuilds this run. Legacy artifacts read raw tables that
    # publish does not touch, so they deliberately stay clean.
    if not dry_run and _configured_genre_source(ctx) == "graph":
        ctx["genres_dirty"] = True
    return {"skipped": False, "dry_run": dry_run,
            "validation_ok": validation_ok, "stats": stats_dict,
            "total": stats_dict.get("total_albums", 0),
            "errors": 0 if validation_ok else 1}


def stage_sonic(ctx: Dict) -> Dict:
    args = ctx["args"]
    force = args.force
    limit = args.limit
    workers_arg = args.workers
    if isinstance(workers_arg, str) and workers_arg.lower() == "auto":
        workers = None
    else:
        workers = int(workers_arg)
    pipeline = SonicFeaturePipeline(
        db_path=ctx["db_path"],
        use_beat_sync=False,
        use_beat3tower=True,
    )
    try:
        try:
            pending = pipeline.get_pending_tracks(limit, force=force)
        except sqlite3.OperationalError as exc:
            logger.warning("Skipping sonic stage; schema missing required columns (%s)", exc)
            return {"pending": None, "skipped": True, "reason": "schema_missing"}
        if not force and len(pending) == 0:
            logger.info("Skipping sonic stage (no pending tracks; use --force to re-run)")
            return {"pending": 0, "skipped": True}
        mode = "beat3tower"
        logger.info(f"Running sonic stage in {mode} mode")
        start_ts = int(time.time())
        # Run the pool in-process. update_sonic.run()'s no-progress watchdog kills
        # a stalled pool and finishes serially, so the Windows spawn import
        # deadlock can never hang the run. (An earlier out-of-process attempt hung
        # in the child's interpreter startup on inherited GUI-worker stdio handles.)
        pipeline.run(
            limit=limit,
            workers=workers,
            force=force,
            progress=getattr(args, "progress", True),
            progress_interval=getattr(args, "progress_interval", 15.0),
            progress_every=getattr(args, "progress_every", 500),
            verbose_each=bool(getattr(args, "verbose", False)),
        )
    finally:
        pipeline.close()
    updated = 0
    try:
        cursor = ctx["conn"].cursor()
        cursor.execute(
            """
            SELECT COUNT(*) AS c
            FROM tracks
            WHERE sonic_analyzed_at IS NOT NULL
              AND sonic_analyzed_at >= ?
            """,
            (start_ts,),
        )
        updated = cursor.fetchone()["c"]
    except sqlite3.OperationalError:
        updated = len(pending)
    return {"pending": len(pending), "skipped": False, "mode": mode, "updated": updated}


def stage_genre_sim(ctx: Dict) -> Dict:
    out_dir = ctx["out_dir"]
    out_path = out_dir / "genre_similarity_matrix.npz"

    from src.config_loader import Config as _Config
    from src.genre.graph_similarity import npz_similarity_source
    sim_source = _Config(ctx["config_path"]).get_ds_genre_similarity_source()
    existing_source = npz_similarity_source(out_path)
    source_mismatch = existing_source is not None and existing_source != sim_source

    force_rebuild = (
        ctx["args"].force
        or bool(ctx.get("genres_dirty"))
        or bool(ctx.get("force_stage"))
        or source_mismatch
    )
    if out_path.exists() and not force_rebuild:
        logger.info("Skipping genre-sim stage (exists: %s; use --force to rebuild)", out_path)
        return {"path": str(out_path), "skipped": True}
    if source_mismatch:
        logger.info(
            "Rebuilding genre-sim (existing matrix source=%s, config wants %s)",
            existing_source, sim_source,
        )
    elif out_path.exists() and force_rebuild and not ctx["args"].force:
        logger.info("Rebuilding genre-sim (new genres detected since last build)")

    logger.info("genre-sim: building similarity matrix (source=%s)...", sim_source)
    if sim_source == "graph":
        try:
            from src.genre.graph_adapter import load_graph_adapter
            from src.genre.graph_similarity import build_graph_similarity, save_graph_similarity_npz
            graph_result = build_graph_similarity(load_graph_adapter())
            save_graph_similarity_npz(graph_result, out_path)
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            logger.warning("Skipping genre-sim stage (graph source failed): %s", exc)
            return {"path": str(out_path), "skipped": True, "reason": str(exc)}
        return {"path": str(out_path), "skipped": False, "stats": graph_result.stats}

    try:
        result = build_genre_similarity_matrix(
            db_path=ctx["db_path"],
            config_path=ctx["config_path"],
            out_path=str(out_path),
            min_count=2,
            max_genres=0,
        )
    except RuntimeError as exc:
        logger.warning("Skipping genre-sim stage: %s", exc)
        return {"path": str(out_path), "skipped": True, "reason": str(exc)}
    return {"path": str(out_path), "skipped": False, "stats": result.stats}


def _write_artifact_manifest(out_dir: Path, fingerprint: str, config_hash: str, stats: Optional[Dict]) -> Path:
    manifest = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "config_hash": config_hash,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats": stats or {},
    }
    manifest_path = out_dir / "artifact_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def stage_artifacts(ctx: Dict) -> Dict:
    out_dir = ctx["out_dir"]
    out_path = out_dir / "data_matrices_step1.npz"
    genre_sim_path = out_dir / "genre_similarity_matrix.npz"
    genre_sim_use = genre_sim_path if genre_sim_path.exists() else None
    force_rebuild = (
        ctx["args"].force
        or bool(ctx.get("genres_dirty"))
        or bool(ctx.get("sonic_dirty"))
        or bool(ctx.get("force_stage"))
    )
    if out_path.exists() and not force_rebuild:
        logger.info("Skipping artifacts stage (exists: %s; use --force to rebuild)", out_path)
        return {"path": str(out_path), "skipped": True}
    if out_path.exists() and force_rebuild and not ctx["args"].force:
        logger.info("Rebuilding artifacts (new genres or sonic updates detected since last build)")
    # Unified on the same beat3tower builder the GUI "Build Artifacts" button uses.
    # genre_source=None defers to playlists.ds_pipeline.genre_source in config
    # (resolved inside build_artifacts) so the analyze pipeline and the GUI button
    # honor the same knob. A hardcoded "legacy" here previously made the config
    # key a silent no-op for analyze runs.
    from argparse import Namespace
    from scripts.build_beat3tower_artifacts import build_artifacts as build_beat3tower_artifacts
    args_ns = Namespace(
        db_path=ctx["db_path"],
        config=ctx["config_path"],
        output=str(out_path),
        genre_sim_path=str(genre_sim_use) if genre_sim_use else None,
        max_tracks=ctx["args"].max_tracks or ctx["args"].limit or 0,
        random_seed=42,
        no_genre_normalization=False,
        sidecar_db=str(ENRICHMENT_DB_PATH),
        genre_source=None,
        verbose=bool(getattr(ctx["args"], "verbose", False)),
    )
    logger.info("artifacts: building DS data matrices (this can take a few minutes)...")
    try:
        build_beat3tower_artifacts(args_ns)
    except RuntimeError as exc:
        logger.warning("Skipping artifacts stage: %s", exc)
        return {"path": str(out_path), "skipped": True, "reason": str(exc)}

    # Fold the ACTIVE sonic-variant sidecar back in. A fresh build leaves
    # X_sonic_variant on the tower blend; without this, every artifacts rebuild
    # silently reverts the production sonic space to the tower rollback. This is
    # the auto-fold that replaces the manual fold_muq_into_artifact.py step. muq
    # is the sole baked variant (SP-B removed MERT and the tower/transform
    # variants) so the fold is unconditional once enabled — see _variant_gate's
    # docstring for the recipe to add a future embedding alongside it.
    fold_enabled, _active_variant = _sonic_fold_settings(ctx["config_path"])
    if fold_enabled:
        muq_sidecar = out_dir / "muq_sidecar.npz"
        if muq_sidecar.exists():
            logger.info("Folding MuQ sidecar into rebuilt artifact (X_sonic_variant=muq)...")
            try:
                from scripts.fold_muq_into_artifact import fold_muq
                fold_muq(
                    out_path, muq_sidecar, set_active="muq", no_backup=True,
                    log_fn=lambda msg="", **kw: logger.info("%s", msg),
                )
                logger.info("MuQ fold complete; X_sonic_variant=muq")
            except Exception as exc:
                logger.error(
                    "MuQ fold FAILED after artifact rebuild — generation will use the WRONG "
                    "sonic space until re-folded: %s", exc
                )
        else:
            logger.error(
                "sonic_variant_override=muq but %s not found — X_sonic_muq will be STALE "
                "(verify only checks the stamp). Build the MuQ sidecar then run "
                "scripts/fold_muq_into_artifact.py.", muq_sidecar
            )

    # Invalidate the in-process @lru_cache'd bundle. run_pipeline() can execute
    # in-process inside a long-lived host (the GUI worker calls it directly,
    # not as a subprocess) — without this, that host keeps serving the bundle
    # it cached before this rebuild until it's restarted. handle_build_artifacts
    # and handle_refresh_genre_artifact in worker.py already clear this cache
    # after their own rebuilds; the main analyze pipeline's rebuild needs the
    # same treatment since it's the third (and most common) rebuild path.
    from src.features.artifacts import load_artifact_bundle
    load_artifact_bundle.cache_clear()

    fingerprint = compute_stage_fingerprint(ctx, "artifacts")
    manifest_path = _write_artifact_manifest(out_dir, fingerprint, ctx.get("config_hash", ""), {})
    # Signal the genre-embedding stage that the artifact changed and its dense
    # sidecar must be rebuilt (otherwise the dense genre vectors go stale).
    ctx["artifacts_dirty"] = True
    return {
        "path": str(out_path),
        "skipped": False,
        "fingerprint": fingerprint,
        "manifest": str(manifest_path),
    }


def stage_genre_embedding(ctx: Dict) -> Dict:
    """Rebuild the dense PMI-SVD genre embedding sidecar (the 'new genre system').

    Corpus-only (skip_prior=True) — no API calls. Reruns whenever the main
    artifact was rebuilt this run (artifacts_dirty) or its mtime changed.
    """
    out_dir = ctx["out_dir"]
    artifact_path = out_dir / "data_matrices_step1.npz"
    sidecar = artifact_path.parent / f"{artifact_path.stem}_genre_emb_dim64.npz"
    if not artifact_path.exists():
        logger.warning("Skipping genre-embedding stage: artifact not found at %s", artifact_path)
        return {"skipped": True, "reason": "artifact_missing"}
    force_rebuild = (
        ctx["args"].force
        or bool(ctx.get("artifacts_dirty"))
        or bool(ctx.get("force_stage"))
    )
    if sidecar.exists() and not force_rebuild:
        logger.info("Skipping genre-embedding stage (exists: %s; use --force to rebuild)", sidecar)
        return {"path": str(sidecar), "skipped": True}
    from scripts.build_genre_embedding import build_genre_embedding_sidecar
    try:
        out = build_genre_embedding_sidecar(artifact_path, skip_prior=True)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Skipping genre-embedding stage: %s", exc)
        return {"path": str(sidecar), "skipped": True, "reason": str(exc)}
    return {"path": str(out), "skipped": False}


def stage_verify(ctx: Dict) -> Dict:
    out_dir = ctx["out_dir"]
    artifact_path = out_dir / "data_matrices_step1.npz"
    if not artifact_path.exists():
        logger.warning("Verify stage skipped: artifact not found at %s", artifact_path)
        return {"skipped": True}
    manifest_path = out_dir / "artifact_manifest.json"
    manifest_fp = None
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest_data = json.load(f)
                manifest_fp = manifest_data.get("fingerprint")
        except Exception:
            manifest_fp = None
    current_fp = compute_stage_fingerprint(ctx, "artifacts")
    bundle = load_artifact_bundle(artifact_path)
    issues = []
    if manifest_fp is None:
        issues.append("missing_manifest")
    elif manifest_fp != current_fp:
        issues.append("stale_artifact")
    if bundle.track_ids.size == 0:
        issues.append("no_tracks")
    if len(bundle.track_id_to_index) != bundle.track_ids.size:
        issues.append("duplicate_track_ids")
    if bundle.X_sonic.shape[0] != bundle.X_genre_raw.shape[0]:
        issues.append("row_mismatch")
    if np.any([k == "" for k in bundle.artist_keys]):
        issues.append("empty_artist_keys")
    # Transition scoring weights the outro->intro match; a track without a real
    # intro/outro scan silently falls back to middle-of-track similarity.
    endpoint_coverage = getattr(bundle, "endpoint_coverage", None)
    if endpoint_coverage is not None:
        endpoint_level, endpoint_message = endpoint_coverage.verdict()
        if endpoint_level != "pass":
            logger.warning("Verify: %s", endpoint_message)
        if endpoint_level == "fail":
            issues.append(
                "muq_endpoints_unusable" if endpoint_coverage.status == "unreadable"
                else "muq_endpoints_coverage_low"
            )
    # Dense genre embedding sidecar (the "new genre system") must exist and be
    # aligned to the exact sparse genre inputs used to build it.
    sidecar_path = artifact_path.parent / f"{artifact_path.stem}_genre_emb_dim64.npz"
    if not sidecar_path.exists():
        issues.append("genre_embedding_missing")
    else:
        try:
            reason = dense_sidecar_mismatch_reason_from_paths(
                artifact_path=artifact_path,
                sidecar_path=sidecar_path,
            )
            if reason is not None:
                logger.warning("Verify: genre embedding sidecar %s", reason)
                issue_by_reason = {
                    "track_ids mismatch": "genre_embedding_track_mismatch",
                    "vocabulary mismatch": "genre_embedding_vocab_mismatch",
                    "schema version mismatch": "genre_embedding_schema_mismatch",
                    "sparse genre identity mismatch": "genre_embedding_sparse_identity_mismatch",
                }
                issues.append(issue_by_reason.get(reason, "genre_embedding_invalid"))
        except Exception as exc:
            logger.warning("Verify: could not read genre embedding sidecar: %s", exc)
            issues.append("genre_embedding_unreadable")
    # Sonic-variant guard: when the ACTIVE variant's sidecar exists and folding is
    # enabled, the active sonic variant MUST be stamped on the artifact. A mismatch
    # means an artifacts rebuild clobbered the variant and the fold did not restore
    # it — generation would silently run on the tower rollback space. Keyed off the
    # active variant's own sidecar (not hardcoded to MERT) so this guard doesn't go
    # dark once an inactive variant's sidecar is archived. Fail loudly.
    try:
        fold_enabled, active_variant = _sonic_fold_settings(ctx["config_path"])
        sidecar = artifact_path.parent / f"{active_variant}_sidecar.npz"
        if fold_enabled and sidecar.exists():
            with np.load(artifact_path, allow_pickle=True) as _z:
                current_variant = (
                    str(_z["X_sonic_variant"]) if "X_sonic_variant" in _z else ""
                )
            if current_variant != active_variant:
                logger.error(
                    "Verify: X_sonic_variant=%r but expected %r — sonic fold missing or "
                    "clobbered; generation would use the wrong sonic space.",
                    current_variant, active_variant,
                )
                issues.append("sonic_variant_mismatch")
    except Exception as exc:
        logger.warning("Verify: could not check X_sonic_variant: %s", exc)
    return {
        "skipped": False,
        "tracks": int(bundle.track_ids.size),
        "genres": int(bundle.genre_vocab.size),
        "issues": issues,
        "artifact_fingerprint": current_fp,
    }


def stage_muq(ctx: Dict) -> Dict:
    """Update the independent MuQ middle-clip and intro/outro caches."""
    _gate = _variant_gate(ctx["config_path"], "muq")
    if _gate:
        logger.info("stage_muq: %s", _gate)
        return {"skipped": True, "pending": 0, "reason": _gate}

    import yaml
    from src.analyze.muq_endpoint_scan import scan_catalog
    from src.analyze.track_paths import load_paths
    from src.analyze.muq_runner import build_muq_embedder, pending_muq, run_muq_extraction
    from src.features.muq_endpoints import muq_endpoints_path

    args = ctx["args"]
    force = bool(args.force)
    limit: Optional[int] = args.limit if args.limit else None
    out_dir = Path(ctx["out_dir"])
    sidecar_path = out_dir / "muq_sidecar.npz"

    device, torch_threads = "cpu", 0
    try:
        with open(ctx["config_path"], "r", encoding="utf-8") as stream:
            _cfg = yaml.safe_load(stream) or {}
        _mcfg = (_cfg.get("analyze") or {}).get("muq") or {}
        device = str(_mcfg.get("device", "cpu"))
        torch_threads = int(_mcfg.get("torch_threads", 0))
    except Exception:
        pass

    try:
        db_paths = load_paths(ctx["db_path"])
    except Exception as exc:
        logger.warning("stage_muq: cannot load file paths from db: %s", exc)
        return {"skipped": True, "pending": 0, "reason": str(exc)}

    universe = list(db_paths.keys())
    if not universe:
        logger.info("stage_muq: no catalog tracks with audio files")
        return {"skipped": True, "pending": 0}
    if force:
        pending = universe
    else:
        pending, _done = pending_muq(sidecar_path, universe)
    if limit is not None:
        pending = pending[:limit]
    result = {"ok": 0, "failed": 0, "fails": []}
    if pending:
        logger.info("stage_muq: %d middle clips pending (device=%s); loading MuQ-MuLan "
                    "(cold cache can take a minute)...", len(pending), device)
        started = time.time()
        embed_fn = build_muq_embedder(device, torch_threads)
        logger.info("stage_muq: MuQ-MuLan loaded in %.1fs", time.time() - started)
        items = [(t, db_paths[t]) for t in pending]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        progress = None
        if getattr(args, "progress", True):
            progress = ProgressLogger(
                logger, total=len(pending), label="muq", unit="tracks",
                interval_s=float(getattr(args, "progress_interval", 15.0)),
                every_n=int(getattr(args, "progress_every", 500)),
                verbose_each=bool(getattr(args, "verbose", False)),
            )
        result = run_muq_extraction(items, embed_fn, sidecar_path, backup_stamp=stamp, progress=progress)
        logger.info("stage_muq: embedded middle clips ok=%d failed=%d -> %s",
                    result["ok"], result["failed"], sidecar_path)
    else:
        logger.info("stage_muq: middle clips up to date; checking intros/outros separately")

    # Adopt the completed library scan in the default installation. Custom
    # output directories keep their own checkpoints and export companions.
    endpoint_parent = out_dir.parent if out_dir.resolve() == DEFAULT_OUT_DIR.resolve() else out_dir
    endpoint_output = endpoint_parent / "muq_endpoints_10s"
    endpoint_db = endpoint_output / "endpoints.sqlite3"
    metadata = Path(ctx["db_path"])
    if endpoint_db.resolve() == metadata.resolve() or (
        endpoint_db.exists() and metadata.exists() and endpoint_db.samefile(metadata)
    ):
        raise ValueError("MuQ endpoint checkpoints must be separate from the metadata database")
    endpoints = scan_catalog(
        db_paths, endpoint_output, device=device, torch_threads=torch_threads, limit=limit,
        companion=muq_endpoints_path(out_dir / "data_matrices_step1.npz"),
        cancellation_check=ctx.get("cancellation_check"), log=logger,
    )
    return {"skipped": not (pending or endpoints["scanned"] or endpoints["published"]),
            "pending": len(pending), **result, "endpoints": endpoints}


def _energy_pending(out_dir):
    from src.analyze.energy_runner import pending_energy
    return pending_energy(out_dir)


def _energy_preflight(cfg):
    from src.analyze.energy_runner import preflight_wsl
    preflight_wsl(cfg)


def _energy_run(cfg, *, force, cancellation_check):
    from src.analyze.energy_runner import run_energy_scan
    return run_energy_scan(
        cfg, repo_root=ROOT_DIR, force=force, logger=logger,
        cancellation_check=cancellation_check,
    )


def _voice_pending(out_dir):
    from src.analyze.energy_runner import pending_voice
    return pending_voice(out_dir)


def _voice_run(cfg, *, force, cancellation_check):
    from src.analyze.energy_runner import run_voice_scan
    return run_voice_scan(
        cfg, repo_root=ROOT_DIR, force=force, logger=logger,
        cancellation_check=cancellation_check,
    )


def _together_run(cfg, *, force, cancellation_check):
    from src.analyze.energy_runner import run_together_scan
    return run_together_scan(
        cfg, repo_root=ROOT_DIR, force=force, logger=logger,
        cancellation_check=cancellation_check,
    )


def _voice_rides_with_energy(ctx: Dict, force: bool) -> bool:
    """True when this run also scans voice and has tracks for it: then one pass does both.

    A track needing both is decoded and embedded once. A track needing one gets only that
    head. If voice is not requested, or has nothing pending, energy scans alone as before.
    """
    if "voice" not in (ctx.get("stages_requested") or ()):
        return False
    return force or _voice_pending(Path(ctx["out_dir"]))[0] > 0


def _fingerprint_skip_allowed(ctx: Dict, stage: str) -> bool:
    """Whether a matching fingerprint may skip this stage.

    `scan` and `muq` check their own caches. A stage whose work an earlier stage already did
    in this run still goes through its function, so the run report says so.
    """
    return stage not in ("scan", "muq") and stage not in (ctx.get("scanned_together") or {})


def _checkpoint_metadata_for_wsl(db_path) -> None:
    """Fold metadata.db's WAL into the main file before a WSL extractor reads it.

    The extractor opens metadata.db as an immutable snapshot over /mnt/c; WAL's -shm
    index can't be coordinated across the Windows<->WSL boundary, so data still only in
    the WAL would be invisible (and mode=ro raised "disk I/O error"). Checkpointing here
    makes the main file complete and current for that snapshot. Best-effort: even a busy
    checkpoint flushes committed frames, which is all the immutable read needs.
    """
    if not db_path:
        return
    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()
        logger.info("stage_energy: checkpointed metadata.db (WAL flushed for WSL immutable read)")
    except Exception as exc:  # noqa: BLE001
        logger.warning("stage_energy: metadata.db checkpoint failed (continuing): %s", exc)


def _run_essentia_stage(ctx: Dict, *, name: str, unavailable: str, count_pending, run) -> Dict:
    """Shared body of the WSL-only Essentia stages (`energy`, `voice`).

    Default-on; skip-fast when up-to-date. Skips loudly (no raise)
    when Essentia is genuinely not configured: explicit `enabled: false`, a
    non-Windows host, or Windows with wsl.exe absent from PATH (WSL2 never
    installed) — the actual "fresh install, no WSL" case. Once wsl.exe is
    found, any remaining setup problem (missing Essentia venv/models,
    unreachable distro, etc.) is "configured-but-broken" and still hard-fails
    (RuntimeError) via `_energy_preflight` below — a stage exception aborts
    the whole analyze run, so only genuine absence may skip. Each stage writes
    its own standalone sidecar — never folded into the sonic blend, never
    writes metadata.db.
    """
    import yaml
    from src.analyze.energy_runner import load_energy_config, energy_paths

    args = ctx["args"]
    out_dir = Path(ctx["out_dir"])

    # Not-configured policy: Essentia is Windows+WSL-only. An absent `analyze.energy`
    # section (Dylan's canonical config.yaml has none — the EnergyConfig dataclass
    # defaults already describe his real WSL setup) must keep preflighting/raising
    # exactly as before, so "section absent" does NOT mean "not configured" here.
    # Skips (no raise, never touches the raising preflight) only for: explicit
    # `enabled: false`; a non-Windows host (WSL can't exist there); or Windows
    # with wsl.exe genuinely absent from PATH. Once wsl.exe is present, any other
    # failure is "configured-but-broken" and must keep raising via `_energy_preflight`.
    try:
        with open(ctx["config_path"], "r", encoding="utf-8") as _fh:
            _raw_cfg = yaml.safe_load(_fh) or {}
    except Exception:
        _raw_cfg = {}
    energy_enabled = bool(((_raw_cfg.get("analyze") or {}).get("energy") or {}).get("enabled", True))
    wsl_absent = sys.platform == "win32" and shutil.which("wsl.exe") is None
    if not energy_enabled or sys.platform != "win32" or wsl_absent:
        reason = (f"{name} analysis not configured — {unavailable} "
                  "(needs Windows + WSL2 + the Essentia venv)")
        logger.info("stage_%s: %s", name, reason)
        return {"skipped": True, "pending": 0, "reason": reason}

    cfg = load_energy_config(ctx["config_path"])
    energy_workers = getattr(args, "energy_workers", None)
    if energy_workers is not None:
        cfg.workers = int(energy_workers)

    artifact_npz, _ckpt, _sidecar = energy_paths(out_dir)
    if not artifact_npz.exists():
        logger.info("stage_%s: artifact missing; skipping (build artifacts first)", name)
        return {"skipped": True, "pending": 0, "reason": "no_artifact"}

    pending, total = count_pending(out_dir)
    if pending == 0 and not args.force:
        logger.info("stage_%s: nothing pending (sidecar complete); skipping", name)
        return {"skipped": True, "pending": 0}

    logger.info("stage_%s: %d/%d track(s) pending (workers=%d, distro=%s)",
                name, pending, total, cfg.workers, cfg.distro)
    _energy_preflight(cfg)  # raises RuntimeError if wsl.exe present but venv/models missing
    # Flush metadata.db's WAL so the WSL extractor's immutable snapshot read is complete.
    _checkpoint_metadata_for_wsl(ctx.get("db_path"))
    res = run(cfg, force=bool(args.force),
              cancellation_check=ctx.get("cancellation_check"))
    return {"skipped": False, "pending": pending, **res}


def stage_energy(ctx: Dict) -> Dict:
    """Scan arousal/danceability into <artifact>/energy/energy_sidecar.npz (the pace axis).

    When the `voice` stage is also requested and has tracks to scan, the same pass scans
    voice too (one decode and embedding per track); `stage_voice` then reports that scan.
    """
    def run(cfg, *, force, cancellation_check):
        if not _voice_rides_with_energy(ctx, force):
            return _energy_run(cfg, force=force, cancellation_check=cancellation_check)
        both = _together_run(cfg, force=force, cancellation_check=cancellation_check)
        ctx.setdefault("scanned_together", {})["voice"] = both["voice"]
        return both["energy"]

    return _run_essentia_stage(
        ctx, name="energy", unavailable="energy/arousal features unavailable",
        count_pending=_energy_pending, run=run,
    )


def stage_voice(ctx: Dict) -> Dict:
    """Scan voice probability into <artifact>/instrumental/instrumental_sidecar.npz.

    The Instrumental checkbox reads it; a track with no result counts as average. When the
    energy stage scanned voice in this run's shared pass, report that scan instead of
    starting another (also under --force: each track was already redone once).
    """
    shared = (ctx.get("scanned_together") or {}).get("voice")
    if shared is not None:
        logger.info("stage_voice: scanned together with energy (%d track(s)); nothing more to scan",
                    shared.get("processed", 0))
        return {"skipped": False, "pending": shared.get("processed", 0), "scanned_with": "energy", **shared}
    return _run_essentia_stage(
        ctx, name="voice", unavailable="the Instrumental checkbox treats new tracks as average",
        count_pending=_voice_pending, run=_voice_run,
    )


def stage_popularity(ctx: Dict) -> Dict:
    """Fetch each qualifying artist's Last.fm top tracks (cached, resumable) and
    build the popularity sidecar. Offline only; never touched at generation."""
    from src.analyze.popularity_runner import (
        init_top_tracks_cache, cached_artist_keys,
        upsert_artist_top_tracks, build_popularity_sidecar,
        popularity_cache_db_path,
    )
    from src.lastfm_client import LastFMClient
    import sqlite3 as _sqlite
    import time as _time
    import yaml
    from datetime import datetime, timezone

    args = ctx["args"]
    out_dir = Path(ctx["out_dir"])
    artifact_npz = out_dir / "data_matrices_step1.npz"
    if not artifact_npz.exists():
        logger.info("stage_popularity: artifact missing; skipping (build artifacts first)")
        return {"skipped": True, "reason": "no_artifact"}
    api_key = _resolve_lastfm_api_key(ctx)
    if not api_key:
        return {"skipped": True,
                "reason": "Last.fm not configured — popularity features unavailable "
                          "(set lastfm.api_key in config.yaml to enable)"}

    with open(ctx["config_path"], "r", encoding="utf-8") as _fh:
        cfg = yaml.safe_load(_fh) or {}
    limit = int(((cfg.get("lastfm") or {}).get("artist_top_tracks_limit", 50)))
    min_tracks = int((((cfg.get("playlists") or {}).get("ds_pipeline") or {}).get("artist_style") or {})
                     .get("toptracks_min_artist_tracks", 8))
    username = (cfg.get("lastfm") or {}).get("username", "")

    enrich_db = popularity_cache_db_path()
    init_top_tracks_cache(enrich_db)
    # qualifying artists: >= min_tracks local tracks, not already cached
    with _sqlite.connect(f"file:{ctx['db_path']}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            "SELECT artist_key, MIN(artist) AS name, COUNT(*) c FROM tracks "
            "WHERE artist_key IS NOT NULL AND artist_key <> '' "
            "GROUP BY artist_key HAVING c >= ?", (min_tracks,),
        ).fetchall()
    already = cached_artist_keys(enrich_db)
    pending = [(r[0], r[1]) for r in rows if args.force or r[0] not in already]

    client = LastFMClient(api_key=api_key, username=username)
    fetched = failed = 0
    total = len(pending)
    t0 = _time.monotonic()
    logger.info("stage_popularity: %d artists to fetch (%d already cached)", total, len(already))
    for i, (artist_key, name) in enumerate(pending, 1):
        try:
            top = client.get_artist_top_tracks(name, limit=limit)
            upsert_artist_top_tracks(
                enrich_db, artist_key,
                datetime.now(timezone.utc).isoformat(), top,
            )
            fetched += 1
        except Exception as exc:  # network/parse — log and continue
            failed += 1
            logger.warning("popularity fetch failed for %s: %s", name, exc)
        if i % 50 == 0 or i == total:
            elapsed = _time.monotonic() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            eta = (total - i) / rate if rate > 0 else 0.0
            logger.info(
                "stage_popularity: %d/%d artists (%d ok, %d failed) | %.1f/s | ETA ~%.0fs",
                i, total, fetched, failed, rate, eta,
            )
        _time.sleep(0.2)  # ~5 req/s courtesy

    stats = build_popularity_sidecar(
        artifact_npz=str(artifact_npz), metadata_db=str(ctx["db_path"]),
        enrichment_db=enrich_db, out_path=str(out_dir / "popularity" / "popularity_sidecar.npz"),
        min_artist_tracks=min_tracks,
    )
    return {"skipped": False, "fetched": fetched, "failed": failed,
            "pending": len(pending), **stats}


STAGE_FUNCS = {
    "scan": stage_scan,
    "mbid": stage_mbid,
    "genres": stage_genres,
    "discogs": stage_discogs,
    "lastfm": stage_lastfm,
    "enrich": stage_enrich,
    "adjudicate": stage_adjudicate,
    "apply": stage_apply,
    "publish": stage_publish,
    "sonic": stage_sonic,
    "muq": stage_muq,
    "genre-sim": stage_genre_sim,
    "artifacts": stage_artifacts,
    "energy": stage_energy,
    "voice": stage_voice,
    "popularity": stage_popularity,
    "genre-embedding": stage_genre_embedding,
    "verify": stage_verify,
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    from src.logging_utils import add_logging_args

    parser = argparse.ArgumentParser(description="Analyze library pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml (default: config.yaml)")
    parser.add_argument("--db-path", help="Override DB path (default from config)")
    parser.add_argument(
        "--stages",
        default=",".join(STAGE_ORDER_DEFAULT),
        help=(
            f"Comma-separated stages to run, sorted to canonical order "
            f"(default: all {len(STAGE_ORDER_DEFAULT)}: {','.join(STAGE_ORDER_DEFAULT)}; "
            f"opt-in: {','.join(s for s in STAGE_RUN_ORDER if s not in STAGE_ORDER_DEFAULT)})"
        ),
    )
    parser.add_argument(
        "--workers",
        default="auto",
        help="Workers for sonic stage (int or 'auto'; default: auto)",
    )
    parser.add_argument(
        "--energy-workers",
        type=int,
        default=None,
        help="Workers for the WSL energy and voice stages (overrides analyze.energy.workers)",
    )
    parser.add_argument("--limit", type=int, help="Limit tracks for sonic/artifacts")
    parser.add_argument("--max-tracks", type=int, default=0, help="Cap tracks for artifact build (0=all)")
    parser.add_argument("--force", action="store_true", help="Force rerun even if outputs exist")
    parser.add_argument("--force-no-match", action="store_true", help="MBID stage: reprocess __NO_MATCH__ tracks")
    parser.add_argument("--force-error", action="store_true", help="MBID stage: reprocess __ERROR__ tracks")
    parser.add_argument("--force-reject", action="store_true", help="MBID stage: reprocess __REJECT__ tracks")
    parser.add_argument("--force-all", action="store_true", help="MBID stage: process all tracks regardless of existing musicbrainz_id")
    parser.add_argument("--out-dir", help="Output directory for artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and exit")
    parser.add_argument("--no-preflight", action="store_true",
                        help="Skip pre-flight connectivity checks for configured services")
    parser.add_argument("--progress", dest="progress", action="store_true", default=True,
                        help="Enable progress logging (default)")
    parser.add_argument("--no-progress", dest="progress", action="store_false",
                        help="Disable progress logging")
    parser.add_argument("--progress-interval", type=float, default=15.0,
                        help="Seconds between progress updates (default: 15)")
    parser.add_argument("--progress-every", type=int, default=500,
                        help="Items between progress updates (default: 500)")
    parser.add_argument("--verbose", action="store_true", help="Verbose per-item progress (DEBUG)")
    parser.add_argument("--lastfm-api-key", default=None,
                        help="Last.fm API key for the lastfm stage (else env LASTFM_API_KEY / config)")
    parser.add_argument("--model", default=None,
                        help="LLM model override for the enrich stage (default: provider default)")
    parser.add_argument("--adjudicate-model", default=None,
                        help="Model for the adjudicate stage (default: sonnet)")
    parser.add_argument("--enrich-chunk-size", type=int, default=50,
                        help="Tags per adjudication chunk in the enrich stage (default: 50)")
    add_logging_args(parser)
    return parser.parse_args(argv)


def _analyze_log_settings(config) -> Tuple[bool, str, int, str]:
    """Resolve logging.analyze_logs.* with documented defaults (mirrors
    _playlist_log_settings in main_app.py)."""
    cfg = config.get('logging', 'analyze_logs', default={}) or {}
    enabled = bool(cfg.get('enabled', True))
    directory = str(cfg.get('dir', 'logs/analyze'))
    retention_days = int(cfg.get('retention_days', 30))
    level_name = str(cfg.get('level', 'DEBUG')).upper()
    return enabled, directory, retention_days, level_name


def _run_preflight(cfg, args: argparse.Namespace, stages: List[str]) -> None:
    """Fail fast on scheduled-but-unreachable external services, before any
    stage (incl. scan/sonic/muq) runs. Bypassed by `--no-preflight` or
    `analyze.preflight: false` in config.yaml. A `pass` (including
    "not configured") and `warn` never block; only `fail` aborts the run.
    """
    if getattr(args, "no_preflight", False) or not cfg.get("analyze", "preflight", default=True):
        logger.info("pre-flight skipped")
        return

    services: List[str] = []
    if "lastfm" in stages or "popularity" in stages:
        services.append("lastfm")
    if "discogs" in stages:
        services.append("discogs")
    if "adjudicate" in stages:
        provider = get_enrichment_provider(args.config)
        if provider in ("claude_code", "anthropic_api", "openai"):
            services.append(provider)

    failures = []
    for service in services:
        result = test_connection(service, cfg)
        if result.status == "fail":
            failures.append(result)

    if failures:
        for result in failures:
            logger.error(
                "pre-flight FAIL: %s — %s%s",
                result.id, result.summary,
                f" (fix: {result.fix_hint})" if result.fix_hint else "",
            )
        names = ", ".join(r.id for r in failures)
        raise RuntimeError(
            f"pre-flight failed: {names}. Fix them, or re-run with --no-preflight."
        )

    logger.info("pre-flight OK (%d services)", len(services))


# Stages that can write metadata.db (everything else writes the enrichment sidecar,
# caches or artifacts only).
METADATA_WRITING_STAGES = frozenset({"scan", "mbid", "genres", "discogs", "sonic", "publish"})
PRERUN_BACKUP_TAG = "analyze_prerun"
PRERUN_BACKUP_KEEP = 3


def _backup_before_first_write(ctx: Dict, stage: str) -> None:
    """Take one verified atomic metadata.db backup before the first stage that can write it.

    Raises RuntimeError (stopping the run before anything is written) if the backup
    fails or the snapshot is not integrity-clean. No-op for non-writing stages, dry
    runs, repeat calls, and a database that does not exist yet.
    """
    from src.db_backup import DatabaseBackupError, rotating_backup

    if ctx.get("prerun_backup") is not None or stage not in METADATA_WRITING_STAGES:
        return
    if getattr(ctx["args"], "dry_run", False):
        return
    db_file = Path(ctx["db_path"])
    if not db_file.is_file() or db_file.stat().st_size == 0:
        ctx["prerun_backup"] = ""
        logger.info("No existing metadata.db at %s; nothing to back up", db_file)
        return
    logger.info("Backing up %s before stage '%s' writes to it", db_file.name, stage)
    try:
        result = rotating_backup(db_file, tag=PRERUN_BACKUP_TAG, keep=PRERUN_BACKUP_KEEP)
    except DatabaseBackupError as exc:
        logger.error("Pre-run metadata.db backup failed; stopping before any write: %s", exc)
        raise RuntimeError(
            f"Analyze Library stopped before writing metadata.db: {exc}"
        ) from exc
    ctx["prerun_backup"] = str(result.dest)
    logger.info("metadata.db backed up (integrity ok) -> %s", result.dest)
    ctx["cancellation_check"]()


def _normalize_stages(raw: str) -> List[str]:
    """Validate a comma-separated stage list and return it de-duplicated in canonical order."""
    requested = [s.strip() for s in raw.split(",") if s.strip()]
    for s in requested:
        if s not in STAGE_FUNCS:
            raise ValueError(f"Unknown stage: {s}")
    rank = {name: i for i, name in enumerate(STAGE_RUN_ORDER)}
    return sorted(set(requested), key=lambda name: (rank.get(name, len(rank)), name))


def run_pipeline(
    args: argparse.Namespace,
    cancellation_check: Optional[Callable[[], None]] = None,
    console_logging: bool = True,
) -> int:
    global logger
    stages_requested = _normalize_stages(args.stages)

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        logger.info("Plan (dry run):")
        logger.info("  stages: %s", ", ".join(stages_requested))
        logger.info("  out_dir: %s", out_dir)
        return 0

    from src.logging_utils import (
        configure_logging, resolve_log_level,
        make_analyze_log_path, cleanup_old_analyze_logs_async,
    )
    run_id = str(uuid.uuid4())
    log_level = resolve_log_level(args)
    if getattr(args, "verbose", False) and not getattr(args, "debug", False) and not getattr(args, "quiet", False) and getattr(args, "log_level", "INFO").upper() == "INFO":
        log_level = "DEBUG"

    cfg = Config(args.config)   # loaded early so the per-run log path can honor config
    a_enabled, a_dir, a_retention, a_level = _analyze_log_settings(cfg)
    explicit_log_file = getattr(args, 'log_file', None)
    if explicit_log_file:
        log_file = explicit_log_file          # honor --log-file exactly as before
        file_level = "DEBUG"
    elif a_enabled:
        log_file = str(make_analyze_log_path(run_id, dir=a_dir))
        file_level = a_level
    else:
        log_file = None
        file_level = "DEBUG"
    configure_logging(
        level=log_level,
        log_file=log_file,
        file_level=file_level,
        run_id=run_id,
        show_run_id=getattr(args, "show_run_id", False),
        console=console_logging,
        force=not console_logging,
    )
    if log_file and not explicit_log_file and a_enabled:
        cleanup_old_analyze_logs_async(dir=a_dir, retention_days=a_retention)

    # Re-get logger after configuration
    logger = logging.getLogger("analyze_library")

    db_path = args.db_path or cfg.library_database_path
    # Hard stop before opening anything: a symlinked/aliased DB means a worktree run
    # that would WAL-corrupt the DB (the 2026-06-22 incident). Fail loudly instead.
    _assert_dbs_not_aliased(db_path, str(ENRICHMENT_DB_PATH))
    config_hash = compute_config_hash(cfg, args)
    git_commit = _get_git_commit()

    # Shared DB connection for quick checks
    import sqlite3

    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.isolation_level = None
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.OperationalError as exc:
        logger.warning("Failed to apply SQLite pragmas (%s)", exc)

    ctx = {
        "config_path": args.config,
        "db_path": db_path,
        "out_dir": out_dir,
        "args": args,
        "conn": conn,
        "genres_dirty": False,
        "sonic_dirty": False,
        "artifacts_dirty": False,
        "config_hash": config_hash,
        "library_root": cfg.library_music_directory,
        "stages_requested": stages_requested,
    }

    def _check_cancelled() -> None:
        if cancellation_check is not None:
            cancellation_check()

    ctx["cancellation_check"] = _check_cancelled

    ensure_analyze_state_schema(conn)

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = {
        "run_id": run_id,
        "started_at": started_at,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "stages": {},
        "out_dir": str(out_dir),
    }
    logger.info("Analyze run start | run_id=%s | db=%s | out_dir=%s | stages=%s", run_id, db_path, out_dir, ", ".join(stages_requested))
    logger.info("  config_hash=%s | git=%s", config_hash, git_commit or "-")
    logger.info(
        "  progress=%s interval=%.1fs every=%d verbose_each=%s",
        "on" if getattr(args, "progress", True) else "off",
        float(getattr(args, "progress_interval", 15.0)),
        int(getattr(args, "progress_every", 500)),
        bool(getattr(args, "verbose", False)),
    )
    pending_snapshot = []
    for st in stages_requested:
        pc, pl = estimate_stage_units(ctx, st)
        if pc is not None:
            pending_snapshot.append(f"{st}={pc:,}" + (f" {pl}" if pl else ""))
    if pending_snapshot:
        logger.info("  pending_estimates: %s", "; ".join(pending_snapshot))

    _run_preflight(cfg, args, stages_requested)

    start_total = time.time()
    try:
        for stage in stages_requested:
            _check_cancelled()
            func = STAGE_FUNCS[stage]
            stage_start = time.time()
            fingerprint_before = compute_stage_fingerprint(ctx, stage)
            last_fp = get_last_fingerprint(conn, stage)
            # MuQ checks its independent caches even if the track IDs are the same.
            # Audio can change in place, or a track can have a middle clip but no endpoints.
            allow_skip = _fingerprint_skip_allowed(ctx, stage)
            ctx["force_stage"] = bool(last_fp and fingerprint_before != last_fp)
            pending_count, pending_label = estimate_stage_units(ctx, stage)
            pending_msg = ""
            if pending_label:
                pending_val = "?" if pending_count is None else f"{pending_count:,}"
                pending_msg = f" | pending={pending_val} {pending_label}"
            else:
                pending_val = "unknown"
            if (not args.force) and allow_skip and last_fp and fingerprint_before == last_fp:
                duration = time.time() - stage_start
                logger.info(
                    "run_id=%s | stage=%s | decision=skipped | reason=fingerprint_same | pending=%s",
                    run_id,
                    stage,
                    pending_val if pending_msg else "unknown",
                )
                report["stages"][stage] = {
                    "decision": "skipped",
                    "reason": "fingerprint_unchanged",
                    "duration_sec": duration,
                    "fingerprint_before": fingerprint_before,
                    "last_success_fingerprint": last_fp,
                    "pending_estimate": pending_count,
                    "pending_label": pending_label,
                    "processed_count": 0,
                    "errors_count": 0,
                    "throughput": None,
                }
                ctx["force_stage"] = False
                _check_cancelled()
                continue

            run_reason = "forced" if args.force else ("fingerprint_changed" if last_fp and fingerprint_before != last_fp else "required")
            if stage in (ctx.get("scanned_together") or {}):
                run_reason = "scanned_with_energy"
            logger.info(
                "run_id=%s | stage=%s | decision=%s | reason=%s | pending=%s",
                run_id,
                stage,
                "forced" if args.force else "ran",
                run_reason,
                pending_val if pending_msg else "unknown",
            )
            _backup_before_first_write(ctx, stage)
            result = func(ctx)
            _check_cancelled()
            duration = time.time() - stage_start
            if isinstance(result, dict) and result.get("paused"):
                report["paused"] = True
                report["paused_stage"] = stage
                report["stages"][stage] = {
                    "decision": "paused",
                    "pause_reason": result.get("pause_reason"),
                    "duration_sec": duration,
                    "fingerprint_before": fingerprint_before,
                    "pending_estimate": pending_count,
                    "pending_label": pending_label,
                }
                logger.warning(
                    "run_id=%s | stage=%s | decision=paused | reason=%s",
                    run_id, stage, result.get("pause_reason"),
                )
                break
            fingerprint_after = compute_stage_fingerprint(ctx, stage)
            if isinstance(result, dict) and result.get("retry_next_run"):
                clear_last_fingerprint(conn, stage)
            else:
                set_last_fingerprint(conn, stage, fingerprint_after)
            items = summarize_items(result)
            processed_count, errors_count, top_err = _extract_processed_and_errors(stage, result)
            rate = None
            if processed_count is not None and duration > 0:
                try:
                    rate = processed_count / duration
                except Exception:
                    rate = None
            logger.info(
                "run_id=%s | stage=%s | decision=%s | reason=%s | processed=%s | elapsed_s=%.2f | throughput=%s | errors=%d | top_error_categories=%s",
                run_id,
                stage,
                "forced" if args.force else "ran",
                run_reason,
                processed_count if processed_count is not None else (items or "-"),
                duration,
                f"{rate:.1f}/s" if rate is not None else "-",
                errors_count,
                top_err or "-",
            )
            if stage == "scan" and isinstance(result, dict):
                mod_reasons = result.get("modified_reasons") or {}
                if mod_reasons:
                    reason_bits = ", ".join(f"{k}={v}" for k, v in sorted(mod_reasons.items()))
                    logger.info("  scan modified breakdown: %s", reason_bits)
                    if args.verbose:
                        examples = result.get("modified_examples") or {}
                        for reason, paths in examples.items():
                            if paths:
                                logger.debug("    %s examples: %s", reason, "; ".join(paths))
            report["stages"][stage] = {
                "decision": "ran",
                "result": result,
                "duration_sec": duration,
                "fingerprint_before": fingerprint_before,
                "fingerprint_after": fingerprint_after,
                "reason": run_reason,
                "pending_estimate": pending_count,
                "pending_label": pending_label,
                "processed_count": processed_count,
                "errors_count": errors_count,
                "throughput": rate,
            }
            ctx["force_stage"] = False
            if stage == "scan":
                scan_total = result.get("scan_total", 0) if isinstance(result, dict) else 0
                file_genres_delta = result.get("file_genres_delta", 0) if isinstance(result, dict) else 0
                orphaned = result.get("orphaned", {}) if isinstance(result, dict) else {}
                orphaned_removed = any((v or 0) > 0 for v in (orphaned or {}).values())
                if scan_total > 0 or (file_genres_delta is not None and file_genres_delta != 0) or orphaned_removed:
                    ctx["genres_dirty"] = True
            elif stage == "genres":
                if result.get("added_artist_genres", 0) > 0 or result.get("added_album_genres", 0) > 0:
                    ctx["genres_dirty"] = True
            elif stage == "discogs":
                if result.get("added_discogs_genres", 0) > 0:
                    ctx["genres_dirty"] = True
            elif stage == "sonic":
                if result.get("updated", 0) > 0:
                    ctx["sonic_dirty"] = True
            elif stage == "muq" and result.get("ok", 0) > 0:
                ctx["sonic_dirty"] = True
    except Exception:
        conn.close()
        raise

    report["total_duration_sec"] = time.time() - start_total
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report_path = out_dir / "analyze_run_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Wrote run report to %s", report_path)
    logger.info("RUN RECAP | run_id=%s | config_hash=%s | report=%s", run_id, config_hash, report_path)
    verify_issues = []
    if "verify" in report["stages"]:
        verify_result = report["stages"]["verify"].get("result") or {}
        verify_issues = verify_result.get("issues") or []
    logger.info("  verify_issues=%s", ",".join(verify_issues) if verify_issues else "none")
    for stage in stages_requested:
        stage_report = report["stages"].get(stage, {})
        decision = stage_report.get("decision", "-")
        reason = stage_report.get("reason", "-")
        pending_before = stage_report.get("pending_estimate")
        processed = stage_report.get("processed_count")
        elapsed = stage_report.get("duration_sec")
        rate = stage_report.get("throughput")
        errors_count = stage_report.get("errors_count", 0)
        top_err = "-"
        result_obj = stage_report.get("result") or {}
        if isinstance(result_obj, dict) and result_obj.get("issues"):
            top_err = ",".join((result_obj.get("issues") or [])[:3])
        logger.info(
            "  stage=%s | decision=%s | reason=%s | pending_before=%s | processed=%s | elapsed=%.2fs | rate=%s | errors=%s | top_error_categories=%s",
            stage,
            decision,
            reason,
            pending_before if pending_before is not None else "-",
            processed if processed is not None else "-",
            elapsed if elapsed is not None else 0.0,
            f"{rate:.2f}/s" if rate else "-",
            errors_count,
            top_err,
        )
    logger.info("Total elapsed: %.2fs", report["total_duration_sec"])
    conn.close()
    return 0


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
