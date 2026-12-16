"""Incremental, checkpointed MuQ intro/outro extraction shared by both analysis entry points."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from src.analyze.muq_runner import MODEL_NAME, MUQ_CLIP_SECONDS, MUQ_SAMPLE_RATE, build_muq_endpoint_embedder
from src.cancellation import CancelledException, OperationCancelled

DIMENSIONS = 512
CHECKPOINT = 10
logger = logging.getLogger(__name__)


@contextmanager
def scan_lock(path: Path):
    """An OS lock releases automatically if the process is interrupted."""
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("This endpoint sidecar already has a scan running") from exc
        yield


@contextmanager
def atomic_output(path: Path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            for attempt in range(5):
                try:
                    temporary.replace(path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.1 * (attempt + 1))
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    with atomic_output(path) as stream:
        stream.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def model_signature() -> dict:
    """Record cached revisions so a restarted scan does not mix checkpoints."""
    from huggingface_hub import try_to_load_from_cache

    encoder = "OpenMuQ/MuQ-large-msd-iter"
    revisions = {}
    for repo in (MODEL_NAME, encoder):
        config = try_to_load_from_cache(repo, "config.json", revision="main")
        if not isinstance(config, str):
            raise RuntimeError(f"The local model cache is missing the configuration for {repo}")
        revisions[repo] = Path(config).parent.name
    return {
        "schema": 1, "model": MODEL_NAME, "revisions": revisions,
        "duration_seconds": MUQ_CLIP_SECONDS, "sample_rate": MUQ_SAMPLE_RATE,
        "dimensions": DIMENSIONS, "decoder": "soundfile-soxr-with-ffmpeg-fallback-v1",
    }


def setup_database(conn: sqlite3.Connection, signature: dict) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS scan_metadata (id INTEGER PRIMARY KEY CHECK(id=1), signature TEXT NOT NULL)")
    conn.execute("""CREATE TABLE IF NOT EXISTS endpoints (
        track_id TEXT PRIMARY KEY, path TEXT NOT NULL, size INTEGER, mtime_ns INTEGER,
        intro BLOB, outro BLOB, error TEXT,
        CHECK ((error IS NULL AND intro IS NOT NULL AND outro IS NOT NULL) OR
               (error IS NOT NULL AND intro IS NULL AND outro IS NULL))
    )""")
    encoded = json.dumps(signature, sort_keys=True)
    conn.execute("INSERT OR IGNORE INTO scan_metadata VALUES (1, ?)", (encoded,))
    if conn.execute("SELECT signature FROM scan_metadata WHERE id=1").fetchone()[0] != encoded:
        raise RuntimeError("Existing sidecar uses a different model revision or endpoint format. Use a new output directory.")
    conn.commit()


def source_stamp(path: str) -> tuple[int, int]:
    info = os.stat(path)
    return info.st_size, info.st_mtime_ns


def plan_scan(conn: sqlite3.Connection | None, catalog: dict[str, str]) -> tuple[set[str], dict[str, tuple[int, int] | None]]:
    previous = {tid: (path, size, mtime) for tid, path, size, mtime in conn.execute(
        "SELECT track_id, path, size, mtime_ns FROM endpoints "
        "WHERE error IS NULL AND length(intro) = ? AND length(outro) = ?", (4 * DIMENSIONS, 4 * DIMENSIONS),
    )} if conn is not None else {}
    done = set()
    todo = {}
    for track_id, path in catalog.items():
        try:
            stamp = source_stamp(path)
        except OSError:
            stamp = None
        if stamp is not None and previous.get(track_id) == (path, *stamp):
            done.add(track_id)
        else:
            todo[track_id] = stamp
    return done, todo


def save_success(conn: sqlite3.Connection, track_id: str, path: str, stamp: tuple[int, int], values: np.ndarray) -> None:
    values = np.asarray(values, dtype="<f4")
    if values.shape != (2, DIMENSIONS) or not np.isfinite(values).all():
        raise ValueError("MuQ did not return two finite 512-dimensional endpoint vectors")
    if not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-4):
        raise ValueError("MuQ returned a non-unit endpoint vector")
    conn.execute("INSERT OR REPLACE INTO endpoints VALUES (?, ?, ?, ?, ?, ?, NULL)", (
        track_id, path, *stamp, values[0].tobytes(), values[1].tobytes(),
    ))


def export_vectors(
    conn: sqlite3.Connection, path: Path, done: set[str], signature: dict, *, source_revision: str = "",
) -> None:
    ids = sorted(done)
    positions = {track_id: i for i, track_id in enumerate(ids)}
    intro = np.empty((len(ids), DIMENSIONS), dtype="<f4")
    outro = np.empty_like(intro)
    for tid, start, end in conn.execute("SELECT track_id, intro, outro FROM endpoints WHERE error IS NULL"):
        if tid in positions:
            row = positions[tid]
            intro[row] = np.frombuffer(start, dtype="<f4")
            outro[row] = np.frombuffer(end, dtype="<f4")
    with atomic_output(path) as stream:
        np.savez(stream, track_ids=np.asarray(ids, dtype=str), intro=intro, outro=outro,
                 signature=json.dumps(signature), source_revision=source_revision)


def _source_revision(conn: sqlite3.Connection, done: set[str], signature: dict) -> str:
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode())
    for row in conn.execute("SELECT track_id, path, size, mtime_ns FROM endpoints WHERE error IS NULL ORDER BY track_id"):
        if row[0] in done:
            digest.update(json.dumps(row).encode())
    return digest.hexdigest()


def _has_revision(path: Path, revision: str) -> bool:
    from zipfile import BadZipFile

    try:
        with np.load(path, allow_pickle=False) as data:
            return {"track_ids", "intro", "outro", "signature"} <= set(data.files) and data["source_revision"].item() == revision
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError):
        return False


def _scan(
    conn: sqlite3.Connection,
    catalog: dict[str, str],
    output: Path,
    *,
    device: str,
    torch_threads: int,
    limit: int | None,
    companion: Path | None,
    check_cancelled: Callable[[], None],
    priority_ids: set[str],
    on_status: Callable[[sqlite3.Connection, set[str], dict], None] | None,
    log: logging.Logger,
) -> dict:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_metadata'").fetchone():
        stored_signature = conn.execute("SELECT signature FROM scan_metadata WHERE id=1").fetchone()
    else:
        stored_signature = None
    signature = json.loads(stored_signature[0]) if stored_signature else None
    done, todo = plan_scan(conn if signature else None, catalog)
    if not done and not any(stamp is not None for stamp in todo.values()):
        raise RuntimeError("None of the catalog files is accessible. Check that the music library is mounted.")
    failed_before = {row[0] for row in conn.execute("SELECT track_id FROM endpoints WHERE error IS NOT NULL")} if signature else set()
    queue = sorted(todo, key=lambda track: (
        todo[track] is None, track in failed_before, Path(catalog[track]).suffix.lower() == ".flac",
        track not in priority_ids, track,
    ))[:limit]
    progress = {"catalog_tracks": len(catalog), "resumed_tracks": len(done), "failed_tracks": 0, "processed_this_run": 0}
    started = time.perf_counter()
    failures = {}
    interrupted = False

    def poll_cancel() -> None:
        nonlocal interrupted
        try:
            check_cancelled()
        except BaseException:
            interrupted = True
            raise

    def report(state: str, error: str | None = None) -> None:
        seconds = time.perf_counter() - started
        remaining = len(todo) - progress["processed_this_run"]
        rate = progress["processed_this_run"] / seconds if seconds else 0
        status = {
            **progress, "state": state, "pid": os.getpid(), "completed_tracks": len(done),
            "remaining_tracks": remaining, "clip_seconds": MUQ_CLIP_SECONDS,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(seconds),
            "estimated_remaining_seconds": round(remaining / rate) if rate else None,
        }
        if error:
            status["error"] = error
        write_json(output / "status.json", status)
        if failures:
            write_json(output / "failures.json", failures)
        log.info("muq endpoints %s: %s/%s ready | %d failed | %.2f tracks/s",
                 state, f"{len(done):,}", f"{len(catalog):,}", len(failures), rate)
        if on_status is not None:
            on_status(conn, done, status)

    report("running")
    try:
        poll_cancel()
        embed = None
        if any(todo[track] is not None for track in queue):
            log.info("muq endpoints: %d track(s) need 10-second intros/outros; %d cached", len(queue), len(done))
            embed = build_muq_endpoint_embedder(device, torch_threads, ffmpeg_fallback=True)
            signature = model_signature()
            setup_database(conn, signature)
        elif signature is None:
            raise RuntimeError("The endpoint scan has no cached model signature.")
        consecutive_failures = 0
        for track_id in queue:
            poll_cancel()
            path = catalog[track_id]
            stamp = todo[track_id]
            try:
                if stamp is None:
                    raise FileNotFoundError(path)
                assert embed is not None
                values = embed(path)
                if source_stamp(path) != stamp:
                    raise RuntimeError("Audio file changed during extraction")
                save_success(conn, track_id, path, stamp, values)
                done.add(track_id)
                consecutive_failures = 0
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                failures[track_id] = type(exc).__name__
                if stamp is not None:
                    consecutive_failures += 1
                conn.execute("INSERT OR REPLACE INTO endpoints VALUES (?, ?, ?, ?, NULL, NULL, ?)", (
                    track_id, path, *(stamp or (None, None)), failures[track_id],
                ))
            progress["processed_this_run"] += 1
            progress["failed_tracks"] = len(failures)
            if progress["processed_this_run"] % CHECKPOINT == 0:
                conn.commit()
                report("running")
            if consecutive_failures >= 10:
                raise RuntimeError(f"Ten consecutive readable files failed to embed. Last failure: {failures[track_id]}")

        conn.commit()
        poll_cancel()
        published = False
        if done:
            revision = _source_revision(conn, done, signature)
            export = output / "endpoints.npz"
            if not _has_revision(export, revision):
                report("exporting")
                export_vectors(conn, export, done, signature, source_revision=revision)
            if companion is not None and not _has_revision(companion, revision):
                with export.open("rb") as source, atomic_output(companion) as staged:
                    shutil.copyfileobj(source, staged)
                published = True
        write_json(output / "failures.json", failures)
        report("limited" if len(queue) < len(todo) else "complete_with_failures" if failures else "complete")
    except BaseException as exc:
        conn.commit()
        if interrupted or isinstance(exc, (KeyboardInterrupt, CancelledException, OperationCancelled)):
            report("interrupted")
        else:
            report("failed", str(exc))
        raise
    return {"cached": progress["resumed_tracks"], "scanned": len(queue), "ok": len(queue) - len(failures),
            "failed": len(failures), "remaining": len(todo) - len(queue), "published": published}


def scan_catalog(
    catalog: dict[str, str],
    output: Path,
    *,
    device: str = "cpu",
    torch_threads: int = 0,
    limit: int | None = None,
    companion: Path | None = None,
    cancellation_check: Callable[[], None] | None = None,
    priority_ids: set[str] | None = None,
    on_status: Callable[[sqlite3.Connection, set[str], dict], None] | None = None,
    log: logging.Logger = logger,
) -> dict:
    """Scan missing or changed endpoints, then atomically publish a complete snapshot of the available rows."""
    output.mkdir(parents=True, exist_ok=True)
    with scan_lock(output / "scan.lock"), closing(sqlite3.connect(output / "endpoints.sqlite3")) as conn:
        return _scan(conn, catalog, output, device=device, torch_threads=torch_threads, limit=limit,
                     companion=companion, check_cancelled=cancellation_check or (lambda: None),
                     priority_ids=priority_ids or set(), on_status=on_status, log=log)
