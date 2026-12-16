"""Confirmed TIDAL exports and their durable mutation receipts."""
from __future__ import annotations

import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from .tidal_client import APPEND_LIMIT, REPLAY_SECONDS as PROVIDER_REPLAY_SECONDS
from .tidal_client import AppendResult, TidalError, playlist_url

BATCH_SIZE = APPEND_LIMIT
# TIDAL documents one hour from completion. Measure from before the first send
# and reserve a margin so a replay cannot cross the provider boundary in flight.
REPLAY_SECONDS = PROVIDER_REPLAY_SECONDS - 5 * 60
RECONCILE_SECONDS = PROVIDER_REPLAY_SECONDS + 5 * 60
RECEIPT_SECONDS = 7 * 24 * 60 * 60


class TidalWriter(Protocol):
    def create_playlist(self, access_token: str, name: str, key: str) -> str: ...

    def append_tracks(
        self, access_token: str, playlist_id: str, track_ids: tuple[str, ...], key: str,
    ) -> AppendResult: ...

    def playlist_items(self, access_token: str, playlist_id: str) -> tuple[str, ...]: ...

    def playlist_visibility(self, access_token: str, playlist_id: str) -> str: ...


class Preview(BaseModel):
    preview_id: str
    title: str
    track_ids: list[str | None]
    rows: list[dict]
    owner: str
    account: str
    expires_at: float


class AppendReceipt(BaseModel):
    key: str = Field(default_factory=lambda: str(uuid4()))
    track_ids: tuple[str, ...]
    started_at: float
    last_send_at: float | None = None
    # Empty is a valid acknowledgement if TIDAL skipped every row in the batch.
    added: tuple[str, ...] | None = None
    skipped: tuple[tuple[str, str], ...] = ()


RowStatus = Literal["added", "skipped"]


class ExportReceipt(BaseModel):
    preview: Preview
    create_key: str = Field(default_factory=lambda: str(uuid4()))
    create_started_at: float
    choices: dict[int, str] = Field(default_factory=dict)
    playlist_id: str | None = None
    batches: list[AppendReceipt] = Field(default_factory=list)
    outcomes: list[tuple[RowStatus, str | None]] = Field(default_factory=list)
    current: AppendReceipt | None = None
    terminal: Literal["complete", "partial", "uncertain"] | None = None
    message: str | None = None

    @property
    def selection(self) -> tuple[str, ...]:
        return tuple(row["match"]["id"] for row in self.preview.rows if row["status"] == "matched")

    def result(
        self, *, status: str | None = None, message: str | None = None, can_retry: bool = False,
    ) -> dict:
        rows = []
        matched_index = 0
        for row in self.preview.rows:
            reason = None
            if row["status"] != "matched":
                outcome = "excluded"
            else:
                if matched_index < len(self.outcomes):
                    outcome, reason = self.outcomes[matched_index]
                elif self.current and matched_index < len(self.outcomes) + len(self.current.track_ids):
                    outcome = "uncertain"
                elif self.playlist_id is None and (self.terminal == "uncertain" or status == "pending"):
                    outcome = "uncertain"
                else:
                    outcome = "pending"
                matched_index += 1
            rows.append({**row, "export_status": outcome, "export_reason": reason})
        return {
            "status": self.terminal or status or "pending",
            "playlist_url": playlist_url(self.playlist_id) if self.playlist_id else None,
            "rows": rows,
            "message": message or self.message,
            "can_retry": can_retry,
        }


class ExportJournal:
    """Separate local SQLite store. The lock database serializes writers across processes."""

    def __init__(self, path: Path, now: Callable[[], float] = time.time) -> None:
        self.path = path
        self.now = now

    @contextmanager
    def acquire(self) -> Iterator[bool]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path.with_suffix(".lock.db"), timeout=0)) as lock:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                yield False
                return
            yield True

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS tidal_exports "
                "(preview_id TEXT PRIMARY KEY, updated_at REAL NOT NULL, receipt TEXT NOT NULL)"
            )
            yield db

    def load(self, preview_id: str) -> ExportReceipt | None:
        if not self.path.is_file():
            return None
        with self._open() as db:
            row = db.execute(
                "SELECT receipt FROM tidal_exports WHERE preview_id = ? AND updated_at > ?",
                (preview_id, self.now() - RECEIPT_SECONDS),
            ).fetchone()
        return ExportReceipt.model_validate_json(row[0]) if row else None

    def save(self, receipt: ExportReceipt) -> None:
        now = self.now()
        with self._open() as db:
            db.execute("DELETE FROM tidal_exports WHERE updated_at <= ?", (now - RECEIPT_SECONDS,))
            db.execute(
                "INSERT OR REPLACE INTO tidal_exports VALUES (?, ?, ?)",
                (receipt.preview.preview_id, now, receipt.model_dump_json()),
            )


def _finish(export: ExportReceipt, journal: ExportJournal, status: Literal["complete", "partial", "uncertain"],
            message: str) -> dict:
    export.terminal, export.message = status, message
    journal.save(export)
    return export.result()


def _replayable(journal: ExportJournal, started_at: float) -> bool:
    return 0 <= journal.now() - started_at < REPLAY_SECONDS


def _acknowledged_rows(batch: AppendReceipt) -> list[tuple[RowStatus, str | None]] | None:
    """TIDAL reports skipped IDs, with no occurrence index for identical IDs."""
    skipped = dict(batch.skipped)
    added = batch.added
    assert added is not None
    if skipped.keys() & set(added):
        return None
    if Counter(batch.track_ids) != Counter(added) + Counter(track_id for track_id, _ in batch.skipped):
        return None
    if tuple(track_id for track_id in batch.track_ids if track_id not in skipped) != added:
        return None
    skip_messages = {
        "NOT_FOUND": "TIDAL reported this track unavailable.",
        "ALREADY_PRESENT": "TIDAL reported this track already present.",
    }
    return [
        ("skipped", skip_messages.get(skipped[track_id], "TIDAL skipped this occurrence."))
        if track_id in skipped else ("added", None)
        for track_id in batch.track_ids
    ]


def export_to_tidal(
    export: ExportReceipt, journal: ExportJournal, client: TidalWriter, access_token: str,
) -> dict:
    """Continue one confirmed export with the journal lock held."""
    selection = export.selection
    existing_playlist = export.playlist_id is not None
    if export.playlist_id is None:
        if not _replayable(journal, export.create_started_at):
            return _finish(export, journal, "uncertain",
                           "TIDAL may have created the playlist. Check TIDAL before starting a new export.")
        export.playlist_id = client.create_playlist(access_token, export.preview.title, export.create_key)
        journal.save(export)
    playlist_id = export.playlist_id
    baseline = tuple(track_id for track_id, (state, _) in zip(selection, export.outcomes) if state == "added")
    if existing_playlist and len(export.outcomes) < len(selection):
        if client.playlist_visibility(access_token, playlist_id) != "UNLISTED":
            return _finish(export, journal, "partial",
                           "The playlist is no longer unlisted. Review its visibility in TIDAL.")
    if existing_playlist and export.current is None and len(export.outcomes) < len(selection):
        if client.playlist_items(access_token, playlist_id) != baseline:
            return _finish(export, journal, "partial",
                           "The TIDAL playlist changed. Open it to review the order before adding more tracks.")

    while len(export.outcomes) < len(selection):
        offset = len(export.outcomes)
        batch = export.current
        if batch and batch.added is None and not _replayable(journal, batch.started_at):
            last_send_at = batch.last_send_at if batch.last_send_at is not None else batch.started_at
            if journal.now() - last_send_at < RECONCILE_SECONDS:
                return export.result(
                    status="partial", can_retry=True,
                    message="TIDAL may still be processing the last write. Wait before checking this export again.",
                )
            remote = client.playlist_items(access_token, playlist_id)
            if remote == baseline + batch.track_ids:
                batch.added = batch.track_ids
            elif remote != baseline:
                return _finish(export, journal, "partial",
                               "TIDAL returned a different order or only part of the batch. Review the playlist in TIDAL.")
            # Exact baseline permits the same request. Retaining the key also
            # covers a late completion whose provider receipt still exists.
        if batch is None:
            batch = AppendReceipt(track_ids=selection[offset:offset + BATCH_SIZE], started_at=journal.now())
            export.current = batch
            journal.save(export)
        if batch.added is None:
            batch.last_send_at = journal.now()
            journal.save(export)
            reply = client.append_tracks(access_token, playlist_id, batch.track_ids, batch.key)
            batch.added = reply.added
            batch.skipped = tuple((item.id, item.reason) for item in reply.skipped)
            journal.save(export)

        outcomes = _acknowledged_rows(batch)
        if outcomes is None:
            return _finish(export, journal, "partial",
                           "TIDAL's receipt could not be matched to individual rows. Review the playlist in TIDAL.")
        expected = baseline + batch.added
        if client.playlist_items(access_token, playlist_id) != expected:
            # A successful write can become visible later. Keep the
            # acknowledgement and only retry the read, never send it again.
            return export.result(
                status="partial", can_retry=True,
                message="TIDAL's playlist differs from the acknowledged order. Check the playlist or retry verification.",
            )
        export.outcomes.extend(outcomes)
        export.batches.append(batch)
        export.current = None
        baseline = expected
        journal.save(export)

    if any(state == "skipped" for state, _ in export.outcomes):
        return _finish(export, journal, "partial", "TIDAL skipped some confirmed tracks. Review the row results.")
    return _finish(export, journal, "complete", "TIDAL confirmed the playlist order.")


def failed_export(export: ExportReceipt, journal: ExportJournal, exc: TidalError) -> dict:
    if exc.playlist_id and export.playlist_id is None:
        export.playlist_id = exc.playlist_id
        return _finish(export, journal, "partial",
                       "TIDAL did not confirm unlisted visibility. Open the playlist to review its settings.")
    if exc.kind in {"auth", "unavailable"}:
        message = ("Reconnect the same TIDAL account to continue this export." if exc.kind == "auth"
                   else "TIDAL could not confirm this step. Retry this export to continue safely.")
        return export.result(status="partial" if export.playlist_id else "pending", message=message, can_retry=True)
    if export.playlist_id is None:
        return _finish(export, journal, "uncertain",
                       "TIDAL rejected the request or its replay. Check TIDAL before starting a new export.")
    return _finish(export, journal, "partial",
                   "TIDAL rejected this step. Open the playlist to review its contents.")
