"""Job list endpoints backed by the saved-playlist store (survive a restart).

``GET /api/jobs``, ``GET/DELETE /api/jobs/{id}``, ``DELETE /api/jobs`` and
``PUT /api/jobs/{id}/playlist``. The in-memory registry still owns live and
tool jobs; the store adds finished generations after a restart and the
listener's edits, which always win over the registry's original playlist.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from .jobs import JobRegistry
from .saved_playlists import (
    MAX_PUT_BYTES,
    PlaylistPut,
    PlaylistRejected,
    SavedPlaylistService,
    StoredPlaylist,
    UpdateResult,
    stored_playlist,
    stored_summary,
)
from .schemas import JobOut

logger = logging.getLogger(__name__)

# A request body is refused above this before it is parsed (the model caps the parsed size).
MAX_REQUEST_BYTES = 2 * MAX_PUT_BYTES

_STORE_DOWN = "MixArc could not reach its saved playlists. Your change is still on screen; try again."


def _stored_job(rec: StoredPlaylist, *, summary: bool) -> JobOut:
    return JobOut(
        job_id=rec.job_id, status="success", created_at=rec.created_at, request_params=rec.request,
        playlist=None if summary else stored_playlist(rec),
        playlist_summary=stored_summary(rec) if summary else None,
    )


def _with_saved_edit(job: JobOut, rec: Optional[StoredPlaylist], *, summary: bool) -> JobOut:
    """A saved edit replaces the registry's original playlist; nothing else changes."""
    if rec is None or not rec.edited or job.status != "success":
        return job
    if summary:
        return job.model_copy(update={"playlist_summary": stored_summary(rec)})
    return job.model_copy(update={"playlist": stored_playlist(rec)})


async def _read_body(request: Request) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_REQUEST_BYTES:
        raise HTTPException(status_code=413, detail="That playlist is too large to save.")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="That playlist is too large to save.")
        chunks.append(chunk)
    return b"".join(chunks)


def install_saved_playlist_routes(
    app: FastAPI,
    registry: JobRegistry,
    service: SavedPlaylistService,
    bridge_busy: Callable[[], bool],
) -> None:
    store = service.store

    async def stored_or_none(job_id: str) -> Optional[StoredPlaylist]:
        try:
            return await service.read(store.get, job_id)
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.warning("Saved playlists unreadable (%s): %s", store.path, exc)
            return None

    @app.get("/api/jobs")
    async def jobs(summary: bool = False) -> list[JobOut]:
        try:
            records = {r.job_id: r for r in await service.read(store.list_all)}
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.warning("Saved playlists unreadable (%s): %s", store.path, exc)
            records = {}
        live = registry.recent(summary=summary)
        known = {job.job_id for job in live}
        merged = [_with_saved_edit(job, records.get(job.job_id), summary=summary) for job in live]
        merged += [_stored_job(rec, summary=summary) for jid, rec in records.items() if jid not in known]
        merged.sort(key=lambda job: job.created_at or 0.0, reverse=True)
        return merged

    @app.delete("/api/jobs")
    async def clear_jobs() -> dict:
        # Keep a genuinely in-flight job (bridge busy); when the bridge is idle a job
        # still "running" is a zombie whose worker died, so it is cleared too.
        try:
            edited = await service.read(store.edited_ids)
            removed = await service.write(store.delete_unedited)
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Saved playlists not cleared (%s): %s", store.path, exc)
            raise HTTPException(status_code=503, detail=_STORE_DOWN) from exc
        cleared = set(registry.clear_ids(keep_running=bridge_busy(), keep=edited)) | set(removed)
        return {"cleared": len(cleared), "kept_edited": len(edited)}

    @app.get("/api/jobs/{job_id}")
    async def job_detail(job_id: str) -> JobOut:
        job = registry.get(job_id)
        if job is not None:
            if job.status != "success" or job.playlist is None:
                return job  # running, failed, or a tool job: nothing to overlay
            return _with_saved_edit(job, await stored_or_none(job_id), summary=False)
        rec = await stored_or_none(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _stored_job(rec, summary=False)

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str) -> dict:
        job = registry.get(job_id)
        if job is not None and job.status in ("running", "pending"):
            raise HTTPException(status_code=409, detail="That job is still running.")
        try:
            removed = await service.write(store.delete, job_id)
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Saved playlist %s not removed (%s): %s", job_id, store.path, exc)
            raise HTTPException(status_code=503, detail=_STORE_DOWN) from exc
        if not registry.remove(job_id) and not removed:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"deleted": job_id}

    @app.put("/api/jobs/{job_id}/playlist")
    async def put_playlist(job_id: str, request: Request) -> dict:
        raw = await _read_body(request)
        try:
            playlist = PlaylistPut.model_validate_json(raw).model_dump(mode="json")
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=json.loads(exc.json(include_url=False))) from exc

        async def save() -> Optional[UpdateResult]:
            return await service.write(store.update_current, job_id, playlist)

        try:
            result = await save()
            if result is None:
                # No stored original: the store was down when this finished, or the job
                # predates it. Save the registry's playlist as the original, then edit.
                finished = registry.finished_playlist(job_id)
                if finished is not None:
                    params, original, created_at = finished
                    await service.write(
                        lambda: store.save_generated(
                            job_id, params, original.model_dump(mode="json"), created_at=created_at))
                    result = await save()
        except PlaylistRejected as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            logger.warning("Playlist %s not saved (%s): %s", job_id, store.path, exc)
            raise HTTPException(status_code=503, detail=_STORE_DOWN) from exc
        if result is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job_id, "edited": result.edited,
            "replacement_count": result.replacement_count, "updated_at": result.updated_at,
        }
