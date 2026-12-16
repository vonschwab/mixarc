"""In-memory job registry for tracking playlist generation tasks."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Collection
from typing import Optional

from .schemas import JobOut, PlaylistOut, PlaylistSummary


class _JobState:
    """Internal mutable state for a job."""

    def __init__(self, job_id: str, max_log_lines: int, request_params: Optional[dict] = None):
        self.job_id = job_id
        self.status = "pending"
        self.stage = ""
        self.error: Optional[str] = None
        self.playlist: Optional[PlaylistOut] = None
        self.tool_result: Optional[dict] = None
        self.logs: deque[str] = deque(maxlen=max_log_lines)
        self.created_at: float = time.time()
        self.request_params: dict = request_params or {}


class JobRegistry:
    """In-memory registry for tracking playlist generation jobs."""

    def __init__(self, max_log_lines: int = 500, max_jobs: int = 50):
        """Initialize the registry.

        Args:
            max_log_lines: Maximum log lines to retain per job.
            max_jobs: Maximum number of jobs to keep in memory (LRU).
        """
        self._jobs: OrderedDict[str, _JobState] = OrderedDict()
        self._max_log_lines = max_log_lines
        self._max_jobs = max_jobs
        self._submitting: set[str] = set()

    def create(self, request_params: Optional[dict] = None, *, submitting: bool = False) -> str:
        """Create a new job and return its ID."""
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = _JobState(job_id, self._max_log_lines, request_params)
        self._jobs[job_id].status = "running"
        if submitting:
            self._submitting.add(job_id)
        else:
            self.confirm(job_id)
        return job_id

    def confirm(self, job_id: str) -> None:
        """Expose a submitted job without losing events received during submission."""
        self._submitting.discard(job_id)
        while len(self._jobs) - len(self._submitting) > self._max_jobs:
            oldest = next(jid for jid in self._jobs if jid not in self._submitting)
            del self._jobs[oldest]

    def reject(self, job_id: str) -> None:
        self._submitting.discard(job_id)
        self._jobs.pop(job_id, None)

    def apply_event(self, event: dict) -> None:
        """Apply an event to a job, updating its state.

        Handles: log, progress, result, error, done, cancelled events.
        """
        job = self._jobs.get(event.get("job_id"))
        if not job:
            return
        etype = event.get("type")
        if etype == "log":
            job.logs.append(f"{event.get('level', 'INFO')}: {event.get('msg', '')}")
        elif etype == "progress":
            job.stage = event.get("detail") or event.get("stage") or job.stage
        elif etype == "result" and event.get("result_type") == "playlist":
            job.playlist = PlaylistOut.from_worker(event.get("playlist", {}))
        elif etype == "result":
            job.tool_result = dict(event)
        elif etype == "error":
            job.error = event.get("message", "Unknown error")
        elif etype == "done":
            if event.get("cancelled"):
                job.status = "cancelled"
            elif event.get("ok"):
                job.status = "success"
            else:
                job.status = "failed"
                if event.get("detail") and not job.error:
                    job.error = event["detail"]

    def _to_out(self, job: _JobState, *, summary: bool = False) -> JobOut:
        """Convert internal state to response model."""
        playlist_summary = None
        if summary and job.playlist is not None:
            playlist_summary = PlaylistSummary(
                name=job.playlist.name, track_count=job.playlist.track_count, metrics=job.playlist.metrics
            )
        return JobOut(
            job_id=job.job_id,
            status=job.status,
            stage=job.stage,
            error=job.error,
            playlist=None if summary else job.playlist,
            playlist_summary=playlist_summary,
            tool_result=None if summary else job.tool_result,
            created_at=job.created_at,
            request_params=job.request_params,
        )

    def get(self, job_id: str) -> Optional[JobOut]:
        """Get a job by ID, or None if not found."""
        job = self._jobs.get(job_id)
        return self._to_out(job) if job and job_id not in self._submitting else None

    def logs(self, job_id: str) -> list[str]:
        """Get all logs for a job, or empty list if not found."""
        job = self._jobs.get(job_id)
        return list(job.logs) if job else []

    def recent(self, *, summary: bool = False) -> list[JobOut]:
        """Get all jobs, newest first."""
        return [
            self._to_out(j, summary=summary)
            for j in reversed(self._jobs.values())
            if j.job_id not in self._submitting
        ]

    def clear_ids(self, keep_running: bool = True, keep: Collection[str] = ()) -> list[str]:
        """Remove finished jobs from the registry, returning their ids.

        By default an in-flight job (``running``/``pending``) is preserved --
        clearing it would orphan the worker events still arriving for it and lose
        its eventual result. Pass ``keep_running=False`` to drop everything.
        ``keep`` names jobs to leave alone (edited playlists survive a clear).
        """
        skip = {"running", "pending"} if keep_running else set()
        to_remove = [
            jid for jid, job in self._jobs.items()
            if jid not in self._submitting and jid not in keep and job.status not in skip
        ]
        for jid in to_remove:
            del self._jobs[jid]
        return to_remove

    def clear(self, keep_running: bool = True) -> int:
        """Like :meth:`clear_ids`, returning how many were cleared."""
        return len(self.clear_ids(keep_running))

    def remove(self, job_id: str) -> bool:
        """Drop one job (never one still being submitted). True if it was there."""
        if job_id in self._submitting or job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        return True

    def finished_playlist(self, job_id: Optional[str]) -> Optional[tuple[dict, PlaylistOut, float]]:
        """(request params, playlist, created_at) of a successful job that produced a playlist."""
        job = self._jobs.get(job_id) if job_id else None
        if job is None or job.status != "success" or job.playlist is None:
            return None
        return job.request_params, job.playlist, job.created_at
