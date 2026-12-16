# tests/unit/test_web_jobs.py
from src.playlist_web.jobs import JobRegistry


def _gen_events(job_id):
    return [
        {"type": "log", "level": "INFO", "msg": "starting", "job_id": job_id},
        {"type": "progress", "stage": "beam", "current": 50, "total": 100, "detail": "searching", "job_id": job_id},
        {"type": "result", "result_type": "playlist", "job_id": job_id, "playlist": {
            "name": "P", "track_count": 1,
            "tracks": [{"position": 0, "artist": "A", "title": "T", "genres": []}],
            "metrics": {"mean_transition": 0.9, "min_transition": 0.8, "distinct_artists": 1}}},
        {"type": "done", "cmd": "generate_playlist", "ok": True, "detail": "Generated 1 tracks", "job_id": job_id},
    ]


def test_registry_tracks_job_to_success_with_playlist():
    reg = JobRegistry()
    jid = reg.create()
    for e in _gen_events(jid):
        reg.apply_event(e)
    job = reg.get(jid)
    assert job.status == "success"
    assert job.playlist.track_count == 1
    assert job.playlist.metrics.distinct_artists == 1
    assert reg.logs(jid)[0].endswith("starting")


def test_registry_marks_failure_with_error():
    reg = JobRegistry()
    jid = reg.create()
    reg.apply_event({"type": "error", "message": "boom", "job_id": jid})
    reg.apply_event({"type": "done", "cmd": "generate_playlist", "ok": False, "job_id": jid})
    job = reg.get(jid)
    assert job.status == "failed"
    assert job.error == "boom"


def test_recent_is_capped_and_newest_first():
    reg = JobRegistry(max_jobs=2)
    ids = [reg.create() for _ in range(3)]
    recent = reg.recent()
    assert len(recent) == 2
    assert recent[0].job_id == ids[-1]


def test_clear_removes_finished_but_keeps_running():
    reg = JobRegistry()
    done_id = reg.create()
    for e in _gen_events(done_id):
        reg.apply_event(e)
    running_id = reg.create()  # still "running", no done event

    cleared = reg.clear()

    assert cleared == 1
    remaining = [j.job_id for j in reg.recent()]
    assert remaining == [running_id]


def test_clear_all_drops_running_when_keep_running_false():
    reg = JobRegistry()
    reg.create()
    reg.create()
    assert reg.clear(keep_running=False) == 2
    assert reg.recent() == []


def test_rejected_submission_does_not_evict_job_and_fast_result_survives_confirmation():
    reg = JobRegistry(max_jobs=1)
    first = reg.create()
    rejected = reg.create(submitting=True)
    assert reg.get(rejected) is None
    reg.reject(rejected)
    assert [job.job_id for job in reg.recent()] == [first]

    accepted = reg.create(submitting=True)
    for event in _gen_events(accepted):
        reg.apply_event(event)
    assert [job.job_id for job in reg.recent()] == [first]
    reg.confirm(accepted)
    summary, = reg.recent(summary=True)
    assert summary.job_id == accepted
    assert summary.status == "success"
    assert summary.playlist is None
    assert summary.playlist_summary.track_count == 1
    assert reg.get(accepted).playlist.tracks[0].title == "T"


def test_clear_ids_spares_kept_jobs_and_reports_what_it_removed():
    reg = JobRegistry()
    plain, kept = reg.create(), reg.create()
    for jid in (plain, kept):
        for e in _gen_events(jid):
            reg.apply_event(e)
    assert reg.clear_ids(keep=[kept]) == [plain]
    assert [j.job_id for j in reg.recent()] == [kept]


def test_remove_drops_one_job_but_never_one_still_being_submitted():
    reg = JobRegistry()
    done, pending = reg.create(), reg.create(submitting=True)
    assert reg.remove(done) is True and reg.remove(done) is False
    assert reg.remove(pending) is False


def test_finished_playlist_only_for_a_successful_job_with_a_playlist():
    reg = JobRegistry()
    ok, running, failed = reg.create({"mode": "artist"}), reg.create(), reg.create()
    for e in _gen_events(ok):
        reg.apply_event(e)
    reg.apply_event({"type": "done", "ok": False, "job_id": failed})
    params, playlist, created_at = reg.finished_playlist(ok)
    assert params == {"mode": "artist"} and playlist.track_count == 1 and created_at > 0
    assert reg.finished_playlist(running) is None and reg.finished_playlist(failed) is None
    assert reg.finished_playlist(None) is None and reg.finished_playlist("nope") is None
