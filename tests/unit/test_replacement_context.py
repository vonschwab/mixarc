"""Replace after a restart: the worker rebuilds its cache from data/replacement_context.db.

The rebuilt cache must give the SAME suggestions as the live one for the same playlist,
including after a replacement was applied, with Radio exclusions and artist rules in force.
Only ids and scalars are stored; arrays (BPM, the artifact) are reloaded.
"""
import json
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.playlist.artist_identity_resolver import parse_artist_identity_config

PLAYLIST = ["t0", "t1", "t2", "t3", "t4", "t5"]
POOL = {f"t{i}": 0.9 - i / 100 for i in range(6, 50)}
BPM = {f"t{i}": 90.0 + i for i in range(50)}


@pytest.fixture()
def env(monkeypatch, synthetic_artifact, tmp_path):
    from src.playlist import bpm_loader
    from src.playlist_gui import worker

    path, _bundle = synthetic_artifact
    monkeypatch.setattr(worker, "_REPLACEMENT_JOBS", worker.OrderedDict())
    monkeypatch.setattr(worker, "_REPLACEMENT_CONTEXT", None)
    monkeypatch.setattr(worker, "_fetch_replacement_display_rows", lambda *_a: {})
    # BPM is reloaded per artifact, keyed by track id, so a reordered artifact still lines up.
    monkeypatch.setattr(bpm_loader, "load_bpm_arrays", lambda ids, **_k: {
        "perceptual_bpm": np.array([BPM.get(str(t), np.nan) for t in ids], dtype=float)})
    out: list[dict] = []
    monkeypatch.setattr(worker, "emit_result", lambda _t, payload: out.append(payload))
    monkeypatch.setattr(worker, "emit_done", lambda *a, **k: out.append({"done": a}))
    monkeypatch.setattr(worker, "emit_error", lambda msg, *a, **k: out.append({"error": msg}))
    return SimpleNamespace(worker=worker, artifact=path, out=out, store=tmp_path / "data" / "replacement_context.db")


def _populate(env, *, cap=None, min_gap=0, radio_excluded=(), identity=None, pool=POOL, playlist=PLAYLIST):
    worker = env.worker
    config = {"playlists": {"ds_pipeline": {
        "pier_bridge": {"max_non_seed_tracks_per_artist": cap},
        "constraints": {"min_gap": min_gap, "artist_identity": identity},
    }}}
    generator = SimpleNamespace(
        config=SimpleNamespace(config=config), radio_excluded_track_ids=set(radio_excluded),
        _last_ds_report={"artifact_path": str(env.artifact), "transition_floor": 1e-9,
                         "playlist_stats": {"candidate_pool": {"seed_sonic_sim_track_ids": dict(pool)}}},
    )
    result = {"name": "P", "tracks": [{"rating_key": t} for t in playlist]}
    worker._populate_last_generation_cache(generator=generator, playlist_result=result,
                                           db_path=str(env.store.parent / "library.db"), job_id="job")
    from src.playlist_gui import replacement_context
    replacement_context.save_context(env.store, "job", worker._REPLACEMENT_JOBS["job"])


def _suggest(env, playlist, position, *, restart):
    worker = env.worker
    if restart:
        worker._REPLACEMENT_JOBS.clear()
        worker._REPLACEMENT_CONTEXT = None
        worker._reset_last_generation_cache()
    env.out.clear()
    worker.handle_find_replacement_suggestions({
        "source_job_id": "job", "position": position, "top_k": 50, "playlist_track_ids": playlist,
        "replacement_context_path": str(env.store)})
    assert not any("error" in o for o in env.out), env.out
    return next(o for o in env.out if "candidates" in o)


def _same(live, rebuilt):
    assert [c["track_id"] for c in rebuilt["candidates"]] == [c["track_id"] for c in live["candidates"]]
    for a, b in zip(live["candidates"], rebuilt["candidates"]):
        for key in ("mean_t", "t_prev", "t_next", "perceptual_bpm"):
            assert b[key] == pytest.approx(a[key], nan_ok=True), key
    for key in ("current_track_id", "prev_track_id", "next_track_id", "position"):
        assert rebuilt[key] == live[key]


def test_a_restart_gives_the_same_suggestions(env):
    _populate(env)
    live = _suggest(env, PLAYLIST, 2, restart=False)
    assert live["candidates"]
    assert env.store.exists()
    _same(live, _suggest(env, PLAYLIST, 2, restart=True))


def test_a_restart_before_any_generation_still_finds_the_sonic_space(env, tmp_path):
    """The live artifact stores its sonic space only as X_sonic_muq. Which space to read is
    process-wide state set when a generation loads config.yaml, and a freshly started worker
    can be asked for replacements before it has generated anything."""
    from src.features.artifacts import get_sonic_variant_override, load_artifact_bundle, set_sonic_variant_override

    with np.load(env.artifact, allow_pickle=True) as data:
        arrays = {k.replace("X_sonic", "X_sonic_muq"): data[k] for k in data.files}
    env.artifact = tmp_path / "muq_only.npz"
    np.savez(env.artifact, **arrays)
    before = get_sonic_variant_override()
    try:
        set_sonic_variant_override("muq")
        _populate(env)
        live = _suggest(env, PLAYLIST, 2, restart=False)
        set_sonic_variant_override(None)   # what a new process starts with
        _same(live, _suggest(env, PLAYLIST, 2, restart=True))
        rebuilt = env.worker._REPLACEMENT_JOBS["job"].artifact_bundle
        set_sonic_variant_override("muq")  # the next generation loads config.yaml ...
        assert load_artifact_bundle(env.artifact) is rebuilt  # ... and must not load a second copy
    finally:
        set_sonic_variant_override(before)


def test_after_a_replacement_was_applied_the_rebuilt_cache_still_agrees(env):
    _populate(env)
    first = _suggest(env, PLAYLIST, 2, restart=False)
    swapped = list(PLAYLIST)
    swapped[2] = first["candidates"][0]["track_id"]
    live = _suggest(env, swapped, 3, restart=False)
    rebuilt = _suggest(env, swapped, 3, restart=True)
    assert rebuilt["prev_track_id"] == swapped[2]
    _same(live, rebuilt)
    # the track now in the playlist is never offered again
    assert swapped[2] not in {c["track_id"] for c in rebuilt["candidates"]}


def test_radio_exclusions_survive_the_restart(env):
    _populate(env)
    unrestricted = _suggest(env, PLAYLIST, 2, restart=False)
    banned = {c["track_id"] for c in unrestricted["candidates"][:5]}
    _populate(env, radio_excluded=banned)
    live = _suggest(env, PLAYLIST, 2, restart=False)
    rebuilt = _suggest(env, PLAYLIST, 2, restart=True)
    assert banned.isdisjoint(c["track_id"] for c in live["candidates"])
    assert banned.isdisjoint(c["track_id"] for c in rebuilt["candidates"])
    _same(live, rebuilt)


def test_artist_rules_survive_the_restart(env):
    _populate(env)
    ruleless = {c["track_id"] for c in _suggest(env, PLAYLIST, 2, restart=False)["candidates"]}
    _populate(env, cap=1, min_gap=2, identity={"enabled": True, "split_delimiters": [" & "]})
    live = _suggest(env, PLAYLIST, 2, restart=False)
    assert {c["track_id"] for c in live["candidates"]} < ruleless  # the rules did bite
    rebuilt = _suggest(env, PLAYLIST, 2, restart=True)
    _same(live, rebuilt)
    assert env.worker._REPLACEMENT_JOBS["job"].artist_rules["artist_identity_cfg"] == parse_artist_identity_config(
        {"enabled": True, "split_delimiters": [" & "]})


def test_only_ids_and_scalars_are_stored(env):
    _populate(env)
    with sqlite3.connect(env.store) as db:
        rows = db.execute("SELECT * FROM contexts").fetchall()
        columns = [r[1] for r in db.execute("PRAGMA table_info(contexts)")]
    assert len(rows) == 1 and columns[:2] == ["job_id", "created_at"]
    from src.playlist_gui import replacement_context
    body = replacement_context.load_context(env.store, "job")
    assert set(body) >= {"artifact_path", "db_path", "playlist_track_ids", "candidate_pool_track_ids",
                         "transition_scalars", "transition_floor", "artist_rules"}
    assert body["playlist_track_ids"] == PLAYLIST
    assert set(body["candidate_pool_track_ids"]) == set(POOL)
    assert all(isinstance(v, (int, float, bool, type(None))) for v in body["transition_scalars"].values())
    json.dumps(body)  # plain data: no arrays


def _rewrite_artifact(path, *, extra=5, drop=(), seed=7):
    """The artifact rebuilt since: rows shuffled, new tracks appended, some tracks gone."""
    old = dict(np.load(path, allow_pickle=True))
    n = len(old["track_ids"])
    rng = np.random.default_rng(seed)
    keep = [i for i in rng.permutation(n) if str(old["track_ids"][i]) not in drop]
    new = {}
    for key, value in old.items():
        if getattr(value, "ndim", 0) >= 1 and len(value) == n:
            rows = value[keep]
            if extra:
                filler = (np.array([f"n{i}" for i in range(extra)]) if value.dtype.kind in "US"
                          else rng.normal(size=(extra, *value.shape[1:])))
                if key == "artist_keys":
                    filler = np.array([f"a{i}" for i in range(extra)])
                rows = np.concatenate([rows, filler.astype(value.dtype)])
            new[key] = rows
        else:
            new[key] = value
    new["track_ids"] = np.array(
        [str(old["track_ids"][i]) for i in keep] + [f"x{i}" for i in range(extra)])
    np.savez(path, **new)
    from src.features.artifacts import load_artifact_bundle
    load_artifact_bundle.cache_clear()  # the loader caches by path; a restart starts empty


def test_a_rebuilt_artifact_with_other_row_order_and_new_tracks_still_works(env):
    _populate(env)
    live = _suggest(env, PLAYLIST, 2, restart=False)
    _rewrite_artifact(env.artifact, extra=5)
    rebuilt = _suggest(env, PLAYLIST, 2, restart=True)
    by_id = {c["track_id"]: c for c in live["candidates"]}
    assert [c["track_id"] for c in rebuilt["candidates"]] == [c["track_id"] for c in live["candidates"]]
    for c in rebuilt["candidates"]:
        assert c["t_prev"] == pytest.approx(by_id[c["track_id"]]["t_prev"])
        assert c["perceptual_bpm"] == BPM[c["track_id"]]  # BPM reloaded for the new row order
    assert not any(c["track_id"].startswith(("x", "n")) for c in rebuilt["candidates"])


def test_pool_tracks_that_are_gone_are_dropped_and_a_missing_playlist_track_is_a_clear_error(env):
    _populate(env)
    _rewrite_artifact(env.artifact, extra=0, drop=("t7", "t8"))
    rebuilt = _suggest(env, PLAYLIST, 2, restart=True)
    assert {"t7", "t8"}.isdisjoint(c["track_id"] for c in rebuilt["candidates"])

    _rewrite_artifact(env.artifact, extra=0, drop=("t3",))
    env.worker._REPLACEMENT_JOBS.clear()
    env.out.clear()
    env.worker.handle_find_replacement_suggestions({
        "source_job_id": "job", "position": 2, "playlist_track_ids": PLAYLIST,
        "replacement_context_path": str(env.store)})
    message = next(o["error"] for o in env.out if "error" in o)
    assert "no longer" in message and "Re-run" in message
    assert any("done" in o and o["done"][1] is False for o in env.out)


def test_without_a_stored_context_the_old_message_stands(env):
    env.out.clear()
    env.worker.handle_find_replacement_suggestions({
        "source_job_id": "gone", "position": 2, "playlist_track_ids": PLAYLIST,
        "replacement_context_path": str(env.store)})
    assert "Re-run it" in next(o["error"] for o in env.out if "error" in o)
    assert not env.store.exists()  # a lookup creates nothing


def test_newest_300_contexts_are_kept(env):
    from src.playlist_gui import replacement_context as rc
    _populate(env)
    cache = env.worker._REPLACEMENT_JOBS["job"]
    for i in range(305):
        rc.save_context(env.store, f"j{i}", cache, now=time.time() + 1 + i)
    with sqlite3.connect(env.store) as db:
        kept = {r[0] for r in db.execute("SELECT job_id FROM contexts")}
    assert len(kept) == 300 and "j304" in kept and "j0" not in kept and "job" not in kept


def test_without_a_path_the_worker_stores_nothing(env, monkeypatch):
    """A command that names no store (every non-web caller, every old test) writes nowhere."""
    worker = env.worker
    saved = []
    from src.playlist_gui import replacement_context as rc
    monkeypatch.setattr(rc, "save_context", lambda *a, **k: saved.append(a))
    _populate(env)
    saved.clear()
    worker._persist_replacement_context({"job_id": "job"})
    assert saved == []
    worker._persist_replacement_context({"job_id": "job", "replacement_context_path": str(env.store)})
    assert len(saved) == 1


def test_a_separate_process_rebuilds_the_same_suggestions(env, monkeypatch):
    """A real restart: nothing but the two files on disk carries over to a new interpreter."""
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    from src.playlist import bpm_loader

    monkeypatch.setattr(bpm_loader, "load_bpm_arrays", lambda *_a, **_k: {})  # no DB in the child
    _populate(env, cap=1, min_gap=2)
    live = _suggest(env, PLAYLIST, 2, restart=False)
    script = textwrap.dedent("""
        import json, sys
        from src.playlist_gui import worker
        out = []
        worker.emit_result = lambda _t, payload: out.append(payload)
        worker.emit_done = lambda *a, **k: out.append({"done": a})
        worker.emit_error = lambda msg, *a, **k: out.append({"error": msg})
        worker.emit_log = lambda *a, **k: None
        worker._fetch_replacement_display_rows = lambda *a: {}
        worker.handle_find_replacement_suggestions({
            "source_job_id": "job", "position": 2, "top_k": 50, "playlist_track_ids": json.loads(sys.argv[2]),
            "replacement_context_path": sys.argv[1]})
        print("RESULT:" + json.dumps(out, default=str))
    """)
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [sys.executable, "-c", script, str(env.store), json.dumps(PLAYLIST)],
        cwd=root, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    line = next(ln for ln in done.stdout.splitlines() if ln.startswith("RESULT:"))
    rebuilt = next(o for o in json.loads(line[len("RESULT:"):]) if "candidates" in o)
    assert [c["track_id"] for c in rebuilt["candidates"]] == [c["track_id"] for c in live["candidates"]]
    for a, b in zip(live["candidates"], rebuilt["candidates"]):
        assert b["mean_t"] == pytest.approx(a["mean_t"])
