"""The combined WSL extractor: one decode and one embedding per track, two sidecars.

Run under plain pytest: essentia is never imported, the audio decode and the models
are replaced with fakes, and the worker pool is replaced by an in-process loop.
"""
import json
import types

import numpy as np
import pytest

import scripts.extract_energy_sidecar as en
import scripts.extract_essentia_sidecars as tog
import scripts.extract_instrumental_sidecar as vo
from src.analyze import energy_runner as er

EMB = np.ones((3, 200), dtype=np.float32)
AV = np.array([[0.2, 0.4], [0.4, 0.6], [0.6, 0.8]])
DC = np.array([[0.5, 0.5], [0.7, 0.3], [0.9, 0.1]])
VI = np.array([[0.9, 0.1], [0.7, 0.3], [0.5, 0.5]])  # voice column is 1


@pytest.fixture
def fake_models(monkeypatch):
    """Stand-ins for the loaded models, recording what was asked of them."""
    calls = {"decode": [], "emb": 0, "av": 0, "dc": 0, "vi": 0}

    def decode(path):
        calls["decode"].append(path)
        return np.ones(16000, dtype=np.float32)

    def emb(audio):
        calls["emb"] += 1
        return EMB

    def head(name, out):
        def run(e):
            calls[name] += 1
            return out
        return run

    monkeypatch.setattr(tog, "_decode", decode)
    monkeypatch.setattr(tog, "_emb", emb)
    monkeypatch.setattr(en, "_av", head("av", AV))
    monkeypatch.setattr(en, "_dc", head("dc", DC))
    monkeypatch.setattr(vo, "_vi", head("vi", VI))
    monkeypatch.setattr(vo, "_VOICE_COL", 1)
    monkeypatch.setattr(tog, "_file_exists", lambda p: p != "/gone.flac")
    return calls


def test_each_head_keeps_its_own_record_format():
    assert en.energy_fields(EMB, AV, DC) == {
        "valence": 0.4, "arousal_p10": 0.44, "arousal_p50": 0.6, "arousal_p90": 0.76,
        "danceability": 0.7, "frames": 3,
    }
    assert vo.voice_fields(EMB, VI, 1) == {"voice_prob": 0.3, "frames": 3}


def test_plan_gives_each_track_only_the_heads_it_needs():
    paths = {t: f"/{t}.flac" for t in "abcd"}
    todo = tog.plan_todo(list("abcd"), paths, done_energy={"a", "c"}, done_voice={"b", "c"}, force=False)
    assert todo == [("a", "/a.flac", False, True), ("b", "/b.flac", True, False), ("d", "/d.flac", True, True)]


def test_force_redoes_both_heads_once_for_every_track():
    todo = tog.plan_todo(["a", "b"], {"a": "/a"}, done_energy={"a", "b"}, done_voice={"a", "b"}, force=True)
    assert todo == [("a", "/a", True, True), ("b", None, True, True)]


def test_a_track_is_decoded_and_embedded_once_for_both_heads(fake_models):
    rec = tog.process(("a", "/a.flac", True, True))
    assert fake_models["decode"] == ["/a.flac"] and fake_models["emb"] == 1
    assert rec["energy"] == {"track_id": "a", **en.energy_fields(EMB, AV, DC)}
    assert rec["voice"] == {"track_id": "a", **vo.voice_fields(EMB, VI, 1)}


def test_a_track_needing_one_head_runs_only_that_head(fake_models):
    only_voice = tog.process(("a", "/a.flac", False, True))
    assert only_voice["energy"] is None and only_voice["voice"]["voice_prob"] == 0.3
    assert fake_models["av"] == 0 and fake_models["dc"] == 0
    only_energy = tog.process(("b", "/b.flac", True, False))
    assert only_energy["voice"] is None and only_energy["energy"]["danceability"] == 0.7
    assert fake_models["vi"] == 1


def test_missing_and_failed_tracks_get_a_record_in_every_wanted_head(fake_models, monkeypatch):
    assert tog.process(("m", "/gone.flac", True, True)) == {
        "energy": {"track_id": "m", "missing": True}, "voice": {"track_id": "m", "missing": True}}
    assert tog.process(("n", None, False, True)) == {"energy": None, "voice": {"track_id": "n", "missing": True}}

    def bad(path):
        raise RuntimeError("cannot decode")

    monkeypatch.setattr(tog, "_decode", bad)
    out = tog.process(("e", "/e.flac", True, True))
    assert out["energy"]["error"] == out["voice"]["error"] and "cannot decode" in out["voice"]["error"]
    monkeypatch.setattr(tog, "_decode", lambda p: np.zeros(0, dtype=np.float32))
    assert tog.process(("z", "/z.flac", True, True))["voice"] == {"track_id": "z", "error": "empty_audio"}


def test_thread_caps_are_set_before_numpy_is_imported():
    source = open(tog.__file__, encoding="utf-8").read()
    # The extractor modules it imports are what import numpy.
    assert source.index("OPENBLAS_NUM_THREADS") < source.index("import scripts.extract_energy_sidecar")


def test_options_match_the_two_single_extractors():
    a = tog._parse_args(["--force", "--limit", "5", "--track-ids", "a,b", "--out-dir", "x", "--workers", "2"])
    assert (a.force, a.limit, a.track_ids, a.out_dir, a.workers) == (True, 5, "a,b", "x", 2)
    d = tog._parse_args([])
    assert (d.workers, d.limit, d.merge_only, d.force, d.track_ids, d.out_dir) == (14, 0, False, False, "", "")
    assert en._parse_args(["--out-dir", "x", "--track-ids", "a"]).out_dir == "x"
    assert vo._parse_args(["--out-dir", "x"]).out_dir == "x"


@pytest.fixture
def run(tmp_path, monkeypatch, fake_models, capsys):
    """Run main() in-process against a scratch output folder; returns (stdout lines, calls)."""
    monkeypatch.setattr(tog, "_artifact_track_ids", lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(en, "_artifact_track_ids", lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(vo, "_artifact_track_ids", lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(tog, "_paths_for",
                        lambda tids: {t: ("/gone.flac" if t == "d" else f"/{t}.flac") for t in tids})
    seen = []
    # Two merges in one second would back up to the same name; WSL's rename overwrites, Windows' does not.
    monkeypatch.setattr(en.os, "rename", en.os.replace)

    def in_process(todo, workers):
        for item in todo:
            seen.append(item)
            yield tog.process(item)

    monkeypatch.setattr(tog, "_results", in_process)

    def go(*argv):
        tog.main(["--out-dir", str(tmp_path), *argv])
        return capsys.readouterr().out.splitlines()

    go.seen = seen
    go.out = tmp_path
    return go


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_main_writes_both_checkpoints_and_both_sidecars_under_the_output_folder(run):
    lines = run()
    assert [r["track_id"] for r in _records(run.out / "energy" / "checkpoint.jsonl")] == ["a", "b", "c", "d"]
    assert [r["track_id"] for r in _records(run.out / "instrumental" / "checkpoint.jsonl")] == ["a", "b", "c", "d"]
    assert _records(run.out / "instrumental" / "checkpoint.jsonl")[3] == {"track_id": "d", "missing": True}
    energy = np.load(run.out / "energy" / "energy_sidecar.npz", allow_pickle=True)
    voice = np.load(run.out / "instrumental" / "instrumental_sidecar.npz", allow_pickle=True)
    assert list(energy["track_ids"]) == ["a", "b", "c", "d"] and energy["danceability"][0] == np.float32(0.7)
    assert voice["voice_prob"][0] == np.float32(0.3) and np.isnan(voice["voice_prob"][3])

    # The lines the analyze stage reads: one pass summary, then one result line per sidecar.
    assert any(er._PROCESSED_RE.match(line) for line in lines)
    summary = next(i for i, line in enumerate(lines) if er._PROCESSED_RE.match(line))
    assert lines[summary - 1] == ""        # a worker's torn log line cannot run into the summary
    assert any(er._TOGETHER_RE.match(line) for line in lines)
    wrote = [line for line in lines if er._SIDECAR_RE.match(line)]
    assert [er._SIDECAR_RE.match(w).group(1).rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for w in wrote] == [
        "energy_sidecar.npz", "instrumental_sidecar.npz"]
    assert [er._RESULT_RE.search(w).groups() for w in wrote] == [("3", "1", "0", "4"), ("3", "1", "0", "4")]


def test_progress_lines_come_often_enough_to_cancel_between(run, monkeypatch):
    monkeypatch.setattr(tog, "_artifact_track_ids", lambda: [f"t{i}" for i in range(60)])
    monkeypatch.setattr(en, "_artifact_track_ids", lambda: [f"t{i}" for i in range(60)])
    lines = run()
    assert [line.strip().split()[0] for line in lines if line.strip().startswith(("25/", "50/"))] == ["25/60", "50/60"]


def test_a_track_done_in_one_checkpoint_only_runs_the_other_head(run):
    energy_dir = run.out / "energy"
    energy_dir.mkdir()
    (energy_dir / "checkpoint.jsonl").write_text(
        json.dumps({"track_id": "a", "valence": 0.1, "arousal_p10": 0.1, "arousal_p50": 0.1,
                    "arousal_p90": 0.1, "danceability": 0.1, "frames": 9}) + "\n", encoding="utf-8")
    run()
    assert run.seen[0] == ("a", "/a.flac", False, True)
    energy = _records(energy_dir / "checkpoint.jsonl")
    assert [r["track_id"] for r in energy] == ["a", "b", "c", "d"] and energy[0]["frames"] == 9


def test_a_crash_mid_scan_leaves_both_checkpoints_resumable(run, monkeypatch, fake_models):
    def dies_after_two(todo, workers):
        for i, item in enumerate(todo):
            if i == 2:
                raise KeyboardInterrupt("cancelled")
            yield tog.process(item)

    monkeypatch.setattr(tog, "_results", dies_after_two)
    with pytest.raises(KeyboardInterrupt):
        tog.main(["--out-dir", str(run.out)])
    assert [r["track_id"] for r in _records(run.out / "energy" / "checkpoint.jsonl")] == ["a", "b"]
    assert [r["track_id"] for r in _records(run.out / "instrumental" / "checkpoint.jsonl")] == ["a", "b"]
    assert not (run.out / "energy" / "energy_sidecar.npz").exists()

    monkeypatch.setattr(tog, "_results", lambda todo, workers: (tog.process(i) for i in todo))
    tog.main(["--out-dir", str(run.out)])
    assert [r["track_id"] for r in _records(run.out / "energy" / "checkpoint.jsonl")] == ["a", "b", "c", "d"]
    assert [r["track_id"] for r in _records(run.out / "instrumental" / "checkpoint.jsonl")] == ["a", "b", "c", "d"]


def test_force_and_limit_and_track_ids_select_like_the_single_extractors(run):
    run()
    run.seen.clear()
    assert run() and run.seen == []                    # nothing pending: nothing is scanned
    run("--force", "--limit", "2")
    assert [s[0] for s in run.seen] == ["a", "b"] and all(s[2] and s[3] for s in run.seen)
    run.seen.clear()
    run("--force", "--track-ids", "c")
    assert [s[0] for s in run.seen] == ["c"]


def test_unknown_track_ids_are_refused(run):
    with pytest.raises(ValueError, match="not in artifact"):
        run("--track-ids", "zzz")


def test_merge_only_rebuilds_both_sidecars_without_scanning(run):
    run()
    (run.out / "energy" / "energy_sidecar.npz").unlink()
    (run.out / "instrumental" / "instrumental_sidecar.npz").unlink()
    run.seen.clear()
    lines = run("--merge-only")
    assert run.seen == []
    assert (run.out / "energy" / "energy_sidecar.npz").exists()
    assert (run.out / "instrumental" / "instrumental_sidecar.npz").exists()
    assert len([line for line in lines if er._SIDECAR_RE.match(line)]) == 2


def test_the_pool_is_a_spawn_pool_with_the_chunking_the_single_scans_use(monkeypatch):
    seen = {}

    class Pool:
        def __init__(self, workers, initializer):
            seen["workers"], seen["init"] = workers, initializer

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def imap_unordered(self, fn, todo, chunksize):
            seen["fn"], seen["chunksize"] = fn, chunksize
            return iter([])

    monkeypatch.setattr(tog.multiprocessing, "get_context",
                        lambda method: seen.setdefault("method", method) and types.SimpleNamespace(Pool=Pool))
    list(tog._results([("a", "/a", True, True)], 3))
    assert seen["method"] == "spawn" and seen["workers"] == 3 and seen["chunksize"] == 4
    assert seen["fn"] is tog.process and seen["init"] is tog._init
