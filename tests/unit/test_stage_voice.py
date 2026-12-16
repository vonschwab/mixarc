"""The `voice` analyze stage: vocal scan behind the Instrumental checkbox."""
import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import scripts.analyze_library as al
from src.analyze import energy_runner as er
from src.playlist.request_models import ANALYZE_LIBRARY_STAGE_ORDER, LibraryPipelineRequest


def _ctx(tmp_path, config_text="library: {}\n", force=False, energy_workers=None):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(config_text, encoding="utf-8")
    np.savez(tmp_path / "data_matrices_step1.npz",
             track_ids=np.array(["a", "b", "c"], dtype=object))
    return {
        "args": types.SimpleNamespace(force=force, energy_workers=energy_workers),
        "config_path": str(cfg), "out_dir": str(tmp_path),
        "db_path": str(tmp_path / "m.db"), "cancellation_check": None,
    }


@pytest.fixture
def windows_with_wsl(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(al.shutil, "which", lambda name: r"C:\Windows\System32\wsl.exe")


def _write_checkpoint(tmp_path, *track_ids):
    folder = tmp_path / "instrumental"
    folder.mkdir()
    (folder / "checkpoint.jsonl").write_text(
        "".join(json.dumps({"track_id": t, "voice_prob": 0.5}) + "\n" for t in track_ids),
        encoding="utf-8",
    )


def test_voice_is_a_default_stage_right_after_energy():
    order = list(ANALYZE_LIBRARY_STAGE_ORDER)
    assert order.index("voice") == order.index("energy") + 1
    assert "voice" in al.STAGE_FUNCS
    assert LibraryPipelineRequest(config_path="x.yaml", stages=["voice"]).stages == ["voice"]


def test_gui_stage_list_matches_the_pipeline():
    source = (Path(al.ROOT_DIR) / "web/src/components/ToolsPanel.tsx").read_text(encoding="utf-8")
    block = source.split("const ALL_STAGES = [", 1)[1].split("]", 1)[0]
    assert [s.strip().strip('"') for s in block.split(",") if s.strip()] == list(ANALYZE_LIBRARY_STAGE_ORDER)


def test_pending_counts_only_tracks_without_a_voice_result(tmp_path):
    _ctx(tmp_path)
    _write_checkpoint(tmp_path, "a", "gone-from-library")
    assert er.pending_voice(tmp_path) == (2, 3)


def test_runs_the_voice_extractor_after_flushing_the_database(tmp_path, monkeypatch, windows_with_wsl):
    order = []
    monkeypatch.setattr(al, "_energy_preflight", lambda cfg: order.append("preflight"))
    monkeypatch.setattr(al, "_checkpoint_metadata_for_wsl", lambda p: order.append("flush"))

    def run(cfg, **kwargs):
        order.append("scan")
        assert cfg.workers == 3
        return {"ok": 3, "missing": 0, "error": 0, "total": 3, "processed": 3, "sidecar": "/x.npz"}

    monkeypatch.setattr(er, "run_voice_scan", run)
    res = al.stage_voice(_ctx(tmp_path, energy_workers=3))
    assert order == ["preflight", "flush", "scan"]
    assert res["skipped"] is False and res["pending"] == 3 and res["ok"] == 3


def test_skips_without_starting_wsl_when_everything_is_scanned(tmp_path, monkeypatch, windows_with_wsl):
    ctx = _ctx(tmp_path)
    _write_checkpoint(tmp_path, "a", "b", "c")
    monkeypatch.setattr(al, "_energy_preflight", lambda cfg: pytest.fail("started WSL"))
    assert al.stage_voice(ctx)["skipped"] is True


def test_skips_when_essentia_is_not_set_up(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(al, "_energy_preflight", lambda cfg: pytest.fail("started WSL"))
    res = al.stage_voice(_ctx(tmp_path))
    assert res["skipped"] is True and "not configured" in res["reason"]


def test_broken_setup_is_an_error_not_a_skip(tmp_path, monkeypatch, windows_with_wsl):
    def boom(cfg):
        raise RuntimeError("WSL energy environment not ready")

    monkeypatch.setattr(al, "_energy_preflight", boom)
    with pytest.raises(RuntimeError, match="WSL"):
        al.stage_voice(_ctx(tmp_path))


def test_scan_launches_the_voice_script_and_reads_its_counts(caplog):
    captured = {}

    class Proc:
        stdout = iter([
            "  50/60  2.00 trk/s  ETA 0.0h\n",
            "scan pass done: 60 tracks in 0.01h\n",
            "wrote /x/instrumental/instrumental_sidecar.npz: ok=57 missing=1 error=2 total=60\n",
        ])

        def wait(self, timeout=None):
            return 0

    def popen(cmd, **kwargs):
        captured["cmd"] = " ".join(cmd)
        return Proc()

    with caplog.at_level(logging.INFO):
        res = er.run_voice_scan(er.EnergyConfig(workers=2), repo_root=Path(r"C:\repo"), force=False,
                                logger=logging.getLogger("t"), popen=popen)
    # By path it fails at import: the script needs the `scripts` package.
    assert "-m scripts.extract_instrumental_sidecar --workers 2" in captured["cmd"]
    assert res == {"ok": 57, "missing": 1, "error": 2, "total": 60, "processed": 60,
                   "sidecar": "/x/instrumental/instrumental_sidecar.npz"}
    assert "voice: scan pass done" in caplog.text


def test_report_shows_this_runs_count_and_unreadable_tracks():
    result = {"processed": 60, "error": 2, "total": 60}
    assert al._extract_processed_and_errors("voice", result) == (60, 2, "sidecar_track_errors")


def test_extractor_prints_progress_and_the_summary_the_stage_reads(tmp_path, monkeypatch, capsys):
    """Progress lines are also what lets a cancel request through mid-scan."""
    import scripts.extract_instrumental_sidecar as ext

    monkeypatch.setattr(ext, "SIDECAR", str(tmp_path / "instrumental_sidecar.npz"))
    monkeypatch.setattr(ext, "CKPT", str(tmp_path / "checkpoint.jsonl"))
    records = [{"track_id": str(i), "voice_prob": 0.5} for i in range(58)]
    records += [{"track_id": "58", "missing": True}, {"track_id": "59", "error": "bad file"}]
    ext._scan_and_merge(iter(records), total=60)
    out = capsys.readouterr().out.splitlines()
    assert any(line.strip().startswith("25/60") for line in out)
    assert any(er._PROCESSED_RE.match(line) for line in out)
    match = er._RESULT_RE.search(out[-1])
    assert match and match.groups() == ("58", "1", "1", "60")
    assert er._SIDECAR_RE.match(out[-1])
    assert np.load(tmp_path / "instrumental_sidecar.npz", allow_pickle=True)["voice_prob"].shape == (60,)


# --- scanned in the same pass as energy -------------------------------------------------

_TOGETHER = {
    "energy": {"ok": 3, "missing": 0, "error": 0, "total": 3, "processed": 3, "sidecar": "/e.npz"},
    "voice": {"ok": 2, "missing": 0, "error": 1, "total": 3, "processed": 3, "sidecar": "/v.npz"},
}


def _write_energy_checkpoint(tmp_path, *track_ids):
    folder = tmp_path / "energy"
    folder.mkdir()
    (folder / "checkpoint.jsonl").write_text(
        "".join(json.dumps({"track_id": t, "arousal_p50": 0.5}) + "\n" for t in track_ids),
        encoding="utf-8",
    )


@pytest.fixture
def wsl_calls(monkeypatch, windows_with_wsl):
    """Every WSL launch the stages make, by kind; separate scans return their own counts."""
    calls = []
    monkeypatch.setattr(al, "_energy_preflight", lambda cfg: None)
    monkeypatch.setattr(al, "_checkpoint_metadata_for_wsl", lambda p: None)

    def together(cfg, **kwargs):
        calls.append(("together", kwargs["force"]))
        return _TOGETHER

    monkeypatch.setattr(er, "run_together_scan", together)
    monkeypatch.setattr(er, "run_energy_scan", lambda cfg, **kw: calls.append(("energy", kw["force"])) or
                        {"ok": 3, "missing": 0, "error": 0, "total": 3, "processed": 3})
    monkeypatch.setattr(er, "run_voice_scan", lambda cfg, **kw: calls.append(("voice", kw["force"])) or
                        {"ok": 3, "missing": 0, "error": 0, "total": 3, "processed": 3})
    return calls


def _both(tmp_path, **kw):
    ctx = _ctx(tmp_path, **kw)
    ctx["stages_requested"] = ["energy", "voice"]
    return ctx


def test_both_stages_requested_scan_each_new_track_once(tmp_path, wsl_calls):
    ctx = _both(tmp_path)
    energy = al.stage_energy(ctx)
    voice = al.stage_voice(ctx)
    assert wsl_calls == [("together", False)]
    assert energy["skipped"] is False and energy["ok"] == 3 and energy["pending"] == 3
    # The voice stage reports its own counts, and says where they came from.
    assert voice["skipped"] is False and voice["scanned_with"] == "energy"
    assert (voice["ok"], voice["error"], voice["processed"]) == (2, 1, 3)
    assert al._extract_processed_and_errors("voice", voice) == (3, 1, "sidecar_track_errors")


def test_force_with_both_stages_redoes_each_track_once(tmp_path, wsl_calls):
    ctx = _both(tmp_path, force=True)
    al.stage_energy(ctx)
    voice = al.stage_voice(ctx)
    assert wsl_calls == [("together", True)]          # voice does not scan a second time
    assert voice["scanned_with"] == "energy"


def test_energy_alone_when_voice_is_not_requested(tmp_path, wsl_calls):
    ctx = _ctx(tmp_path)
    ctx["stages_requested"] = ["energy"]
    al.stage_energy(ctx)
    assert wsl_calls == [("energy", False)]
    assert "scanned_together" not in ctx
    ctx2 = _ctx(tmp_path)                                  # no stage list at all (e.g. run from the GUI)
    al.stage_energy(ctx2)
    assert wsl_calls == [("energy", False), ("energy", False)]


def test_energy_alone_when_every_track_already_has_a_voice_result(tmp_path, wsl_calls):
    _write_checkpoint(tmp_path, "a", "b", "c")
    ctx = _both(tmp_path)
    al.stage_energy(ctx)
    assert wsl_calls == [("energy", False)]
    assert al.stage_voice(ctx)["skipped"] is True and wsl_calls == [("energy", False)]


def test_voice_still_runs_alone_when_energy_has_nothing_to_do(tmp_path, wsl_calls):
    _write_energy_checkpoint(tmp_path, "a", "b", "c")
    ctx = _both(tmp_path)
    assert al.stage_energy(ctx)["skipped"] is True
    voice = al.stage_voice(ctx)
    assert wsl_calls == [("voice", False)]
    assert voice["skipped"] is False and "scanned_with" not in voice


def test_a_failed_combined_scan_leaves_voice_to_run_on_its_own_later(tmp_path, wsl_calls, monkeypatch):
    def boom(cfg, **kwargs):
        raise RuntimeError("extractor exited with code 1")

    monkeypatch.setattr(er, "run_together_scan", boom)
    ctx = _both(tmp_path)
    with pytest.raises(RuntimeError):
        al.stage_energy(ctx)
    assert "scanned_together" not in ctx
    al.stage_voice(ctx)                                # a later run of the voice stage alone
    assert wsl_calls == [("voice", False)]


def test_the_voice_stage_is_never_skipped_on_its_fingerprint_after_a_shared_scan():
    plain = {"stages_requested": ["energy", "voice"]}
    shared = {"scanned_together": {"voice": {}}}
    assert al._fingerprint_skip_allowed(plain, "voice") is True
    assert al._fingerprint_skip_allowed(shared, "voice") is False
    assert al._fingerprint_skip_allowed(shared, "energy") is True
    assert al._fingerprint_skip_allowed(plain, "muq") is False and al._fingerprint_skip_allowed(plain, "scan") is False


def test_the_run_report_says_voice_was_scanned_with_energy(tmp_path, monkeypatch, windows_with_wsl):
    db = tmp_path / "metadata.db"
    import sqlite3
    sqlite3.connect(db).close()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"library:\n  database_path: {db}\n  music_directory: {tmp_path}\n", encoding="utf-8")
    np.savez(tmp_path / "data_matrices_step1.npz", track_ids=np.array(["a", "b", "c"], dtype=object))
    monkeypatch.setattr(al, "_energy_preflight", lambda c: None)
    monkeypatch.setattr(al, "_checkpoint_metadata_for_wsl", lambda p: None)
    monkeypatch.setattr(er, "run_together_scan", lambda c, **kw: _TOGETHER)
    args = al.parse_args(["--config", str(cfg), "--db-path", str(db), "--stages", "energy,voice",
                          "--out-dir", str(tmp_path)])
    assert al.run_pipeline(args) == 0
    report = json.loads((tmp_path / "analyze_run_report.json").read_text(encoding="utf-8"))
    assert report["stages"]["voice"]["decision"] == "ran"
    assert report["stages"]["voice"]["reason"] == "scanned_with_energy"
    assert report["stages"]["voice"]["processed_count"] == 3
    assert report["stages"]["voice"]["errors_count"] == 1
    assert report["stages"]["energy"]["reason"] != "scanned_with_energy"
