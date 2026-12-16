"""Drive the WSL-only Essentia extractors (energy and voice) from the Windows pipeline.

The Windows runtime never imports essentia; this module shells out to
`wsl.exe ... /opt/ess/bin/python scripts/extract_energy_sidecar.py` (or
`extract_instrumental_sidecar.py`). Each writes its own standalone sidecar:
energy (the pace axis) under <artifact>/energy/, voice probability (the
Instrumental checkbox) under <artifact>/instrumental/. Both use the same
environment, configured under `analyze.energy`.

When a run needs both, `run_together_scan` launches `extract_essentia_sidecars.py`, which
decodes and embeds each track once and still writes the two checkpoints and sidecars.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml


@dataclass
class EnergyConfig:
    distro: str = "Ubuntu-22.04"
    python: str = "/opt/ess/bin/python"
    models_dir: str = "/opt/ess/models"
    workers: int = 14


def load_energy_config(config_path: str) -> EnergyConfig:
    """Read analyze.energy from config.yaml; defaults on any miss."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}
    block = ((cfg.get("analyze") or {}).get("energy") or {})
    default = EnergyConfig()
    return EnergyConfig(
        distro=str(block.get("distro", default.distro)),
        python=str(block.get("python", default.python)),
        models_dir=str(block.get("models_dir", default.models_dir)),
        workers=int(block.get("workers", default.workers)),
    )


def win_path_to_wsl(p: str) -> str:
    p = str(p).replace("\\", "/")
    if len(p) > 1 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:]
    return p


def energy_paths(out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    return (
        out_dir / "data_matrices_step1.npz",
        out_dir / "energy" / "checkpoint.jsonl",
        out_dir / "energy" / "energy_sidecar.npz",
    )


def _pending_tracks(artifact_npz: Path, ckpt: Path) -> tuple[int, int]:
    """(artifact tracks with no checkpoint record, artifact tracks)."""
    if not artifact_npz.exists():
        return (0, 0)
    with np.load(artifact_npz, allow_pickle=True) as z:
        track_ids = [str(t) for t in z["track_ids"]]
    done: set[str] = set()
    if ckpt.exists():
        with open(ckpt, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["track_id"])
                except Exception:
                    continue
    pending = sum(1 for t in track_ids if t not in done)
    return (pending, len(track_ids))


def pending_energy(out_dir: Path) -> tuple[int, int]:
    artifact_npz, ckpt, _ = energy_paths(out_dir)
    return _pending_tracks(artifact_npz, ckpt)


def pending_voice(out_dir: Path) -> tuple[int, int]:
    out_dir = Path(out_dir)
    return _pending_tracks(
        out_dir / "data_matrices_step1.npz", out_dir / "instrumental" / "checkpoint.jsonl"
    )


def preflight_wsl(cfg: EnergyConfig, *, runner: Callable = subprocess.run) -> None:
    """Raise RuntimeError if the WSL distro, venv, or models are unreachable."""
    probe = (
        f"test -x {cfg.python} "
        f"&& test -f {cfg.models_dir}/msd-musicnn-1.pb "
        f"&& test -f {cfg.models_dir}/emomusic-msd-musicnn-2.pb "
        f"&& test -f {cfg.models_dir}/danceability-msd-musicnn-1.pb "
        f"&& test -f {cfg.models_dir}/voice_instrumental-msd-musicnn-1.pb"
    )
    cmd = ["wsl.exe", "-d", cfg.distro, "-u", "root", "--", "bash", "-c", probe]
    try:
        res = runner(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "WSL not available (wsl.exe not found). The energy and voice stages need WSL2 + "
            "the Essentia venv at /opt/ess. See project_energy_feature_exploration."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"WSL preflight failed to run: {exc!r}") from exc
    if getattr(res, "returncode", 1) != 0:
        raise RuntimeError(
            f"WSL energy environment not ready (distro={cfg.distro}, python={cfg.python}, "
            f"models={cfg.models_dir}). Set up the /opt/ess venv + models, or fix "
            f"analyze.energy in config.yaml. stderr: {getattr(res, 'stderr', '')!r}"
        )


_RESULT_RE = re.compile(
    r"ok=(\d+)\s+missing=(\d+)\s+error=(\d+)\s+total=(\d+)"
)
_SIDECAR_RE = re.compile(r"^wrote\s+(\S+):")
_PROCESSED_RE = re.compile(r"^scan pass done:\s+(\d+)\s+tracks\b")
# Combined pass only: how many tracks each head actually scanned.
_TOGETHER_RE = re.compile(r"^scanned together:\s+energy=(\d+)\s+voice=(\d+)")


def _run_wsl_extractor(
    cfg: EnergyConfig,
    *,
    script: str,
    label: str,
    repo_root: Path,
    force: bool,
    logger,
    cancellation_check: Optional[Callable[[], None]] = None,
    popen: Callable = subprocess.Popen,
    sidecars: tuple[str, ...] = (),
) -> dict:
    """Run a WSL extractor, stream progress to logger, return parsed counts.

    Cancellation is checked once per output line, so an extractor has to print
    progress regularly to be cancellable.

    A single-sidecar extractor returns one flat dict. With `sidecars` (file-name stems, one
    per sidecar the extractor writes) the `wrote <path>: ok=...` lines are kept apart by
    sidecar and the result is {stem: counts}, each with its own `processed` and `sidecar`.
    """
    wsl_repo = win_path_to_wsl(str(repo_root))
    inner = (
        f"cd {shlex.quote(wsl_repo)} && {shlex.quote(cfg.python)} "
        f"{script} --workers {int(cfg.workers)}"
    )
    if force:
        inner += " --force"
    cmd = ["wsl.exe", "-d", cfg.distro, "-u", "root", "--", "bash", "-c", inner]

    proc = popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    result = {"ok": 0, "missing": 0, "error": 0, "total": 0, "sidecar": None}
    per_sidecar = {stem: dict(result) for stem in sidecars}
    try:
        for raw in proc.stdout:  # type: ignore[union-attr]
            if cancellation_check is not None:
                cancellation_check()  # raises on cancel
            line = raw.rstrip()
            if not line:
                continue
            logger.info("%s: %s", label, line)
            scanned = _PROCESSED_RE.match(line)
            if scanned:
                result["processed"] = int(scanned.group(1))
            together = _TOGETHER_RE.match(line)
            if together:
                for stem, count in zip(sidecars, together.groups()):
                    per_sidecar[stem]["processed"] = int(count)
            m = _RESULT_RE.search(line)
            sm = _SIDECAR_RE.match(line)
            target = result
            if sidecars:
                target = next((per_sidecar[stem] for stem in sidecars if sm and stem in sm.group(1)), None)
            if target is not None:
                if m:
                    target["ok"], target["missing"], target["error"], target["total"] = (
                        int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)),
                    )
                if sm:
                    target["sidecar"] = sm.group(1)
        rc = proc.wait()
    except BaseException:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        raise
    if rc != 0:
        raise RuntimeError(f"{label} extractor exited with code {rc}")
    for counts in per_sidecar.values():
        counts.setdefault("processed", result.get("processed", 0))
    return per_sidecar if sidecars else result


def run_energy_scan(cfg: EnergyConfig, **kwargs) -> dict:
    """Scan arousal/valence/danceability. Keywords as for `_run_wsl_extractor`."""
    return _run_wsl_extractor(
        cfg, script="scripts/extract_energy_sidecar.py", label="energy", **kwargs)


def run_voice_scan(cfg: EnergyConfig, **kwargs) -> dict:
    """Scan voice probability. Keywords as for `_run_wsl_extractor`.

    Launched as a module: the script imports its helpers from the `scripts` package.
    """
    return _run_wsl_extractor(
        cfg, script="-m scripts.extract_instrumental_sidecar", label="voice", **kwargs)


def run_together_scan(cfg: EnergyConfig, **kwargs) -> dict:
    """Scan energy and voice in one pass: {"energy": counts, "voice": counts}.

    Keywords as for `_run_wsl_extractor`. Each head's counts read like its own single scan's
    (energy over the whole sidecar, voice over this run) and carry `processed`, the number of
    tracks that head scanned. Launched as a module for the same reason as `run_voice_scan`.
    """
    res = _run_wsl_extractor(
        cfg, script="-m scripts.extract_essentia_sidecars", label="energy+voice",
        sidecars=("energy_sidecar", "instrumental_sidecar"), **kwargs)
    return {"energy": res["energy_sidecar"], "voice": res["instrumental_sidecar"]}
