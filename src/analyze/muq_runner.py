"""MuQ-MuLan sonic embedding extraction for the analyze `muq` stage.

Incremental + resumable: embeds only tracks lacking a MuQ vector into muq_sidecar.npz
(single npz, atomic save). Backs up the existing sidecar before the first overwrite —
it is a ~16-29h CPU artifact, treated like the irreplaceable MERT data. Productionized
from scripts/research/embed_muq_full.py.

A bad file's failure is recorded in the returned `fails` list, never fatal — the
calling stage logs the summary.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MODEL_NAME = "OpenMuQ/MuQ-MuLan-large"
SAVE_EVERY = 500
MUQ_SAMPLE_RATE = 24000
MUQ_CLIP_SECONDS = 10


def sidecar_ids(sidecar_path) -> set[str]:
    p = Path(sidecar_path)
    if not p.exists():
        return set()
    with np.load(str(p), allow_pickle=True) as z:
        return {str(t) for t in z["track_ids"]}


def _failed_path(sidecar_path) -> Path:
    return Path(sidecar_path).with_name("muq_failed.json")


def failed_ids(sidecar_path) -> set[str]:
    """Track ids recorded as permanently failed (unreadable/bad files) in the companion
    muq_failed.json, so the MuQ model is not reloaded to retry them on every run (mirrors
    MERT's ``done ∪ failed`` skip set). ``--force`` bypasses this and re-attempts all."""
    p = _failed_path(sidecar_path)
    if not p.exists():
        return set()
    try:
        return set(json.loads(p.read_text(encoding="utf-8")).keys())
    except Exception:
        return set()


def pending_muq(sidecar_path, universe_ids: Sequence[str]) -> Tuple[List[str], int]:
    have = sidecar_ids(sidecar_path)
    skip = have | failed_ids(sidecar_path)
    return [t for t in universe_ids if t not in skip], len(have)


def _load_existing(sidecar_path) -> Dict[str, np.ndarray]:
    p = Path(sidecar_path)
    if not p.exists():
        return {}
    out: Dict[str, np.ndarray] = {}
    with np.load(str(p), allow_pickle=True) as z:
        for tid, emb in zip(z["track_ids"], z["embeddings"]):
            out[str(tid)] = np.asarray(emb, dtype=np.float32)
    return out


def _atomic_save(sidecar_path, done: Dict[str, np.ndarray]) -> None:
    if not done:
        return
    p = Path(sidecar_path)
    tids = list(done.keys())
    embs = np.stack([done[t] for t in tids]).astype(np.float32)
    tmp = p.with_name(p.stem + ".tmp.npz")   # must end in .npz (savez appends otherwise)
    np.savez(str(tmp), track_ids=np.array(tids, dtype=object), embeddings=embs, model=MODEL_NAME)
    tmp.replace(p)


def _backup(sidecar_path, stamp: str) -> Optional[Path]:
    p = Path(sidecar_path)
    if not p.exists():
        return None
    bak = p.with_name(f"{p.stem}.bak_{stamp}.npz")
    shutil.copy2(str(p), str(bak))
    return bak


def _update_failures(sidecar_path, new_fails: Sequence[Tuple[str, str]], succeeded: Sequence[str]) -> None:
    """Merge this run's failures into muq_failed.json (tid->reason) and drop any track that
    succeeded this run (e.g. a file that became readable). Deletes the file if nothing failed."""
    p = _failed_path(sidecar_path)
    rec: Dict[str, str] = {}
    if p.exists():
        try:
            rec = dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            rec = {}
    for tid in succeeded:
        rec.pop(tid, None)
    for tid, reason in new_fails:
        rec[tid] = reason
    if not rec:
        if p.exists():
            p.unlink()
        return
    tmp = p.with_name(p.stem + ".tmp.json")
    tmp.write_text(json.dumps(rec, indent=0, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def _build_waveform_embedder(device: str, torch_threads: int) -> Callable[[np.ndarray], np.ndarray]:
    import torch
    from muq import MuQMuLan

    if torch_threads:
        torch.set_num_threads(int(torch_threads))
    model = MuQMuLan.from_pretrained(MODEL_NAME).to(device).eval()

    def embed_waveform(y: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            wav = torch.tensor(y, dtype=torch.float32).unsqueeze(0).to(device)
            v = model(wavs=wav)[0].detach().cpu().numpy()
        return (v / np.linalg.norm(v)).astype(np.float32)

    return embed_waveform


def build_muq_embedder(device: str = "cpu", torch_threads: int = 0) -> Callable[[str], np.ndarray]:
    """Load MuQ-MuLan once; return embed(path) -> unit-norm float32 vector (middle 10s)."""
    import librosa

    embed_waveform = _build_waveform_embedder(device, torch_threads)

    def embed(path: str) -> np.ndarray:
        d = librosa.get_duration(path=path)
        y, _ = librosa.load(
            path, sr=MUQ_SAMPLE_RATE, mono=True,
            offset=max(0.0, (d - MUQ_CLIP_SECONDS) / 2), duration=MUQ_CLIP_SECONDS,
        )
        return embed_waveform(y)

    return embed


def _read_endpoint_waveforms(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the two end windows. Pad short clips away from the actual boundary."""
    import librosa
    import soundfile

    with soundfile.SoundFile(path) as audio:
        sample_rate = audio.samplerate
        frames = min(audio.frames, sample_rate * MUQ_CLIP_SECONDS)
        if not frames:
            raise ValueError("Audio file contains no frames")
        start = audio.read(frames, dtype="float32", always_2d=True)
        audio.seek(audio.frames - frames)
        end = audio.read(frames, dtype="float32", always_2d=True)
    if len(start) != frames or len(end) != frames:
        raise ValueError("Could not read all requested audio frames")

    def prepare(clip: np.ndarray) -> np.ndarray:
        return librosa.resample(clip.mean(axis=1), orig_sr=sample_rate, target_sr=MUQ_SAMPLE_RATE)

    samples = MUQ_SAMPLE_RATE * MUQ_CLIP_SECONDS
    start = prepare(start)[:samples]
    end = prepare(end)[-samples:]
    return np.pad(start, (0, samples - len(start))), np.pad(end, (samples - len(end), 0))


def _read_ffmpeg_endpoints(path: str, ffmpeg: str, ffprobe: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode endpoints for containers that libsndfile cannot open, such as M4A."""
    run_options = {
        "capture_output": True, "check": True, "timeout": 60,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }
    probed = subprocess.run(
        [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a:0",
         "-show_entries", "stream=duration:format=duration", "-of", "json", path], **run_options,
    )
    info = json.loads(probed.stdout)
    if not info.get("streams"):
        raise ValueError("FFprobe found no audio stream")
    duration = None
    for section in (info["streams"][0], info.get("format", {})):
        try:
            candidate = float(section.get("duration"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(candidate) and candidate > 0:
            duration = candidate
            break
    if duration is None:
        raise ValueError("FFprobe did not return an audio duration")

    samples = MUQ_SAMPLE_RATE * MUQ_CLIP_SECONDS

    def decode(offset: float) -> np.ndarray:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-protocol_whitelist", "file",
             "-ss", f"{offset:.9f}", "-i", path, "-t", str(MUQ_CLIP_SECONDS), "-map", "0:a:0",
             "-ac", "1", "-ar", str(MUQ_SAMPLE_RATE), "-f", "f32le", "pipe:1"], **run_options,
        )
        clip = np.frombuffer(result.stdout, dtype="<f4")[:samples]
        if not len(clip):
            raise ValueError("FFmpeg returned no audio frames")
        return clip

    start = decode(0.0)
    offset = max(0.0, duration - MUQ_CLIP_SECONDS)
    end = decode(offset) if offset else start
    return np.pad(start, (0, samples - len(start))), np.pad(end, (samples - len(end), 0))


def build_muq_endpoint_embedder(
    device: str = "cpu", torch_threads: int = 0, *, ffmpeg_fallback: bool = False,
) -> Callable[[str], np.ndarray]:
    """Return embed(path) -> separate intro and outro vectors, in that order."""
    ffmpeg = shutil.which("ffmpeg") if ffmpeg_fallback else None
    ffprobe = shutil.which("ffprobe") if ffmpeg_fallback else None
    embed_waveform = _build_waveform_embedder(device, torch_threads)

    def embed(path: str) -> np.ndarray:
        try:
            start, end = _read_endpoint_waveforms(path)
        except (OSError, RuntimeError, ValueError):
            if not ffmpeg or not ffprobe:
                raise
            start, end = _read_ffmpeg_endpoints(path, ffmpeg, ffprobe)
        endpoints = np.stack((embed_waveform(start), embed_waveform(end)))
        if not np.isfinite(endpoints).all():
            raise ValueError("MuQ returned an invalid endpoint embedding")
        return endpoints

    return embed


def run_muq_extraction(
    items: Sequence[Tuple[str, Optional[str]]],
    embed_fn: Callable[[str], np.ndarray],
    sidecar_path,
    *,
    backup_stamp: Optional[str] = None,
    save_every: int = SAVE_EVERY,
    progress=None,
) -> Dict[str, object]:
    """Embed each (track_id, path); append into the sidecar (atomic, resumable). Backs up
    the existing sidecar once (when backup_stamp given) before the first write. A bad file's
    failure is recorded in the returned `fails` list, never fatal. Returns {ok, failed, fails}.

    ``progress`` (optional) is any object with ``.update(n, detail)`` / ``.finish()`` — a
    ``ProgressLogger`` from the caller. ``None`` is a no-op (byte-identical to before)."""
    done = _load_existing(sidecar_path)
    if backup_stamp is not None:
        _backup(sidecar_path, backup_stamp)
    ok = 0
    fails: List[Tuple[str, str]] = []
    succeeded: List[str] = []
    for k, (tid, path) in enumerate(items, 1):
        if not path:
            fails.append((tid, "no_path"))
        else:
            try:
                done[tid] = np.asarray(embed_fn(path), dtype=np.float32)
                ok += 1
                succeeded.append(tid)
            except Exception as exc:  # one bad file must not kill the scan
                fails.append((tid, type(exc).__name__))
        if progress is not None:
            progress.update(1, detail=path)
        # checkpoint only on items with a path — matches the pre-reporter loop,
        # where a no-path item's `continue` skipped this check (keeps progress=None byte-identical)
        if path and k % save_every == 0:
            _atomic_save(sidecar_path, done)
    _atomic_save(sidecar_path, done)
    if progress is not None:
        progress.finish()
    _update_failures(sidecar_path, fails, succeeded)
    return {"ok": ok, "failed": len(fails), "fails": fails}
