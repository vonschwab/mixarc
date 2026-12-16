"""Render a continuous, ReplayGain-adjusted master from read-only library files."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .radio_playlist import MAX_UPLOAD_BYTES, MIN_SHOW_MS, AudioFormat, RadioTrack, rule_issues

RATE = 48_000
FRAME_BYTES = 2 * 4  # Stereo signed 32-bit PCM.
REFERENCE_LUFS = -18.0
HEADROOM_DB = -2.0
_STEREO = f"aresample={RATE}:osf=fltp:ochl=stereo"
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ENCODE = {"flac": ["-c:a", "flac", "-sample_fmt", "s32"], "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"]}


class RadioRenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class RadioSection:
    artist: str
    title: str
    start_second: int
    duration_ms: int = 0


@dataclass(frozen=True)
class RadioMaster:
    path: Path
    duration_ms: int
    sections: tuple[RadioSection, ...]

    @property
    def tracklist(self) -> str:
        return "".join(
            f"{_one_line(s.artist)} - {_one_line(s.title)} - "
            f"{s.start_second // 3600:02d}:{s.start_second // 60 % 60:02d}:{s.start_second % 60:02d}\n"
            for s in self.sections
        )


def _one_line(value: str) -> str:
    return " ".join(value.split())


def _ffmpeg(*args: str) -> list[str]:
    return ["ffmpeg", "-hide_banner", "-nostdin", *args]


def _local_input(path: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-i", str(path)]


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=300, check=True, creationflags=_HIDDEN)


def _tag_gain(path: Path) -> tuple[float, float] | None:
    probe = _run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a:0",
                  "-show_entries", "format_tags:stream_tags:stream=codec_name,channels", "-of", "json", str(path)])
    data = json.loads(probe.stdout)
    stream = next(iter(data.get("streams", [])), {})
    # Opus can mix header gain and R128 tags. Measure the decoded signal in that case.
    if stream.get("codec_name") == "opus" or stream.get("channels", 2) > 2:
        return None
    tags = {k.casefold(): v for k, v in {**data.get("format", {}).get("tags", {}), **stream.get("tags", {})}.items()}
    try:
        gain = float(str(tags["replaygain_track_gain"]).casefold().removesuffix("db").strip())
        peak = float(tags["replaygain_track_peak"])
    except (KeyError, ValueError, TypeError):
        return None
    if not (math.isfinite(gain) and -60 <= gain <= 60 and math.isfinite(peak) and peak > 0):
        return None
    return gain, 20 * math.log10(peak)


def _measured_gain(path: Path) -> tuple[float, float]:
    scan = _run(_ffmpeg(*_local_input(path), "-map", "0:a:0", "-af",
                        f"{_STEREO},loudnorm=I={REFERENCE_LUFS}:TP={HEADROOM_DB}:LRA=50:print_format=json",
                        "-f", "null", "-"))
    block = re.search(r'\{\s*"input_i".*?\}', scan.stderr, re.DOTALL)
    if not block:
        raise RadioRenderError("FFmpeg returned no loudness measurement.")
    data = json.loads(block.group())
    loudness, peak = float(data["input_i"]), float(data["input_tp"])
    gain = REFERENCE_LUFS - loudness if math.isfinite(loudness) else 0.0
    return gain, peak


def render_radio(
    tracks: list[RadioTrack], directory: Path, audio_format: AudioFormat, title: str, description: str,
    report_progress: Callable[[int], None],
) -> RadioMaster:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RadioRenderError("Install FFmpeg and ffprobe on the computer running MixArc, then try again.")
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"show.{audio_format}"
    frames = 0
    durations: list[int] = []
    sections: list[RadioSection] = []
    with TemporaryDirectory(dir=directory) as scratch:
        scratch_path = Path(scratch)
        pcm = scratch_path / "track.pcm"
        output = scratch_path / final.name
        args = _ffmpeg("-v", "error", "-f", "s32le", "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
                       *_ENCODE[audio_format], str(output))
        with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              creationflags=_HIDDEN) as encoder:
            assert encoder.stdin is not None
            try:
                for position, track in enumerate(tracks, 1):
                    report_progress(position)
                    try:
                        gain, peak = _tag_gain(track.path) or _measured_gain(track.path)
                        applied = min(gain, HEADROOM_DB - peak, 12.0)
                        filt = f"{_STEREO},volume={applied:.6f}dB"
                        _run(_ffmpeg("-v", "error", "-y", *_local_input(track.path), "-map", "0:a:0",
                                     "-af", filt, "-c:a", "pcm_s32le", "-f", "s32le", str(pcm)))
                        track_frames, remainder = divmod(pcm.stat().st_size, FRAME_BYTES)
                        if remainder or not track_frames:
                            raise RadioRenderError("The file decoded to no complete audio frames.")
                        second = frames // RATE
                        if sections and sections[-1].start_second == second:
                            raise RadioRenderError("Two tracks start in the same Mixcloud timestamp second.")
                        duration_ms = track_frames * 1000 // RATE
                        sections.append(RadioSection(track.artist, track.title, second, duration_ms))
                        durations.append(duration_ms)
                        frames += track_frames
                        with pcm.open("rb") as source:
                            shutil.copyfileobj(source, encoder.stdin)
                    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RadioRenderError) as exc:
                        reason = str(exc) if isinstance(exc, RadioRenderError) else "Check that it plays locally."
                        raise RadioRenderError(f"Could not render track {position} ({track.title}). {reason}") from exc
                encoder.stdin.close()
                if encoder.wait(timeout=120) != 0:
                    raise RadioRenderError("FFmpeg failed to finish the show file.")
            finally:
                if encoder.poll() is None:
                    encoder.kill()
        if frames * 1000 <= MIN_SHOW_MS * RATE:
            raise RadioRenderError("The rendered show must run longer than 15 minutes.")
        issues = rule_issues(tracks, durations, title, description)
        if issues:
            raise RadioRenderError(" ".join(issues))
        if output.stat().st_size > MAX_UPLOAD_BYTES:
            raise RadioRenderError("The show exceeds Mixcloud’s 4 GB limit. Render MP3 or choose a shorter playlist.")
        output.replace(final)
    master = RadioMaster(final, round(frames * 1000 / RATE), tuple(sections))
    (directory / "tracklist.txt").write_text(master.tracklist, encoding="utf-8")
    return master
