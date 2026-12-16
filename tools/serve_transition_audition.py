"""Serve the MixArc listening test on this computer's loopback interface."""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import threading
import wave
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(__file__).with_name("transition_audition")
HOST = "127.0.0.1"
PORT = 8874
RATE = 44100
CHANNELS = 2
SAMPLE_BYTES = 2
FLAGS = ("silence", "speech")
PAGE_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def valid_outcome(value: object) -> bool:
    return (type(value) is int and 1 <= value <= 5) or (type(value) is str and value in FLAGS)


class Audition:
    def __init__(self, directory: Path, ffmpeg: str, round_label: str = "", *, clip_seconds: int = 10):
        if not 1 <= clip_seconds <= 30:
            raise ValueError("Clip length must be between 1 and 30 seconds.")
        answer_key = json.loads((directory / "scoring-key.json").read_text(encoding="utf-8"))
        local_paths = json.loads((directory.parent / "audition.json").read_text(encoding="utf-8"))
        track_paths = {(row["from_track_id"], row["to_track_id"]): row for row in local_paths}
        self.clips = {}
        for index, row in enumerate(answer_key, 1):
            if row["pair"] != index or len(row["clips"]) != 2:
                raise ValueError("The audition needs consecutively numbered pairs with two clips each.")
            paths = track_paths[row["from_track_id"], row["to_track_id"]]
            clips = []
            for field, cue in zip(("outro_file", "intro_file"), row["clips"], strict=True):
                path = Path(paths[field]).resolve(strict=True)
                start = float(cue["start_seconds"])
                stop = float(cue["stop_seconds"])
                if not path.is_file() or not (0 <= start < stop <= start + clip_seconds + 0.001):
                    raise ValueError(f"Invalid local clip for pair {index}.")
                clips.append((path, start, stop))
            self.clips[index] = clips
        if not self.clips:
            raise ValueError("The audition contains no pairs.")
        self.ffmpeg = ffmpeg
        self.round_label = round_label
        self.scores_path = directory / "site-ratings.json"
        self.lock = threading.Lock()
        self.scores = (
            json.loads(self.scores_path.read_text(encoding="utf-8")) if self.scores_path.is_file() else {}
        )
        pair_keys = {str(pair) for pair in self.clips}
        if not isinstance(self.scores, dict) or any(
            key not in pair_keys or not valid_outcome(value)
            for key, value in self.scores.items()
        ):
            raise ValueError("The local ratings file contains invalid scores.")

    def state(self) -> dict:
        with self.lock:
            outcomes = self.scores.copy()
        pairs = []
        for number, ((_, a_start, a_stop), (_, b_start, b_stop)) in self.clips.items():
            seam = round((a_stop - a_start) * RATE) / RATE
            duration = seam + round((b_stop - b_start) * RATE) / RATE
            pairs.append({"number": number, "seam": seam, "duration": duration})
        return {
            "pairs": pairs,
            "scores": {key: value for key, value in outcomes.items() if type(value) is int},
            "flags": {key: value for key, value in outcomes.items() if type(value) is str},
            "round_label": self.round_label,
        }

    def save(self, pair: int, score: int | str) -> None:
        with self.lock:
            updated = {**self.scores, str(pair): score}
            scratch = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.scores_path.parent, delete=False) as temp:
                    scratch = Path(temp.name)
                    json.dump(updated, temp, indent=2)
                    temp.write("\n")
                scratch.replace(self.scores_path)
            finally:
                if scratch is not None:
                    scratch.unlink(missing_ok=True)
            self.scores = updated

    @lru_cache(maxsize=12)
    def audio(self, pair: int) -> bytes:
        """Join two precisely bounded clips in memory, without gain changes or a gap."""
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setparams((CHANNELS, SAMPLE_BYTES, RATE, 0, "NONE", "not compressed"))
            for path, start, stop in self.clips[pair]:
                frames = round((stop - start) * RATE)
                audio = subprocess.run(
                    [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-protocol_whitelist", "file",
                     "-ss", f"{start:.6f}", "-i", str(path), "-t", f"{frames / RATE:.9f}",
                     "-map", "0:a:0", "-ac", str(CHANNELS), "-ar", str(RATE), "-f", "s16le", "pipe:1"],
                    capture_output=True, timeout=30, check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).stdout
                size = frames * CHANNELS * SAMPLE_BYTES
                if not audio or len(audio) < size - RATE * CHANNELS * SAMPLE_BYTES // 10:
                    raise ValueError("The decoder did not return the expected clip length.")
                writer.writeframes(audio[:size].ljust(size, b"\x00"))
        return output.getvalue()


class AuditionServer(ThreadingHTTPServer):
    def __init__(self, port: int, audition: Audition):
        self.audition = audition
        super().__init__((HOST, port), AuditionHandler)
        self.host_header = f"{HOST}:{self.server_port}"
        self.origin = f"http://{self.host_header}"


class AuditionHandler(BaseHTTPRequestHandler):
    server: AuditionServer

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src blob:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The user can switch pairs while an audio response is in flight.

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _local_request(self) -> bool:
        if self.headers.get("Host") != self.server.host_header or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._json(403, {"error": "Open the audition using its local address."})
            return False
        return True

    def do_GET(self) -> None:
        if not self._local_request():
            return
        route = urlsplit(self.path).path
        if route in PAGE_FILES:
            filename, content_type = PAGE_FILES[route]
            self._send(200, (SITE / filename).read_bytes(), content_type)
        elif route == "/api/session":
            self._json(200, self.server.audition.state())
        else:
            match = re.fullmatch(r"/api/audio/(\d{1,4})", route)
            if not match or int(match[1]) not in self.server.audition.clips:
                self._json(404, {"error": "This page or transition was not found."})
                return
            try:
                audio = self.server.audition.audio(int(match[1]))
            except (OSError, ValueError, subprocess.SubprocessError):
                self._json(500, {"error": "This transition could not be loaded. Check the local library and try again."})
                return
            self._send(200, audio, "audio/wav")

    def do_POST(self) -> None:
        if not self._local_request():
            return
        if self.path != "/api/score":
            self._json(404, {"error": "This endpoint was not found."})
            return
        if self.headers.get("Origin") != self.server.origin or self.headers.get_content_type() != "application/json":
            self._json(403, {"error": "Save ratings from the listening test."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 256:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            pair, score = data["pair"], data["score"]
            if type(pair) is not int or pair not in self.server.audition.clips or not valid_outcome(score):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self._json(400, {"error": "Choose a rating or a clip flag for a valid transition."})
            return
        try:
            self.server.audition.save(pair, score)
        except OSError:
            self._json(500, {"error": "The rating could not be saved. Try again."})
            return
        self._json(200, {"pair": pair, "score": score})

    def log_message(self, _format, *_args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listening-dir", type=Path, help="The pilot's blind-listening directory")
    parser.add_argument("--round-label", default="", help="Optional title for this listening round")
    parser.add_argument("--clip-seconds", type=int, default=10, help="Maximum length on each side of the handoff (1–30)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="Open the site in the default browser")
    args = parser.parse_args()
    directory = args.listening_dir
    if directory is None:
        keys = (ROOT / "test-results/muq-transition-pilot-final").glob("*/blind-listening/scoring-key.json")
        key = max(keys, key=lambda path: path.stat().st_mtime, default=None)
        if key is None:
            parser.error("the blind-listening directory was not found. Pass --listening-dir.")
        directory = key.parent
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg is required to play the transitions.")
    try:
        audition = Audition(directory.resolve(), ffmpeg, args.round_label, clip_seconds=args.clip_seconds)
        server = AuditionServer(args.port, audition)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    with server:
        print(f"MixArc listening test  {server.origin}/  ({len(audition.clips)} pairs)", flush=True)
        if args.open:
            threading.Thread(target=webbrowser.open, args=(server.origin + "/",), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
