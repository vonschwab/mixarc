"""Run the album export and hand changed CSV bytes to Google Drive for desktop."""

from __future__ import annotations

import argparse
from hashlib import sha256
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import string
import subprocess
import sys
from typing import BinaryIO

from export_album_library import atomic_text


def find_drive_file(filename: str) -> Path:
    relative = Path("My Drive", "Music Library Exports", filename)
    candidates = [Path(f"{letter}:/") / relative for letter in string.ascii_uppercase]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one existing synced file at {relative}. Found {len(matches)}. "
            "Sign in to Drive for desktop or specify the existing file with --drive-file."
        )
    return matches[0]


def write_contents(handle: BinaryIO, contents: bytes) -> None:
    handle.seek(0)
    handle.write(contents)
    handle.truncate()
    handle.flush()


def sync_export(source: Path, destination: Path, state: Path, initial_checksum: str, log: logging.Logger) -> None:
    desired = source.read_bytes()
    desired_checksum = sha256(desired).hexdigest()
    try:
        last_checksum = state.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        last_checksum = initial_checksum

    # Edit the existing file in place so Drive can sync it as a new revision.
    with destination.open("r+b") as handle:
        previous = handle.read()
        if previous != desired:
            if sha256(previous).hexdigest() != last_checksum:
                raise ValueError("The synced CSV differs from the last verified copy. Verify the Drive file first.")
            try:
                write_contents(handle, desired)
                handle.seek(0)
                if handle.read() != desired:
                    raise OSError("The updated CSV did not match on readback.")
            except OSError:
                write_contents(handle, previous)
                raise

    if last_checksum != desired_checksum or not state.exists():
        with atomic_text(state, "ascii") as handle:
            handle.write(desired_checksum + "\n")

    if previous != desired:
        log.info("Updated the existing CSV in the Drive sync folder.")
    else:
        log.info("The synced CSV already matches the export.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--drive-file", type=Path, help="Existing file in a custom Drive sync location")
    parser.add_argument("--initial-drive-checksum", required=True, help="SHA-256 of the verified Drive CSV")
    args = parser.parse_args()

    root = args.music_dir.resolve()
    output = args.output.resolve()
    if output.suffix.lower() != ".csv" or output.is_relative_to(root):
        parser.error("--output must be a .csv file outside --music-dir")
    output.parent.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger(__name__)
    log.setLevel(logging.INFO)
    handler = RotatingFileHandler(output.parent / "windows-refresh.log", maxBytes=512_000, backupCount=2)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)

    try:
        result = subprocess.run(
            [
                str(Path(sys.executable).with_name("python.exe")),
                str(Path(__file__).with_name("export_album_library.py")),
                "--music-dir",
                str(root),
                "--output",
                str(output),
                "--if-changed",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        for line in result.stdout.splitlines():
            log.info("%s", line)
        if result.returncode:
            raise ValueError(f"Album export failed with exit code {result.returncode}.")

        destination = (args.drive_file or find_drive_file(output.name)).resolve()
        if destination.is_relative_to(root) or destination == output:
            raise ValueError("The Drive destination must be distinct from the local export and music files.")
        sync_export(output, destination, output.with_suffix(".drive-checksum"), args.initial_drive_checksum, log)
    except (OSError, ValueError) as error:
        log.error("Refresh failed. %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
