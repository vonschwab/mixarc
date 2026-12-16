"""Pure, side-effect-free scaffold shared by Essentia sidecar extractors.

Intentionally does NOT import essentia — safe to import under plain pytest.
Mirrors (does not modify) the inline helpers in scripts/extract_energy_sidecar.py;
de-duplicating the energy script is deferred housekeeping (isolation of the live
pace axis takes priority).
"""
from __future__ import annotations

import json
import os
import time
from typing import IO, Iterable

import numpy as np


def win_to_wsl_path(path: str) -> str:
    p = path.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        p = f"/mnt/{drive}{p[2:]}"
    return p


def read_checkpoint_ids(ckpt_path: str) -> set[str]:
    done: set[str] = set()
    if not os.path.exists(ckpt_path):
        return done
    with open(ckpt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["track_id"])
            except (ValueError, KeyError):
                continue
    return done


def append_checkpoint(fh: IO[str], record: dict) -> None:
    fh.write(json.dumps(record) + "\n")
    fh.flush()


def _iter_records(ckpt_path: str) -> Iterable[dict]:
    with open(ckpt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def merge_sidecar_npz(
    sidecar_path: str, ckpt_path: str, columns: dict[str, str], *, meta: dict[str, str] | None = None
) -> str:
    """Assemble aligned float32 columns from the checkpoint JSONL and write the sidecar.

    columns: {output_array_name: checkpoint_record_key}. Records lacking a key
    (missing/errored tracks) get np.nan so the track_id row is still present.
    A track scanned more than once uses its latest record, except that a failed
    rescan never replaces an earlier good one.

    The new file is written in full before it takes the live name, so a failed
    write leaves the existing sidecar in place.

    meta: optional {key: value} strings (e.g. model provenance) written as literal
    object arrays alongside track_ids + the float columns.
    """
    def complete(rec: dict) -> bool:
        return all(isinstance(rec.get(key), (int, float)) for key in columns.values())

    latest: dict[str, dict] = {}
    for rec in _iter_records(ckpt_path):
        tid = rec.get("track_id")
        if tid is None:
            continue
        if complete(rec) or not complete(latest.get(str(tid), {})):
            latest[str(tid)] = rec

    tids = list(latest)
    cols: dict[str, list[float]] = {
        name: [
            float(rec[key]) if isinstance(rec.get(key), (int, float)) else float("nan")
            for rec in latest.values()
        ]
        for name, key in columns.items()
    }

    arrays = {name: np.asarray(vals, dtype=np.float32) for name, vals in cols.items()}
    save_kwargs: dict = {
        "track_ids": np.array(tids, dtype=object),
        **arrays,
    }
    if meta:
        for k, v in meta.items():
            save_kwargs[k] = np.array(v, dtype=object)
    tmp = sidecar_path + ".tmp.npz"
    np.savez_compressed(tmp, **save_kwargs)
    if os.path.exists(sidecar_path):
        bak = sidecar_path + "." + time.strftime("%Y%m%d_%H%M%S") + ".bak"
        os.rename(sidecar_path, bak)
        print(f"backed up existing sidecar -> {bak}")
    os.replace(tmp, sidecar_path)
    return sidecar_path
