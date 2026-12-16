"""Energy and voice sidecars in one Essentia pass.

RUNS UNDER WSL ONLY, as a module from the repo root:
    /opt/ess/bin/python -m scripts.extract_essentia_sidecars --workers 14

The `energy` and `voice` analyze stages read the same msd-musicnn embedding. Run apart,
every new track is decoded and embedded twice. Here a track is decoded and embedded once and
both heads read it. Everything else stays separate and keeps its own format:

- scripts/extract_energy_sidecar.py owns the energy checkpoint, sidecar and feature maths;
- scripts/extract_instrumental_sidecar.py owns the voice ones;
- this script only decides which heads a track still needs, runs them on one embedding, and
  appends each head's record to that head's checkpoint, so a cancelled or crashed pass leaves
  both checkpoints resumable (a track with one head done only gets the other next time).

Same options as the single extractors; --out-dir sends both outputs to a scratch folder.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from typing import Any, Iterable, Iterator

# Must be set BEFORE numpy is imported (the extractor modules below import it); see
# extract_instrumental_sidecar.py for why a spawn worker's pool initializer is too late.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import scripts.extract_energy_sidecar as energy  # noqa: E402
import scripts.extract_instrumental_sidecar as voice  # noqa: E402
from scripts.ess_sidecar_common import append_checkpoint, read_checkpoint_ids  # noqa: E402

# The whole point is one shared embedding: refuse to run if the two heads ever diverge.
assert energy.EMB_PB == voice.EMB_PB, "energy and voice must read the same embedding model"

_emb: Any = None  # loaded per worker by _init()
# A track's work item: (track_id, wsl path or None, needs energy, needs voice).
Item = tuple[str, "str | None", bool, bool]


def _artifact_track_ids() -> list[str]:
    return energy._artifact_track_ids()


def _paths_for(track_ids: list[str]) -> dict[str, str]:
    return voice._paths_for(track_ids)


def _file_exists(path: str) -> bool:
    return os.path.exists(path)


def _decode(path: str):
    import essentia.standard as es

    return es.MonoLoader(filename=path, sampleRate=16000, resampleQuality=4)()


def _init() -> None:
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    import essentia

    essentia.log.warningActive = False
    import essentia.standard as es

    global _emb
    _emb = es.TensorflowPredictMusiCNN(graphFilename=energy.EMB_PB, output="model/dense/BiasAdd")
    energy.load_head()
    voice.load_head()


def plan_todo(
    track_ids: list[str],
    paths: dict[str, str],
    done_energy: set[str],
    done_voice: set[str],
    force: bool,
) -> list[Item]:
    """Every track that still needs at least one head, with the heads it needs."""
    todo: list[Item] = []
    for tid in track_ids:
        need_energy = force or tid not in done_energy
        need_voice = force or tid not in done_voice
        if need_energy or need_voice:
            todo.append((tid, paths.get(tid), need_energy, need_voice))
    return todo


def _fan_out(tid: str, want_energy: bool, want_voice: bool, **fields) -> dict:
    return {
        "energy": {"track_id": tid, **fields} if want_energy else None,
        "voice": {"track_id": tid, **fields} if want_voice else None,
    }


def process(item: Item) -> dict:
    """One track: decode and embed once, run the wanted heads. {"energy": rec|None, "voice": rec|None}."""
    tid, path, want_energy, want_voice = item
    if not path or not _file_exists(path):
        return _fan_out(tid, want_energy, want_voice, missing=True)
    try:
        audio = _decode(path)
        if len(audio) == 0:
            return _fan_out(tid, want_energy, want_voice, error="empty_audio")
        emb = _emb(audio)
        out: dict = {"energy": None, "voice": None}
        if want_energy:
            out["energy"] = {"track_id": tid, **energy.energy_fields(emb, energy._av(emb), energy._dc(emb))}
        if want_voice:
            out["voice"] = {"track_id": tid, **voice.voice_fields(emb, voice._vi(emb), voice._VOICE_COL)}
        return out
    except Exception as exc:  # never crash the pool on one track
        return _fan_out(tid, want_energy, want_voice, error=repr(exc)[:200])


def _results(todo: list[Item], workers: int) -> Iterator[dict]:
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=_init) as pool:
        yield from pool.imap_unordered(process, todo, chunksize=4)


def _scan_and_merge(results: Iterable[dict], total: int) -> None:
    """Checkpoint each head's record as it arrives, then publish both sidecars.

    The analyze stage parses the summary and `wrote` lines, and can only cancel when a
    line is printed, so progress is reported often.
    """
    n = n_energy = n_voice = 0
    voice_counts = {"ok": 0, "missing": 0, "error": 0}
    t0 = time.time()
    with open(energy.CKPT, "a", encoding="utf-8") as fe, open(voice.CKPT, "a", encoding="utf-8") as fv:
        for res in results:
            if res["energy"] is not None:
                append_checkpoint(fe, res["energy"])
                n_energy += 1
            vrec = res["voice"]
            if vrec is not None:
                append_checkpoint(fv, vrec)
                n_voice += 1
                voice_counts["missing" if vrec.get("missing") else "error" if vrec.get("error") else "ok"] += 1
            n += 1
            if n % 25 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"  {n}/{total}  {rate:.2f} trk/s  ETA {(total - n) / rate / 3600:.1f}h", flush=True)
    # A terminated worker can leave half a line of Essentia log text on the shared pipe;
    # start the lines the stage parses on a fresh one.
    print(flush=True)
    print(f"scan pass done: {n} tracks in {(time.time() - t0) / 3600:.2f}h", flush=True)
    print(f"scanned together: energy={n_energy} voice={n_voice}", flush=True)
    energy._merge()  # prints its own `wrote ...` line, counted over the whole artifact
    path = voice._merge()
    print(f"wrote {path}: ok={voice_counts['ok']} missing={voice_counts['missing']} "
          f"error={voice_counts['error']} total={n_voice}", flush=True)


def _parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0, help="process at most N tracks (smoke test)")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-process all, ignoring both checkpoints")
    ap.add_argument("--track-ids", type=str, default="", help="comma-separated track_ids to restrict to")
    ap.add_argument(
        "--out-dir", type=str, default="",
        help="write <out-dir>/energy/ and <out-dir>/instrumental/ instead of the live artifact (scratch runs)",
    )
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)
    if args.out_dir:
        energy.set_out_dir(args.out_dir)
        voice.set_out_dir(args.out_dir)
    os.makedirs(energy.OUTDIR, exist_ok=True)
    os.makedirs(voice.OUTDIR, exist_ok=True)
    if args.merge_only:
        energy._merge()
        print(f"wrote {voice._merge()}")
        return

    tids = _artifact_track_ids()
    wanted = {t.strip() for t in args.track_ids.split(",") if t.strip()}
    if wanted:
        if wanted - set(tids):
            raise ValueError(f"track_ids not in artifact: {sorted(wanted - set(tids))}")
        tids = [t for t in tids if t in wanted]
    done_energy = read_checkpoint_ids(energy.CKPT)
    done_voice = read_checkpoint_ids(voice.CKPT)
    todo = plan_todo(tids, _paths_for(tids), done_energy, done_voice, args.force)
    if args.limit > 0:
        todo = todo[: args.limit]
    print(
        f"artifact={len(tids)} energy_done={len(done_energy)} voice_done={len(done_voice)} "
        f"todo={len(todo)} workers={args.workers}",
        flush=True,
    )
    if not todo:
        print("nothing to do.")
        return
    _scan_and_merge(_results(todo, args.workers), len(todo))


if __name__ == "__main__":
    main()
