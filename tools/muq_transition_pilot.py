"""Compare middle-based and ten-second endpoint scores on fixed playlists.

From the repository root, in an environment with the MuQ extra installed, run
py -m tools.muq_transition_pilot. The default input is the local pace audition
manifest. A different manifest can supply a playlists list with seed, arm
(optional), and ordered track_ids per playlist. Reports and embeddings go into
a new run directory. Audio and the live artifact are read-only.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import time
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from scripts.fold_muq_into_artifact import apply_center_l2
from src.analyze.muq_runner import (
    MODEL_NAME,
    MUQ_CLIP_SECONDS,
    build_muq_endpoint_embedder,
    run_muq_extraction,
)
from src.analyze.track_paths import load_paths
from src.features.sonic_centering import SonicCentering
from src.logging_utils import ProgressLogger
from src.playlist.transition_metrics import build_transition_metric_context, score_transition_edge

ROOT = Path(__file__).resolve().parents[1]


def compare_playlists(playlists, middle, row_by_id, reference, endpoints):
    """Score the same directed edges in both arms, without bridging missing tracks."""
    baseline = build_transition_metric_context(
        X_sonic=middle, center_transitions=True, sonic_centering=reference,
    )
    starts = np.zeros_like(middle)
    ends = np.zeros_like(middle)
    for track_id, (start, end) in endpoints.items():
        starts[row_by_id[track_id]] = start
        ends[row_by_id[track_id]] = end
    real = build_transition_metric_context(
        X_sonic=middle, X_start=starts, X_end=ends, center_transitions=True,
        sonic_centering=reference,
    )

    results = []
    for playlist in playlists:
        tracks = playlist["track_ids"]
        edges = []
        for position, (a, b) in enumerate(zip(tracks, tracks[1:]), 1):
            if a not in endpoints or b not in endpoints:
                continue
            current = score_transition_edge(baseline, row_by_id[a], row_by_id[b])
            actual = score_transition_edge(real, row_by_id[a], row_by_id[b])
            edges.append({
                "position": position, "from_track_id": a, "to_track_id": b,
                "middle_score": current["T"], "endpoint_score": actual["T"],
                "middle_cosine": current["T_centered_cos"], "endpoint_cosine": actual["T_centered_cos"],
            })
        results.append({
            "seed": playlist["seed"], "arm": playlist.get("arm"),
            "edge_count": len(tracks) - 1, "compared_edges": len(edges),
            "weakest_by_middle": [e["position"] for e in sorted(edges, key=lambda e: e["middle_score"])[:5]],
            "weakest_by_endpoints": [e["position"] for e in sorted(edges, key=lambda e: e["endpoint_score"])[:5]],
            "edges": edges,
        })
    return results


def audition_edges(results):
    """Mix the two weakest-edge lists without identifying which scorer flagged each pair."""
    pairs = {}
    for playlist in results:
        selected = set(playlist["weakest_by_middle"]) | set(playlist["weakest_by_endpoints"])
        for edge in playlist["edges"]:
            if edge["position"] in selected:
                pair = (edge["from_track_id"], edge["to_track_id"])
                pairs.setdefault(pair, {"from_track_id": pair[0], "to_track_id": pair[1]})
    shuffled = list(pairs.values())
    random.Random(0).shuffle(shuffled)
    return shuffled


def summarize_results(results):
    edges = [edge for playlist in results for edge in playlist["edges"]]
    comparable = [playlist for playlist in results if playlist["compared_edges"] >= 2]
    return {
        "compared_edges": len(edges),
        "fully_compared_playlists": sum(p["compared_edges"] == p["edge_count"] for p in results),
        "playlists_with_a_weakest_edge_comparison": len(comparable),
        "playlists_with_a_different_weakest_edge": sum(
            p["weakest_by_middle"][0] != p["weakest_by_endpoints"][0] for p in comparable
        ),
        "median_absolute_score_change": statistics.median(
            abs(e["endpoint_score"] - e["middle_score"]) for e in edges
        ) if edges else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/run_audits/pace_audition/pace_manifest.json")
    parser.add_argument("--artifact", type=Path, default=ROOT / "data/artifacts/beat3tower_32k/data_matrices_step1.npz")
    parser.add_argument("--metadata-db", type=Path, default=ROOT / "data/metadata.db")
    parser.add_argument("--output-directory", type=Path, default=ROOT / "test-results")
    parser.add_argument("--limit-playlists", type=int, help="Only process the first N fixed playlists")
    parser.add_argument("--endpoint-cache", type=Path, help="Score a previously generated endpoints_10s.npz")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    if args.limit_playlists is not None and args.limit_playlists < 1:
        parser.error("--limit-playlists must be positive")
    if args.torch_threads < 0:
        parser.error("--torch-threads must be nonnegative")
    if not args.manifest.is_file():
        parser.error(f"playlist manifest missing: {args.manifest}. Pass --manifest with fixed playlist track IDs.")
    if args.endpoint_cache is not None and not args.endpoint_cache.is_file():
        parser.error(f"endpoint cache missing: {args.endpoint_cache}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    playlists = manifest["playlists"][:args.limit_playlists]
    if not playlists or any(len(p["track_ids"]) < 2 for p in playlists):
        parser.error("the manifest must contain playlists with at least two ordered track IDs")
    playlists = [{**p, "track_ids": [str(t) for t in p["track_ids"]]} for p in playlists]
    track_ids = list(dict.fromkeys(t for p in playlists for t in p["track_ids"]))
    with np.load(args.artifact, allow_pickle=True) as artifact:
        if artifact["muq_model"].item() != MODEL_NAME:
            parser.error(f"the artifact must use {MODEL_NAME}")
        middle_all = artifact["X_sonic_muq"]
        artifact_mean = artifact["muq_transform_mean"]
        artifact_rows = {str(t): i for i, t in enumerate(artifact["track_ids"])}

    middle_reference = middle_all.mean(axis=0, keepdims=True)
    reference = SonicCentering(middle_reference, middle_reference, middle_reference, middle_reference, len(middle_all))
    included = []
    for track_id in track_ids:
        if track_id not in artifact_rows:
            continue
        vector = middle_all[artifact_rows[track_id]]
        if np.isfinite(vector).all() and vector.any():
            included.append(track_id)
    row_by_id = {t: i for i, t in enumerate(included)}
    middle = middle_all[[artifact_rows[t] for t in included]]
    del middle_all

    db_paths = load_paths(args.metadata_db)
    saved_paths = manifest.get("file_paths", {})
    audio_paths = {}
    for track_id in included:
        for path in (db_paths.get(track_id), saved_paths.get(track_id)):
            if path and Path(path).is_file():
                audio_paths[track_id] = path
                break
    if not audio_paths and args.endpoint_cache is None:
        parser.error("none of the selected tracks has accessible audio and a MuQ middle embedding")

    args.output_directory.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="muq-transition-pilot-", dir=args.output_directory))
    sidecar = args.endpoint_cache
    model_seconds = extraction_seconds = None
    failures = []
    if sidecar is None:
        sidecar = run_dir / "endpoints_10s.npz"
        print(f"Extracting {len(audio_paths)} tracks from {len(playlists)} playlists. Results: {run_dir}", flush=True)
        started = time.perf_counter()
        embed = build_muq_endpoint_embedder(args.device, args.torch_threads)
        model_seconds = time.perf_counter() - started
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        progress = ProgressLogger(logging.getLogger(__name__), len(audio_paths), "MuQ endpoints", unit="tracks")
        started = time.perf_counter()
        extraction = run_muq_extraction(list(audio_paths.items()), embed, sidecar, save_every=10, progress=progress)
        extraction_seconds = time.perf_counter() - started
        failures = extraction["fails"]
    endpoints = {}
    if sidecar.exists():
        with np.load(sidecar, allow_pickle=True) as data:
            ids = data["track_ids"]
            vectors = data["embeddings"]
            if data["model"].item() != MODEL_NAME or vectors.shape != (len(ids), 2, middle.shape[1]):
                parser.error(f"{sidecar} must contain separate intro and outro vectors from {MODEL_NAME}")
            selected = [i for i, tid in enumerate(ids) if tid in row_by_id and np.isfinite(vectors[i]).all()]
            raw = vectors[selected].reshape(-1, middle.shape[1])
            normalized = apply_center_l2(raw, artifact_mean, np.ones(len(raw), dtype=bool)).reshape(-1, 2, middle.shape[1])
            endpoints = dict(zip(ids[selected], normalized))

    results = compare_playlists(playlists, middle, row_by_id, reference, endpoints)
    summary = summarize_results(results)
    report = {
        "model": MODEL_NAME, "clip_seconds": MUQ_CLIP_SECONDS, "device": args.device if args.endpoint_cache is None else None,
        "reference": "Both arms use the existing artifact's centering and default MuQ transition calibration.",
        "manifest": str(args.manifest), "artifact": str(args.artifact), "endpoint_cache": str(sidecar),
        "tracks_requested": len(track_ids), "tracks_with_middle_embedding": len(included),
        "tracks_with_endpoints": len(endpoints), "missing_middle_ids": [t for t in track_ids if t not in row_by_id],
        "missing_audio_ids": [t for t in included if t not in audio_paths],
        "decode_failures": failures, "model_load_seconds": model_seconds,
        "extraction_seconds": extraction_seconds, "summary": summary, "playlists": results,
    }
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    audition = audition_edges(results)
    for pair in audition:
        pair["outro_file"] = audio_paths.get(pair["from_track_id"])
        pair["intro_file"] = audio_paths.get(pair["to_track_id"])
    (run_dir / "audition.json").write_text(json.dumps(audition, indent=2) + "\n", encoding="utf-8")
    compared = summary["compared_edges"]
    print(f"Compared {compared} edges using {len(endpoints)} tracks. {report_path}")
    return 0 if compared else 1


if __name__ == "__main__":
    raise SystemExit(main())
