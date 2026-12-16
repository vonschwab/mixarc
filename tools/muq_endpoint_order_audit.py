"""Exercise MixArc's tail-ordering pass on fixed playlists with cached MuQ endpoints."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.fold_muq_into_artifact import apply_center_l2
from src.analyze.muq_runner import MODEL_NAME
from src.features.artifacts import load_artifact_bundle
from src.features.sonic_centering import SonicCentering
from src.playlist.pier_bridge.tail_dp import batch_T, optimize_segment_tail
from src.playlist.spacing import make_spacing_key_getter
from src.playlist.transition_metrics import build_transition_metric_context

ROOT = Path(__file__).resolve().parents[1]


def read_endpoints(path: Path, track_ids: set[str]) -> dict:
    if path.suffix == ".sqlite3":
        vectors = {}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            signature = json.loads(conn.execute("SELECT signature FROM scan_metadata WHERE id=1").fetchone()[0])
            if signature["model"] != MODEL_NAME or signature["dimensions"] != 512:
                raise ValueError("Expected a MuQ-MuLan endpoint sidecar")
            ids = sorted(track_ids)
            for start in range(0, len(ids), 400):
                subset = ids[start:start + 400]
                placeholders = ",".join("?" for _ in subset)
                rows = conn.execute(
                    f"SELECT track_id, intro, outro FROM endpoints WHERE error IS NULL AND track_id IN ({placeholders})",
                    subset,
                )
                for tid, intro, outro in rows:
                    vectors[tid] = np.stack((np.frombuffer(intro, dtype="<f4"), np.frombuffer(outro, dtype="<f4")))
        return vectors

    with np.load(path, allow_pickle=True) as cache:
        if "embeddings" in cache:
            model = cache["model"].item()
            embeddings = cache["embeddings"]
        else:
            model = json.loads(cache["signature"].item())["model"]
            embeddings = np.stack((cache["intro"], cache["outro"]), axis=1)
        if model != MODEL_NAME or embeddings.shape[1:] != (2, 512):
            raise ValueError("Expected MuQ-MuLan intro/outro vectors")
        return {tid: pair for tid, pair in zip(map(str, cache["track_ids"]), embeddings, strict=True) if tid in track_ids}


def trial_order(context, segments, n_tracks):
    order = list(range(n_tracks))
    for a, b in segments:
        interior = order[a + 1:b]
        tail = interior[-2:]
        swap = optimize_segment_tail(
            context, segment_path=interior, pier_a=a, pier_b=b, candidates=tail,
            epsilon=0.02, is_allowed_pair=lambda x, y: {x, y} == set(tail),
        )
        if swap is not None:
            order[b - 2:b] = swap.new_tail
    return order


def trial(bundle, playlist, anchors, vectors, transform_mean, spacing):
    tracks = playlist["track_ids"]
    rows = [bundle.track_id_to_index[t] for t in tracks]
    middle = bundle.X_sonic[rows]
    available = np.array([t in vectors and np.isfinite(vectors[t]).all() for t in tracks])
    start = np.full_like(middle, np.nan)
    end = np.full_like(middle, np.nan)
    if available.any():
        raw = np.stack([vectors[t] for t, valid in zip(tracks, available, strict=True) if valid])
        raw = raw.reshape(-1, middle.shape[1])
        normalized = apply_center_l2(raw, transform_mean, np.ones(len(raw), dtype=bool)).reshape(-1, 2, middle.shape[1])
        start[available], end[available] = normalized[:, 0], normalized[:, 1]

    reference = bundle.sonic_centering.full
    centers = SonicCentering(reference, reference, reference, reference, len(bundle.track_ids))
    kwargs = {"X_sonic": middle, "center_transitions": True, "sonic_centering": centers}
    baseline = build_transition_metric_context(**kwargs)
    endpoints = build_transition_metric_context(**kwargs, X_start=start, X_end=end)
    positions = list(range(len(tracks)))
    fixed = sorted({0, len(tracks) - 1} | {i for i, t in enumerate(tracks) if t in anchors})
    keys = [spacing(row) for row in rows]
    appearances = Counter(key for track_keys in keys for key in track_keys)
    segments = [
        (a, b) for a, b in zip(fixed, fixed[1:])
        if b - a >= 3 and available[b - 3:b + 1].all()
        and all(appearances[key] == 1 for i in (b - 2, b - 1) for key in keys[i])
    ]
    middle_order = trial_order(baseline, segments, len(tracks))
    endpoint_order = trial_order(endpoints, segments, len(tracks))
    endpoint_matrix = batch_T(endpoints, positions, positions)
    baseline_matrix = batch_T(baseline, positions, positions)
    missing = ~(available[:, None] & available[None, :]) & ~np.eye(len(tracks), dtype=bool)
    np.testing.assert_allclose(endpoint_matrix[missing], baseline_matrix[missing], atol=1e-7)

    def metrics(order):
        edges = endpoint_matrix[order[:-1], order[1:]]
        assert sorted(order) == positions and all(order[i] == i for i in fixed)
        return {"min": float(edges.min()), "p10": float(np.percentile(edges, 10))}

    return {
        "seed": playlist["seed"], "arm": playlist["arm"], "tested_tails": len(segments),
        "checked_missing_endpoint_edges": int(missing.sum()),
        "middle_order": [tracks[i] for i in middle_order], "endpoint_order": [tracks[i] for i in endpoint_order],
        "original_under_endpoint_scores": metrics(positions),
        "middle_order_under_endpoint_scores": metrics(middle_order),
        "endpoint_order_under_endpoint_scores": metrics(endpoint_order),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/run_audits/pace_audition/pace_manifest.json")
    parser.add_argument("--artifact", type=Path, default=ROOT / "data/artifacts/beat3tower_32k/data_matrices_step1.npz")
    parser.add_argument("--endpoint-cache", type=Path, required=True, help="Pilot NPZ, finished endpoint export, or live SQLite sidecar")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    track_ids = {t for playlist in manifest["playlists"] for t in playlist["track_ids"]}
    vectors = read_endpoints(args.endpoint_cache, track_ids)
    bundle = load_artifact_bundle(args.artifact, sonic_variant_override="muq")
    with np.load(args.artifact, allow_pickle=True) as artifact:
        transform_mean = artifact["muq_transform_mean"]
    spacing = make_spacing_key_getter(bundle)
    cases = []
    for playlist in manifest["playlists"]:
        if len(playlist["track_ids"]) >= 2 and all(t in bundle.track_id_to_index for t in playlist["track_ids"]):
            fixed = set(manifest["provenance"]["seeds"][playlist["seed"]]["piers"])
            cases.append(trial(bundle, playlist, fixed, vectors, transform_mean, spacing))

    summary = {
        "playlists_tested": len(cases), "tails_tested": sum(c["tested_tails"] for c in cases),
        "manifest_tracks_with_endpoints": len(vectors), "manifest_tracks": len(track_ids),
        "different_orders": sum(c["middle_order"] != c["endpoint_order"] for c in cases),
        "checked_missing_endpoint_edges": sum(c["checked_missing_endpoint_edges"] for c in cases),
        "endpoint_p10_higher": sum(c["endpoint_order_under_endpoint_scores"]["p10"] >
                                   c["middle_order_under_endpoint_scores"]["p10"] for c in cases),
        "endpoint_min_higher": sum(c["endpoint_order_under_endpoint_scores"]["min"] >
                                   c["middle_order_under_endpoint_scores"]["min"] for c in cases),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    scope = (
        "Fixed saved playlists and seed positions. Only the last two non-seed tracks before an anchor may trade places "
        "when both artists are unique in that playlist and the affected edges have real endpoints. Both orders are "
        "evaluated with the same endpoint scores and existing calibration."
    )
    args.report.write_text(json.dumps({"scope": scope, "summary": summary, "playlists": cases}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
