"""Run paired pier-bridge searches with the same saved seeds and candidate pools."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
import sqlite3
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from scripts.fold_muq_into_artifact import apply_center_l2
from src.features.artifacts import load_artifact_bundle
from src.playlist.artist_identity_resolver import parse_artist_identity_config
from src.playlist.bpm_loader import load_bpm_arrays
from src.playlist.config import default_ds_config
from src.playlist.mode_presets import apply_mode_presets, resolve_pace_mode
from src.playlist.pier_bridge_builder import build_pier_bridge_playlist
from src.playlist.pipeline.bundle_restrict import _slice_bundle
from src.playlist.pipeline.core import _resolve_pace_overrides
from src.playlist.pipeline.pier_bridge_overrides import apply_pier_bridge_overrides
from src.playlist.transition_metrics import build_transition_metric_context, resolve_transition_calib, score_transition_edge
from tools.muq_endpoint_order_audit import ROOT, read_endpoints


def build_tuning(playlists, saved, pace, size):
    settings = deepcopy(playlists)
    settings.update(saved)
    apply_mode_presets(settings)
    overrides = settings.get("ds_pipeline", {})
    bridge = overrides.get("pier_bridge", {})
    config = default_ds_config(saved["cohesion_mode"], playlist_len=size, overrides=overrides)
    tuning, _, _ = apply_pier_bridge_overrides(
        pier_bridge_config=None, cfg=config, overrides=overrides, pb_overrides=bridge,
        artist_playlist=False, dry_run=False, audit_cfg=None,
    )
    pace_settings = resolve_pace_mode(pace, overrides=_resolve_pace_overrides(overrides, bridge))
    tuning = replace(
        tuning, pace_bridge_floor=float(pace_settings["bridge_floor"]),
        bpm_stability_min=float(config.candidate.bpm_stability_min),
        bpm_bridge_max_log_distance=float(pace_settings["bpm_bridge_max_log_distance"]),
        bpm_trust_min_onset_rate=float(pace_settings["bpm_trust_min_onset_rate"]),
        onset_bridge_max_log_distance=float(pace_settings["onset_bridge_max_log_distance"]),
        bpm_bridge_soft_penalty_strength=float(pace_settings["bpm_bridge_soft_penalty_strength"]),
        onset_bridge_soft_penalty_strength=float(pace_settings["onset_bridge_soft_penalty_strength"]),
        # These pools are already narrowed to saved playlists. A 97th-percentile
        # corridor on top of that leaves only one or two tracks for the beam.
        corridor_width_percentile=0.0,
        variable_bridge_length=False, edge_delete_enabled=False,
    )
    return tuning, int(config.construct.min_gap or 1), parse_artist_identity_config(
        overrides.get("constraints", {}).get("artist_identity"),
    )


def snapshot_rhythm(metadata_db, track_ids, scratch):
    """Use the ordinary pace loader on a disposable file derived from a read-only query."""
    ordered = sorted(track_ids)
    with closing(sqlite3.connect(metadata_db.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        rows = []
        for begin in range(0, len(ordered), 400):
            subset = ordered[begin:begin + 400]
            marks = ",".join("?" for _ in subset)
            rows.extend(source.execute(
                f"SELECT track_id, sonic_features FROM tracks WHERE track_id IN ({marks})", subset,
            ))
    with closing(sqlite3.connect(scratch)) as destination, destination:
        destination.execute("CREATE TABLE tracks(track_id TEXT PRIMARY KEY, sonic_features TEXT)")
        destination.executemany("INSERT INTO tracks VALUES (?, ?)", rows)


def measure(result, bundle, context, seeds):
    edges = [
        score_transition_edge(context, a, b)
        for a, b in zip(result.track_indices, result.track_indices[1:])
    ]
    values = [edge["T"] for edge in edges]
    endpoint_cosines = [edge["T_centered_cos"] for edge in edges]
    genres = [edge["G"] for edge in edges if "G" in edge and np.isfinite(edge["G"])]
    weakest = min(range(len(edges)), key=values.__getitem__) if values else None
    return {
        "success": result.success, "reason": result.failure_reason, "track_ids": result.track_ids,
        "track_count": len(result.track_ids), "missing_seeds": sorted(set(seeds) - set(result.track_ids)),
        "seed_order": [t for t in result.track_ids if t in seeds],
        "distinct_artists": len(set(bundle.artist_keys[result.track_indices])),
        "weakest_T": min(values) if values else None, "p10_T": float(np.percentile(values, 10)) if values else None,
        "weakest_endpoint_cosine": min(endpoint_cosines) if endpoint_cosines else None,
        "p10_endpoint_cosine": float(np.percentile(endpoint_cosines, 10)) if endpoint_cosines else None,
        "mean_genre_cosine": float(np.mean(genres)) if genres else None,
        "weakest_pair": result.track_ids[weakest:weakest + 2] if weakest is not None else None,
    }


def run_case(base, cached, transform_mean, seeds, wanted, scope, tuning, rhythms, modes, gap, identity, random_seed,
             fixed_seed_order, endpoint_weight):
    rows = [i for i, track in enumerate(base.track_ids) if str(track) in scope]
    middle = _slice_bundle(base, rows)
    raw = np.stack([cached[str(t)] for t in middle.track_ids]).reshape(-1, middle.X_sonic.shape[1])
    normalized = apply_center_l2(raw, transform_mean, np.ones(len(raw), dtype=bool)).reshape(len(rows), 2, -1)
    endpoints = replace(middle, X_sonic_start=normalized[:, 0], X_sonic_end=normalized[:, 1])
    center, scale, gain = resolve_transition_calib(endpoints.sonic_variant)
    context = build_transition_metric_context(
        X_sonic=endpoints.X_sonic, X_start=endpoints.X_sonic_start, X_mid=endpoints.X_sonic_mid,
        X_end=endpoints.X_sonic_end, X_genre=endpoints.X_genre_smoothed, sonic_centering=endpoints.sonic_centering,
        center_transitions=tuning.center_transitions, weight_end_start=tuning.weight_end_start,
        weight_mid_mid=tuning.weight_mid_mid, weight_full_full=tuning.weight_full_full,
        calib_center=center, calib_scale=scale, calib_gain=gain,
    )

    def build(bundle, search_tuning):
        random.seed(random_seed)
        np.random.seed(random_seed)
        # The production fixed-order switch belongs to DJ bridging, which is
        # mutually exclusive with genre steering. Isolate seed order in this
        # test process alone so genre steering still runs in both arms.
        seed_order = patch(
            "src.playlist.pier_bridge.stage_seed_plan._order_seeds_by_bridgeability",
            side_effect=lambda indices, *_args, **_kwargs: list(indices),
        ) if fixed_seed_order else nullcontext()
        with seed_order:
            result = build_pier_bridge_playlist(
                seed_track_ids=seeds, total_tracks=wanted, bundle=bundle,
                candidate_pool_indices=list(range(len(rows))), allowed_track_ids_set=scope,
                cfg=replace(search_tuning), min_gap=gap, artist_identity_cfg=identity,
                genre_mode=modes["genre_mode"], sonic_mode=modes["sonic_mode"],
                perceptual_bpm=rhythms["perceptual_bpm"][rows], tempo_stability_arr=rhythms["tempo_stability"][rows],
                onset_rate=rhythms["onset_rate"][rows],
            )
        return measure(result, bundle, context, seeds)

    endpoint_tuning = tuning
    if endpoint_weight is not None:
        remainder = tuning.weight_mid_mid + tuning.weight_full_full
        mid_share = tuning.weight_mid_mid / remainder if remainder else 0.5
        endpoint_tuning = replace(
            tuning, weight_end_start=endpoint_weight, weight_mid_mid=(1 - endpoint_weight) * mid_share,
            weight_full_full=(1 - endpoint_weight) * (1 - mid_share),
        )
    return {
        "candidates": len(rows), "wanted": wanted, "search_endpoint_weight": endpoint_tuning.weight_end_start,
        "evaluation_endpoint_weight": tuning.weight_end_start,
        "middle": build(middle, tuning), "endpoints": build(endpoints, endpoint_tuning),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/run_audits/pace_audition/pace_manifest.json")
    parser.add_argument("--artifact", type=Path, default=ROOT / "data/artifacts/beat3tower_32k/data_matrices_step1.npz")
    parser.add_argument("--metadata-db", type=Path, default=ROOT / "data/metadata.db")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--endpoint-cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Only test the first N saved cases")
    parser.add_argument("--fixed-seed-order", action="store_true", help="Keep the explicit seed order to isolate bridge selection")
    parser.add_argument("--endpoint-weight", type=float, help="Set the endpoint arm's search weight; keep evaluation fixed")
    args = parser.parse_args()
    if args.endpoint_weight is not None and not 0 <= args.endpoint_weight <= 1:
        parser.error("--endpoint-weight must be between 0 and 1")
    args.report.parent.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))["playlists"]
    settings_from_manifest = manifest["provenance"]
    modes = settings_from_manifest["fixed_modes"]
    all_playlists = manifest["playlists"]
    pools = {}
    for playlist in all_playlists:
        regime = settings_from_manifest["seeds"][playlist["seed"]]["regime"]
        pools.setdefault(regime, set()).update(playlist.get("candidate_track_ids", playlist["track_ids"]))
    ids = set().union(*pools.values())
    cached = read_endpoints(args.endpoint_cache, ids)
    cached = {tid: endpoint for tid, endpoint in cached.items() if np.isfinite(endpoint).all()}
    artifact = load_artifact_bundle(args.artifact, sonic_variant_override="muq", use_muq_endpoints=False)
    base_rows = [i for i, t in enumerate(artifact.track_ids) if str(t) in cached and artifact.X_sonic[i].any()]
    base = _slice_bundle(artifact, base_rows)
    with np.load(args.artifact, allow_pickle=True) as data:
        transform_mean = data["muq_transform_mean"]

    runs = []
    with NamedTemporaryFile(dir=args.report.parent, suffix=".sqlite3", delete=False) as handle:
        scratch = Path(handle.name)
    try:
        snapshot_rhythm(args.metadata_db, set(base.track_id_to_index), scratch)
        rhythms = load_bpm_arrays(base.track_ids, db_path=str(scratch))
        with threadpool_limits(limits=1):
            for playlist in all_playlists[:args.limit]:
                seed = playlist["seed"]
                regime = settings_from_manifest["seeds"][seed]["regime"]
                scope = pools[regime] & set(base.track_id_to_index)
                seeds = settings_from_manifest["seeds"][seed]["piers"]
                wanted = int(playlist.get("target_tracks", len(playlist["track_ids"])))
                label = {"seed": seed, "pace": playlist["arm"]}
                if not set(seeds) <= scope or len(scope) < wanted:
                    runs.append({**label, "skipped": "insufficient endpoint coverage"})
                    continue
                print(f"Comparing {seed} ({playlist['arm']}) with {len(scope)} candidates", flush=True)
                tuning, gap, identity = build_tuning(settings, modes, playlist["arm"], wanted)
                runs.append({**label, "input_seeds": seeds, **run_case(
                    base, cached, transform_mean, seeds, wanted, scope, tuning, rhythms, modes, gap,
                    identity, settings_from_manifest["random_seed"], args.fixed_seed_order, args.endpoint_weight,
                )})
    finally:
        scratch.unlink(missing_ok=True)
    comparable = [r for r in runs if "middle" in r and all(
        r[kind]["success"] and not r[kind]["missing_seeds"] and r[kind]["track_count"] == r["wanted"]
        and (not args.fixed_seed_order or r[kind]["seed_order"] == r["input_seeds"])
        for kind in ("middle", "endpoints")
    )]
    comparison = {}
    for metric in ("weakest_T", "p10_T", "weakest_endpoint_cosine", "p10_endpoint_cosine", "mean_genre_cosine", "distinct_artists"):
        changes = [r["endpoints"][metric] - r["middle"][metric] for r in comparable]
        comparison[metric] = {
            "higher": sum(delta > 1e-6 for delta in changes),
            "lower": sum(delta < -1e-6 for delta in changes),
            "tied": sum(abs(delta) <= 1e-6 for delta in changes),
            "median_change": float(np.median(changes)) if changes else None,
        }
    summary = {
        "planned_cases": len(runs), "full_length_paired_cases": len(comparable),
        "different_complete_orders": sum(r["middle"]["track_ids"] != r["endpoints"]["track_ids"] for r in comparable),
        "different_seed_orders": sum(r["middle"]["seed_order"] != r["endpoints"]["seed_order"] for r in comparable),
        "comparison": comparison,
    }
    report = {
        "scope": "Same explicit seeds, fixed candidate pools in the same regime, and pace settings. "
                 "Both output orders are judged on the same endpoint metric. The pilot gives the beam the wider fixed pool "
                 "by setting corridor_width_percentile to zero. Variable bridge length and edge deletion are disabled. "
                 "The experiment starts after pool selection.",
        "fixed_seed_order": args.fixed_seed_order, "endpoint_weight_override": args.endpoint_weight,
        "summary": summary, "runs": runs,
    }
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
