"""A bounded ordering fallback for a thin sonic-character shortlist."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, cast

import numpy as np

from src.cancellation import raise_if_cancelled
from src.features.sonic_centering import SonicCentering
from src.playlist.artist_identity_resolver import parse_artist_identity_config
from src.playlist.bpm_axis import bpm_log_distance
from src.playlist.bpm_loader import load_bpm_arrays
from src.playlist.config import Mode, default_ds_config
from src.playlist.instrumental_loader import instrumental_sidecar_path, resolve_instrumental_lean
from src.playlist.mode_presets import resolve_pace_mode
from src.playlist.pier_bridge.pace_gate import compute_instrumental_penalty
from src.playlist.replacement_memory import ReplacementMemoryConfig, resolve_replacement_lean
from src.playlist.pipeline.pier_bridge_overrides import apply_pier_bridge_overrides
from src.playlist.spacing import make_spacing_key_getter
from src.playlist.transition_metrics import (
    build_transition_metric_context,
    transition_scoring_kwargs,
    score_transition_edge,
)


def _best_path(scores: np.ndarray) -> tuple[int, ...]:
    """Maximize path bottleneck over this fixed content, with total score as a tie-break."""
    n = scores.shape[0]
    states = {(1 << i, i): (float("inf"), 0.0, (i,)) for i in range(n)}
    best = max(states.values(), default=(0.0, 0.0, ()))
    for _ in range(1, n):
        raise_if_cancelled()
        next_states = {}
        for (visited, last), (weakest, total, path) in states.items():
            for index in range(n):
                bit = 1 << index
                edge = float(scores[last, index])
                if visited & bit or not np.isfinite(edge):
                    continue
                key = visited | bit, index
                candidate = min(weakest, edge), total + edge, (*path, index)
                old = next_states.get(key)
                if old is None or candidate > old:
                    next_states[key] = candidate
        if not next_states:
            break
        states = next_states
        best = max(states.values())
    return best[2]


def _pair_pace(ids, db_path, pace_mode, overrides, stability_min):
    """Translate the ordinary BPM and onset bands to adjacent tracks."""
    n = len(ids)
    penalties = np.ones((n, n))
    banned = np.zeros((n, n), dtype=bool)
    pace = resolve_pace_mode(pace_mode)
    candidate = overrides.get("candidate_pool", {})
    pier = overrides.get("pier_bridge", {})
    if pace_mode == "off":
        return penalties, banned
    rhythm = load_bpm_arrays(np.asarray(ids), db_path=db_path)
    onset = rhythm["onset_rate"]
    bpm = rhythm["perceptual_bpm"].copy()
    minimum_onset = float(pier.get("bpm_trust_min_onset_rate", pace["bpm_trust_min_onset_rate"]))
    trusted = (rhythm["tempo_stability"] >= stability_min) & (~np.isfinite(onset) | (onset >= minimum_onset))
    bpm[~trusted] = np.nan
    hard = float(candidate.get("pace_bridge_floor", pace["bridge_floor"])) > 0
    for name, values in (("bpm", bpm), ("onset", onset)):
        limit = float(pier.get(f"{name}_bridge_max_log_distance", pace[f"{name}_bridge_max_log_distance"]))
        strength = float(pier.get(f"{name}_bridge_soft_penalty_strength", pace[f"{name}_bridge_soft_penalty_strength"]))
        distance = bpm_log_distance(values[:, None], values[None, :])
        mismatch = np.isfinite(distance) & (distance > limit)
        if hard:
            banned |= mismatch
        penalties[mismatch] *= 1 - max(0.0, min(strength, 1.0))
    return penalties, banned


def _lean_choices(choices, voice_prob, weight, seed_epoch, replacement_penalty=None):
    """Pick one track per artist and order the artists, leaning away from vocals and
    from tracks the listener replaced by hand (replacement memory).

    Rank counts from 1 (best) down to 0, less the penalties the pool and the beam
    subtract. With no penalty this is the shortlist order, unchanged.
    """
    def leaned(position, count, index):
        rank = 1 - position / count - compute_instrumental_penalty(voice_prob, cand=index, weight=weight)
        return rank - (0.0 if replacement_penalty is None else float(replacement_penalty[index]))

    picks = []
    for rank, (keys, tracks) in enumerate(choices.items()):
        start = seed_epoch % len(tracks)
        rotated = tracks[start:] + tracks[:start]
        _, (track, index) = max(enumerate(rotated), key=lambda item: leaned(item[0], len(rotated), item[1][1]))
        picks.append((leaned(rank, len(choices), index), keys, track, index))
    return sorted(picks, key=lambda pick: -pick[0])  # stable: ties keep shortlist order


def order_short_genre(
    *,
    bundle,
    candidates: list[dict],
    target: int,
    requested: int,
    artifact_path: str,
    db_path: str,
    cohesion_mode: str,
    pace_mode: str,
    overrides: dict,
    seed_epoch: int = 0,
    seed_member_ids: Iterable[str] = (),
) -> tuple[list[dict], dict[str, Any]]:
    """Choose different artists by rank (and Instrumental, when on), then order the chosen tracks."""
    cfg = default_ds_config(cast(Mode, cohesion_mode), playlist_len=target, overrides=overrides)
    pb_cfg, _, _ = apply_pier_bridge_overrides(
        pier_bridge_config=None,
        cfg=cfg,
        overrides=overrides,
        pb_overrides=overrides.get("pier_bridge", {}),
        artist_playlist=False,
        dry_run=False,
        audit_cfg=None,
    )
    identity = parse_artist_identity_config(overrides.get("constraints", {}).get("artist_identity"))
    key_for = make_spacing_key_getter(bundle, identity)
    choices = defaultdict(list)
    for track in candidates:
        index = bundle.track_id_to_index.get(str(track["rating_key"]))
        if index is not None:
            choices[key_for(index)].append((track, index))
    used: set[str] = set()
    rows = []
    selected = []
    lean = None
    if pb_cfg.instrumental_enabled:
        lean = resolve_instrumental_lean(
            bundle.track_ids,
            sidecar_path=instrumental_sidecar_path(artifact_path),
            weight=pb_cfg.instrumental_penalty_weight,
        )
    voice_prob = lean.voice_prob if lean is not None else None
    # Replacement memory: this run's seeds are the shortlist anchors the caller passes in.
    memory = resolve_replacement_lean(
        bundle,
        [bundle.track_id_to_index[str(t)] for t in seed_member_ids if str(t) in bundle.track_id_to_index],
        cfg=ReplacementMemoryConfig.from_overrides(overrides),
        metadata_db_path=db_path,
    )
    for _, keys, track, index in _lean_choices(
        choices, voice_prob, pb_cfg.instrumental_penalty_weight, seed_epoch, memory.penalty,
    ):
        if used.isdisjoint(keys):
            selected.append(track)
            rows.append(index)
            used.update(keys)
        if len(selected) >= target:
            break
    if not selected:
        return [], {}

    ids = [str(t["rating_key"]) for t in selected]
    centering = bundle.sonic_centering
    if centering is None and pb_cfg.center_transitions:
        centering = SonicCentering.from_matrices(
            bundle.X_sonic,
            bundle.X_sonic_start,
            bundle.X_sonic_mid,
            bundle.X_sonic_end,
        )
    weights = (pb_cfg.weight_end_start, pb_cfg.weight_mid_mid, pb_cfg.weight_full_full)
    endpoint_calib = (pb_cfg.transition_endpoint_calib_center, pb_cfg.transition_endpoint_calib_scale)
    context = build_transition_metric_context(
        X_sonic=bundle.X_sonic[rows],
        X_start=None if bundle.X_sonic_start is None else bundle.X_sonic_start[rows],
        X_mid=None if bundle.X_sonic_mid is None else bundle.X_sonic_mid[rows],
        X_end=None if bundle.X_sonic_end is None else bundle.X_sonic_end[rows],
        center_transitions=pb_cfg.center_transitions,
        sonic_centering=centering,
        **transition_scoring_kwargs(bundle.sonic_variant, weights=weights, endpoint_calib=endpoint_calib),
    )
    edges = [[score_transition_edge(context, i, j) for j in range(len(ids))] for i in range(len(ids))]
    raw_scores = np.array([[edge["T"] for edge in row] for row in edges])
    pace_penalty, pace_banned = _pair_pace(ids, db_path, pace_mode, overrides, pb_cfg.bpm_stability_min)
    scores = raw_scores * pace_penalty
    scores[pace_banned | (raw_scores < pb_cfg.transition_floor)] = -np.inf
    order = _best_path(scores)
    track_ids = [ids[i] for i in order]
    edge_scores = [
        {**edges[i][j], "prev_id": ids[i], "cur_id": ids[j], "prev_idx": rows[i], "cur_idx": rows[j]}
        for i, j in zip(order, order[1:])
    ]
    values = [edge["T"] for edge in edge_scores]
    metrics = {
        "distinct_artists": len(order),
        "min_transition": float(min(values)) if values else None,
        "mean_transition": float(np.mean(values)) if values else None,
        "p10_transition": float(np.percentile(values, 10)) if values else None,
        "p90_transition": float(np.percentile(values, 90)) if values else None,
        "edge_metric_source": "final_emitted_playlist",
    }
    playlist_stats = {
        **metrics,
        "edge_scores": edge_scores,
        "transition_floor": pb_cfg.transition_floor,
        "transition_centered": pb_cfg.center_transitions,
        "transition_weights": weights,
        "transition_endpoint_calib": endpoint_calib,
        "corridor_universe_size": len(candidates),
        "receipt_pool": {"admitted": len(candidates), "considered": len(candidates)},
    }
    if lean is not None:
        playlist_stats["instrumental"] = lean.receipt(rows[i] for i in order)
    memory.log_summary(rows[i] for i in order)
    playlist_stats["replacement_memory"] = memory.receipt(rows[i] for i in order)
    report = {
        "metrics": metrics,
        "requested_len": requested,
        "actual_len": len(order),
        "track_ids_ordered": track_ids,
        "artifact_path": artifact_path,
        "transition_floor": pb_cfg.transition_floor,
        "transition_centered": pb_cfg.center_transitions,
        "transition_weights": weights,
        "transition_endpoint_calib": endpoint_calib,
        "playlist_stats": {
            "playlist": playlist_stats,
            "candidate_pool": {"pool_size": len(candidates)},
        },
    }
    return [selected[i] for i in order], report
