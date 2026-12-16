"""Finalize artist-mode diagnostics without losing pipeline identity semantics."""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable

import numpy as np

from src.playlist.identity_keys import normalize_primary_artist_key
from src.playlist.reporter import carry_over_edge_fields


def finalize_playlist_report(report: dict, tracks: list[dict], *, edge_scorer: Callable, verbose: bool = False) -> None:
    ids = [str(t.get("rating_key") or t.get("track_id") or t.get("id") or "") for t in tracks]
    unchanged = ids == [str(tid) for tid in report.get("track_ids_ordered", [])]
    stats = report.setdefault("playlist_stats", {})
    playlist = stats.setdefault("playlist", {})
    metrics = report.setdefault("metrics", {})
    edges = playlist.get("edge_scores") or report.get("edge_scores") or []
    if not unchanged or len(edges) != max(0, len(ids) - 1):
        previous_edges = edges
        edges = edge_scorer(
            tracks, report.get("artifact_path"),
            transition_floor=report.get("transition_floor"),
            transition_gamma=report.get("transition_gamma"),
            center_transitions=bool(report.get("transition_centered")),
            embedding_random_seed=report.get("random_seed"),
            verbose=verbose,
            transition_weights=playlist.get("transition_weights") or report.get("transition_weights"),
            transition_endpoint_calib=(
                playlist.get("transition_endpoint_calib") or report.get("transition_endpoint_calib")
            ),
        )
        edges = carry_over_edge_fields(edges, previous_edges)
    report["edge_scores"] = playlist["edge_scores"] = edges
    values = [float(e["T"]) for e in edges if isinstance(e, dict)
              and isinstance(e.get("T"), (int, float)) and math.isfinite(e["T"])]
    if values:
        playlist["min_transition"] = min(values)
        playlist["mean_transition"] = float(np.mean(values))
        playlist["p10_transition"], playlist["p90_transition"] = map(float, np.percentile(values, [10, 90]))
        floor = report.get("transition_floor")
        if floor is None:
            floor = playlist.get("transition_floor")
        if floor is not None:
            playlist["below_floor_count"] = sum(t < float(floor) for t in values)

    # Reuse computed pipeline identities for an unchanged order. If content
    # changes, match identity_keys_for_index's canonical primary-credit contract.
    counts = (metrics.get("artist_counts") or playlist.get("artist_counts")) if unchanged else None
    if counts is None:
        counts = dict(Counter(
            normalize_primary_artist_key(str(t.get("artist") or t.get("artist_key") or ""))
            or f"unknown_artist:{tid or pos}"
            for pos, (tid, t) in enumerate(zip(ids, tracks))
        ))
    playlist["artist_counts"] = metrics["artist_counts"] = counts
    playlist["distinct_artists"] = metrics["distinct_artists"] = len(counts)
    for key in ("min_transition", "mean_transition", "p10_transition", "p90_transition"):
        if key in playlist:
            metrics[key] = playlist[key]
    metrics["below_floor"] = playlist.get("below_floor_count")
    if len(values) == max(0, len(ids) - 1):
        playlist["edge_metric_source"] = metrics["edge_metric_source"] = "final_emitted_playlist"
    report["track_ids_ordered"] = ids
    report["actual_len"] = len(ids)
