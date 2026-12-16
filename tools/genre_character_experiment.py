"""Offline comparison of MixArc genre playlists with a sonic reference model."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import gc
import json
import logging
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import RidgeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_loader import Config, resolve_database_path
from src.features.artifacts import load_artifact_bundle
from src.genre.authority import canonical_genre_names, resolved_genres_by_album
from src.library_snapshot import clear_library_snapshots
from src.local_library_client import LocalLibraryClient
from src.m3u_exporter import M3UExporter
from src.playlist import artist_style, genre_mode
from src.playlist.artist_aliases import resolve_alias
from src.playlist.artist_identity_resolver import parse_artist_identity_config
from src.playlist.filtering import filter_by_scrobbles
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.live_albums import compute_live_ban, get_active_registry
from src.playlist.pier_bridge.taxonomy_steering import get_taxonomy_steering
from src.playlist.spacing import make_spacing_key_getter
from src.playlist.transition_metrics import (
    build_transition_metric_context,
    resolve_transition_calib,
    score_transition_edge,
)
from src.playlist_gui.policy import derive_runtime_config
from src.playlist_gui.ui_state import UIStateModel
from src.playlist_gui.worker import load_config_with_overrides
from src.playlist_generator import PlaylistGenerator


@dataclass
class Catalog:
    ids: np.ndarray
    album: np.ndarray
    artist: np.ndarray
    titles: list[str]
    audio: np.ndarray
    ready: np.ndarray
    tags: dict[str, set[str]]
    names: dict[str, str]


@dataclass
class Fit:
    member: np.ndarray
    artist_affinity: np.ndarray
    sound: np.ndarray
    shortlist: set[str]
    anchors: set[str]
    examples: np.ndarray
    diagnostics: dict


def read_catalog(conn, bundle):
    ids = bundle.track_ids.astype(str)
    metadata = {
        row[0]: row[1:]
        for row in conn.execute("SELECT track_id, album_id, file_path, duration_ms, is_blacklisted FROM tracks")
    }
    rows = [metadata.get(tid, (None, None, None, True)) for tid in ids]
    genre_rows = resolved_genres_by_album(conn)
    tags = {
        album: {row.genre_id for row in genres if row.assignment_layer in {"observed_leaf", "legacy"}}
        for album, genres in genre_rows.items()
    }
    identities = [identity_keys_for_index(bundle, i) for i in range(len(ids))]
    artist_ids = [resolve_alias(identity.artist_key) for identity in identities]
    _, artist = np.unique(artist_ids, return_inverse=True)
    audio = np.asarray(bundle.X_sonic, dtype=np.float32).copy()
    audio -= audio.mean(axis=0)
    norms = np.linalg.norm(audio, axis=1)
    ready = (
        np.asarray(
            [
                bool(album and path and duration and 47_000 <= duration <= 720_000 and not blocked)
                for album, path, duration, blocked in rows
            ]
        )
        & np.isfinite(norms)
        & (norms > 1e-8)
    )
    audio = np.divide(audio, norms[:, None], out=np.zeros_like(audio), where=ready[:, None])
    return Catalog(
        ids,
        np.array([row[0] or "" for row in rows]),
        artist,
        [identity.title_key for identity in identities],
        audio,
        ready,
        tags,
        canonical_genre_names(conn),
    )


def artist_support(catalog, member, known):
    releases = defaultdict(set)
    tagged = defaultdict(set)
    for idx in np.flatnonzero(known & catalog.ready):
        artist, album = catalog.artist[idx], catalog.album[idx]
        releases[artist].add(album)
        if member[idx]:
            tagged[artist].add(album)
    return np.array([len(tagged[a]) / (len(releases[a]) + 1) for a in catalog.artist])


def balanced_indices(catalog, candidates, *, per_artist, per_album, limit=None):
    artists, albums = Counter(), Counter()
    recordings = set()
    kept = []
    for idx in candidates:
        artist, album = catalog.artist[idx], catalog.album[idx]
        recording = artist, catalog.titles[idx]
        if artists[artist] >= per_artist or albums[album] >= per_album or recording in recordings:
            continue
        artists[artist] += 1
        albums[album] += 1
        recordings.add(recording)
        kept.append(int(idx))
        if limit is not None and len(kept) == limit:
            break
    return np.asarray(kept, dtype=int)


def neighbour_support(catalog, references, *, queries=None, examples=False, batch_size=1024, neighbours=3):
    """Average nearest examples from distinct artists, excluding the query artist."""
    refs = references[np.argsort(catalog.artist[references], kind="stable")]
    artists, starts = np.unique(catalog.artist[refs], return_index=True)
    if len(artists) <= neighbours:
        raise ValueError(f"Need at least {neighbours + 1} reference artists")
    grouped = {a: i for i, a in enumerate(artists)}
    reference_audio = catalog.audio[refs].T.copy()
    if queries is None:
        queries = np.arange(len(catalog.ids))
    scores = np.empty(len(queries), dtype=np.float32)
    nearest = np.empty(len(queries), dtype=int) if examples else None
    for start in range(0, len(scores), batch_size):
        end = min(start + batch_size, len(scores))
        indices = queries[start:end]
        similarity = catalog.audio[indices] @ reference_audio
        artist_max = np.maximum.reduceat(similarity, starts, axis=1)
        own_artist = np.array([grouped.get(a, -1) for a in catalog.artist[indices]])
        rows = np.flatnonzero(own_artist >= 0)
        artist_max[rows, own_artist[rows]] = -np.inf
        if nearest is not None:
            ends = np.r_[starts[1:], len(refs)]
            for row, a in enumerate(artist_max.argmax(axis=1)):
                first, last = starts[a], ends[a]
                nearest[start + row] = refs[first + similarity[row, first:last].argmax()]
        top = np.partition(artist_max, -neighbours, axis=1)[:, -neighbours:]
        scores[start:end] = top.mean(axis=1)
    return scores, nearest


def centroid_support(catalog, references, queries):
    summed = np.zeros((int(catalog.artist.max()) + 1, catalog.audio.shape[1]), dtype=np.float32)
    np.add.at(summed, catalog.artist[references], catalog.audio[references])
    lengths = np.linalg.norm(summed, axis=1)
    summed /= np.maximum(lengths[:, None], 1e-8)
    total = summed.sum(axis=0)
    remainder = total - summed[catalog.artist[queries]]
    return np.einsum("ij,ij->i", catalog.audio[queries], remainder) / np.maximum(
        np.linalg.norm(remainder, axis=1), 1e-8
    )


def empirical_rank(values, reference):
    return np.searchsorted(np.sort(reference), values, side="right") / len(reference)


def pairwise_auc(pos, neg):
    ranks = rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_character(catalog, family, genre_name, track_count, method):
    rng = np.random.default_rng(1441)
    known = np.asarray([bool(catalog.tags.get(a)) for a in catalog.album])
    member = np.asarray([bool(catalog.tags.get(a, set()) & family) for a in catalog.album])
    affinity = artist_support(catalog, member, known)
    positive = balanced_indices(
        catalog,
        rng.permutation(np.flatnonzero(member & catalog.ready)),
        per_artist=6,
        per_album=3,
        limit=1050,
    )
    # Draw nearby counterexamples from tagged albums, excluding artists represented in the genre.
    positive_scores, examples = neighbour_support(catalog, positive, examples=True)
    negative_order = np.argsort(-positive_scores, kind="stable")
    eligible_negative = catalog.ready & known & (affinity == 0)
    negative = balanced_indices(
        catalog,
        negative_order[eligible_negative[negative_order]],
        per_artist=5,
        per_album=2,
        limit=min(1000, max(150, 2 * len(positive))),
    )
    negative_scores, _ = neighbour_support(catalog, negative)
    margin = positive_scores - negative_scores

    # Evaluate on unseen artists with related genres chosen by taxonomy,
    # independently of any model score.
    steering = get_taxonomy_steering()
    adjacent = sorted(
        genre_mode.neighbors_above_threshold(steering, genre_name, catalog.names, 0.08).items(),
        key=lambda pair: (-pair[1], pair[0]),
    )
    nearby_genres = {genre for genre, _ in adjacent if genre not in family}
    validation_negative = eligible_negative & np.asarray(
        [bool(catalog.tags.get(album, set()) & nearby_genres) for album in catalog.album]
    )
    folds = rng.integers(0, 3, size=int(catalog.artist.max()) + 1)
    aucs = []
    discriminative = np.full(len(catalog.ids), np.nan)
    for fold in range(3):
        held = folds[catalog.artist] == fold
        train_pos = positive[~held[positive]]
        test_pos = positive[held[positive]]
        if len(set(catalog.artist[train_pos])) < 4 or not len(test_pos):
            continue
        train_near, _ = neighbour_support(catalog, train_pos)
        order = np.argsort(-train_near, kind="stable")
        test_neg = balanced_indices(
            catalog,
            rng.permutation(np.flatnonzero(validation_negative & held)),
            per_artist=3,
            per_album=2,
            limit=max(30, len(test_pos) * 2),
        )
        if not len(test_neg):
            continue
        train_neg = balanced_indices(
            catalog,
            order[(eligible_negative & ~held)[order]],
            per_artist=5,
            per_album=2,
            limit=len(negative),
        )
        queries = np.r_[test_pos, test_neg]
        train_contrast, _ = neighbour_support(catalog, train_neg, queries=queries)
        train_mean = centroid_support(catalog, train_pos, queries)
        train_near = train_near[queries]
        background = balanced_indices(
            catalog,
            rng.permutation(np.flatnonzero(validation_negative & ~held)),
            per_artist=5,
            per_album=2,
            limit=len(negative),
        )
        if not len(background):
            continue
        examples_train = np.r_[train_pos, background]
        y = np.r_[np.ones(len(train_pos)), np.zeros(len(background))]
        artist_counts = Counter(catalog.artist[examples_train])
        weight = np.array([1 / artist_counts[a] for a in catalog.artist[examples_train]])
        for group in (y == 0, y == 1):
            weight[group] *= len(weight) / (2 * weight[group].sum())
        learner = RidgeClassifier(alpha=2.0)
        learner.fit(catalog.audio[examples_train], y, sample_weight=weight)
        discriminative[held] = learner.decision_function(catalog.audio[held])
        aucs.append(
            [
                pairwise_auc(score[: len(test_pos)], score[len(test_pos) :])
                for score in (train_mean, train_near, train_near - train_contrast, discriminative[queries])
            ]
        )

    # Soft artist-level and release-level preferences follow acoustic scoring.
    # Outsiders require both convincing genre resemblance and a positive contrast.
    if method == "ridge" and np.isfinite(discriminative).all():
        character, selected_model = discriminative, "ridge"
    else:
        character, selected_model = margin, "contrast"
    sound = 0.8 * empirical_rank(character, character[positive]) + 0.2 * empirical_rank(
        positive_scores, positive_scores[positive]
    )
    priority = sound + 0.20 * np.sqrt(affinity) + 0.08 * member
    proven_artist = affinity >= 1 / 3
    established_match = (member | proven_artist) & (sound >= 0.18)
    discovery = (
        ~(member | proven_artist)
        & (positive_scores >= np.quantile(positive_scores[positive], 0.55))
        & (character >= max(np.quantile(character[positive], 0.75), np.quantile(character[negative], 0.90)))
    )
    order = np.argsort(-priority, kind="stable")
    core = balanced_indices(
        catalog,
        order[(catalog.ready & established_match)[order]],
        per_artist=5,
        per_album=3,
        limit=track_count * 8,
    )
    wildcards = balanced_indices(
        catalog,
        order[(catalog.ready & discovery)[order]],
        per_artist=1,
        per_album=1,
        limit=max(2, track_count // 4),
    )
    # Give a thin genre room to use its catalog before turning to neighbors.
    if len(core) < track_count * 2:
        core = balanced_indices(
            catalog,
            order[(catalog.ready & (member | established_match))[order]],
            per_artist=5,
            per_album=3,
            limit=track_count * 8,
        )
    seed_candidates = core[member[core]]
    anchors = seed_candidates[: max(40, track_count * 3)]
    diagnostics = {
        "publishedTracks": int((member & catalog.ready).sum()),
        "referenceArtists": int(len(set(catalog.artist[positive]))),
        "referenceTracks": len(positive),
        "negativeTracks": len(negative),
        "shortlistTracks": len(core) + len(wildcards),
        "outsideTracksAvailable": len(wildcards),
        "selectedModel": selected_model,
        "validationFolds": len(aucs),
        "heldOutAuc": dict(zip(("centroid", "positiveOnly", "contrast", "ridge"), np.mean(aucs, axis=0).tolist()))
        if aucs
        else {},
    }
    return Fit(
        member,
        affinity,
        sound,
        set(catalog.ids[np.r_[core, wildcards]]),
        set(catalog.ids[anchors]),
        examples,
        diagnostics,
    )


def load_cached_history(cfg, at):
    sidecar = Path(resolve_database_path(cfg)).with_suffix(".lastfm_history.db")
    if not sidecar.exists():
        return []
    with closing(sqlite3.connect(sidecar.as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT payload FROM lastfm_cache WHERE username=?", (cfg.get("lastfm", "username", default=""),)
        ).fetchone()
    return [t for t in json.loads(row[0]) if 0 < t.get("timestamp", 0) <= at.timestamp()] if row else []


def sparse_bridgeability(cfg):
    """Measure bridgeability within the shortlist against other artists."""
    engine_cluster = artist_style.cluster_artist_tracks
    engine_veto = artist_style.compute_pier_bridgeability
    raw_identity = cfg.get("playlists", "ds_pipeline", default={}).get("constraints", {}).get("artist_identity")

    def cluster(**kwargs):
        key_for = make_spacing_key_getter(kwargs["bundle"], parse_artist_identity_config(raw_identity))

        def check(x_norm, members, _excluded, k, *, eligible_mask, **calibration):
            eligible = np.flatnonzero(eligible_mask)
            restricted = x_norm[eligible]
            scores = np.zeros(len(members))
            for row, idx in enumerate(members):
                others = np.array([col for col, ref in enumerate(eligible) if key_for(ref) & key_for(idx)])
                loc = np.searchsorted(eligible, idx)
                if loc < len(eligible) and eligible[loc] == idx:
                    scores[row] = engine_veto(restricted, [loc], others, k, **calibration)[0]
            return scores

        with patch.object(artist_style, "compute_pier_bridgeability", check):
            return engine_cluster(**kwargs)

    return cluster


def run_generator(cfg, library, lastfm, at, genre, tracks, fit=None, *, epoch=0, sparse=False):
    class ReplayClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at

    def pool(_conn, _steering, family, _genre, **kwargs):
        return fit.shortlist, {g: 1.0 for g in family}, 1.0

    generator = PlaylistGenerator(library_client=library, config=cfg, lastfm_client=lastfm)
    try:
        with patch("src.playlist.filtering.datetime", ReplayClock):
            if fit is None:
                return generator.create_playlist_for_genre(
                    genre,
                    track_count=tracks,
                    cohesion_mode_override="dynamic",
                    random_seed=0,
                    dry_run=True,
                    seed_epoch=epoch,
                    genre_strategy="related",
                )
            cluster_provider = sparse_bridgeability(cfg) if sparse else artist_style.cluster_artist_tracks
            with (
                patch.object(genre_mode, "resolve_pool_with_relaxation", pool),
                patch.object(genre_mode, "seed_member_track_ids", return_value=fit.anchors),
                patch("src.playlist_generator.cluster_artist_tracks", cluster_provider),
            ):
                return generator.create_playlist_for_genre(
                    genre,
                    track_count=tracks,
                    cohesion_mode_override="dynamic",
                    random_seed=0,
                    dry_run=True,
                    seed_epoch=epoch,
                    genre_strategy="related",
                )
    finally:
        if generator.metadata:
            generator.metadata.close()


def transition_matrix(ids, report, bundle):
    weights = report.get("transition_weights") or (0.70, 0.15, 0.15)
    midpoint, scale, gain = resolve_transition_calib(bundle.sonic_variant)
    context = build_transition_metric_context(
        X_sonic=bundle.X_sonic,
        X_start=bundle.X_sonic_start,
        X_mid=bundle.X_sonic_mid,
        X_end=bundle.X_sonic_end,
        center_transitions=report["transition_centered"],
        sonic_centering=bundle.sonic_centering,
        weight_end_start=weights[0],
        weight_mid_mid=weights[1],
        weight_full_full=weights[2],
        calib_center=midpoint,
        calib_scale=scale,
        calib_gain=gain,
    )
    indices = [bundle.track_id_to_index[tid] for tid in ids]
    return np.array([[score_transition_edge(context, src, dst)["T"] for dst in indices] for src in indices])


def polish_order(ids, edges, report, bundle, cfg):
    """Improve weak joins through a bounded reorder of the same tracks."""
    indices = [bundle.track_id_to_index[tid] for tid in ids]
    transitions = transition_matrix(ids, report, bundle)
    initial = tuple(range(len(ids)))
    original = transitions[initial[:-1], initial[1:]]
    if not np.allclose(original, [edge["T"] for edge in edges], atol=2e-5):
        raise RuntimeError("Ordering refinement uses a different transition metric")
    constraints = cfg.get("playlists", "ds_pipeline", default={}).get("constraints", {})
    spacing_keys = make_spacing_key_getter(bundle, parse_artist_identity_config(constraints.get("artist_identity")))
    placements = [spacing_keys(i) for i in indices]
    min_gap = int(constraints.get("min_gap", 9))
    conflict = {(i, j) for i in initial for j in initial if i != j and placements[i] & placements[j]}

    def quality(order):
        if any(
            (index, other) in conflict for pos, index in enumerate(order) for other in order[pos + 1 : pos + min_gap]
        ):
            return None
        values = transitions[order[:-1], order[1:]]
        lowest = np.sort(values)[:3]
        # When the weakest joins are equivalent, prefer smaller changes to the arc.
        travel = sum(abs(i - idx) for i, idx in enumerate(order))
        travel += 3 * ((order[0] != initial[0]) + (order[-1] != initial[-1]))
        return (*np.minimum(lowest, 0.45).round(4), -travel, float(values.mean()))

    order = initial
    for _ in range(min(8, len(ids))):
        best = order
        high = quality(order)
        # Spacing is checked before accepting any reorder. Changes to the
        # opening or closer carry an extra movement cost.
        for i in range(len(ids)):
            for j in range(len(ids)):
                if i == j:
                    continue
                moved = list(order)
                moved.insert(j, moved.pop(i))
                swapped = list(order)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                for candidate in (tuple(moved), tuple(swapped)):
                    score = quality(candidate)
                    if score is not None and (high is None or score > high):
                        best, high = candidate, score
        if best == order:
            break
        order = best
    return order, transitions[order[:-1], order[1:]], quality(order) is not None


def short_playlist(cfg, library, lastfm, args, fit, bundle):
    """A short, artist-distinct path through the most characteristic candidates."""
    generator = PlaylistGenerator(library_client=library, config=cfg)
    candidates = generator._filter_title_excluded_tracks(
        library.get_tracks_by_ids(sorted(fit.shortlist)),
        context="genre_character_shortlist",
    )
    pipeline = cfg.get("playlists", "ds_pipeline", default={})
    if pipeline.get("candidate_pool", {}).get("exclude_live_albums", True):
        banned = compute_live_ban(resolve_database_path(cfg), get_active_registry()).banned_track_ids
        candidates = [track for track in candidates if track["rating_key"] not in banned]
    if lastfm is not None and cfg.recently_played_filter_enabled:

        class ReplayClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return args.as_at

        with patch("src.playlist.filtering.datetime", ReplayClock):
            candidates = filter_by_scrobbles(
                tracks=candidates,
                scrobbles=lastfm.get_recent_tracks(),
                lookback_days=cfg.recently_played_lookback_days,
                stage="candidate_pool",
            ).filtered_tracks

    def priority(track):
        idx = bundle.track_id_to_index[track["rating_key"]]
        return fit.sound[idx] + 0.20 * np.sqrt(fit.artist_affinity[idx]) + 0.08 * fit.member[idx]

    candidates.sort(key=priority, reverse=True)
    raw_identity = pipeline.get("constraints", {}).get("artist_identity")
    key_for = make_spacing_key_getter(bundle, parse_artist_identity_config(raw_identity))
    used = set()
    selected = []
    for track in candidates:
        keys = key_for(bundle.track_id_to_index[track["rating_key"]])
        if used.isdisjoint(keys):
            selected.append(track)
            used.update(keys)
        if len(selected) >= min(10, args.tracks):
            break
    if len(selected) < 2:
        return None

    # Optimize sequencing after selection. A subset DP is small at ten tracks.
    ids = [track["rating_key"] for track in selected]
    report = {"transition_centered": True, "transition_weights": (0.7, 0.15, 0.15)}
    scores = transition_matrix(ids, report, bundle)
    paths = {(1 << i, i): (1.0, 0.0, (i,)) for i in range(len(ids))}
    for _ in range(1, len(ids)):
        advanced = {}
        for (visited, last), (weakest, total, order) in paths.items():
            for index in range(len(ids)):
                bit = 1 << index
                if visited & bit:
                    continue
                state = visited | bit, index
                edge = scores[last, index]
                candidate = (min(weakest, edge), total + edge, (*order, index))
                if state not in advanced or candidate > advanced[state]:
                    advanced[state] = candidate
        paths = advanced
    weakest, total, order = max(paths.values())
    mean = total / (len(ids) - 1)
    report["metrics"] = {"min_transition": weakest, "mean_transition": mean, "distinct_artists": len(ids)}
    report["edge_scores"] = [{"T": scores[i, j]} for i, j in zip(order, order[1:])]
    return {
        "ds_report": report,
        "tracks": [selected[i] for i in order],
        "track_ids": [ids[i] for i in order],
        "warnings": [],
    }


def summarize(result, fit, catalog, library, bundle, exporter, output_name, cfg, *, polish):
    if not result:
        return {"error": "The ordering engine returned no playlist."}
    report = result["ds_report"]
    metrics = report["metrics"]
    ids = result["track_ids"]
    edges = report.get("playlist_stats", {}).get("playlist", {}).get("edge_scores") or report.get("edge_scores") or []
    if len(edges) != len(ids) - 1:
        raise RuntimeError("Transition scores did not align with the emitted order")
    tracks = result["tracks"]
    transitions = [edge["T"] for edge in edges]
    warnings = result.get("warnings", [])
    if polish and len(ids) > 2:
        order, transitions, spacing_ok = polish_order(ids, edges, report, bundle, cfg)
        ids, tracks = [ids[i] for i in order], [tracks[i] for i in order]
        if spacing_ok:
            warnings = [warning for warning in warnings if not warning.startswith("artist_gap_violation")]
    saved = exporter.export_playlist(output_name, tracks, library)
    if not saved:
        raise RuntimeError("No playlist export was written")
    info = []
    for pos, (tid, track) in enumerate(zip(ids, tracks)):
        idx = bundle.track_id_to_index[tid]
        neighbour = fit.examples[idx]
        example_artist = str(bundle.track_artists[neighbour])
        example_title = str(bundle.track_titles[neighbour])
        info.append(
            {
                "id": tid,
                "artist": track["artist"],
                "title": track["title"],
                "album": track.get("album", ""),
                "tagged": bool(fit.member[idx]),
                "artistAffinity": round(float(fit.artist_affinity[idx]), 3),
                "established": bool(fit.artist_affinity[idx] >= 1 / 3),
                "sound": round(float(fit.sound[idx]), 3),
                "transition": round(float(transitions[pos - 1]), 3) if pos else None,
                "reference": f"{example_artist} — {example_title}",
                "genres": sorted(catalog.names.get(g, g) for g in catalog.tags.get(catalog.album[idx], set())),
            }
        )
    return {
        "path": f"{output_name}.m3u8",
        "count": len(info),
        "tagged": sum(t["tagged"] for t in info),
        "establishedArtists": sum(t["established"] for t in info),
        "character": float(np.mean([t["sound"] for t in info])),
        "weakest": float(min(transitions)),
        "meanTransition": float(np.mean(transitions)),
        "weakestBeforePolish": metrics["min_transition"],
        "distinctArtists": metrics["distinct_artists"],
        "warnings": warnings,
        "tracks": info,
    }


def compare_version(cfg, library, lastfm, args, genre, fit, prototype, catalog, bundle, exporter, output_name):
    targets = [args.tracks]
    if prototype is not None:
        targets.extend(max(6, round(args.tracks * ratio)) for ratio in (0.8, 0.6, 0.5, 0.4))
    best_degraded = None
    summary = {"error": "No playlist could be ordered from the candidate tracks."}
    attempts = []
    for epoch, target in enumerate(dict.fromkeys(targets)):
        if epoch and prototype is not None and len(fit.shortlist) < args.tracks * 3:
            short = short_playlist(cfg, library, lastfm, args, fit, bundle)
            if short:
                summary = summarize(
                    short,
                    fit,
                    catalog,
                    library,
                    bundle,
                    exporter,
                    output_name,
                    cfg,
                    polish=False,
                )
                return {**summary, "target": min(10, args.tracks), "attemptedTargets": attempts, "shortFallback": True}
        attempts.append(target)
        try:
            result = run_generator(
                cfg,
                library,
                lastfm,
                args.as_at,
                genre,
                target,
                prototype,
                epoch=epoch,
                sparse=len(fit.shortlist) < args.tracks * 3,
            )
            if not result:
                continue
            candidate = summarize(
                result,
                fit,
                catalog,
                library,
                bundle,
                exporter,
                output_name,
                cfg,
                polish=prototype is not None,
            )
        except (ValueError, RuntimeError) as exc:
            summary = {"error": str(exc)}
            continue
        candidate["target"] = target
        if not candidate["warnings"]:
            return {**candidate, "attemptedTargets": attempts}
        if best_degraded is None:
            best_degraded = candidate
    if best_degraded is not None:
        # A later degraded attempt may have overwritten its export. Restore the
        # retained order directly from the snapshot.
        tracks = library.get_tracks_by_ids([t["id"] for t in best_degraded["tracks"]])
        exporter.export_playlist(output_name, tracks, library)
        return {**best_degraded, "attemptedTargets": attempts}
    return {**summary, "attemptedTargets": attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--genres", nargs="+", default=["slowcore", "shoegaze", "funk", "dub techno"])
    parser.add_argument("--tracks", type=int, default=20)
    parser.add_argument("--model", choices=("contrast", "ridge"), default="ridge")
    parser.add_argument("--as-at", type=datetime.fromisoformat, default=datetime(2026, 12, 12, 20, 10, 41))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = str(ROOT / "config.yaml")
    cfg = Config(config_path)
    ui = UIStateModel(
        mode="genre",
        genre_mode="dynamic",
        sonic_mode="dynamic",
        track_count=args.tracks,
        recency_days=30,
        artist_spacing="strong",
    )
    cfg.config = load_config_with_overrides(config_path, derive_runtime_config(ui).overrides)
    source = Path(resolve_database_path(cfg))
    history = load_cached_history(cfg, args.as_at)
    lastfm = SimpleNamespace(get_recent_tracks=lambda **_: history) if history else None
    artifact = Path(cfg.get("playlists", "ds_pipeline", default={})["artifact_path"])
    if not artifact.is_absolute():
        artifact = ROOT / artifact
    bundle = load_artifact_bundle(artifact)
    comparisons = []
    exporter = M3UExporter(str(output))
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".genre-character-replay-") as tmp:
        snapshot = Path(tmp) / "snapshot.db"
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as read:
            with closing(sqlite3.connect(snapshot)) as target:
                read.backup(target)
            catalog = read_catalog(read, bundle)
            genres = {}
            for genre in args.genres:
                resolved = genre_mode.resolve_genre_query(read, genre)
                if resolved is None:
                    parser.error(f"Unknown genre {genre!r}")
                genres[genre] = resolved.name, genre_mode.genre_family_ids(read, resolved.genre_id)
        cfg.config["library"]["database_path"] = str(snapshot)
        with LocalLibraryClient(db_path=str(snapshot)) as library:
            try:
                for genre in args.genres:
                    print(f"Fitting {genre}", flush=True)
                    label, family = genres[genre]
                    fit = fit_character(catalog, family, label, args.tracks, args.model)
                    print(fit.diagnostics, flush=True)
                    comparison = {"genre": genre, **fit.diagnostics}
                    stem = genre.lower().replace(" ", "-")
                    for name, prototype in (("Current", None), ("Character", fit)):
                        print(f"Generating {genre} · {name}", flush=True)
                        summary = compare_version(
                            cfg,
                            library,
                            lastfm,
                            args,
                            genre,
                            fit,
                            prototype,
                            catalog,
                            bundle,
                            exporter,
                            f"{stem}-{name.lower()}",
                        )
                        print({k: v for k, v in summary.items() if k != "tracks"}, flush=True)
                        comparison[name.lower()] = summary
                    comparisons.append(comparison)
                    (output / "genre-character-results.json").write_text(
                        json.dumps({"historyCount": len(history), "genres": comparisons}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            finally:
                clear_library_snapshots()
        gc.collect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    main()
