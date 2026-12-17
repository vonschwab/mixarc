"""Stage 2 of the pier-bridge build: the spaces the beam and the reports score in.

``apply_pace_gate`` settles the BPM band of the pace gate on the config.
``build_scoring_spaces`` builds the transition metric context (the one source of
transition scores), the normalized sonic and genre spaces, genre IDF, the pairwise
genre-edge provider, the ladder and arc genre graphs, and the allowed-track set.
It appends data-quality notes to the run's ``warnings`` list and hands on a
``ScoringSpaces`` record.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.pier_bridge.build_context import (
    BuildRequest,
    ResolvedSeeds,
    ScoringSpaces,
    logger,
)
from src.playlist.pier_bridge.config import PierBridgeConfig, _compute_genre_idf
from src.playlist.pier_bridge.genre import (
    _apply_idf_weighting,
    _ensure_genre_similarity_overrides_loaded,
    _load_genre_similarity_graph,
)
from src.playlist.transition_metrics import TransitionMetricContext


def _require_usable_genre_steering(
    cfg: "PierBridgeConfig", X_genre_dense: Optional[np.ndarray]
) -> None:
    """Fail loudly when a configured genre-steering source cannot act — a configured
    knob that can't act is an error, not a silently dead segment.

    'taxonomy' (the canonical default) steers on the in-artifact X_genre_raw and can
    always act. 'dense' requires the dim64 sidecar embedding (X_genre_dense), which is
    absent when the sidecar vocabulary does not match the artifact; the old code then
    silently produced zero arc targets on every segment ("no usable g_targets").
    """
    if not bool(getattr(cfg, "genre_steering_enabled", False)):
        return
    source = str(getattr(cfg, "genre_steering_source", "taxonomy"))
    if source == "dense" and X_genre_dense is None:
        raise ValueError(
            "genre_steering_source='dense' but the dense genre embedding is unavailable "
            "(X_genre_dense is None — the dim64 sidecar vocabulary does not match the "
            "artifact). Use genre_steering_source='taxonomy' (the default) or rebuild "
            "the dense sidecar via scripts/build_genre_embedding.py."
        )


def apply_pace_gate(cfg: PierBridgeConfig, perceptual_bpm: Optional[np.ndarray]) -> PierBridgeConfig:
    """The config with the pace gate's BPM band resolved (or a loud warning when it cannot act)."""
    # Pace gating is BPM/onset-band based (the rhythm tower axis was removed
    # in SP-B; under muq it had already fallen back to BPM permanently).
    rhythm_matrix: Optional[np.ndarray] = None
    if float(getattr(cfg, "pace_bridge_floor", 0.0)) > 0.0:
        if perceptual_bpm is not None:
            from src.playlist.pier_bridge.pace_gate import bpm_fallback_max_log_distance

            _bpm_cap = float(getattr(cfg, "bpm_bridge_max_log_distance", float("inf")))
            if not np.isfinite(_bpm_cap):
                _bpm_cap = bpm_fallback_max_log_distance(float(cfg.pace_bridge_floor))
                cfg = replace(cfg, bpm_bridge_max_log_distance=_bpm_cap)
            logger.info(
                "Pace bridge gate: perceptual-BPM band (bpm_bridge_max_log_distance=%.2f)",
                float(cfg.bpm_bridge_max_log_distance),
            )
        else:
            logger.warning(
                "Pace bridge gate DISABLED: pace_bridge_floor=%.2f is set but no "
                "perceptual-BPM data is available (a configured knob that can't act).",
                float(cfg.pace_bridge_floor),
            )
    return cfg


def _transition_context(
    bundle: ArtifactBundle,
    cfg: PierBridgeConfig,
    X_full_raw: np.ndarray,
    X_start_raw: Optional[np.ndarray],
    X_mid_raw: Optional[np.ndarray],
    X_end_raw: Optional[np.ndarray],
) -> TransitionMetricContext:
    """The transition metric context, and a log line counting tracks without an intro/outro scan."""
    # Keep the full artifact reference even after recency/blacklist/allowed-set
    # restriction. Beam, repair, final reporting and replacements share this space.
    from src.playlist.transition_metrics import build_transition_metric_context

    transition_metric_context = build_transition_metric_context(
        X_sonic=X_full_raw, X_start=X_start_raw, X_mid=X_mid_raw, X_end=X_end_raw,
        center_transitions=bool(cfg.center_transitions),
        sonic_centering=getattr(bundle, "sonic_centering", None),
        weight_end_start=float(cfg.weight_end_start),
        weight_mid_mid=float(cfg.weight_mid_mid),
        weight_full_full=float(cfg.weight_full_full),
        calib_center=float(cfg.transition_calib_center),
        calib_scale=float(cfg.transition_calib_scale),
        calib_gain=float(cfg.transition_calib_gain),
        endpoint_calib_center=float(cfg.transition_endpoint_calib_center),
        endpoint_calib_scale=float(cfg.transition_endpoint_calib_scale),
    )
    if transition_metric_context.end_scanned is not None and transition_metric_context.start_scanned is not None:
        _unscanned = int((~(transition_metric_context.end_scanned & transition_metric_context.start_scanned)).sum())
        logger.info(
            "Transition scoring: %d/%d tracks have no intro/outro scan; their handoffs use the middle-of-track score",
            _unscanned, int(transition_metric_context.end_scanned.size),
        )
    return transition_metric_context


def _log_transition_saturation(
    cfg: PierBridgeConfig,
    X_full_raw: np.ndarray,
    X_start_raw: Optional[np.ndarray],
    X_end_raw: Optional[np.ndarray],
    X_start_tr_norm: Optional[np.ndarray],
    X_end_tr_norm: Optional[np.ndarray],
) -> None:
    """DEBUG only: sampled raw versus transformed end-to-start similarity."""
    # Instrument transition saturation (sampled); compare raw vs transformed end→start
    if logger.isEnabledFor(logging.DEBUG) and X_end_raw is not None and X_start_raw is not None:
        rng = np.random.default_rng(0)
        n = int(X_full_raw.shape[0])
        sample_n = int(min(5000, n))
        prev = rng.integers(0, n, size=sample_n)
        cand = rng.integers(0, n, size=sample_n)
        end_raw = X_end_raw[prev]
        start_raw = X_start_raw[cand]
        raw_sims = np.sum(end_raw * start_raw, axis=1) / (
            (np.linalg.norm(end_raw, axis=1) * np.linalg.norm(start_raw, axis=1)) + 1e-12
        )
        end_tr = X_end_tr_norm[prev] if X_end_tr_norm is not None else None
        start_tr = X_start_tr_norm[cand] if X_start_tr_norm is not None else None
        if end_tr is not None and start_tr is not None:
            tr_sims = np.sum(end_tr * start_tr, axis=1)
            if cfg.center_transitions:
                tr_sims = (tr_sims + 1.0) / 2.0
            logger.debug(
                "Transition end→start sample: raw[min=%.4f p05=%.4f p50=%.4f p95=%.4f max=%.4f] "
                "transformed[min=%.4f p05=%.4f p50=%.4f p95=%.4f max=%.4f] center_transitions=%s",
                float(np.min(raw_sims)),
                float(np.percentile(raw_sims, 5)),
                float(np.percentile(raw_sims, 50)),
                float(np.percentile(raw_sims, 95)),
                float(np.max(raw_sims)),
                float(np.min(tr_sims)),
                float(np.percentile(tr_sims, 5)),
                float(np.percentile(tr_sims, 50)),
                float(np.percentile(tr_sims, 95)),
                float(np.max(tr_sims)),
                bool(cfg.center_transitions),
            )


def _genre_track_counts(
    X_genre_raw: Optional[np.ndarray], _genre_vocab_list: List[Any]
) -> Optional[dict[str, int]]:
    """Per-genre track counts for the taxonomy waypoint mass filter."""
    genre_track_counts: Optional[dict[str, int]] = None
    if X_genre_raw is not None and _genre_vocab_list:
        genre_track_counts = {
            str(_genre_vocab_list[j]): int((X_genre_raw[:, j] > 0).sum())
            for j in range(len(_genre_vocab_list))
        }
    return genre_track_counts


def _pair_sim_provider(
    cfg: PierBridgeConfig,
    bundle: ArtifactBundle,
    X_genre_raw: Optional[np.ndarray],
    _genre_vocab_list: List[Any],
) -> Any:
    """The tag-level pairwise genre-edge provider under taxonomy steering, else None."""
    # Pairwise genre-edge floor: under taxonomy steering the gate MUST score at
    # tag level (calibration 2026-06-10: the smoothed-vector cosine cannot
    # separate bad edges from good — Sharp Pins->Springsteen 0.693 vs the
    # praised YYY->StVincent 0.677). Without the provider the beam falls back
    # to that cosine, so its absence here is a loud misconfiguration.
    pair_sim_provider = None
    if (
        bool(cfg.genre_steering_enabled)
        and str(getattr(cfg, "genre_steering_source", "taxonomy")) == "taxonomy"
        and float(getattr(cfg, "genre_pair_floor", 0.0)) > 0.0
    ):
        if X_genre_raw is not None and _genre_vocab_list:
            from src.playlist.pier_bridge.taxonomy_steering import (
                build_taxonomy_pair_provider,
                get_taxonomy_steering,
            )
            pair_sim_provider = build_taxonomy_pair_provider(
                get_taxonomy_steering(), X_genre_raw, bundle.genre_vocab
            )
            logger.info(
                "Pairwise genre-edge floor active: floor=%.2f (tag-level taxonomy provider)",
                float(cfg.genre_pair_floor),
            )
        else:
            logger.warning(
                "Pairwise genre-edge floor DEGRADED: genre_pair_floor=%.2f is set but "
                "X_genre_raw/genre_vocab unavailable — the beam will gate on the "
                "smoothed-vector cosine, which does NOT separate bad edges from good",
                float(cfg.genre_pair_floor),
            )
    return pair_sim_provider


def _genre_idf(
    cfg: PierBridgeConfig, X_genre_raw: Optional[np.ndarray], X_genre_norm: Optional[np.ndarray]
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Genre IDF and the IDF-weighted genre matrix (dj_bridging vector mode only)."""
    # Compute IDF for genre vector mode (Phase 2)
    genre_idf: Optional[np.ndarray] = None
    X_genre_norm_idf: Optional[np.ndarray] = None
    if bool(cfg.dj_genre_use_idf) and bool(cfg.dj_bridging_enabled):
        if X_genre_raw is not None:
            logger.info("Computing genre IDF (power=%.2f norm=%s)...",
                        cfg.dj_genre_idf_power, cfg.dj_genre_idf_norm)
            genre_idf = _compute_genre_idf(X_genre_raw, cfg)
            logger.info("  IDF computed: min=%.3f median=%.3f max=%.3f",
                        float(np.min(genre_idf)), float(np.median(genre_idf)), float(np.max(genre_idf)))

            # Create IDF-weighted matrix for S3 pooling and beam search
            if X_genre_norm is not None:
                X_genre_norm_idf = _apply_idf_weighting(X_genre_norm, genre_idf)
        else:
            logger.warning("IDF enabled but X_genre_raw unavailable; using base genre weights")
    return genre_idf, X_genre_norm_idf


def _add_bridging_warnings(
    request: BuildRequest,
    cfg: PierBridgeConfig,
    seeds: ResolvedSeeds,
    X_genre_norm: Optional[np.ndarray],
    warnings: list[dict[str, Any]],
) -> None:
    """Append the dj_bridging notes: seeds without genre data, anchors removed as duplicates."""
    bundle = request.bundle
    seed_track_ids = request.seed_track_ids
    seed_indices = seeds.indices
    num_seeds = seeds.count

    if bool(cfg.dj_bridging_enabled):
        if X_genre_norm is None:
            warnings.append({
                "type": "genre_missing",
                "scope": "global",
                "message": "Genre guidance reduced because metadata is missing; consider adding genres.",
                "anchors_missing": int(num_seeds),
            })
        else:
            seed_vecs = X_genre_norm[seed_indices]
            norms = np.linalg.norm(seed_vecs, axis=1)
            missing_ids = [
                str(bundle.track_ids[idx])
                for idx, nval in zip(seed_indices, norms)
                if float(nval) <= 1e-8
            ]
            if missing_ids:
                warnings.append({
                    "type": "genre_missing",
                    "scope": "anchors",
                    "message": "Genre guidance reduced because metadata is missing; consider adding genres.",
                    "missing_anchor_ids": missing_ids,
                })
        if bool(cfg.dj_anchors_must_include_all) and len(seed_indices) != len(seed_track_ids):
            warnings.append({
                "type": "anchor_deduped",
                "scope": "anchors",
                "message": "Duplicate anchors were removed while must_include_all is set.",
                "requested_count": int(len(seed_track_ids)),
                "resolved_count": int(len(seed_indices)),
            })


def _ladder_graph(
    bundle: ArtifactBundle, cfg: PierBridgeConfig, warnings: list[dict[str, Any]]
) -> Tuple[Optional[dict[str, list[tuple[str, float]]]], Optional[np.ndarray]]:
    """The hand-curated similarity graph and the vocab for the dj_bridging ladder route."""
    genre_graph: Optional[dict[str, list[tuple[str, float]]]] = None
    genre_vocab: Optional[np.ndarray] = None
    if bool(cfg.dj_bridging_enabled):
        route_shape = str(cfg.dj_route_shape or "linear").strip().lower()
        if route_shape == "ladder":
            genre_vocab = getattr(bundle, "genre_vocab", None)
            if genre_vocab is None:
                warnings.append({
                    "type": "genre_ladder_unavailable",
                    "scope": "global",
                    "message": "Genre ladder disabled; missing genre vocab.",
                })
            else:
                # One folder deeper than the builder module: parents[3] is the repo root.
                repo_root = Path(__file__).resolve().parents[3]
                genre_yaml = repo_root / "data" / "genre_similarity.yaml"
                if bool(cfg.dj_ladder_use_smoothed_waypoint_vectors):
                    _ensure_genre_similarity_overrides_loaded(genre_yaml)
                genre_graph = _load_genre_similarity_graph(
                    genre_yaml,
                    min_similarity=float(cfg.dj_ladder_min_similarity),
                )
                if not genre_graph:
                    warnings.append({
                        "type": "genre_ladder_unavailable",
                        "scope": "global",
                        "message": "Genre ladder disabled; similarity graph unavailable.",
                    })
    return genre_graph, genre_vocab


def _arc_graph(
    bundle: ArtifactBundle, cfg: PierBridgeConfig
) -> Optional[dict[str, list[tuple[str, float]]]]:
    """The niche genre graph for genre-arc steering, or None when steering is off."""
    # Genre-arc steering: build the niche genre graph ONCE per run from the dense
    # genre embedding (distinct from the hand-curated YAML graph above). Used to
    # route dense per-segment g_targets when steering is enabled.
    genre_graph_arc: Optional[dict[str, list[tuple[str, float]]]] = None
    if bool(cfg.genre_steering_enabled) and getattr(bundle, "genre_emb", None) is not None and getattr(bundle, "genre_vocab", None) is not None:
        from src.playlist.pier_bridge.genre_graph import build_genre_graph
        genre_graph_arc = build_genre_graph(
            bundle.genre_emb, bundle.genre_vocab,
            k=int(getattr(cfg, "dj_ladder_top_labels", 8) or 8),
            min_cos=float(getattr(cfg, "dj_ladder_min_similarity", 0.35) or 0.35),
            hub_labels={"rock", "indie", "alternative", "pop", "indie rock", "electronic"},
        )
    return genre_graph_arc


def _allowed_indices(request: BuildRequest, seed_indices: List[int]) -> Optional[Set[int]]:
    """``allowed_track_ids_set`` as bundle rows, with the seeds always allowed."""
    bundle = request.bundle
    allowed_track_ids_set = request.allowed_track_ids_set

    # Precompute allowed indices set if caller passed allowed_track_ids_set.
    # (In style-aware runs, the bundle is often already restricted, but this still
    # acts as a hard gate for candidate admission inside pier-bridge.)
    allowed_set_indices: Optional[Set[int]] = None
    if allowed_track_ids_set is not None:
        allowed_set_indices = set()
        for tid in allowed_track_ids_set:
            idx = bundle.track_id_to_index.get(str(tid))
            if idx is not None:
                allowed_set_indices.add(idx)
        # Ensure piers are always allowed
        allowed_set_indices.update(seed_indices)
    return allowed_set_indices


def build_scoring_spaces(
    request: BuildRequest,
    cfg: PierBridgeConfig,
    seeds: ResolvedSeeds,
    warnings: list[dict[str, Any]],
) -> ScoringSpaces:
    """Build the scoring spaces; data-quality notes are appended to ``warnings``."""
    bundle = request.bundle
    X_genre_smoothed = request.X_genre_smoothed
    seed_indices = seeds.indices

    # Get sonic matrices (raw beat3tower space)
    X_full_raw = bundle.X_sonic
    X_start_raw = bundle.X_sonic_start
    X_mid_raw = bundle.X_sonic_mid
    X_end_raw = bundle.X_sonic_end

    transition_metric_context = _transition_context(
        bundle, cfg, X_full_raw, X_start_raw, X_mid_raw, X_end_raw
    )
    X_full_tr_norm = transition_metric_context.X_full
    X_start_tr_norm = transition_metric_context.X_start
    X_mid_tr_norm = transition_metric_context.X_mid
    X_end_tr_norm = transition_metric_context.X_end
    X_full_norm = transition_metric_context.X_sonic_norm
    logger.debug("Pier+Bridge sonic sim space: dim=%d", int(X_full_norm.shape[1]))
    logger.debug(
        "Transition coordinate system: reference=artifact reference_rows=%d candidate_rows=%d centered=%s",
        getattr(getattr(bundle, "sonic_centering", None), "track_count", len(bundle.track_ids)),
        len(bundle.track_ids), bool(cfg.center_transitions),
    )

    _log_transition_saturation(cfg, X_full_raw, X_start_raw, X_end_raw, X_start_tr_norm, X_end_tr_norm)

    # Extract genre matrices from bundle (Phase 2: needed for IDF and vector mode)
    # Prefer parameter if provided, otherwise extract from bundle
    X_genre_raw = getattr(bundle, "X_genre_raw", None)
    X_genre_dense = getattr(bundle, "X_genre_dense", None)
    if X_genre_smoothed is None:
        X_genre_smoothed = getattr(bundle, "X_genre_smoothed", None)

    # No silent no-op: a configured steering source that cannot act must fail loudly.
    _require_usable_genre_steering(cfg, X_genre_dense)

    # Per-genre track counts for taxonomy waypoint mass filter (routing fix)
    _genre_vocab_list = list(np.asarray(bundle.genre_vocab, dtype=object)) if getattr(bundle, "genre_vocab", None) is not None else []
    genre_track_counts = _genre_track_counts(X_genre_raw, _genre_vocab_list)

    pair_sim_provider = _pair_sim_provider(cfg, bundle, X_genre_raw, _genre_vocab_list)

    # Genre similarity for soft edge penalty / tiebreak (cosine on smoothed genre vectors)
    X_genre_use = X_genre_smoothed if X_genre_smoothed is not None else None
    X_genre_norm = None
    if X_genre_use is not None:
        denom_g = np.linalg.norm(X_genre_use, axis=1, keepdims=True) + 1e-12
        X_genre_norm = X_genre_use / denom_g

    transition_metric_context = replace(
        transition_metric_context,
        X_genre_norm=X_genre_norm,
    )

    genre_idf, X_genre_norm_idf = _genre_idf(cfg, X_genre_raw, X_genre_norm)

    _add_bridging_warnings(request, cfg, seeds, X_genre_norm, warnings)

    genre_graph, genre_vocab = _ladder_graph(bundle, cfg, warnings)

    genre_graph_arc = _arc_graph(bundle, cfg)

    allowed_set_indices = _allowed_indices(request, seed_indices)

    return ScoringSpaces(
        X_full_norm=X_full_norm,
        X_full_tr_norm=X_full_tr_norm,
        X_start_tr_norm=X_start_tr_norm,
        X_mid_tr_norm=X_mid_tr_norm,
        X_end_tr_norm=X_end_tr_norm,
        metric_context=transition_metric_context,
        X_genre_raw=X_genre_raw,
        X_genre_smoothed=X_genre_smoothed,
        X_genre_dense=X_genre_dense,
        X_genre_norm=X_genre_norm,
        X_genre_norm_idf=X_genre_norm_idf,
        genre_idf=genre_idf,
        genre_vocab=genre_vocab,
        genre_graph=genre_graph,
        genre_graph_arc=genre_graph_arc,
        genre_track_counts=genre_track_counts,
        pair_sim_provider=pair_sim_provider,
        allowed_set_indices=allowed_set_indices,
    )
