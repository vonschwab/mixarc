"""Stage 1 of the pier-bridge build: which tracks may be used.

Resolves the run's config (transition calibration, corridor width, genre steering
versus dj_bridging), looks the seeds up in the bundle, and builds the track universe:
the deduped candidate pool, the library-wide corridor universe with its relevance
mask, duration hygiene and popularity gate, the per-row identity keys, and the
replacement-memory penalty.  It hands the config, ``ResolvedSeeds`` and a
``TrackUniverse`` to the stages that follow.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Set, Tuple

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_style import seed_genre_relevance_mask
from src.playlist.candidate_pool import (
    _apply_popularity_gate,
    compute_duration_penalty,
    compute_seed_reference_duration_ms,
)
from src.playlist.identity_keys import identity_keys_for_index
from src.playlist.pier_bridge.build_context import (
    BuildRequest,
    ResolvedSeeds,
    TrackUniverse,
    logger,
)
from src.playlist.pier_bridge.config import PierBridgeConfig, resolve_transition_scoring
from src.playlist.pier_bridge.corridor import resolve_corridor_width_percentile
from src.playlist.pier_bridge.eligible_universe import EligibleUniverse, build_eligible_universe
from src.playlist.pier_bridge.seeds import _dedupe_candidate_pool
from src.playlist.replacement_memory import propagate_same_song


def _corridor_genre_relevance_floor(genre_mode: Optional[str]) -> Optional[float]:
    """Corridor relevance-mask genre-similarity floor, keyed by genre_mode.

    Phase 1 provisional mapping (spec docs/superpowers/specs/2026-07-12-
    corridor-first-pooling-design.md section 4; NOT yet Phase-2-calibrated):
      - "off" (or unspecified/unrecognized) -> None: mask disabled, corridor
        universe ungated by genre relevance. Unspecified is treated the same
        as "off" deliberately -- see build_pier_bridge_playlist's genre_mode
        docstring for why the production caller doesn't wire this yet; a
        missing signal must never be guessed into an active gate.
      - "strict"/"narrow" -> 0.30, matching today's
        PierBridgeConfig.pier_bridgeability_genre_floor default (the pier-
        veto's own tight-mode floor) -- same order of strictness, reused
        rather than inventing a new constant.
      - "dynamic"/"discover" -> 0.20, a looser floor for the two modes that
        already admit more genre variation upstream.
    """
    if genre_mode is None:
        return None
    m = str(genre_mode).strip().lower()
    if m in ("strict", "narrow"):
        return 0.30
    if m in ("dynamic", "discover"):
        return 0.20
    return None  # "off" or unrecognized -> mask disabled


def resolve_build_config(
    cfg: Optional[PierBridgeConfig], bundle: ArtifactBundle, sonic_mode: Optional[str]
) -> PierBridgeConfig:
    """The run's config: defaults, transition calibration for the loaded sonic
    variant, the per-mode corridor width, and genre steering superseding dj_bridging."""
    if cfg is None:
        cfg = PierBridgeConfig()
    # Variant-aware transition calibration. The rescale sigmoid's center/scale
    # must track the ACTIVE sonic variant's cosine band or the transition
    # score saturates. Resolve once here, from the variant the artifact
    # actually loaded (bundle.sonic_variant), so every downstream consumer
    # (the transition context, the edge-score wrappers, the beam) reads the
    # correct band. muq is the sole registered variant post-SP-B; unknown/
    # unregistered variants (including the retired mert/tower path) raise —
    # a configured sonic space the transition rescale can't calibrate is a
    # startup error, not a silent fallback.
    # sonic_variant is an Optional bundle field (defensive only — the real
    # ArtifactBundle always carries it).
    cfg = resolve_transition_scoring(cfg, getattr(bundle, "sonic_variant", None))
    logger.info(
        "Transition scoring: weights end-start/mid/full=%.2f/%.2f/%.2f | middle sigmoid center=%.3f "
        "scale=%.3f | end-start sigmoid center=%.3f scale=%.3f",
        float(cfg.weight_end_start), float(cfg.weight_mid_mid), float(cfg.weight_full_full),
        float(cfg.transition_calib_center), float(cfg.transition_calib_scale),
        float(cfg.transition_endpoint_calib_center), float(cfg.transition_endpoint_calib_scale),
    )
    # Per-mode corridor width (spec section 4, pulled forward from Phase 2 by
    # Dylan's 2026-07-18 decision). Resolved ONCE here, before any corridor
    # code below runs, into a concrete float written back onto
    # cfg.corridor_width_percentile -- every corridor call site in this
    # function (the segment-pool closure, the widening ladder, the universe
    # log line) already reads that field unchanged, so this single
    # replace() is the entire seam; see resolve_corridor_width_percentile's
    # docstring for the priority order (explicit override > sonic_mode > the
    # "dynamic" fallback for unspecified/unrecognized modes; "off" -> 0.0).
    cfg = replace(
        cfg,
        corridor_width_percentile=resolve_corridor_width_percentile(
            sonic_mode,
            override=cfg.corridor_width_percentile,
            strict=cfg.corridor_width_percentile_strict,
            narrow=cfg.corridor_width_percentile_narrow,
            dynamic=cfg.corridor_width_percentile_dynamic,
            discover=cfg.corridor_width_percentile_discover,
        ),
    )
    # Genre steering supersedes the older dj_bridging waypoint system. They are two
    # overlapping genre-arc implementations (dense 64-dim arc vote vs. 893-dim waypoint
    # pooling) and were never meant to run together. When steering is on, force
    # dj_bridging off so only the steering path drives genre routing.
    if bool(cfg.genre_steering_enabled) and bool(cfg.dj_bridging_enabled):
        logger.info(
            "genre_steering_enabled=True supersedes dj_bridging_enabled; disabling dj_bridging for this run."
        )
        cfg = replace(cfg, dj_bridging_enabled=False)
    return cfg


def resolve_seeds(request: BuildRequest) -> ResolvedSeeds:
    """Validate the seeds and look them up in the bundle (duplicates removed, order kept)."""
    seed_track_ids = request.seed_track_ids
    total_tracks = request.total_tracks
    bundle = request.bundle

    num_seeds = len(seed_track_ids)
    if num_seeds == 0:
        raise ValueError("At least one seed is required")
    if num_seeds > total_tracks:
        raise ValueError(f"Number of seeds ({num_seeds}) exceeds total_tracks ({total_tracks})")

    # Resolve seed indices
    seed_indices: List[int] = []
    for tid in seed_track_ids:
        idx = bundle.track_id_to_index.get(str(tid))
        if idx is None:
            raise ValueError(f"Seed track not found in bundle: {tid}")
        seed_indices.append(idx)

    # Remove duplicates while preserving order
    seed_indices = list(dict.fromkeys(seed_indices))
    num_seeds = len(seed_indices)
    seed_id_set = {str(bundle.track_ids[i]) for i in seed_indices}

    logger.info("Pier+Bridge: %d seeds, target %d tracks", num_seeds, total_tracks)
    return ResolvedSeeds(indices=seed_indices, id_set=seed_id_set, count=num_seeds)


def _dedupe_universe(request: BuildRequest, seed_indices: List[int]) -> Tuple[List[int], Set[int]]:
    """The candidate pool deduped by artist+title, without the seeds; also the seed set."""
    bundle = request.bundle

    # Deduplicate candidate pool by artist+title
    from src.playlist.live_albums import get_active_registry
    deduped_pool, _ = _dedupe_candidate_pool(
        request.candidate_pool_indices, bundle, albums_by_index=request.albums_by_index,
        live_registry=get_active_registry(),
    )

    # Exclude seed indices from candidate pool
    seed_set = set(seed_indices)
    universe = [idx for idx in deduped_pool if idx not in seed_set]

    logger.info("Pier+Bridge: universe size after dedupe and seed exclusion: %d", len(universe))
    return universe, seed_set


def _relevance_mask(request: BuildRequest, seeds: ResolvedSeeds) -> Optional[np.ndarray]:
    """The genre-mode-keyed relevance mask over library rows, or None when inactive."""
    bundle = request.bundle
    genre_mode = request.genre_mode
    X_genre_smoothed = request.X_genre_smoothed
    seed_indices = seeds.indices

    # Genre-mode-keyed relevance mask (Task 4). Computed once per
    # generation from the run's seed/pier indices -- seed_genre_relevance_mask
    # max-pools their genre profile, same function the pier-veto uses
    # (artist_style.py), just handed the pier set instead of one artist's
    # catalog. `_xg_for_mask` mirrors the fallback applied to
    # X_genre_smoothed later in the build: X_genre_smoothed is resolved from
    # `bundle` here too since that later fallback hasn't executed yet at this
    # point.
    _corridor_genre_floor = _corridor_genre_relevance_floor(genre_mode)
    _xg_for_mask = X_genre_smoothed if X_genre_smoothed is not None else getattr(bundle, "X_genre_smoothed", None)
    corridor_relevance_mask: Optional[np.ndarray] = None
    if _corridor_genre_floor is not None:
        corridor_relevance_mask = seed_genre_relevance_mask(
            _xg_for_mask, seed_indices, _corridor_genre_floor,
        )
        if corridor_relevance_mask is not None:
            logger.info(
                "Corridor relevance mask: %d/%d library rows eligible "
                "(genre_mode=%s floor=%.2f)",
                int(corridor_relevance_mask.sum()), int(corridor_relevance_mask.size),
                str(genre_mode), float(_corridor_genre_floor),
            )
        else:
            logger.warning(
                "Corridor relevance mask inactive (genre_mode=%s floor=%.2f) — %s; "
                "falling back to the ungated full universe.",
                str(genre_mode), float(_corridor_genre_floor),
                "X_genre_smoothed absent" if _xg_for_mask is None
                else "seed set has no genre profile",
            )
    return corridor_relevance_mask


def _duration_reference(
    cfg: PierBridgeConfig, bundle: ArtifactBundle, seed_indices: List[int]
) -> Tuple[Optional[float], float]:
    """The seed-median reference duration and the penalty weight; (None, 0.0) when off."""
    _corridor_duration_reference_ms: Optional[float] = None
    _corridor_duration_penalty_weight = 0.0
    if bool(cfg.duration_penalty_enabled):
        _ref = compute_seed_reference_duration_ms(
            getattr(bundle, "durations_ms", None), seed_indices,
        )
        if _ref and _ref > 0:
            _corridor_duration_reference_ms = float(_ref)
            _corridor_duration_penalty_weight = float(cfg.duration_penalty_weight)
        # else: no durations column / no seed with a known positive
        # duration -- mirrors candidate_pool.py's duration_penalty_active
        # falling back to inert when reference_duration_ms <= 0.
    return _corridor_duration_reference_ms, _corridor_duration_penalty_weight


def _eligible_universe(
    request: BuildRequest,
    cfg: PierBridgeConfig,
    seeds: ResolvedSeeds,
    corridor_relevance_mask: Optional[np.ndarray],
    _corridor_duration_reference_ms: Optional[float],
    _corridor_duration_penalty_weight: float,
) -> EligibleUniverse:
    """The library-wide eligible universe the corridor pools narrow per segment."""
    bundle = request.bundle
    seed_indices = seeds.indices

    # The corridor's eligible universe is intentionally WIDER than the deduped
    # candidate pool minus seeds (`universe`): it bypasses the upstream
    # candidate-pool's sonic/genre-mode gating entirely (that gating never runs
    # for corridor mode in Phase 1). Task 4 wires it back in via the mode-keyed
    # relevance mask (`seed_genre_relevance_mask`, floor from
    # `_corridor_genre_relevance_floor`) -- see docs/superpowers/specs/
    # 2026-07-12-corridor-first-pooling-design.md section 4. Seeds/piers are
    # exempt from the mask by construction (build_eligible_universe never
    # excludes a seed index, mask or no mask).
    #
    # Phase 1 leaves one of build_eligible_universe's hard-exclusion inputs
    # deliberately inert:
    #   - `excluded_track_ids=set()`: recency/blacklist exclusion is already
    #     baked into `bundle` itself by pipeline.core's restrict_bundle() call
    #     BEFORE bundle reaches this function, so re-passing it here would be
    #     redundant, not missing.
    #
    # Task 7 C1 fix: `duration_reference_ms`/`duration_penalty_weight` and
    # `title_hard_exclude_flags` are now wired for real. cfg.duration_*
    # fields (see PierBridgeConfig) are populated by core.py's
    # generate_playlist_ds from cfg.candidate -- the SAME CandidatePoolConfig
    # fields the legacy pool reads -- via `replace(pb_cfg, ...)`, so a
    # generation reads one config source regardless of pooling mode. The
    # reference duration itself is the seed-median of positive seed
    # durations, computed by `compute_seed_reference_duration_ms` (imported
    # from candidate_pool.py, not re-derived, so the math can't drift from
    # legacy's identical computation). `cfg.duration_penalty_enabled=False`
    # (the PierBridgeConfig default, e.g. for a PierBridgeConfig built
    # directly by a test without threading through core.py) keeps
    # `duration_reference_ms=None`/`duration_penalty_weight=0.0` -- the
    # module's documented "off" state -- so the Task 3 dead-knob-trap
    # regression (tests/integration/test_corridor_pooling.py) stays green.
    # `title_hard_exclude_flags` has no separate enabled bool (mirrors
    # legacy: candidate_pool.py applies it unconditionally from
    # cfg.title_hard_exclude_flags) -- an empty frozenset (the default) is
    # itself the off-state.
    corridor_universe = build_eligible_universe(
        bundle=bundle,
        seed_indices=seed_indices,
        excluded_track_ids=set(),
        relevance_mask=corridor_relevance_mask,
        duration_reference_ms=_corridor_duration_reference_ms,
        duration_cutoff_multiplier=float(cfg.duration_cutoff_multiplier),
        duration_penalty_weight=_corridor_duration_penalty_weight,
        # cfg.title_hard_exclude_flags is a tuple (JSON-safe on PierBridgeConfig,
        # see its field comment); build_eligible_universe's frozen interface
        # expects a frozenset -- convert only at this point-of-use.
        title_hard_exclude_flags=frozenset(cfg.title_hard_exclude_flags),
        instrumental_enabled=bool(cfg.instrumental_enabled),
        instrumental_penalty_weight=float(cfg.instrumental_penalty_weight),
        voice_prob=request.voice_prob,
    )
    logger.info(
        "Corridor duration/title hygiene: duration_penalty_enabled=%s "
        "reference_ms=%s weight=%.3f title_hard_exclude_flags=%s "
        "excluded_duration_cutoff=%d excluded_title_hygiene=%d",
        bool(cfg.duration_penalty_enabled),
        f"{_corridor_duration_reference_ms:.0f}" if _corridor_duration_reference_ms else "None",
        _corridor_duration_penalty_weight,
        sorted(cfg.title_hard_exclude_flags),
        int(corridor_universe.stats.get("excluded_duration_cutoff", 0)),
        int(corridor_universe.stats.get("excluded_title_hygiene", 0)),
    )
    return corridor_universe


def _beam_duration_penalty(
    cfg: PierBridgeConfig,
    bundle: ArtifactBundle,
    corridor_universe: EligibleUniverse,
    _corridor_duration_reference_ms: Optional[float],
    _corridor_duration_penalty_weight: float,
) -> Optional[np.ndarray]:
    """Per-bundle-row duration penalty for the beam, or None when the term is off."""
    corridor_duration_penalty_values: Optional[np.ndarray] = None
    # C1 beam rehome: precompute the per-candidate duration penalty over
    # the corridor-eligible indices (a superset of every candidate the
    # beam will see this generation) using the SAME reference/weight just
    # resolved above and the SAME compute_duration_penalty math legacy's
    # pool uses. Stays None (beam term off) when the penalty is disabled
    # or there is no usable seed reference -- mirrors the universe build's
    # own duration_active gate just above.
    if _corridor_duration_reference_ms is not None and _corridor_duration_penalty_weight > 0.0:
        _durations_ms_full = getattr(bundle, "durations_ms", None)
        if _durations_ms_full is not None:
            corridor_duration_penalty_values = np.zeros(len(bundle.track_ids), dtype=np.float64)
            for _idx in corridor_universe.indices:
                _dur = float(_durations_ms_full[int(_idx)])
                if _dur > 0.0 and _dur > _corridor_duration_reference_ms:
                    corridor_duration_penalty_values[int(_idx)] = compute_duration_penalty(
                        _dur, _corridor_duration_reference_ms, _corridor_duration_penalty_weight
                    )
    if corridor_duration_penalty_values is not None:
        logger.info(
            "Corridor beam duration penalty: active (reference_ms=%.0f weight=%.2f)",
            float(_corridor_duration_reference_ms),
            float(_corridor_duration_penalty_weight),
        )
    else:
        if not bool(cfg.duration_penalty_enabled):
            _duration_inactive_reason = "duration_penalty_enabled=False"
        elif _corridor_duration_reference_ms is None:
            _duration_inactive_reason = "no seed track has a known duration"
        elif _corridor_duration_penalty_weight <= 0.0:
            _duration_inactive_reason = "duration_penalty_weight is 0"
        else:
            _duration_inactive_reason = "the artifact has no duration data"
        logger.info("Corridor beam duration penalty: inactive (%s)", _duration_inactive_reason)
    return corridor_duration_penalty_values


def _apply_bangers_gate(
    corridor_universe: EligibleUniverse,
    popularity_ranks: np.ndarray,
    popularity_rank_cutoff: int,
    seed_set: Set[int],
    on_tag_guarantee_indices: Optional[Set[int]],
) -> EligibleUniverse:
    """The corridor universe with the Oops-All-Bangers rank cutoff applied."""
    # Oops, All Bangers (Task 5 reseat, design spec §3: "popularity filter
    # applies to the corridor universe when enabled"). Applied ONCE here,
    # at universe build -- NOT inside eligible_universe.py (its reviewed
    # interface stays frozen this task) -- via the SAME rank-cutoff gate
    # candidate_pool.py's legacy pool uses (_apply_popularity_gate,
    # imported above, not copied). core.py's `_run_pier_bridge` closure
    # plumbs the same (popularity_ranks, popularity_rank_cutoff) pair it
    # already resolves once via `_banger_gate_inputs` for the legacy pool
    # (aligned to the FULL bundle, so it applies unchanged here). No
    # relax-to-fill cascade: unlike the legacy path's `_banger_relaxation_
    # steps` cascade (core.py), the corridor path's only relaxation
    # mechanism is the widening ladder (Task 4) -- core.py's relax-to-fill
    # loop only rebuilds the LEGACY `pool`/`universe` variable, which the
    # corridor branch never reads, so it is inert here by construction,
    # not by an explicit skip. Seeds are exempt (unioned back in), mirroring
    # every other exclusion in this universe (seeds are never dropped from
    # their own generation for failing a popularity check).
    #
    # CRITICAL review fix: on-tag guarantee ids MUST be exempted here too,
    # the same way seeds are. Legacy parity: candidate_pool.py's
    # select_pool_guarantee (:1348-1369) resolves its guarantee universe
    # bypassing _apply_popularity_gate entirely -- the tag guarantee
    # OVERRIDES bangers, not the other way around. Without this exemption,
    # a below-cutoff on-tag track would be dropped from corridor_universe
    # entirely, and _build_corridor_segment_pool's force_include lookup
    # (scoped to avail_idx, itself derived from corridor_universe.indices)
    # can only skip an id that isn't there -- it has no way to know the id
    # was supposed to be force-included. This exemption, run BEFORE that
    # lookup ever executes, is the only correct place to fix this (hence
    # on_tag_guarantee_indices is resolved before this runs).
    _pre_gate_idx = corridor_universe.indices.tolist()
    _kept_list, _pop_excluded_raw = _apply_popularity_gate(
        _pre_gate_idx, np.asarray(popularity_ranks), int(popularity_rank_cutoff)
    )
    _tag_guarantee_exempt = set(int(i) for i in (on_tag_guarantee_indices or ()))
    _kept_set = set(int(i) for i in _kept_list) | seed_set | _tag_guarantee_exempt
    _keep_mask = np.fromiter(
        (int(i) in _kept_set for i in _pre_gate_idx),
        dtype=bool, count=len(_pre_gate_idx),
    )
    _pop_excluded_net = int(len(_pre_gate_idx) - int(_keep_mask.sum()))
    corridor_universe = replace(
        corridor_universe,
        indices=corridor_universe.indices[_keep_mask],
        X_norm=corridor_universe.X_norm[_keep_mask],
        duration_rank_penalty=corridor_universe.duration_rank_penalty[_keep_mask],
        stats={
            **corridor_universe.stats,
            "excluded_popularity_gate": _pop_excluded_net,
            "eligible_count": int(_keep_mask.sum()),
        },
    )
    # excluded_raw = the gate's own verdict (rank outside cutoff),
    # before seed/tag-guarantee exemption is unioned back in;
    # excluded_net = before-after, i.e. what actually left the
    # universe. exempted = the reconciling delta between them (Minor
    # 2 review fix: these two numbers previously diverged whenever a
    # seed or (as of this fix) a guarantee id had an out-of-cutoff
    # rank, with no way to tell from the log alone).
    logger.info(
        "Corridor bangers gate: cutoff=top-%d before=%d after=%d "
        "excluded_raw=%d excluded_net=%d exempted=%d",
        int(popularity_rank_cutoff), len(_pre_gate_idx),
        int(corridor_universe.indices.size), int(_pop_excluded_raw),
        _pop_excluded_net, int(_pop_excluded_raw - _pop_excluded_net),
    )
    return corridor_universe


def _identity_keys(
    bundle: ArtifactBundle, corridor_universe: EligibleUniverse
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Artist and track identity keys aligned to ``corridor_universe.indices``."""
    # Identity-key arrays, precomputed ONCE PER GENERATION, aligned to
    # corridor_universe.indices -- review fix (2026-07-17): legacy
    # (segment_pool_builder.SegmentCandidatePoolBuilder.build) runs ALL
    # structural filters, including the identity-key ones
    # (disallow_seed_artist_in_interiors, disallow_pier_artists_in_interiors,
    # track-key collision), on the full universe BEFORE scoring/capping.
    # The original Task 3 pass ran these post-cap (on build_corridor's
    # already-capped result) purely to avoid the per-segment cost of
    # identity_keys_for_index -- but that reordering is a real correctness
    # bug, not just a perf tradeoff: a segment whose corridor top-K is
    # dominated by used_track_keys collisions could starve even though
    # clean, lower-ranked candidates exist just below the cap (legacy
    # structurally can't hit this, since it filters first). Computing
    # these arrays ONCE here (not per segment) gets both: filter-before-cap
    # correctness AND no repeated identity_keys_for_index cost.
    corridor_artist_keys: List[str] = []
    corridor_track_keys: List[Tuple[str, str]] = []
    for _idx in corridor_universe.indices.tolist():
        try:
            _keys = identity_keys_for_index(bundle, int(_idx))
            corridor_artist_keys.append(_keys.artist_key)
            corridor_track_keys.append(_keys.track_key)
        except Exception:
            corridor_artist_keys.append("")
            corridor_track_keys.append(("", ""))
    return corridor_artist_keys, corridor_track_keys


def _replacement_penalty(
    request: BuildRequest,
    corridor_universe: Optional[EligibleUniverse],
    corridor_track_keys: List[Tuple[str, str]],
    seed_indices: List[int],
) -> Tuple[Optional[np.ndarray], float]:
    """The replacement-memory penalty array and its weight; (None, 0.0) when inactive."""
    bundle = request.bundle
    replacement_lean = request.replacement_lean

    # Replacement memory: other versions of a replaced song (the exact dedupe key
    # computed just above, no extra pass) carry the same lean; seeds/piers never do.
    replacement_penalty: Optional[np.ndarray] = None
    replacement_weight = 0.0
    if replacement_lean is not None and replacement_lean.active:
        replacement_weight = float(replacement_lean.weight)
        replacement_penalty = propagate_same_song(
            replacement_lean,
            universe_indices=corridor_universe.indices.tolist() if corridor_universe is not None else [],
            track_keys=corridor_track_keys,
            key_of=lambda i: identity_keys_for_index(bundle, int(i)).track_key,
            protected=seed_indices,
        )
    return replacement_penalty, replacement_weight


def build_track_universe(
    request: BuildRequest, cfg: PierBridgeConfig, seeds: ResolvedSeeds
) -> TrackUniverse:
    """Build the track universe the segments draw from (see the module docstring)."""
    bundle = request.bundle
    on_tag_guarantee_ids = request.on_tag_guarantee_ids
    tag_steering_relax_bridge_admission = request.tag_steering_relax_bridge_admission
    popularity_rank_cutoff = request.popularity_rank_cutoff
    popularity_ranks = request.popularity_ranks
    seed_indices = seeds.indices

    universe, seed_set = _dedupe_universe(request, seed_indices)

    # Resolve on-tag guarantee ids -> indices once (mirrors allowed_set_indices,
    # resolved with the scoring spaces). Steering-gated: only non-empty when the
    # caller passed
    # on_tag_guarantee_ids (tag steering resolved on-tag authority rows);
    # None/empty means bridge_admission_relaxed below stays False and the
    # segment pool is byte-identical to the pre-Phase-A path. Moved here
    # (review fix, Task 5, CRITICAL): must be resolved BEFORE the corridor
    # branch's bangers popularity gate runs, so that gate can exempt
    # guarantee ids the same way it exempts seeds -- see the bangers-gate
    # comment below for why this ordering is load-bearing, not cosmetic.
    on_tag_guarantee_indices: Optional[Set[int]] = None
    if on_tag_guarantee_ids:
        on_tag_guarantee_indices = set()
        for tid in on_tag_guarantee_ids:
            idx = bundle.track_id_to_index.get(str(tid))
            if idx is not None:
                on_tag_guarantee_indices.add(idx)
    _bridge_admission_relaxed = bool(
        tag_steering_relax_bridge_admission and on_tag_guarantee_indices
    )

    # ── Corridor pooling (Phase 1 Task 3, dev flag) ────────────────────────────
    # cfg.pooling == "corridor" swaps the per-segment pool builders for a
    # library-wide eligible universe (build_eligible_universe) narrowed per
    # segment by a self-calibrating min-sim corridor (build_corridor), instead
    # of `universe` above (deduped_pool minus seeds) + the legacy KNN-union /
    # segment-scored builders. `legacy` (default) is completely untouched --
    # this block only runs when the flag is on.
    #
    # Phase 1 Task 8: corridor pooling is THE sole path -- the "legacy"/
    # "corridor" dev flag (PierBridgeConfig.pooling) and every legacy
    # KNN-union / segment-scored pool builder it used to select between were
    # deleted. `pooling_mode` stays as a local constant (rather than being
    # excised at every call site) so the corridor-only code below reads
    # identically to how it did behind the flag -- every remaining
    # `pooling_mode == "corridor"` check is now always-true by construction.
    pooling_mode = "corridor"
    corridor_universe: Optional[EligibleUniverse] = None
    corridor_genre_dense_universe: Optional[np.ndarray] = None
    corridor_artist_keys: List[str] = []
    corridor_track_keys: List[Tuple[str, str]] = []
    # C1 beam rehome (controller decision, Task 7 follow-up): a precomputed
    # per-candidate duration-penalty array, threaded into the beam.
    corridor_duration_penalty_values: Optional[np.ndarray] = None
    if pooling_mode == "corridor":
        corridor_relevance_mask = _relevance_mask(request, seeds)
        _corridor_duration_reference_ms, _corridor_duration_penalty_weight = _duration_reference(
            cfg, bundle, seed_indices
        )
        corridor_universe = _eligible_universe(
            request, cfg, seeds, corridor_relevance_mask,
            _corridor_duration_reference_ms, _corridor_duration_penalty_weight,
        )
        corridor_duration_penalty_values = _beam_duration_penalty(
            cfg, bundle, corridor_universe,
            _corridor_duration_reference_ms, _corridor_duration_penalty_weight,
        )
        if popularity_rank_cutoff is not None and popularity_ranks is not None:
            corridor_universe = _apply_bangers_gate(
                corridor_universe, popularity_ranks, popularity_rank_cutoff,
                seed_set, on_tag_guarantee_indices,
            )
        _genre_dense_full_for_corridor = getattr(bundle, "X_genre_dense", None)
        if _genre_dense_full_for_corridor is not None:
            corridor_genre_dense_universe = _genre_dense_full_for_corridor[corridor_universe.indices]
        logger.info(
            "Corridor universe: eligible=%d/%d (excluded_total=%d width_percentile=%.2f "
            "relevance_excluded=%d popularity_excluded=%d)",
            int(corridor_universe.stats.get("eligible_count", 0)),
            int(corridor_universe.stats.get("universe_size_total", 0)),
            int(corridor_universe.stats.get("excluded_total", 0)),
            float(cfg.corridor_width_percentile),
            int(corridor_universe.stats.get("excluded_relevance_mask", 0)),
            int(corridor_universe.stats.get("excluded_popularity_gate", 0)),
        )
        corridor_artist_keys, corridor_track_keys = _identity_keys(bundle, corridor_universe)

    replacement_penalty, replacement_weight = _replacement_penalty(
        request, corridor_universe, corridor_track_keys, seed_indices
    )

    return TrackUniverse(
        universe=universe,
        corridor=corridor_universe,
        genre_dense=corridor_genre_dense_universe,
        artist_keys=corridor_artist_keys,
        track_keys=corridor_track_keys,
        duration_penalty_values=corridor_duration_penalty_values,
        duration_reference_ms=_corridor_duration_reference_ms,
        duration_penalty_weight=_corridor_duration_penalty_weight,
        on_tag_guarantee_indices=on_tag_guarantee_indices,
        pooling_mode=pooling_mode,
        replacement_penalty=replacement_penalty,
        replacement_weight=replacement_weight,
    )
