"""
Playlist Generator - Core logic for creating Data Science-powered playlists
"""
from typing import List, Dict, Any, Iterable, Optional, Set, Sequence, Tuple
from collections import Counter
from dataclasses import replace
import random
import logging
import os
import math
import numpy as np
from .string_utils import normalize_artist_key
from src.config_loader import DEFAULT_MIN_TRACK_DURATION_SECONDS, resolve_database_path
from src.features.artifacts import load_artifact_bundle
from src.playlist.ds_pipeline_runner import DsRunResult, generate_playlist_ds as run_ds_pipeline
from src.playlist.artist_style import (
    ArtistStyleConfig,
    allocate_piers_by_tag_affinity,
    build_genre_neighbor_candidate_pool,
    cluster_artist_tracks,
    order_clusters,
    reorder_avoiding_low_support_terminal,
    select_popular_piers,
    _select_k,
    _artist_indices_in_bundle,
)
from src.playlist.artist_identity_resolver import parse_artist_identity_config
from src.playlist.pier_bridge_builder import PierBridgeConfig, resolve_pier_bridge_tuning
from src.playlist.pier_bridge.config import roam_kwargs_from_dict
from src.playlist.config import default_ds_config, get_min_sonic_similarity, resolve_cohesion_mode
from src.playlist.genre_ds_params import resolve_genre_ds_params
from src.playlist.final_metrics import finalize_playlist_report
# Phase 2: Import utilities from refactored module
from src.playlist import utils
# Phase 3: Import filtering from refactored module
from src.playlist import filtering

# Phase 4: Import history_analyzer from refactored module
from src.playlist import history_analyzer

# Phase 9: Import reporter from refactored module
from src.playlist import reporter

# Title artifact detection for audit logging
from src.playlist.title_quality import detect_title_artifacts

logger = logging.getLogger(__name__)


def anchor_ids_for_report(anchor_ids: Optional[Iterable[Any]], fallback_seed: Optional[Any] = None) -> List[str]:
    """Sorted, de-duplicated anchor ids for the report's ``pier_seed_ids``.

    ``fallback_seed`` stands in when there are no anchors (a single-seed run).
    Empty and None entries are dropped.
    """
    ids = {str(a).strip() for a in (anchor_ids or ()) if a is not None and str(a).strip()}
    if not ids and fallback_seed is not None and str(fallback_seed).strip():
        ids = {str(fallback_seed).strip()}
    return sorted(ids)


# DS pipeline config wiring helper (CLI/GUI share this codepath).
def build_ds_overrides(ds_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build the `overrides` dict passed into the DS pipeline from `playlists.ds_pipeline`.

    This centralizes config wiring so CLI and GUI runs resolve pier-bridge tuning
    consistently (including `ds_pipeline.pier_bridge.*`).
    """
    legacy_overrides = ds_cfg.get("overrides") or {}
    overrides: Dict[str, Any] = {
        "scoring": ds_cfg.get("scoring", {}),
        "constraints": ds_cfg.get("constraints", {}),
        "candidate_pool": ds_cfg.get("candidate_pool", {}),
        "pier_bridge": ds_cfg.get("pier_bridge", {}),
        "genre_graph": ds_cfg.get("genre_graph", {}),
        "genre_source": ds_cfg.get("genre_source", "legacy"),
        "embedding": ds_cfg.get("embedding", {}),
        # Replacement memory (soft lean away from tracks the listener replaced by hand).
        # Read straight off the overrides by the pipeline (no PierBridgeConfig field).
        "replacement_memory": ds_cfg.get("replacement_memory", {}),
    }

    # Merge legacy overrides (if any) on top
    for key in ["candidate", "construct"]:
        if key in legacy_overrides:
            overrides[key] = legacy_overrides[key]

    # Back-compat: allow `center_transitions` at top-level ds_pipeline or in constraints.
    center_transitions = bool(ds_cfg.get("center_transitions", False))
    if overrides.get("constraints", {}).get("center_transitions"):
        center_transitions = True
    if center_transitions:
        constraints_updates = {**overrides.get("constraints", {}), "center_transitions": True}
        overrides = {**overrides, "constraints": constraints_updates}

    return overrides


# Phase 2: Delegate to refactored utils module (backward compatibility)
def sanitize_for_logging(text: str) -> str:
    """Sanitize text for Windows console logging by replacing unencodable characters"""
    return utils.sanitize_for_logging(text)


def safe_get_artist(track: Dict[str, Any], lowercase: bool = True) -> str:
    """
    Safely get artist name from a track dictionary with None-safe fallback

    Args:
        track: Track dictionary
        lowercase: Whether to convert to lowercase

    Returns:
        Artist name (empty string if None or missing)
    """
    return utils.safe_get_artist(track, lowercase=lowercase)


def safe_get_artist_key(track: Dict[str, Any]) -> str:
    """Safely get normalized artist key from a track dictionary."""
    return utils.safe_get_artist_key(track)


def _convert_seconds_to_ms(seconds: Optional[int]) -> int:
    """Helper to convert seconds to milliseconds with None safety."""
    return utils.convert_seconds_to_ms(seconds)


def _build_edge_audit_rows(
    edge_scores_list: List[Dict[str, Any]],
    tracks: List[Dict[str, Any]],
    transition_floor: float = 0.20,
    beam_components: Optional[List[Dict[str, Any]]] = None,
    artifact_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build per-edge audit row dicts for emit_selected_edge_audit.

    Zips the enriched edge_scores_list with the track list to populate
    from_artist, from_title, to_artist, to_title, and below_transition_floor.
    When beam_components is provided, merges per-edge component dicts by the
    (from, to) pair of tracks so beam-internal fields (bridge_score,
    trans_score_in_beam, progress_t, progress_jump, local_sonic_raw_cos,
    penalties) are populated instead of rendering as 'n/a' in the audit table.
    An edge the beam never scored (a repair or deletion made it) stays 'n/a'.
    With artifact_path, each row also carries genre_pair_sim: the tag-level
    taxonomy similarity the beam's genre floor acts on, shown next to G.
    """
    if not edge_scores_list or not tracks:
        return []
    pair_sims = reporter.edge_genre_pair_sims(artifact_path, edge_scores_list)
    beam_by_pair = {
        (int(bc["from_idx"]), int(bc["to_idx"])): bc
        for bc in (beam_components or [])
        if isinstance(bc, dict) and bc.get("from_idx") is not None and bc.get("to_idx") is not None
    }
    rows: List[Dict[str, Any]] = []
    for i, edge in enumerate(edge_scores_list):
        if not isinstance(edge, dict):
            continue
        # Tracks[i] is "from" and tracks[i+1] is "to" (edges[0] = tracks[0]->tracks[1])
        from_track = tracks[i] if i < len(tracks) else {}
        to_track = tracks[i + 1] if (i + 1) < len(tracks) else {}
        t_val = edge.get("T")
        below_floor = (
            isinstance(t_val, (int, float)) and t_val == t_val and t_val < float(transition_floor)
        )
        # Merge the beam-captured component dict for this pair of tracks (if the beam scored it)
        beam_comp: Dict[str, Any] = {}
        if edge.get("prev_idx") is not None and edge.get("cur_idx") is not None:
            beam_comp = beam_by_pair.get((int(edge["prev_idx"]), int(edge["cur_idx"])), {})
        to_title = str(to_track.get("title") or "?")
        row = {
            "from_idx": edge.get("prev_idx"),
            "to_idx": edge.get("cur_idx"),
            "from_artist": str(from_track.get("artist") or "?"),
            "from_title": str(from_track.get("title") or "?"),
            "to_artist": str(to_track.get("artist") or "?"),
            "to_title": to_title,
            "T": t_val,
            "T_centered_cos": edge.get("T_centered_cos"),
            "S": edge.get("S"),
            "G": edge.get("G"),
            "genre_pair_sim": pair_sims.get((edge.get("prev_idx"), edge.get("cur_idx"))),
            # Beam-captured fields: prefer beam_comp values, fall back to edge dict
            "bridge_score": beam_comp.get("bridge_score") if beam_comp else edge.get("bridge_score"),
            "trans_score_in_beam": beam_comp.get("trans_score_in_beam") if beam_comp else edge.get("trans_score_in_beam"),
            "progress_t": beam_comp.get("progress_t") if beam_comp else edge.get("progress_t"),
            "progress_jump": beam_comp.get("progress_jump") if beam_comp else edge.get("progress_jump"),
            "local_sonic_raw_cos": beam_comp.get("local_sonic_raw_cos") if beam_comp else edge.get("local_sonic_raw_cos"),
            "local_sonic_penalty_applied": beam_comp.get("local_sonic_penalty_applied") if beam_comp else edge.get("local_sonic_penalty_applied"),
            "genre_penalty_applied": beam_comp.get("genre_penalty_applied") if beam_comp else edge.get("genre_penalty_applied"),
            "below_transition_floor": below_floor,
            "to_title_flags": detect_title_artifacts(to_title),
            "bpm_a": edge.get("bpm_a"),
            "bpm_b": edge.get("bpm_b"),
            "bpm_log_dist": edge.get("bpm_log_dist"),
        }
        rows.append(row)
    return rows


def _resolve_popularity_rank_cutoff(popularity_mode: str, bangers_cfg: dict) -> Optional[int]:
    """Oops, All Bangers admission-gate cutoff. off -> None (gate disabled);
    on -> rank_cutoff_on (default 50); oops -> rank_cutoff_oops (default 10)."""
    m = str(popularity_mode or "off").lower()
    if m == "on":
        return int((bangers_cfg or {}).get("rank_cutoff_on", 50))
    if m == "oops":
        return int((bangers_cfg or {}).get("rank_cutoff_oops", 10))
    return None


def _resolve_popular_seeds_mode(popular_seeds_mode: str, popularity_mode: str) -> str:
    """Popular-seed pier mode: off / on / fire. OOPS (the all-bangers bridge gate) forces
    'fire' so the piers are unambiguous hits too. Artist-mode-only by construction (this is
    called on the artist-mode entry point; seed mode never reaches here)."""
    if str(popularity_mode or "off").lower() == "oops":
        return "fire"
    m = str(popular_seeds_mode or "off").lower()
    return m if m in {"off", "on", "fire"} else "off"


def _cap_order(
    medoids: List[int],
    X_norm: np.ndarray,
    target: int,
    support_by_index: Optional[Dict[int, float]] = None,
) -> List[int]:
    """Sequence medoids in sonic space and cap to target_pier_count (avoids ceiling
    overshoot, e.g. 5 clusters x ceil(6/5)=2 per cluster = 10 when we want 6).

    ``support_by_index``, when given (i.e. ``pier_support_terminal_avoidance``
    is on), applies the Task 3 arc-aware ordering tie-break AFTER capping — the
    terminal seats are defined by the FINAL (capped) pier sequence, not the
    pre-cap candidate set."""
    ordered = order_clusters(medoids, X_norm)
    if len(ordered) > target:
        logger.info(
            "Capping medoids from %d to target_pier_count=%d", len(ordered), target,
        )
        ordered = ordered[:target]
    if support_by_index is not None:
        ordered, changed = reorder_avoiding_low_support_terminal(ordered, support_by_index, X_norm)
        if changed:
            logger.info(
                "Arc-aware ordering: moved the lowest-support pier off the terminal seat "
                "(support=%.3f) via an alternate sonic-order start",
                min(support_by_index.get(i, 1.0) for i in ordered),
            )
    return ordered


def _build_artist_pier_config(
    *,
    pb_tuning: Dict[str, Any],
    ds_defaults: Any,
    ds_cfg: Dict[str, Any],
    weight_bridge: float,
    weight_transition: float,
    genre_tiebreak_weight: float,
    bridge_floor: float,
    popularity_penalty_strength: float = 0.0,
    popularity_rank_cutoff: Optional[int] = None,
) -> PierBridgeConfig:
    """Build the artist-style PierBridgeConfig from resolved pier-bridge tuning.

    Single construction site for both artist-style entry points (popular-seeds and the
    plain artist path). The artist path supplies a *pre-built* PierBridgeConfig, which
    short-circuits ``apply_pier_bridge_overrides``' own construction — so EVERY mode-tuned
    field the beam reads must be threaded from ``pb_tuning`` here, or it silently falls to
    a ``PierBridgeConfig`` dataclass default. That is the bug this helper exists to prevent:
    before 2026-07-02 the two hand-built constructors omitted nine fields, so every artist
    playlist ran the beam/pool at HALF config width and with the two genre guardrails off
    (see docs/CLEANUP_LIST.md). Only the genuinely artist-specific overrides (bridge_floor,
    bridge/transition weights, genre tiebreak, popularity) are explicit args; everything
    else comes from ``pb_tuning`` verbatim.
    """
    pier = ds_cfg.get("pier_bridge") or {}
    return PierBridgeConfig(
        transition_floor=float(ds_defaults.construct.transition_floor),
        bridge_floor=float(bridge_floor),
        center_transitions=bool(ds_defaults.construct.center_transitions),
        weight_bridge=float(weight_bridge),
        weight_transition=float(weight_transition),
        genre_tiebreak_weight=float(genre_tiebreak_weight),
        genre_penalty_threshold=float(pb_tuning["genre_penalty_threshold"]),
        genre_penalty_strength=float(pb_tuning["genre_penalty_strength"]),
        popularity_penalty_strength=float(popularity_penalty_strength),
        popularity_rank_cutoff=popularity_rank_cutoff,
        genre_steering_enabled=bool(pb_tuning.get("genre_steering_enabled", False)),
        genre_steering_source=str(pb_tuning.get("genre_steering_source", "taxonomy")),
        weight_genre=float(pb_tuning.get("weight_genre", 0.0)),
        genre_arc_floor=float(pb_tuning.get("genre_arc_floor", 0.0)),
        genre_arc_floor_percentile=float(pb_tuning.get("genre_arc_floor_percentile", 0.0)),
        genre_admission_percentile=float(pb_tuning.get("genre_admission_percentile", 0.0)),
        # The nine fields below were silently dropping to PierBridgeConfig dataclass
        # defaults before 2026-07-02 (beam/pool at HALF config width + genre guardrails
        # off). They MUST be threaded from tuning here — adding a beam/genre knob to
        # config without adding it here re-introduces the same silent-drop bug.
        segment_pool_genre_weight=float(pb_tuning.get("segment_pool_genre_weight", 0.0)),
        genre_pair_floor=float(pb_tuning.get("genre_pair_floor", 0.0)),
        genre_pair_penalty=float(pb_tuning.get("genre_pair_penalty", 0.5)),
        initial_beam_width=int(pb_tuning.get("initial_beam_width", 20)),
        max_beam_width=int(pb_tuning.get("max_beam_width", 100)),
        initial_neighbors_m=int(pb_tuning.get("initial_neighbors_m", 100)),
        max_neighbors_m=int(pb_tuning.get("max_neighbors_m", 400)),
        initial_bridge_helpers=int(pb_tuning.get("initial_bridge_helpers", 50)),
        max_bridge_helpers=int(pb_tuning.get("max_bridge_helpers", 200)),
        variable_bridge_length=bool(pier.get("variable_bridge_length", False)),
        variable_bridge_flex=int(pier.get("variable_bridge_flex", 2)),
        variable_bridge_min_edge=float(pier.get("variable_bridge_min_edge", 0.30)),
        variable_bridge_epsilon=float(pier.get("variable_bridge_epsilon", 0.02)),
        variable_bridge_max_flex_segments=int(pier.get("variable_bridge_max_flex_segments", 3)),
        variable_bridge_stop_on_no_path=bool(
            pier.get("variable_bridge_stop_on_no_path", True)
        ),
    )


class PlaylistGenerator:
    """Generates playlists based on listening history and similarity"""

    radio_excluded_track_ids: frozenset[str] = frozenset()

    def __init__(
        self,
        library_client=None,
        config=None,
        lastfm_client=None,
        track_matcher=None,
        metadata_client=None,
        config_path: Optional[str] = None,
    ):
        if config_path is not None:
            from src.config_loader import Config
            from src.local_library_client import LocalLibraryClient

            config = config or Config(config_path)
            library_client = library_client or LocalLibraryClient(
                db_path=resolve_database_path(config)
            )
        if library_client is None or config is None:
            raise TypeError("PlaylistGenerator requires library_client and config, or config_path")

        self.library = library_client
        self.config = config
        self.lastfm = lastfm_client
        self.matcher = track_matcher
        self.metadata = metadata_client  # Metadata database for genre lookups
        self.pipeline_override: Optional[str] = None
        self._logged_ds_artifact_warning = False
        self._last_ds_report: Optional[Dict[str, Any]] = None
        self.genre_similarity_cache = {}  # Legacy cache placeholder
        self._warn_if_ds_artifact_missing()
        # Runtime flags (CLI/GUI) for optional run audits. Default OFF;
        # config.yaml keys can still enable these without flags.
        self._audit_run_enabled: bool = False
        self._audit_run_dir: Optional[str] = None

    def _ensure_metadata_client(self):
        if self.metadata is None:
            try:
                db_path = resolve_database_path(self.config)
                from src.metadata_client import MetadataClient

                self.metadata = MetadataClient(db_path)
            except Exception as exc:
                logger.warning("Metadata DB unavailable (%s)", exc)
                return None
        return self.metadata

    def _radio_eligible_tracks(self, tracks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.radio_excluded_track_ids:
            return tracks
        return [track for track in tracks if str(track.get("rating_key") or track.get("track_id"))
                not in self.radio_excluded_track_ids]

    def _radio_eligible_anchor_bundle(self, artifact_path):
        bundle = load_artifact_bundle(artifact_path)
        if not self.radio_excluded_track_ids:
            return bundle
        from src.playlist.pipeline.bundle_restrict import _slice_bundle

        keep = [i for i, key in enumerate(bundle.track_ids) if str(key) not in self.radio_excluded_track_ids]
        return _slice_bundle(bundle, keep) if len(keep) != len(bundle.track_ids) else bundle

    def _assert_radio_seeds(self, seed_ids) -> None:
        if self.radio_excluded_track_ids and self.radio_excluded_track_ids.intersection(str(key) for key in seed_ids):
            raise ValueError(
                "A seed track is excluded by this Radio channel's programming history: it has already aired "
                "within the channel's track cooldown, or its artist is still in the channel's artist rotation. "
                "Choose a different seed, or allow explicit seed overrides for the channel."
            )

    def _get_blacklisted_track_ids(self) -> Set[str]:
        """Fetch blacklisted track ids from the metadata database."""
        metadata = self._ensure_metadata_client()
        if metadata is None:
            return set()
        try:
            return set(metadata.fetch_blacklisted_track_ids())
        except Exception as exc:
            logger.warning("Failed to fetch blacklist ids (%s)", exc)
            return set()

    def _build_duration_exclusions_for_ds(
        self,
        *,
        seed_track_ids: Sequence[str],
        allowed_track_ids: Optional[List[str]],
        ds_cfg: Dict[str, Any],
    ) -> Set[str]:
        metadata = self._ensure_metadata_client()
        if metadata is None:
            return set()

        min_seconds = self.config.get(
            "playlists", "min_track_duration_seconds", default=DEFAULT_MIN_TRACK_DURATION_SECONDS
        )
        min_ms = int(min_seconds * 1000)
        max_ms = 0
        cutoff_multiplier = float(
            (ds_cfg.get("candidate_pool") or {}).get("duration_cutoff_multiplier", 2.5)
        )

        seed_durations: List[int] = []
        if seed_track_ids:
            seed_duration_map = metadata.fetch_track_durations([str(t) for t in seed_track_ids])
            for tid in seed_track_ids:
                dur = int(seed_duration_map.get(str(tid), 0))
                if dur > 0:
                    seed_durations.append(dur)

        seed_median_ms = 0
        if seed_durations:
            seed_durations.sort()
            mid = len(seed_durations) // 2
            if len(seed_durations) % 2 == 1:
                seed_median_ms = seed_durations[mid]
            else:
                seed_median_ms = int((seed_durations[mid - 1] + seed_durations[mid]) / 2)

        cutoff_ms = int(seed_median_ms * cutoff_multiplier) if seed_median_ms else 0

        excluded: Set[str] = set()
        if allowed_track_ids:
            allowed_set = {str(t) for t in allowed_track_ids}
            duration_map = metadata.fetch_track_durations(list(allowed_set))
            for tid in allowed_set:
                duration_ms = int(duration_map.get(tid, 0))
                if duration_ms <= 0:
                    excluded.add(tid)
                    continue
                if min_ms > 0 and duration_ms < min_ms:
                    excluded.add(tid)
                    continue
                if cutoff_ms > 0 and duration_ms > cutoff_ms:
                    excluded.add(tid)
        else:
            excluded = metadata.fetch_track_ids_by_duration_limits(
                min_ms=min_ms,
                max_ms=max_ms,
                cutoff_ms=cutoff_ms,
            )

        if excluded:
            logger.info(
                "Duration exclusions (pre-order): excluded=%d min_ms=%s cutoff_ms=%s seed_median_ms=%s",
                len(excluded),
                min_ms if min_ms > 0 else "n/a",
                cutoff_ms if cutoff_ms > 0 else "n/a",
                seed_median_ms if seed_median_ms > 0 else "n/a",
            )
        return excluded

    def _title_exclusion_settings(self) -> tuple[bool, tuple[str, ...]]:
        ds_cfg = self.config.get("playlists", "ds_pipeline", default={}) or {}
        candidate_cfg = ds_cfg.get("candidate_pool", {}) if isinstance(ds_cfg, dict) else {}
        enabled = bool(candidate_cfg.get("title_exclusion_enabled", False))
        raw_words = candidate_cfg.get("title_exclusion_words", ()) or ()
        if isinstance(raw_words, str):
            words = (raw_words,)
        else:
            words = tuple(str(word) for word in raw_words)
        return enabled, words

    def _invariant_result_fields(self) -> Dict[str, Any]:
        """Hard-invariant breach fields for a playlist result dict.

        Attached to EVERY mode's result, not just genre mode: the post-order
        validator runs on every generation, and a breach is a breach regardless of
        how the playlist was requested. Genre mode is merely where it surfaces most
        — artist mode disallows the seed artist in bridge interiors, so its segment
        pools cannot collapse onto a single artist the same way (spec
        2026-07-25-genre-mode-pass1-invariants.md §2).

        ``degraded`` means the playlist is still usable but broke a stated guarantee
        or had to score transitions with a weaker signal than usual (see
        ``reporter.endpoint_scoring_warning``); it never withholds the result.
        """
        warnings = list(getattr(self, "_last_invariant_warnings", []) or [])
        # A transition-scoring fallback is surfaced on the same channel: the
        # playlist is usable but its ordering used a weaker signal than usual.
        _playlist_stats = ((getattr(self, "_last_ds_report", None) or {}).get("playlist_stats") or {}).get("playlist") or {}
        endpoint_warning = reporter.endpoint_scoring_warning(_playlist_stats.get("endpoint_scoring"))
        if endpoint_warning:
            warnings.append(endpoint_warning)
        return {"warnings": warnings, "degraded": bool(warnings)}

    def _filter_title_excluded_tracks(
        self,
        tracks: List[Dict[str, Any]],
        *,
        context: str,
    ) -> List[Dict[str, Any]]:
        enabled, words = self._title_exclusion_settings()
        if not enabled or not words:
            return list(tracks)
        filtered = filtering.filter_by_title_exclusions(
            tracks=list(tracks),
            exclusion_words=words,
        )
        removed = len(tracks) - len(filtered)
        if removed:
            logger.info(
                "Title exclusions: context=%s before=%d after=%d excluded=%d",
                context,
                len(tracks),
                len(filtered),
                removed,
            )
        return filtered

    def _filter_title_excluded_bundle_indices(
        self,
        bundle: Any,
        indices: List[int],
        *,
        context: str,
    ) -> List[int]:
        enabled, words = self._title_exclusion_settings()
        if not enabled or not words or getattr(bundle, "track_titles", None) is None:
            return list(indices)
        filtered = [
            int(idx) for idx in indices
            if not filtering.is_title_excluded(bundle.track_titles[int(idx)], words)
        ]
        removed = len(indices) - len(filtered)
        if removed:
            logger.info(
                "Title exclusions: context=%s before=%d after=%d excluded=%d",
                context,
                len(indices),
                len(filtered),
                removed,
            )
        return filtered

    def _apply_blacklist_to_ids(
        self,
        *,
        allowed_track_ids: Optional[List[str]],
        excluded_track_ids: Optional[Set[str]],
        blacklist_ids: Set[str],
        context: str,
    ) -> tuple[Optional[List[str]], Set[str], int]:
        """Apply blacklist to allowed/excluded sets and return updated values."""
        if not blacklist_ids:
            return allowed_track_ids, excluded_track_ids or set(), 0
        removed_from_allowed = 0
        if allowed_track_ids:
            before = len(allowed_track_ids)
            allowed_track_ids = [
                tid for tid in allowed_track_ids if str(tid) not in blacklist_ids
            ]
            removed_from_allowed = before - len(allowed_track_ids)
        updated_excluded = set(excluded_track_ids or set())
        updated_excluded.update(blacklist_ids)
        excluded_from_pool = removed_from_allowed if allowed_track_ids is not None else len(blacklist_ids)
        logger.info(
            "Blacklist exclusions: context=%s blacklisted_total=%d excluded_from_pool=%d",
            context,
            len(blacklist_ids),
            excluded_from_pool,
        )
        return allowed_track_ids, updated_excluded, removed_from_allowed

    def _get_pipeline_choice(self, pipeline_override: Optional[str] = None) -> str:
        return "ds"

    def _warn_if_ds_artifact_missing(self) -> None:
        """Log once if DS pipeline is configured but artifacts are missing or unreadable."""
        if self._logged_ds_artifact_warning:
            return
        ds_cfg = self.config.get('playlists', 'ds_pipeline', default={}) or {}
        artifact_path = ds_cfg.get('artifact_path')
        if not artifact_path:
            return
        from pathlib import Path
        try:
            path = Path(artifact_path)
            if not path.exists():
                logger.error("DS pipeline enabled but artifact missing at %s; DS runs will fail until provided.", artifact_path)
                self._logged_ds_artifact_warning = True
                return
            # Lightweight readability check
            try:
                load_artifact_bundle(path)
            except Exception as exc:  # pragma: no cover - defensive
                logger.error("DS pipeline artifact unreadable (%s); DS runs will fail until fixed.", exc)
            self._logged_ds_artifact_warning = True
        except Exception:
            # Avoid breaking init; warn once
            logger.error("DS pipeline artifact check failed; DS runs will fail until fixed.")
            self._logged_ds_artifact_warning = True

    def _compute_edge_scores_from_artifact(
        self,
        tracks: List[Dict[str, Any]],
        artifact_path: Optional[str],
        transition_floor: Optional[float] = None,
        transition_gamma: Optional[float] = None,
        embedding_random_seed: Optional[int] = None,
        center_transitions: bool = False,
        verbose: bool = False,
        transition_weights: Optional[tuple[float, float, float]] = None,
        transition_endpoint_calib: Optional[Sequence[Optional[float]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Compute per-edge scores (T/S/G) for the final playlist order using artifact matrices.
        """
        # Phase 9: Delegate to reporter module
        return reporter.compute_edge_scores_from_artifact(
            tracks=tracks,
            artifact_path=artifact_path,
            transition_floor=transition_floor,
            transition_gamma=transition_gamma,
            embedding_random_seed=embedding_random_seed,
            center_transitions=center_transitions,
            verbose=verbose,
            last_ds_report=getattr(self, "_last_ds_report", None),
            transition_weights=transition_weights,
            transition_endpoint_calib=transition_endpoint_calib,
        )

    def _seed_lock_label(self, key: str) -> str:
        try:
            track = self.library.get_track_by_key(key)
        except Exception:
            track = None
        return f"{track.get('artist')} - {track.get('title')}" if track else key

    def _translate_seed_locks(
        self,
        seed_locks: Dict[str, int],
        id_map: Dict[str, str],
        resolved_ids: Optional[List[str]],
        *,
        requested_seed_count: int,
    ) -> Tuple[Optional[Dict[str, int]], List[str]]:
        """Re-key seed locks from library ids to the bundle ids the pipeline sees.

        A lock whose seed did not survive resolution (no match in the analyzed
        library, blacklisted) is dropped with a WARNING and a notice that rides
        out in the playlist's warnings. The builder validates positions.
        """
        resolved = {str(r) for r in (resolved_ids or [])}
        if len(resolved) < 2 and requested_seed_count <= 1:
            return None, []  # a single seed has nothing to order
        out: Dict[str, int] = {}
        notices: List[str] = []
        for key, pos in seed_locks.items():
            bundle_id = id_map.get(str(key)) or (str(key) if str(key) in resolved else None)
            if bundle_id is None or bundle_id not in resolved:
                notices.append(
                    f"Seed lock ignored: {self._seed_lock_label(str(key))} was not used as a seed (it could not "
                    "be matched in the analyzed library or is blacklisted)."
                )
                continue
            if bundle_id in out:
                notices.append(
                    f"Seed lock ignored: {self._seed_lock_label(str(key))} resolves to "
                    "the same track as an earlier lock, which was kept."
                )
                continue
            out[bundle_id] = pos
        for notice in notices:
            logger.warning("Seed locks: %s", notice)
        return (out or None), notices

    def _maybe_generate_ds_playlist(
        self,
        seed_track_id: Optional[str],
        target_length: int,
        pipeline_override: Optional[str] = None,
        mode_override: Optional[str] = None,
        seed_artist: Optional[str] = None,
        allowed_track_ids: Optional[List[str]] = None,
        excluded_track_ids: Optional[Set[str]] = None,
        anchor_seed_ids: Optional[List[str]] = None,
        anchor_seed_tracks: Optional[List[Dict[str, Any]]] = None,
        pier_bridge_config=None,
        internal_connector_ids: Optional[List[str]] = None,
        internal_connector_max_per_segment: int = 0,
        internal_connector_priority: bool = True,
        artist_style_enabled: bool = False,
        artist_playlist: bool = False,
        pool_source: Optional[str] = None,
        dry_run: bool = False,
        audit_context_extra: Optional[Dict[str, Any]] = None,
        pace_mode: Optional[str] = None,
        tag_anchor_track_ids: Optional[Set[str]] = None,
        seed_artist_keys_override: Optional[Sequence[str]] = None,
        multi_artist_group_count: int = 1,
        seed_locks: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run DS pipeline and return ordered track dicts; raise on failure.

        ``seed_locks`` ({library seed id: position in the final seed order}) is
        seeds-mode only; ids are translated to the bundle ids the pipeline sees.
        """
        if not seed_track_id:
            raise ValueError("DS pipeline requires a seed track id; none provided.")
        self._assert_radio_seeds([seed_track_id, *(anchor_seed_ids or [])])

        ds_cfg = self.config.get('playlists', 'ds_pipeline', default={}) or {}
        artifact_path = ds_cfg.get('artifact_path')
        if not artifact_path:
            raise ValueError("DS pipeline artifact_path is not configured.")
        mode = mode_override or ds_cfg.get('mode', 'dynamic')
        random_seed = ds_cfg.get('random_seed', 0)
        enable_logging = ds_cfg.get('enable_logging', False)

        overrides = build_ds_overrides(ds_cfg)
        overrides.setdefault("library", {})["database_path"] = resolve_database_path(self.config)
        # Runtime flags (CLI/GUI) can enable optional behaviors without editing config.yaml.
        # These merge on top of config-driven `playlists.ds_pipeline.pier_bridge.*`.
        pb_overrides = overrides.get("pier_bridge")
        if not isinstance(pb_overrides, dict):
            pb_overrides = {}
        if getattr(self, "_audit_run_enabled", False):
            ar = pb_overrides.get("audit_run")
            if not isinstance(ar, dict):
                ar = {}
            ar["enabled"] = True
            if getattr(self, "_audit_run_dir", None):
                ar["out_dir"] = str(getattr(self, "_audit_run_dir"))
            pb_overrides["audit_run"] = ar
        overrides["pier_bridge"] = pb_overrides

        seed_to_use = str(seed_track_id)
        anchor_seed_ids_resolved: Optional[List[str]] = None
        _lock_id_map: Dict[str, str] = {}
        try:
            bundle = load_artifact_bundle(artifact_path)
            if seed_track_id not in bundle.track_id_to_index and seed_artist:
                artist_norm = normalize_artist_key(seed_artist)
                # try track_artists match
                if bundle.track_artists is not None:
                    for idx, artist in enumerate(bundle.track_artists):
                        if (normalize_artist_key(str(artist)) == artist_norm
                                and str(bundle.track_ids[idx]) not in self.radio_excluded_track_ids):
                            seed_to_use = str(bundle.track_ids[idx])
                            logger.info(
                                "DS pipeline seed not found; falling back to artist match %s -> %s",
                                seed_track_id,
                                seed_to_use,
                            )
                            break

            # Resolve anchor seed tracks to bundle track_ids by matching title+artist
            # anchor_seed_ids are Plex rating_keys which don't match bundle track_ids (MD5 hashes)
            if anchor_seed_tracks and len(anchor_seed_tracks) > 1 and bundle.track_artists is not None and bundle.track_titles is not None:

                anchor_seed_ids_resolved = []
                for seed_track in anchor_seed_tracks:
                    seed_title = str(seed_track.get('title', '')).strip().lower()
                    seed_artist_name = normalize_artist_key(str(seed_track.get('artist', '')))
                    seed_album = str(seed_track.get('album', '')).strip()
                    # Check both track_id and rating_key for MD5 hash
                    seed_track_id_hash = str(seed_track.get('track_id') or seed_track.get('rating_key') or '')

                    if not seed_title or not seed_artist_name:
                        continue

                    # Find ALL matching tracks in bundle (may be multiple versions)
                    candidate_indices = []
                    for idx in range(len(bundle.track_artists)):
                        bundle_artist = normalize_artist_key(str(bundle.track_artists[idx]))
                        bundle_title = str(bundle.track_titles[idx]).strip().lower()
                        if bundle_artist == seed_artist_name and bundle_title == seed_title:
                            candidate_indices.append(idx)

                    if not candidate_indices:
                        continue

                    # If multiple matches, try to match by track_id (MD5) first
                    matched_idx = None
                    if len(candidate_indices) > 1 and seed_track_id_hash:
                        for idx in candidate_indices:
                            if str(bundle.track_ids[idx]) == seed_track_id_hash:
                                matched_idx = idx
                                logger.debug(
                                    "Matched seed '%s - %s' by exact track_id",
                                    seed_artist_name, seed_title
                                )
                                break

                    # If no exact track_id match and we have multiple candidates, use album-based disambiguation
                    if matched_idx is None and len(candidate_indices) > 1:
                        # Get album info for each candidate from library
                        candidate_albums = []
                        for idx in candidate_indices:
                            candidate_track_id = str(bundle.track_ids[idx])
                            candidate_track = self.library.get_track_by_key(candidate_track_id)
                            candidate_album = str(candidate_track.get('album', '')) if candidate_track else ''
                            candidate_albums.append((idx, candidate_album))

                        if seed_album:
                            # Check if seed album has version keywords
                            album_lower = seed_album.lower()
                            version_keywords = ['instrumental', 'live', 'acoustic', 'remix', 'demo', 'remaster']
                            seed_has_version = any(kw in album_lower for kw in version_keywords)

                            if seed_has_version:
                                # Seed wants a specific version - prefer exact album match or matching version keyword
                                for idx, candidate_album in candidate_albums:
                                    if candidate_album.lower() == album_lower:
                                        matched_idx = idx
                                        logger.debug(
                                            "Matched seed '%s - %s' (album=%s) by exact album match",
                                            seed_artist_name, seed_title, seed_album
                                        )
                                        break
                                # If no exact match, look for matching version keyword
                                if matched_idx is None:
                                    for kw in version_keywords:
                                        if kw in album_lower:
                                            for idx, candidate_album in candidate_albums:
                                                if kw in candidate_album.lower():
                                                    matched_idx = idx
                                                    logger.debug(
                                                        "Matched seed '%s - %s' (album=%s) by version keyword '%s'",
                                                        seed_artist_name, seed_title, seed_album, kw
                                                    )
                                                    break
                                            if matched_idx is not None:
                                                break
                            else:
                                # Seed wants standard/album version - avoid tracks with version keywords in album
                                # Prefer candidates WITHOUT version keywords in their album names
                                best_idx = None
                                for idx, candidate_album in candidate_albums:
                                    candidate_album_lower = candidate_album.lower()
                                    has_version_in_album = any(kw in candidate_album_lower for kw in version_keywords)
                                    if not has_version_in_album:
                                        best_idx = idx
                                        break
                                if best_idx is not None:
                                    matched_idx = best_idx
                                    logger.debug(
                                        "Matched seed '%s - %s' (album=%s) by preferring non-version album",
                                        seed_artist_name, seed_title, seed_album
                                    )

                    # Use first match if only one candidate or no disambiguation worked
                    if matched_idx is None:
                        matched_idx = candidate_indices[0]

                    anchor_seed_ids_resolved.append(str(bundle.track_ids[matched_idx]))
                    if seed_track_id_hash:
                        _lock_id_map[seed_track_id_hash] = str(bundle.track_ids[matched_idx])

                if anchor_seed_ids_resolved:
                    logger.info(
                        "Resolved %d/%d anchor seeds by title+artist match",
                        len(anchor_seed_ids_resolved),
                        len(anchor_seed_tracks),
                    )
                else:
                    logger.debug("No anchor seeds resolved by title+artist match")

            self._assert_radio_seeds([seed_to_use, *(anchor_seed_ids_resolved or [])])
            blacklist_ids = self._get_blacklisted_track_ids()

            # Live-album ban (song-scoped; live-only songs rescued). Separate
            # set + its own log line so it can never quietly shrink the library.
            _exclude_live = bool(
                ((self.config.get("playlists", "ds_pipeline", default={}) or {})
                 .get("candidate_pool", {}) or {}).get("exclude_live_albums", True)
            )
            if _exclude_live:
                from src.playlist.live_albums import compute_live_ban, get_active_registry
                _ban = compute_live_ban(resolve_database_path(self.config), get_active_registry())
                if _ban.banned_track_ids or _ban.rescued:
                    logger.info(
                        "Live ban: excluded %d track(s) across %d marked album(s); rescued %d live-only song(s)",
                        len(_ban.banned_track_ids),
                        len({
                            (str(e.get("artist") or ""), str(e.get("album") or ""))
                            for e in get_active_registry().entries
                        }),
                        len(_ban.rescued),
                    )
                blacklist_ids = set(blacklist_ids) | _ban.banned_track_ids

            if blacklist_ids:
                if str(seed_to_use) in blacklist_ids:
                    logger.warning(
                        "Seed track %s is blacklisted; searching for alternative seed from same artist",
                        seed_to_use
                    )
                    # Try to find a non-blacklisted track by the same artist
                    alternative_seed = None
                    if seed_artist and bundle.track_artists is not None:
                        artist_norm = normalize_artist_key(seed_artist)
                        for idx, artist in enumerate(bundle.track_artists):
                            candidate_id = str(bundle.track_ids[idx])
                            if (normalize_artist_key(str(artist)) == artist_norm and
                                candidate_id not in blacklist_ids and candidate_id not in self.radio_excluded_track_ids):
                                alternative_seed = candidate_id
                                logger.info(
                                    "Found alternative non-blacklisted seed: %s (artist: %s)",
                                    alternative_seed,
                                    seed_artist
                                )
                                break

                    if alternative_seed:
                        seed_to_use = alternative_seed
                    else:
                        raise ValueError(
                            f"Seed track {seed_to_use} is blacklisted and no non-blacklisted alternative found for artist '{seed_artist or 'unknown'}'"
                        )
                if anchor_seed_ids_resolved:
                    before = len(anchor_seed_ids_resolved)
                    anchor_seed_ids_resolved = [
                        sid
                        for sid in anchor_seed_ids_resolved
                        if str(sid) not in blacklist_ids
                    ]
                    removed = before - len(anchor_seed_ids_resolved)
                    if removed:
                        logger.info(
                            "Blacklist exclusions: removed %d anchor seeds",
                            removed,
                        )
                allowed_track_ids, excluded_track_ids, _ = self._apply_blacklist_to_ids(
                    allowed_track_ids=allowed_track_ids,
                    excluded_track_ids=excluded_track_ids,
                    blacklist_ids=blacklist_ids,
                    context="ds_pipeline",
                )
                if allowed_track_ids is not None and not allowed_track_ids:
                    raise ValueError("All allowed tracks were blacklisted; aborting DS run.")

            # Episode history remains a hard exclusion even when Last.fm recency is relaxed.
            if self.radio_excluded_track_ids:
                excluded_track_ids = set(excluded_track_ids or ()) | self.radio_excluded_track_ids
                if allowed_track_ids is not None:
                    allowed_track_ids = [key for key in allowed_track_ids if str(key) not in self.radio_excluded_track_ids]
                    if not allowed_track_ids:
                        raise ValueError("No tracks in this candidate pool are eligible for the selected Radio channel.")
            seed_ids_for_duration = [str(seed_to_use)]
            if anchor_seed_ids_resolved:
                seed_ids_for_duration.extend([str(sid) for sid in anchor_seed_ids_resolved])
            duration_excluded = self._build_duration_exclusions_for_ds(
                seed_track_ids=seed_ids_for_duration,
                allowed_track_ids=allowed_track_ids,
                ds_cfg=ds_cfg,
            )
            if duration_excluded:
                updated_excluded = set(excluded_track_ids or set())
                updated_excluded.update(duration_excluded)
                excluded_track_ids = updated_excluded
        except FileNotFoundError:
            raise FileNotFoundError(f"DS pipeline artifact missing at {artifact_path}")
        except Exception as exc:
            raise RuntimeError(f"DS pipeline artifact load failed ({exc})")

        self._last_ds_report = None
        self._last_invariant_warnings: List[str] = []

        seed_locks_resolved: Optional[Dict[str, int]] = None
        seed_lock_notices: List[str] = []
        if seed_locks:
            seed_locks_resolved, seed_lock_notices = self._translate_seed_locks(
                seed_locks, _lock_id_map, anchor_seed_ids_resolved,
                requested_seed_count=len(anchor_seed_tracks or []),
            )

        # Read genre similarity configuration
        playlists_cfg = self.config.config.get('playlists', {})
        pace_mode_effective = pace_mode or playlists_cfg.get("pace_mode") or "dynamic"
        # Genre gate + hybrid weights — resolved via the shared helper so the
        # gui_fidelity harness (and any other caller) resolves them identically
        # (these are explicit generate_playlist_ds params, NOT carried in overrides).
        _genre_params = resolve_genre_ds_params(playlists_cfg, mode)
        sonic_weight = _genre_params["sonic_weight"]
        genre_weight = _genre_params["genre_weight"]
        min_genre_sim = _genre_params["min_genre_similarity"]
        genre_method = _genre_params["genre_method"]
        genre_admission_pct = _genre_params["genre_admission_percentile"]
        genre_enabled = min_genre_sim is not None
        # Raw genre_mode string (Phase 1 Task 5 req 0): the corridor path's
        # genre-mode-keyed relevance mask (Phase 1 Task 4) needs the mode
        # itself, not just the numbers it resolves to above.
        genre_mode_resolved = _genre_params["genre_mode"]
        # Raw sonic_mode string (per-mode corridor width, spec section 4,
        # pulled forward from Phase 2 by Dylan's 2026-07-18 decision): the
        # corridor path's sonic-mode-keyed width needs the mode itself, same
        # seam as genre_mode_resolved above.
        sonic_mode_resolved = _genre_params["sonic_mode"]

        # Phase 1 Task 8 fix: this guard predates corridor pooling, when Artist
        # mode's ONLY admission mechanism was a hand-built allowed_track_ids
        # hard clamp (build_balanced_candidate_pool's per-cluster external
        # pool) -- an empty clamp meant clustering silently produced nothing
        # to generate from. Corridor pooling's library-wide eligible universe
        # (+ genre-mode-keyed relevance mask, duration/title hygiene) is now
        # Artist mode's admission mechanism instead, and deliberately leaves
        # allowed_track_ids=None (unrestricted -- see create_playlist_for_artist
        # / _create_playlists_from_single_artists) once clustering has
        # resolved real piers, exactly the pool-starvation "amputated
        # manifold" fix docs/archive/research/POOL_STARVATION_RESEARCH_2026-07-12.md (M1)
        # describes. Only an EXPLICIT EMPTY LIST (a caller that tried to
        # build a restriction and got nothing) is still the real failure
        # this guard exists to catch; None means "intentionally unrestricted."
        if artist_style_enabled and allowed_track_ids is not None and not allowed_track_ids:
            raise ValueError(
                "Artist style mode enabled but allowed_track_ids is empty; refusing to run DS without clamp."
            )

        pool_source_effective = pool_source or ("restricted" if allowed_track_ids else "unrestricted")

        logger.info(
            "Invoking DS pipeline seed=%s mode=%s target_length=%d allowed_ids=%d artist_style_enabled=%s pool_source=%s genre_gate=%s",
            seed_to_use,
            mode,
            target_length,
            len(allowed_track_ids or []),
            bool(artist_style_enabled),
            pool_source_effective,
            f"enabled (min_sim={min_genre_sim})" if genre_enabled else "disabled",
        )
        logger.info(
            "Genre params: sonic_weight=%s genre_weight=%s min_genre_sim=%s method=%s",
            sonic_weight,
            genre_weight,
            min_genre_sim,
            genre_method,
        )
        if anchor_seed_ids_resolved:
            logger.info("Passing %d anchor_seed_ids to pipeline: %s", len(anchor_seed_ids_resolved), anchor_seed_ids_resolved[:5])

        # Tag steering (Task 6, 2026-07-27): narrow tag_anchor_track_ids to the pier
        # ids that are actually being handed down BEFORE the pipeline call, so a
        # tag anchor that stopped being a pier upstream (most commonly: blacklist
        # filtering above, ~line 793) never reaches the builder's diagnostic in a
        # state that would look like a genuine anomaly. This is diagnostics-only
        # narrowing -- it does not change which tracks get selected or excluded,
        # only which ids the builder is told to expect as anchors.
        if tag_anchor_track_ids:
            _effective_pier_ids = {
                str(pid)
                for pid in (
                    anchor_seed_ids_resolved
                    if anchor_seed_ids_resolved is not None
                    else (anchor_seed_ids or [])
                )
            }
            _effective_pier_ids.add(str(seed_to_use))
            _dropped_tag_anchor_ids = {
                str(tid) for tid in tag_anchor_track_ids if str(tid) not in _effective_pier_ids
            }
            if _dropped_tag_anchor_ids:
                tag_anchor_track_ids = {
                    str(tid)
                    for tid in tag_anchor_track_ids
                    if str(tid) not in _dropped_tag_anchor_ids
                }
                if not tag_anchor_track_ids:
                    # Review follow-up (2026-07-27): an empty narrowed set makes the
                    # builder's own gate (`if tag_anchor_gap_insertion and
                    # tag_anchor_track_ids:`) falsy, so its "NONE matched a pier"
                    # warning never runs -- this site is the only place left that
                    # still knows anchors were ever requested, so it must escalate
                    # itself rather than let the total loss go unreported. Unlike
                    # the partial-loss INFO below, don't claim blacklist as the
                    # cause: narrowing here is purely pier-membership, so a total
                    # loss is just as likely to mean garbage/unresolvable ids.
                    logger.warning(
                        "Tag steering anchors: ALL %d supplied anchor id(s) were lost "
                        "before reaching the pipeline -- none are among the piers being "
                        "passed, gap insertion cannot act: %s",
                        len(_dropped_tag_anchor_ids),
                        sorted(_dropped_tag_anchor_ids),
                    )
                else:
                    logger.info(
                        "Tag steering anchors: %d id(s) no longer among the piers being passed "
                        "to the pipeline (most often blacklist exclusion) -- dropping from "
                        "tag_anchor_track_ids before handoff: %s",
                        len(_dropped_tag_anchor_ids),
                        sorted(_dropped_tag_anchor_ids),
                    )

        audit_context_extra_effective: Optional[Dict[str, Any]] = None
        if audit_context_extra is not None:
            audit_context_extra_effective = dict(audit_context_extra)
        else:
            audit_context_extra_effective = {}
        recency_extra = audit_context_extra_effective.get("recency")
        if not isinstance(recency_extra, dict):
            recency_extra = {}
        if "lookback_days" not in recency_extra:
            recency_extra["lookback_days"] = int(getattr(self.config, "recently_played_lookback_days", 0))
        audit_context_extra_effective["recency"] = recency_extra
        ds_result: DsRunResult = run_ds_pipeline(
            artifact_path=artifact_path,
            seed_track_id=seed_to_use,
            anchor_seed_ids=anchor_seed_ids_resolved,  # Use resolved bundle track_ids, not Plex rating_keys
            mode=mode,
            pace_mode=str(pace_mode_effective),
            length=target_length,
            random_seed=random_seed,
            overrides=overrides,
            enable_logging=enable_logging,
            allowed_track_ids=allowed_track_ids,
            excluded_track_ids=excluded_track_ids,
            pier_bridge_config=pier_bridge_config,
            dry_run=bool(dry_run),
            pool_source=pool_source_effective,
            artist_style_enabled=bool(artist_style_enabled),
            artist_playlist=bool(artist_playlist),
            audit_context_extra=audit_context_extra_effective,
            # Genre similarity parameters
            sonic_weight=sonic_weight,
            genre_weight=genre_weight,
            min_genre_similarity=min_genre_sim,
            genre_method=genre_method,
            genre_admission_percentile=genre_admission_pct,
            genre_mode=genre_mode_resolved,
            sonic_mode=sonic_mode_resolved,
            internal_connector_ids=internal_connector_ids,
            internal_connector_max_per_segment=internal_connector_max_per_segment,
            internal_connector_priority=internal_connector_priority,
            tag_anchor_track_ids=tag_anchor_track_ids,
            seed_artist_keys_override=seed_artist_keys_override,
            multi_artist_group_count=multi_artist_group_count,
            seed_locks=seed_locks_resolved,
        )

        tracks: List[Dict[str, Any]] = []
        # NOTE: `generate_playlist_ds` returns a DsRunResult, whose `playlist_stats`
        # field holds the pipeline's FULL stats dict (ds_pipeline_runner assigns
        # `playlist_stats=result.stats`). So `playlist_stats["playlist"]` is the
        # playlist-level stats — reading `.stats` off this object instead yields
        # nothing, because DsRunResult has no such attribute.
        ds_stats = getattr(ds_result, "playlist_stats", {}) or {}
        playlist_stats_only = ds_stats.get("playlist") or {}
        # Hard-invariant warnings from post-order validation (Pass 1).
        self._last_invariant_warnings = list(
            playlist_stats_only.get("invariant_warnings") or []
        ) + seed_lock_notices
        pool_seed_sonic = (ds_stats.get("candidate_pool") or {}).get("seed_sonic_sim_track_ids") or {}
        if hasattr(self.library, "get_tracks_by_ids"):
            fetched = getattr(self.library, "get_tracks_by_ids")(ds_result.track_ids)  # type: ignore[attr-defined]
            lookup = {str(t.get("rating_key")): t for t in fetched or []}
            tracks = [lookup[str(tid)] for tid in ds_result.track_ids if str(tid) in lookup]
        else:
            for tid in ds_result.track_ids:
                track = self.library.get_track_by_key(str(tid))
                if track:
                    tracks.append(track)

        if not tracks:
            raise RuntimeError("DS pipeline returned no usable tracks from library lookup.")

        if pool_seed_sonic:
            for track in tracks:
                tid = track.get("rating_key") or track.get("id") or track.get("track_id")
                if tid is None:
                    continue
                sonic_val = pool_seed_sonic.get(str(tid))
                if sonic_val is None and str(tid) == str(ds_result.track_ids[0]):
                    sonic_val = 1.0  # ensure seed shows perfect similarity
                if sonic_val is not None:
                    track["sonic_similarity"] = sonic_val

        metrics = ds_result.metrics or {}
        actual_len = len(ds_result.track_ids)
        self._last_ds_report = {
            "metrics": metrics,
            "requested_len": target_length,
            "actual_len": actual_len,
            "track_ids_ordered": list(ds_result.track_ids),
            "playlist_stats": ds_stats,
            "artifact_path": artifact_path,
            "transition_floor": playlist_stats_only.get("transition_floor"),
            "transition_gamma": playlist_stats_only.get("transition_gamma"),
            "transition_centered": bool(playlist_stats_only.get("transition_centered")),
            "transition_weights": playlist_stats_only.get("transition_weights"),
            "transition_endpoint_calib": playlist_stats_only.get("transition_endpoint_calib"),
            "random_seed": random_seed,
            "cohesion_mode": mode,
            # Baseline for the playlist Map's seed marks, for every mode that runs the
            # pipeline (bundle ids = the returned tracks' rating_key). Paths that run
            # post-order validation overwrite it with their exempt-pier set.
            "pier_seed_ids": anchor_ids_for_report(anchor_seed_ids_resolved, seed_to_use),
        }
        # Log candidate pool stats for diagnostics
        pool_stats = ds_stats.get("candidate_pool", {})
        if pool_stats:
            logger.info(
                "Candidate pool SUMMARY: size=%d distinct_artists=%d eligible_artists=%d",
                pool_stats.get("pool_size", 0),
                pool_stats.get("distinct_artists", 0),
                pool_stats.get("eligible_artists", 0),
            )
            logger.info(
                "Candidate pool EXCLUSIONS: total_candidates=%d below_floor=%d below_genre=%d below_bpm_floor=%d artist_cap_excluded=%d eligible=%d",
                pool_stats.get("total_candidates_considered", 0),
                pool_stats.get("below_similarity_floor", 0),
                pool_stats.get("below_genre_similarity", 0),
                pool_stats.get("below_bpm_floor", 0),
                pool_stats.get("artist_cap_excluded", 0),
                pool_stats.get("eligible_count", 0),
            )

        logger.info(
            "DS pipeline success pipeline=ds seed=%s mode=%s requested_len=%d actual_len=%d distinct_artists=%s max_artist=%s min_transition=%s mean_transition=%s below_floor=%s",
            seed_to_use,
            mode,
            target_length,
            actual_len,
            len((metrics.get('artist_counts') or {}).keys()),
            max((metrics.get('artist_counts') or {}).values()) if metrics.get("artist_counts") else None,
            metrics.get("min_transition"),
            metrics.get("mean_transition"),
            metrics.get("below_floor"),
        )
        # Attach playlist stats for edge logging
        self._last_ds_report["playlist_stats"] = getattr(ds_result, "playlist_stats", {}) if self._last_ds_report else {}
        # Store the emit_selected_edge_audit flag so the caller can invoke the audit after edge score recompute
        _emit_audit_flag = bool(pb_overrides.get("emit_selected_edge_audit", False))
        if pier_bridge_config is not None:
            _emit_audit_flag = bool(getattr(pier_bridge_config, "emit_selected_edge_audit", _emit_audit_flag))
        self._last_ds_report["emit_selected_edge_audit"] = _emit_audit_flag
        return tracks


    def filter_tracks(self, tracks: List[Dict[str, Any]],
                     history: List[Dict[str, Any]],
                     exempt_tracks: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """
        Filter out recently played tracks to keep playlist fresh

        Args:
            tracks: List of candidate tracks
            history: Play history to exclude
            exempt_tracks: Optional list of tracks exempt from filtering (e.g., seed tracks)

        Returns:
            Filtered list of tracks

        Phase 3: Delegates to filtering.filter_by_recently_played()
        """
        tracks = self._filter_title_excluded_tracks(
            tracks,
            context="candidate_filter",
        )

        # Check if filtering is enabled
        if not self.config.recently_played_filter_enabled:
            logger.info("Recently played filtering is disabled")
            return tracks

        # Get filter configuration
        lookback_days = self.config.recently_played_lookback_days
        min_playcount = self.config.recently_played_min_playcount

        # Delegate to filtering module
        result = filtering.filter_by_recently_played(
            tracks=tracks,
            play_history=history,
            lookback_days=lookback_days,
            min_playcount=min_playcount,
            exempt_tracks=exempt_tracks,
            stage="candidate_pool",
        )

        return result.filtered_tracks

    def _filter_by_scrobbles(
        self,
        tracks: List[Dict[str, Any]],
        scrobbles: List[Dict[str, Any]],
        lookback_days: int,
        sample_limit: int = 5,
        exempt_tracks: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Filter candidates using Last.FM scrobbles without DB matching.
        Uses normalized artist/title keys (ignoring mbid for consistency).

        Phase 3: Delegates to filtering.filter_by_scrobbles()
        """
        result = filtering.filter_by_scrobbles(
            tracks=tracks,
            scrobbles=scrobbles,
            lookback_days=lookback_days,
            exempt_tracks=exempt_tracks,
            sample_limit=sample_limit,
            stage="candidate_pool",
        )
        return result.filtered_tracks

    def _ensure_seed_tracks_present(
        self,
        seed_tracks: List[Dict[str, Any]],
        candidates: List[Dict[str, Any]],
        target_length: int,
    ) -> List[Dict[str, Any]]:
        """
        Ensure all seed tracks are kept in the final playlist without reordering the DS
        ordering of candidates. Missing seeds are inserted at positions that avoid
        immediate same-artist adjacency when possible. Length is capped at target_length,
        preserving all seeds when there is room.

        Phase 3: Delegates to filtering.ensure_seed_tracks_present()
        """
        return filtering.ensure_seed_tracks_present(
            seed_tracks=seed_tracks,
            candidates=candidates,
            target_length=target_length,
        )

    def _log_recency_edge_diff(self, before_tracks: List[Dict[str, Any]], after_tracks: List[Dict[str, Any]]) -> None:
        """Diagnostic: log adjacency changes introduced by recency filtering (no behavior change)."""
        # Phase 9: Delegate to reporter module
        reporter.log_recency_edge_diff(
            before_tracks=before_tracks,
            after_tracks=after_tracks,
        )

    def _freshness_enabled(self) -> bool:
        """Is the personal listening-history ("Freshness") filter switched on?

        `playlists.recently_played_filter.enabled` is the ONLY switch. The
        lookback window and play-count threshold are stored settings that are
        submitted on every request whether or not Freshness is ticked -- they
        configure the filter, they never turn it on.
        """
        return bool(getattr(self.config, "recently_played_filter_enabled", False))

    def _freshness_settings_label(self) -> str:
        """The stored Freshness thresholds, for log lines."""
        return "window=%sd plays>=%s" % (
            getattr(self.config, "recently_played_lookback_days", "?"),
            max(1, int(getattr(self.config, "recently_played_min_playcount", 0) or 0)),
        )

    def _compute_excluded_from_scrobbles(
        self, candidates: List[Dict[str, Any]], scrobbles: List[Dict[str, Any]], lookback_days: int, seed_id: Optional[str]
    ) -> Set[str]:
        """
        Return rating_keys to exclude based on scrobbles, preserving seed_id if present.
        Uses artist::title matching (ignoring mbid) for consistency between Last.fm and library.

        This is the single chokepoint for personal Last.fm recency exclusions
        (every mode -- artist, seeds, genre, history -- comes through here), so
        the Freshness switch is enforced HERE and not left to each caller. Until
        2026-12-14 the only guard was `lookback_days <= 0`; five of six callers
        did not check the switch themselves, so a disabled Freshness filter still
        excluded every track scrobbled inside the saved window (Bummer Camp run
        284c768a: 1,412 tracks). The play-count threshold was ignored outright.

        Phase 3: Delegates to filtering.filter_by_scrobbles() and converts result to excluded IDs
        """
        if not self._freshness_enabled():
            logger.info(
                "Freshness filter disabled: no personal listening-history exclusions applied "
                "(stored %s kept, inactive)",
                self._freshness_settings_label(),
            )
            return set()
        if not scrobbles or lookback_days <= 0:
            return set()

        # Find the seed track to exempt if seed_id is provided
        exempt_tracks = None
        if seed_id:
            seed_track = next((t for t in candidates if str(t.get("rating_key")) == str(seed_id)), None)
            if seed_track:
                exempt_tracks = [seed_track]

        # Use filtering module to determine which tracks would be filtered
        result = filtering.filter_by_scrobbles(
            tracks=candidates,
            scrobbles=scrobbles,
            lookback_days=lookback_days,
            exempt_tracks=exempt_tracks,
            sample_limit=0,  # Disable logging samples here
            stage="candidate_pool",
            min_playcount=int(getattr(self.config, "recently_played_min_playcount", 0) or 0),
        )

        # Convert filtered tracks to excluded IDs (tracks that were removed)
        filtered_ids = {str(t.get("rating_key")) for t in result.filtered_tracks if t.get("rating_key")}
        all_ids = {str(t.get("rating_key")) for t in candidates if t.get("rating_key")}
        excluded = all_ids - filtered_ids

        if seed_id and seed_id in excluded:
            logger.warning("Recency exclusions contained seed_id %s; preserving seed.", seed_id)

        return excluded

    def _compute_excluded_from_history(
        self,
        candidates: List[Dict[str, Any]],
        history: List[Dict[str, Any]],
        lookback_days: int,
        exempt_tracks: Optional[List[Dict[str, Any]]] = None,
    ) -> Set[str]:
        """
        Return rating_keys to exclude based on local play history.

        This is a pre-order operation (candidate_pool stage). The returned set
        contains track_ids that should be excluded from DS candidate selection.

        Phase 3: Delegates to filtering.filter_by_recently_played() and converts
        result to excluded IDs.
        """
        if (
            not history
            or lookback_days <= 0
            or not getattr(self.config, "recently_played_filter_enabled", False)
        ):
            return set()

        result = filtering.filter_by_recently_played(
            tracks=candidates,
            play_history=history,
            lookback_days=lookback_days,
            min_playcount=getattr(self.config, "recently_played_min_playcount", 0),
            exempt_tracks=exempt_tracks,
            stage="candidate_pool",
        )
        filtered_ids = {str(t.get("rating_key")) for t in result.filtered_tracks if t.get("rating_key")}
        all_ids = {str(t.get("rating_key")) for t in candidates if t.get("rating_key")}
        return all_ids - filtered_ids

    def _post_order_validate_ds_output(
        self,
        *,
        ordered_tracks: List[Dict[str, Any]],
        expected_length: int,
        excluded_track_ids: Set[str],
        exempt_pier_track_ids: Set[str],
        audit_path: Optional[str] = None,
    ) -> None:
        """
        Post-order validation for DS pier-bridge runs (NO mutations allowed).

        Invariant: recency filtering must occur pre-order (candidate selection).
        After DS ordering completes, we validate only; we never filter/drop/reorder.
        """
        # The playlist Map marks seeds from this set. _maybe_generate_ds_playlist records a
        # baseline; the validating call sites overwrite it with their exempt-pier set, but an
        # empty set never wipes a good baseline.
        if getattr(self, "_last_ds_report", None) is not None:
            exempt_ids_for_report = anchor_ids_for_report(exempt_pier_track_ids)
            if exempt_ids_for_report:
                self._last_ds_report["pier_seed_ids"] = exempt_ids_for_report

        ordered_ids: List[str] = []
        for t in ordered_tracks:
            tid = t.get("rating_key") or t.get("id") or t.get("track_id")
            if tid is not None:
                ordered_ids.append(str(tid))

        overlap = [
            tid
            for tid in ordered_ids
            if tid in excluded_track_ids and tid not in exempt_pier_track_ids
        ]
        radio_excluded = set(getattr(self, "radio_excluded_track_ids", None) or ())
        radio_overlap = [
            tid for tid in ordered_ids
            if tid in radio_excluded and tid not in exempt_pier_track_ids
        ]
        logger.info(
            "stage=post_order_validation | recency_overlap=%d | final_size=%d | expected=%d | "
            "freshness=%s (%s) personal_recency_exclusions=%d | "
            "radio_history_exclusions=%d radio_overlap=%d",
            len(overlap),
            len(ordered_ids),
            int(expected_length),
            "enabled" if self._freshness_enabled() else "disabled",
            self._freshness_settings_label(),
            len(excluded_track_ids or ()),
            len(radio_excluded),
            len(radio_overlap),
        )

        errors: List[str] = []
        if expected_length > 0 and len(ordered_ids) != int(expected_length):
            # Exact-N length is no longer enforced — variable bridge length lets the
            # total land in a band (Dylan's call, 2026-06-27; retired alongside the
            # builder assembly check and post_validation.py). Record it at INFO;
            # the recency/title guards below still raise. Pathologically
            # small pools are caught upstream by pool-size checks + the band bound.
            logger.info(
                "post_order_validation: length_in_band final=%d expected=%d (allowed: variable bridge length)",
                len(ordered_ids), int(expected_length),
            )

        if overlap:
            offenders: List[str] = []
            for tid in overlap[:10]:
                track = next((x for x in ordered_tracks if str(x.get("rating_key") or x.get("id") or x.get("track_id")) == tid), None)
                if track:
                    artist = utils.sanitize_for_logging(str(track.get("artist", "")))
                    title = utils.sanitize_for_logging(str(track.get("title", "")))
                    offenders.append(f"{tid} ({artist} - {title})")
                else:
                    offenders.append(tid)
            errors.append(f"recency_overlap={len(overlap)} offenders={offenders}")

        title_exclusion_enabled, title_exclusion_words = self._title_exclusion_settings()
        if title_exclusion_enabled and title_exclusion_words:
            title_offenders = [
                track for track in ordered_tracks
                if filtering.is_title_excluded(track.get("title", ""), title_exclusion_words)
            ]
            if title_offenders:
                labels = [
                    f"{utils.sanitize_for_logging(str(track.get('artist', '')))} - "
                    f"{utils.sanitize_for_logging(str(track.get('title', '')))}"
                    for track in title_offenders[:10]
                ]
                errors.append(
                    f"title_exclusion_overlap={len(title_offenders)} offenders={labels}"
                )

        if errors:
            msg = "post_order_validation_failed: " + " | ".join(errors)
            if audit_path:
                msg += f" (audit: {audit_path})"
            raise ValueError(msg)

    def _is_collaboration_of(self, collaboration_name: str, base_artist: str) -> bool:
        """
        Check if a collaboration name includes the base artist

        Args:
            collaboration_name: Full artist name (potentially a collaboration)
            base_artist: Base artist name to check for

        Returns:
            True if collaboration_name is a collaboration including base_artist

        Phase 4: Delegates to history_analyzer.is_collaboration_of()
        """
        return history_analyzer.is_collaboration_of(
            collaboration_name=collaboration_name,
            base_artist=base_artist,
        )

    def _analyze_top_artists_from_history(self, history: List[Dict[str, Any]],
                                          artist_count: int) -> Dict[str, List[Dict[str, Any]]]:
        """
        Analyze listening history to get top played artists and their tracks

        Args:
            history: List of played tracks
            artist_count: Number of top artists to return

        Returns:
            Dict mapping artist name to list of their played tracks

        Phase 4: Delegates to history_analyzer.analyze_top_artists()
        """
        return history_analyzer.analyze_top_artists(
            history=history,
            artist_count=artist_count,
            include_collaborations=True,  # Original behavior includes collaborations
        )

    def _get_seed_tracks_for_artist(self, artist: str, tracks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Get seed tracks for an artist: 1 top played + random from top 20

        Args:
            artist: Artist name
            tracks: List of tracks by this artist

        Returns:
            List of seed tracks (count from config.seed_count)

        Phase 4: Delegates to history_analyzer.get_seed_tracks_for_artist()
        """
        seed_count = self.config.get('playlists', 'seed_count', default=5)
        tracks = self._filter_title_excluded_tracks(
            tracks,
            context="history_seed_selection",
        )

        return history_analyzer.get_seed_tracks_for_artist(
            artist=artist,
            tracks=tracks,
            seed_count=seed_count,
        )

    def create_playlist_batch(
        self,
        count: int,
        dynamic: bool = False,
        pipeline_override: Optional[str] = None,
        cohesion_mode_override: Optional[str] = None,
    ) -> List[List[Dict[str, Any]]]:
        """
        Create multiple playlists with single seed artist per playlist

        Args:
            count: Number of playlists to create
            dynamic: Enable dynamic mode (mix sonic + genre-based discovery)

        Returns:
            List of playlist dictionaries with tracks and metadata
        """
        logger.info("="*70)
        logger.info(f"Creating {count} playlists (1 seed artist per playlist)")
        if dynamic:
            logger.info("Dynamic mode enabled: 60% sonic similarity + 40% genre-based discovery")
        logger.info("="*70)

        # Get listening history - prefer Last.FM if available
        if self.lastfm and self.matcher:
            history = self._get_lastfm_history()
        else:
            history = self._get_local_history()

        if not history:
            logger.warning("No listening history found")
            return []

        history = self._radio_eligible_tracks(history)

        # We need exactly 'count' artists (one per playlist)
        artists_needed = count

        logger.info(f"\nNeed {artists_needed} artists (one per playlist)")
        logger.info("Each artist will provide 4 seed tracks\n")

        # Get top played artists and their tracks
        top_artists_tracks = self._analyze_top_artists_from_history(history, artists_needed)

        if len(top_artists_tracks) < artists_needed:
            logger.warning(f"Only found {len(top_artists_tracks)} artists, need {artists_needed}")
            return []

        # Get seed tracks for each artist (2 most played + 2 random from top 10)
        logger.info(f"\n{'='*70}")
        logger.info("Selecting seed tracks for each artist:")
        logger.info(f"{'='*70}\n")

        artist_seeds = {}
        for artist, tracks in top_artists_tracks.items():
            logger.info(f"  Artist: {artist}")
            seeds = self._get_seed_tracks_for_artist(artist, tracks)
            if seeds:
                artist_seeds[artist] = seeds

        # Fetch genre tags for artists (Last.FM genres removed; rely on DB/file genres)
        logger.info(f"\n{'='*70}")
        logger.info("Genre tags: using database/file sources only (Last.FM disabled for genres)")
        logger.info(f"{'='*70}\n")

        # Create playlists from single artists
        playlists = self._create_playlists_from_single_artists(
            artist_seeds,
            history,
            dynamic=dynamic,
            pipeline_override=pipeline_override,
            cohesion_mode_override=cohesion_mode_override,
        )

        return playlists

    def create_playlist_for_artist(
        self,
        artist_name: Optional[str] = None,
        track_count: int = 30,
        track_title: Optional[str] = None,
        track_titles: Optional[List[str]] = None,
        dynamic: bool = False,
        dry_run: bool = False,
        verbose: bool = False,
        cohesion_mode_override: Optional[str] = None,
        artist_only: bool = False,
        anchor_seed_ids: Optional[List[str]] = None,
        seed_epoch: int = 0,
        include_collaborations: bool = False,
        exclude_seed_tracks_from_recency: bool = False,
        artist: Optional[str] = None,
        num_tracks: Optional[int] = None,
        mode: Optional[str] = None,
        random_seed: Optional[int] = None,
        popular_seeds_mode: str = "off",
        popularity_mode: str = "off",
        artist_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Create a single playlist for a specific artist without requiring listening history

        Args:
            artist_name: Name of the artist to create playlist for
            track_count: Target number of tracks in playlist
            artist_names: Optional 2+ artist names for the multi-artist blend.
                When given with >=2 entries, piers are drawn from the region the
                artists share (spec 2026-07-29-multi-artist-blend-design.md).
                artist_name remains the first/primary name for logging and
                fallback.

        Returns:
            Playlist dictionary with tracks and metadata, or None if unable to create
        """
        if artist_name is None:
            artist_name = artist
        if artist_name is None:
            raise ValueError("artist_name is required")
        if num_tracks is not None:
            track_count = num_tracks
        if mode is not None:
            cohesion_mode_override = mode
            dynamic = mode == "dynamic"
        if random_seed is not None:
            self.config.config.setdefault("playlists", {}).setdefault("ds_pipeline", {})["random_seed"] = random_seed

        # Oops, All Bangers: OOPS mode forces popular-seed pier selection so piers
        # are the artist's hits, not just the centroid medoids.
        popular_seeds_mode = _resolve_popular_seeds_mode(popular_seeds_mode, popularity_mode)

        logger.info(f"Creating playlist for artist: {artist_name}")

        # Get all tracks by this artist from local library
        all_library_tracks = self._radio_eligible_tracks(self.library.get_all_tracks())

        # Filter to just this artist (normalized key match)
        artist_key = normalize_artist_key(artist_name)
        artist_tracks = [
            t for t in all_library_tracks
            if safe_get_artist_key(t) == artist_key
        ]

        # Multi-artist blend (review Finding 3): a thin PRIMARY chip must not
        # abort generation before the blend's own group logic
        # (partition_artist_groups / select_multi_artist_piers, which run
        # much further down) gets a chance to run -- they are written to
        # handle exactly this: drop the thin chip, or build piers from the
        # surviving chip(s) plus any joint credit. Both early "not enough
        # tracks" returns below previously looked at `artist_tracks`
        # (primary-only), so a thin FIRST chip aborted even when a
        # well-stocked second chip was requested alongside it -- swapping
        # chip order made the identical pairing succeed. Compute every
        # requested chip's combined library reach once, up front, and let
        # both early returns below consult it before giving up.
        _early_ma_names = [n for n in (artist_names or []) if str(n).strip()]
        _ma_combined_track_count: Optional[int] = None
        if len(_early_ma_names) >= 2:
            _combined_keys = {normalize_artist_key(n) for n in _early_ma_names}
            _ma_combined_track_count = len({
                t.get('rating_key') for t in all_library_tracks
                if safe_get_artist_key(t) in _combined_keys
            })

        # Review Finding 5: a PRIMARY chip with zero library tracks (typo,
        # or an artist genuinely absent from the library) passes the two
        # thin-primary guards below whenever `_ma_combined_track_count` looks
        # healthy, but the seed-derivation block further down (~200 lines,
        # "Artist '{name}' has no tracks after duration/title/freshness
        # exclusions") still works off THIS variable, `artist_tracks`
        # (primary-only) -- and raises before the multi-artist branch ever
        # gets a chance to build piers from the surviving chip(s). That raise
        # is an internal-looking hard error, not the drop-the-chip-and-report
        # path the blend was written to provide. select_multi_artist_piers's
        # own MultiArtistBlendFailed handling already drops an empty chip and
        # reports it via a relaxation -- but its single-artist FALLBACK always
        # re-targets `artist_name`, so if `artist_name` itself is the empty
        # chip, that fallback is generating from nothing. Swapping the local
        # "effective primary" to the first OTHER named chip that actually has
        # tracks fixes both: the seed-derivation block below no longer
        # crashes on an empty list, and any eventual single-artist fallback
        # targets a real artist. `_ma_names` (passed to
        # select_multi_artist_piers further down) is untouched by this swap,
        # so the ORIGINAL empty chip is still dropped and reported by that
        # function's own relaxation plumbing exactly as designed -- this only
        # changes who this function treats as "the artist" when there's
        # nothing else to do with an empty primary.
        if not artist_tracks and len(_early_ma_names) >= 2:
            _dropped_primary_name = artist_name
            for _candidate_name in _early_ma_names[1:]:
                _candidate_key = normalize_artist_key(_candidate_name)
                _candidate_tracks = [
                    t for t in all_library_tracks
                    if safe_get_artist_key(t) == _candidate_key
                ]
                if _candidate_tracks:
                    logger.warning(
                        "Multi-artist: primary chip '%s' has no tracks in your "
                        "library -- proceeding from '%s' instead (review "
                        "Finding 5); the blend itself still evaluates every "
                        "requested chip, including '%s'.",
                        _dropped_primary_name, _candidate_name, _dropped_primary_name,
                    )
                    artist_name = _candidate_name
                    artist_key = _candidate_key
                    artist_tracks = _candidate_tracks
                    break

        # Review Finding 4: the two thin-primary bypasses just below only make
        # sense when the multi-artist branch (guarded further down by
        # `style_cfg.enabled and artifact_path and (not artist_only) and (not
        # track_title) and not fixed_seed_tracks`) will actually run --
        # otherwise generation falls through to the legacy/single-artist path
        # on a thin `artist_tracks` list with nothing to rescue it, exactly
        # what those guards exist to prevent. `style_cfg`/`artifact_path`
        # aren't built until much later, so re-derive the two cheap config
        # reads here (side-effect-free; the real ones later read the same
        # keys) rather than restructure the whole function's ordering.
        # `fixed_seed_tracks` isn't computed yet either -- `anchor_seed_ids`
        # truthiness is a conservative stand-in (fixed_seed_tracks can only
        # ever be non-empty when anchor_seed_ids was given), so this can only
        # under-bypass (fail closed to the pre-Finding-3 guard), never
        # over-bypass into the exact bug Finding 4 describes.
        _ma_ds_cfg_early = self.config.get("playlists", "ds_pipeline", default={}) or {}
        _ma_blend_reachable = bool(
            (_ma_ds_cfg_early.get("artist_style", {}) or {}).get("enabled", False)
            and _ma_ds_cfg_early.get("artifact_path")
            and not artist_only
            and not track_title
            and not anchor_seed_ids
            and (_ma_ds_cfg_early.get("multi_artist", {}) or {}).get("enabled", True)
            and len(_early_ma_names) >= 2
        )

        # Mix in collaborations when explicitly requested, or as a fallback when
        # the artist has too few solo tracks to seed from.
        solo_count = len(artist_tracks)
        seek_collaborations = include_collaborations or solo_count < 4
        if seek_collaborations:
            if include_collaborations:
                logger.info(
                    "Include-collaborations enabled (%d solo tracks); searching for collaborations...",
                    solo_count,
                )
            else:
                logger.info(
                    "Artist has only %d exact match tracks, searching for collaborations...",
                    solo_count,
                )

            solo_ids = {t.get('rating_key') for t in artist_tracks if t.get('rating_key')}
            collaboration_tracks = [
                t for t in all_library_tracks
                if t.get('rating_key') not in solo_ids
                and self._is_collaboration_of(t.get('artist', ''), artist_name)
            ]

            if collaboration_tracks:
                collab_artists: Dict[str, int] = {}
                for track in collaboration_tracks:
                    collab_artist = track.get('artist', '')
                    collab_artists[collab_artist] = collab_artists.get(collab_artist, 0) + 1
                for collab_artist, count in collab_artists.items():
                    logger.info(f"  Found collaboration: {collab_artist} ({count} tracks)")

                artist_tracks.extend(collaboration_tracks)
                logger.info(
                    "Found %d total tracks (%d solo, %d collaborations)",
                    len(artist_tracks), solo_count, len(collaboration_tracks),
                )
            elif solo_count < 4:
                if (
                    _ma_combined_track_count is not None
                    and _ma_combined_track_count >= 4
                    and _ma_blend_reachable
                ):
                    logger.info(
                        "Multi-artist: primary chip '%s' has only %d solo track(s) and no "
                        "collaborations, but the pairing %s has %d combined -- continuing "
                        "to blend pier selection instead of aborting (review Finding 3).",
                        artist_name, solo_count, _early_ma_names, _ma_combined_track_count,
                    )
                else:
                    logger.warning(
                        "Artist has only %d tracks and no collaborations found, need at least 4",
                        solo_count,
                    )
                    return None
            elif include_collaborations:
                logger.info("No collaboration tracks found for %s; using solo tracks only", artist_name)

        if len(artist_tracks) < 4:
            if (
                _ma_combined_track_count is not None
                and _ma_combined_track_count >= 4
                and _ma_blend_reachable
            ):
                logger.info(
                    "Multi-artist: primary chip '%s' has only %d track(s) (including "
                    "collaborations), but the pairing %s has %d combined -- continuing "
                    "to blend pier selection instead of aborting (review Finding 3).",
                    artist_name, len(artist_tracks), _early_ma_names, _ma_combined_track_count,
                )
            else:
                logger.warning(f"Artist has only {len(artist_tracks)} total tracks (including collaborations), need at least 4")
                return None

        logger.info(f"Using {len(artist_tracks)} tracks for {artist_name}")

        # Add play count (0 for all, since we don't have history)
        for track in artist_tracks:
            track['play_count'] = 0

        ds_cfg = self.config.get('playlists', 'ds_pipeline', default={}) or {}
        scrobbles: List[Dict[str, Any]] = []
        history: List[Dict[str, Any]] = []
        seed_recency_excluded_ids: Set[str] = set()
        if self.lastfm:
            try:
                scrobbles = self._get_lastfm_scrobbles_raw(use_cache=True)
            except Exception as exc:
                logger.warning("Last.FM scrobble fetch failed; skipping scrobble recency filter (%s)", exc, exc_info=True)
        elif exclude_seed_tracks_from_recency and getattr(self.config, "recently_played_filter_enabled", False):
            try:
                history = self._get_local_history()
            except Exception as exc:
                logger.warning("Local history fetch failed; skipping seed freshness filter (%s)", exc, exc_info=True)

        if (
            exclude_seed_tracks_from_recency
            and getattr(self.config, "recently_played_filter_enabled", False)
        ):
            if scrobbles:
                seed_recency_excluded_ids = self._compute_excluded_from_scrobbles(
                    all_library_tracks,
                    scrobbles,
                    lookback_days=self.config.recently_played_lookback_days,
                    seed_id=None,
                )
            elif history:
                seed_recency_excluded_ids = self._compute_excluded_from_history(
                    all_library_tracks,
                    history,
                    lookback_days=self.config.recently_played_lookback_days,
                )
            logger.info(
                "Seed freshness filter: %s (%d excluded tracks)",
                "enabled" if seed_recency_excluded_ids else "enabled; no recent seed candidates found",
                len(seed_recency_excluded_ids),
            )

        fixed_seed_tracks: List[Dict[str, Any]] = []
        fixed_anchor_ids: Optional[List[str]] = None
        if anchor_seed_ids:
            fixed_anchor_ids = [str(tid) for tid in anchor_seed_ids if str(tid).strip()]
            if fixed_anchor_ids:
                self._assert_radio_seeds(fixed_anchor_ids)
                if track_title:
                    logger.info("Both track_title and anchor_seed_ids provided; using anchor_seed_ids.")
                if track_titles:
                    logger.info("Both track_titles and anchor_seed_ids provided; using anchor_seed_ids.")
                if hasattr(self.library, "get_tracks_by_ids"):
                    fetched = self.library.get_tracks_by_ids(fixed_anchor_ids)
                    lookup = {str(t.get("rating_key")): t for t in fetched or []}
                    for tid in fixed_anchor_ids:
                        track = lookup.get(str(tid))
                        if track:
                            fixed_seed_tracks.append(track)
                else:
                    for tid in fixed_anchor_ids:
                        track = self.library.get_track_by_key(str(tid))
                        if track:
                            fixed_seed_tracks.append(track)

                if fixed_seed_tracks:
                    artist_key_norm = normalize_artist_key(artist_name)
                    mismatched = [
                        t for t in fixed_seed_tracks
                        if safe_get_artist_key(t) != artist_key_norm
                    ]
                    if mismatched:
                        logger.warning(
                            "Fixed pier seeds include non-matching artists (%d/%d); filtering to requested artist.",
                            len(mismatched),
                            len(fixed_seed_tracks),
                        )
                        fixed_seed_tracks = [
                            t for t in fixed_seed_tracks
                            if safe_get_artist_key(t) == artist_key_norm
                        ]
                    if not fixed_seed_tracks:
                        logger.warning(
                            "No fixed pier seeds matched artist '%s'; falling back to default seeds.",
                            artist_name,
                        )
                else:
                    logger.warning("No tracks found for anchor_seed_ids; falling back to default seeds.")
        elif track_titles:
            normalized_titles = [str(t).strip() for t in track_titles if str(t).strip()]
            if normalized_titles:
                seen_titles: set[str] = set()
                for title in normalized_titles:
                    key = title.casefold()
                    if key in seen_titles:
                        continue
                    seen_titles.add(key)
                    selected = self._select_canonical_track(artist_tracks, title)
                    if selected:
                        fixed_seed_tracks.append(selected)
                    else:
                        logger.warning(
                            "Requested seed track '%s' not found for artist %s",
                            title,
                            artist_name,
                        )
                if fixed_seed_tracks:
                    logger.info(
                        "Using %d fixed seed tracks from title list for %s",
                        len(fixed_seed_tracks),
                        artist_name,
                    )
                else:
                    logger.warning(
                        "No requested seed tracks found for artist %s; falling back to default seeds.",
                        artist_name,
                    )
            else:
                logger.warning("track_titles provided but empty after normalization; falling back to default seeds.")

        # If a specific track title is provided, select canonical match and keep seeds focused
        seed_tracks: List[Dict[str, Any]] = []
        if fixed_seed_tracks:
            seed_tracks = fixed_seed_tracks
            logger.info("Using %d fixed pier seeds for %s", len(seed_tracks), artist_name)
        elif track_title:
            selected = self._select_canonical_track(artist_tracks, track_title)
            if selected:
                seed_tracks = [selected]
                logger.info("Using specified seed track: %s - %s", selected.get("artist"), selected.get("title"))
            else:
                logger.warning("Requested seed track '%s' not found for artist %s; falling back to random seeds.", track_title, artist_name)

        if seed_tracks:
            before = len(seed_tracks)
            seed_tracks = self._filter_title_excluded_tracks(
                seed_tracks,
                context="artist_seed_selection",
            )
            if seed_recency_excluded_ids:
                before_freshness = len(seed_tracks)
                seed_tracks = [
                    t for t in seed_tracks
                    if str(t.get("rating_key")) not in seed_recency_excluded_ids
                ]
                removed = before_freshness - len(seed_tracks)
                if removed:
                    logger.info(
                        "Seed freshness filter: removed %d selected seed tracks for %s",
                        removed,
                        artist_name,
                    )
            if before and not seed_tracks:
                logger.warning(
                    "All selected seed tracks for %s were removed by title/freshness exclusions; falling back to automatic seeds.",
                    artist_name,
                )

        if not seed_tracks:
            # Get 4 seed tracks (2 most played + 2 random from top 10)
            # Since we don't have play counts, just pick 4 random tracks
            # Filter by duration before selecting (exclude short/long tracks)
            from src.playlist.filtering import is_valid_duration
            valid_tracks = [t for t in artist_tracks if is_valid_duration(t, min_seconds=47, max_seconds=720)]
            valid_tracks = self._filter_title_excluded_tracks(
                valid_tracks,
                context="artist_seed_selection",
            )
            if seed_recency_excluded_ids:
                before = len(valid_tracks)
                valid_tracks = [
                    t for t in valid_tracks
                    if str(t.get("rating_key")) not in seed_recency_excluded_ids
                ]
                removed = before - len(valid_tracks)
                if removed:
                    logger.info(
                        "Seed freshness filter: removed %d automatic seed candidates for %s",
                        removed,
                        artist_name,
                    )
            if len(valid_tracks) == 0:
                raise ValueError(
                    f"Artist '{artist_name}' has no tracks after duration/title/freshness exclusions "
                    "(duration=47s-720s)"
                )
            if len(valid_tracks) < 4:
                logger.warning(f"Artist has only {len(valid_tracks)} valid-duration tracks (requested 4); using all valid tracks")
            import random
            base_seed = int(ds_cfg.get("random_seed", 0) or 0)
            seed_epoch_val = int(seed_epoch or 0)
            rng = random.Random(base_seed + seed_epoch_val)
            seed_tracks = rng.sample(valid_tracks, min(4, len(valid_tracks)))

        anchor_seed_ids_override = None
        if fixed_seed_tracks:
            anchor_seed_ids_override = [
                str(t.get("rating_key")) for t in seed_tracks if t.get("rating_key")
            ]
        seed_titles = [track.get('title') for track in seed_tracks]
        logger.info(f"Seeds ({len(seed_tracks)}): {', '.join(seed_titles)}")

        # Genre tags are sourced from database/file tags only (Last.FM disabled for genres)

        # DS scope selection
        allowed_track_ids: Optional[List[str]] = None
        if artist_only:
            # IMPORTANT: Filter artist_tracks by duration for DS candidate pool
            # This ensures no tracks outside valid duration range (47s-720s) are selected
            from src.playlist.filtering import is_valid_duration
            ds_candidates = [t for t in artist_tracks if is_valid_duration(t, min_seconds=47, max_seconds=720)]
            ds_candidates = self._filter_title_excluded_tracks(
                ds_candidates,
                context="artist_only_candidate_scope",
            )
            excluded_ids = set()
            if scrobbles:
                excluded_ids = self._compute_excluded_from_scrobbles(
                    ds_candidates,
                    scrobbles,
                    lookback_days=self.config.recently_played_lookback_days,
                    seed_id=seed_tracks[0].get("rating_key") if seed_tracks else None,
                )
                if excluded_ids and len(ds_candidates) - len(excluded_ids) <= 1:
                    logger.warning("Recency exclusions would empty artist-only DS candidate set; skipping recency exclusion.")
                    excluded_ids = set()
            allowed_track_ids = [t.get("rating_key") for t in ds_candidates if t.get("rating_key") and str(t.get("rating_key")) not in excluded_ids]
            if allowed_track_ids:
                logger.info("DS candidate ids (sample): %s", [str(i) for i in allowed_track_ids[:3]])
            logger.info("DS scope: artist_only")
        else:
            logger.info("DS scope: library")
            # Apply library-wide exclusions pre-DS
            all_ids = [str(t.get("rating_key")) for t in all_library_tracks if t.get("rating_key")]
            excluded_ids = set()
            if scrobbles:
                excluded_ids = self._compute_excluded_from_scrobbles(
                    all_library_tracks,
                    scrobbles,
                    lookback_days=self.config.recently_played_lookback_days,
                    seed_id=seed_tracks[0].get("rating_key") if seed_tracks else None,
                )
                if excluded_ids and len(all_ids) - len(excluded_ids) <= 1:
                    logger.warning("Recency exclusions would empty DS library candidate set; skipping recency exclusion.")
                    excluded_ids = set()
            allowed_track_ids = None  # avoid huge lists; use exclusions instead
        if os.environ.get("PLAYLIST_DIAG_RECENCY"):
            logger.info(
                "Recency diag: scope=%s excluded=%d allowed=%s threshold=10000",
                "artist_only" if artist_only else "library",
                len(excluded_ids),
                len(allowed_track_ids) if allowed_track_ids else 0,
            )

        ds_tracks = None
        last_error = None

        # ─────────────────────────────────────────────────────────────────────
        # Style-aware artist mode (optional; config-gated)
        # ─────────────────────────────────────────────────────────────────────
        style_cfg_raw = ds_cfg.get("artist_style", {}) or {}
        style_cfg = ArtistStyleConfig(
            enabled=bool(style_cfg_raw.get("enabled", False)),
            cluster_k_min=style_cfg_raw.get("cluster_k_min", 3),
            cluster_k_max=style_cfg_raw.get("cluster_k_max", 6),
            cluster_k_heuristic_enabled=style_cfg_raw.get("cluster_k_heuristic_enabled", True),
            piers_per_cluster=style_cfg_raw.get("piers_per_cluster", 1),
            # per_cluster_candidate_pool_size / pool_balance_mode: NOT populated
            # here any more (final-review minor, corridor-phase1-pooling,
            # 2026-07-18) -- both are retired (build_balanced_candidate_pool,
            # the only reader, was deleted in Task 8; grep-gated zero readers
            # remain) and warn loudly via _warn_retired_keys if still set in
            # config.yaml. ArtistStyleConfig's own field defaults are inert
            # either way.
            internal_connector_priority=style_cfg_raw.get("internal_connector_priority", True),
            internal_connector_max_per_segment=style_cfg_raw.get("internal_connector_max_per_segment", 2),
            medoid_top_k=style_cfg_raw.get("medoid_top_k", 5),
            bridge_floor_strict=style_cfg_raw.get("bridge_floor", {}).get("strict", 0.10),
            bridge_floor_narrow=style_cfg_raw.get("bridge_floor", {}).get("narrow", 0.05),
            bridge_floor_dynamic=style_cfg_raw.get("bridge_floor", {}).get("dynamic", 0.02),
            bridge_weight=style_cfg_raw.get("bridge_score_weights", {}).get("bridge", 0.7),
            transition_weight=style_cfg_raw.get("bridge_score_weights", {}).get("transition", 0.3),
            genre_tiebreak_weight=style_cfg_raw.get("genre_tiebreak_weight", 0.05),
            genre_neighbor_pool_enabled=bool(style_cfg_raw.get("genre_neighbor_pool_enabled", False)),
            genre_neighbor_pool_size=int(style_cfg_raw.get("genre_neighbor_pool_size", 500)),
            genre_neighbor_min_similarity=float(style_cfg_raw.get("genre_neighbor_min_similarity", 0.25)),
            genre_neighbor_min_confidence=(
                None
                if style_cfg_raw.get("genre_neighbor_min_confidence") is None
                else float(style_cfg_raw.get("genre_neighbor_min_confidence", 0.50))
            ),
            genre_neighbor_compatible_threshold=float(style_cfg_raw.get("genre_neighbor_compatible_threshold", 0.35)),
            genre_neighbor_conflict_threshold=float(style_cfg_raw.get("genre_neighbor_conflict_threshold", 0.15)),
            medoid_energy_weight=float(style_cfg_raw.get("medoid_energy_weight", 0.0)),
            energy_feature=str(style_cfg_raw.get("energy_feature", "arousal_p50")),
            energy_slot_lo_pct=float(style_cfg_raw.get("energy_slot_lo_pct", 10.0)),
            energy_slot_hi_pct=float(style_cfg_raw.get("energy_slot_hi_pct", 90.0)),
            dedupe_versions=bool(style_cfg_raw.get("dedupe_versions", True)),
            medoid_popularity_weight=float(style_cfg_raw.get("medoid_popularity_weight", 0.0)),
            medoid_tag_weight=float(
                (ds_cfg.get("pier_bridge", {}) or {}).get("tag_steering_pier_weight", 0.3)
            ),
            pier_bridgeability_enabled=bool(style_cfg_raw.get("pier_bridgeability_enabled", True)),
            pier_bridgeability_floor_t=float(style_cfg_raw.get("pier_bridgeability_floor_t", 0.30)),
            pier_bridgeability_k=int(style_cfg_raw.get("pier_bridgeability_k", 10)),
            pier_bridgeability_genre_floor=float(style_cfg_raw.get("pier_bridgeability_genre_floor", 0.30)),
            pier_support_enabled=bool(style_cfg_raw.get("pier_support_enabled", True)),
            pier_support_k=int(style_cfg_raw.get("pier_support_k", 10)),
            pier_support_demotion_strength=float(style_cfg_raw.get("pier_support_demotion_strength", 1.0)),
            pier_support_floor=float(style_cfg_raw.get("pier_support_floor", 0.50)),
            pier_support_terminal_avoidance=bool(style_cfg_raw.get("pier_support_terminal_avoidance", True)),
        )
        playlists_cfg = self.config.config.get("playlists", {}) or {}
        cohesion_mode_effective = cohesion_mode_override or ("dynamic" if dynamic else resolve_cohesion_mode(playlists_cfg))
        artifact_path = ds_cfg.get("artifact_path")
        pool_source = "legacy"

        logger.info(
            "Artist style mode %s: artist=%s cohesion_mode=%s",
            "ENABLED" if style_cfg.enabled else "DISABLED",
            artist_name,
            cohesion_mode_effective,
        )

        using_artist_style = False
        pier_cfg = None
        style_seed_track_id: Optional[str] = None
        style_anchor_tracks: Optional[List[Dict[str, Any]]] = None
        style_anchor_ids: Optional[List[str]] = None
        style_allowed_track_ids: Optional[List[str]] = None
        style_ds_allowed_track_ids: Optional[List[str]] = None
        internal_connector_ids: Optional[List[str]] = None
        # Initialized here (not just inside the try block below) so the
        # Finding-5 relaxation merge at this function's ds_tracks
        # reconvergence point can safely check it even when the artist-style
        # block below never runs at all (style_cfg.enabled False, artist_only,
        # track_title, or fixed_seed_tracks) -- all of which are ordinary
        # single-artist paths with nothing to merge.
        _multi_artist_relaxations: List[Dict[str, Any]] = []

        if style_cfg.enabled and artifact_path and (not artist_only) and (not track_title) and not fixed_seed_tracks:
            try:
                bundle = self._radio_eligible_anchor_bundle(artifact_path)

                # Tag steering (artist mode): resolve the user's selected tags once per run.
                _pb_cfg_dict = ds_cfg.get("pier_bridge", {}) or {}
                _steering_tag_list = [
                    str(t) for t in (_pb_cfg_dict.get("tag_steering_tags") or []) if str(t).strip()
                ]
                steering_target = None
                if _steering_tag_list:
                    from src.playlist.tag_steering import resolve_tag_steering_target
                    steering_target, _, _ = resolve_tag_steering_target(
                        _steering_tag_list,
                        genre_vocab=[str(v) for v in getattr(bundle, "genre_vocab", [])],
                        genre_emb=getattr(bundle, "genre_emb", None),
                    )

                # Tag steering sonic-prototype term (artist mode): library-learned
                # sonic centroid for the selected tags, biasing which of the
                # artist's own tracks become piers toward the on-tag sound.
                # `bundle.X_sonic` is the active sonic space (resolved from the
                # artifact's MuQ matrix via artifacts.sonic_variant_override) --
                # the same matrix cluster_artist_tracks clusters on, so this stays
                # space-consistent with no mixing of sonic spaces.
                sonic_tag_affinity = None
                sonic_tag_weight = 0.0
                # Authority on-tag tracks (seed-excluded) to GUARANTEE into the candidate
                # universe below — the artist-style genre gates score genre-similarity to
                # the SEED artist, not the requested tag, so on-tag-but-genre-far tracks
                # (e.g. Ghost Box for a Boards of Canada + hauntology steer: sonically
                # close, genre-sim ~0.1 << 0.30 floor) get cut before steering runs.
                _on_tag_track_ids: list = []
                _xmq = getattr(bundle, "X_sonic", None)
                if _steering_tag_list and _xmq is not None:
                    from src.playlist.tag_steering import (
                        resolve_tag_sonic_prototype_rows,
                        sonic_prototype_from_rows,
                        sonic_global_mean,
                    )
                    _pb = (ds_cfg.get("pier_bridge", {}) or {})
                    _min_support = int(_pb.get("tag_steering_prototype_min_support", 25))
                    _t2r = {str(t): i for i, t in enumerate(bundle.track_ids)}
                    _rows, _n, _ = resolve_tag_sonic_prototype_rows(
                        _steering_tag_list,
                        metadata_db_path=resolve_database_path(self.config),
                        track_id_to_row=_t2r,
                        exclude_artist=artist_name,
                        min_support=_min_support,
                    )
                    if _rows is not None:
                        # Membership rescue is independent of the sonic prototype's
                        # cohesion (that only gates steering STRENGTH, not candidacy).
                        _on_tag_track_ids = [str(bundle.track_ids[r]) for r in _rows]
                        _xmq_arr = np.asarray(_xmq, dtype=np.float64)
                        _gm = sonic_global_mean(_xmq_arr)
                        _proto, _cohesion, _ = sonic_prototype_from_rows(
                            _xmq_arr, _rows, global_mean=_gm
                        )
                        _min_coh = float(_pb.get("tag_steering_prototype_min_cohesion", 0.15))
                        if _proto is None:
                            logger.warning(
                                "Tag steering sonic prototype: degenerate (near-zero-norm) "
                                "centroid over %d support rows — sonic term disabled, using "
                                "genre-dense only.", _n,
                            )
                        elif _cohesion < _min_coh:
                            logger.warning(
                                "Tag steering sonic prototype: cohesion %.3f < %.2f (sonically "
                                "multimodal tag) — sonic term disabled, using genre-dense only.",
                                _cohesion, _min_coh,
                            )
                        else:
                            _xmn = _xmq_arr / (np.linalg.norm(_xmq_arr, axis=1, keepdims=True) + 1e-12)
                            sonic_tag_affinity = (_xmn - _gm) @ _proto
                            sonic_tag_weight = float(_pb.get("tag_steering_sonic_weight", 0.5))
                            logger.info(
                                "Tag steering sonic prototype: support=%d cohesion=%.3f weight=%.2f",
                                _n, _cohesion, sonic_tag_weight,
                            )

                base_seed = int(ds_cfg.get("random_seed", 0) or 0)
                seed_epoch_val = int(seed_epoch or 0)
                cluster_seed = base_seed + seed_epoch_val

                # Calculate medoid_top_k based on presence setting (max_artist_fraction)
                # to ensure the playlist has the desired number of seed artist piers
                max_artist_fraction = ds_cfg.get("candidate_pool", {}).get("max_artist_fraction", 0.125)
                target_pier_count = max(3, round(track_count * max_artist_fraction))

                # Predict number of clusters to calculate piers per cluster
                artist_key_norm = normalize_artist_key(artist_name)
                artist_track_count = len(_artist_indices_in_bundle(
                    bundle, artist_name, include_collaborations=include_collaborations
                ))
                predicted_k = _select_k(artist_track_count, style_cfg)

                # Calculate medoid_top_k (piers per cluster) to achieve target pier count
                medoid_top_k_calculated = max(1, math.ceil(target_pier_count / predicted_k))

                # Override with explicit config value or seed_epoch logic if present
                if seed_epoch_val > 0 and style_cfg.medoid_top_k:
                    medoid_top_k = max(1, int(style_cfg.medoid_top_k))
                else:
                    medoid_top_k = medoid_top_k_calculated

                # Tag steering: over-produce medoids per cluster so the tag-weighted
                # allocator (below) has enough tag-ranked candidates to reallocate.
                # Guard MUST match the allocator-branch guard exactly — otherwise a
                # tags+fire+cache-miss run inflates medoid_top_k but falls through to
                # the legacy path, silently changing piers for no benefit.
                if (
                    steering_target is not None
                    and popular_seeds_mode != "fire"
                    and getattr(bundle, "X_genre_dense", None) is not None
                ):
                    medoid_top_k = max(medoid_top_k, target_pier_count)

                logger.info(
                    "Artist presence pier calculation: max_artist_fraction=%.3f target_piers=%d "
                    "predicted_clusters=%d medoid_top_k=%d (track_count=%d)",
                    max_artist_fraction, target_pier_count, predicted_k, medoid_top_k, track_count
                )

                # Popular-seeds activation: when enabled and a Last.fm client exists,
                # override the medoid popularity weight and load per-track popularity
                # values aligned to the bundle. Default path: popularity_values=None
                # (cluster_artist_tracks treats None as no-op, byte-identical to today).
                popularity_values = None
                if popular_seeds_mode in {"on", "fire"} and getattr(self, "lastfm", None) is not None:
                    from datetime import datetime, timezone
                    from src.analyze.popularity_runner import (
                        popularity_cache_db_path,
                        load_artist_popularity_values,
                    )
                    pop_w = float(style_cfg_raw.get("popular_seeds_weight", 1.0))
                    style_cfg = replace(style_cfg, medoid_popularity_weight=pop_w)
                    popularity_values = load_artist_popularity_values(
                        bundle, artist_name, client=self.lastfm,
                        db_path=popularity_cache_db_path(),
                        metadata_db_path=resolve_database_path(self.config),
                        limit=int((self.config.config.get("lastfm", {}) or {}).get("artist_top_tracks_limit", 50)),
                        max_age_days=int(style_cfg_raw.get("popularity_max_age_days", 30)),
                        now_iso=datetime.now(timezone.utc).isoformat(),
                        include_collaborations=include_collaborations,
                    )

                # Scarcity-gated freshness: re-admit the seed artist's recently-played
                # tracks only as needed to fill target_piers (Artist Presence wins over
                # freshness for the seed artist alone). Freshness stays hard elsewhere.
                _relaxed_excluded = None
                if exclude_seed_tracks_from_recency and seed_recency_excluded_ids:
                    from src.playlist.seed_eligibility import seed_recency_exclusion_for_presence
                    # Multi-artist blend (review Finding 4): recency re-admission
                    # must cover every requested chip, not just the primary --
                    # `_early_ma_names` was computed above alongside the thin-
                    # first-chip gate (Finding 3). Scoping this to `artist_name`
                    # alone left chip #2..N's recently-played tracks hard-
                    # excluded, so their groups fell under the cluster floor and
                    # the user saw a false "not enough tracks in your library"
                    # notice for a catalog they own in full. A single-artist call
                    # (no second chip) collapses this to exactly today's set --
                    # `_early_ma_names` is empty, so the loop below runs once,
                    # over `artist_name`, same as the code it replaces.
                    _recency_scope_names = list(dict.fromkeys([artist_name] + _early_ma_names))
                    # Review Finding 7: evaluate re-admission PER CHIP, not
                    # against a pooled fresh count. seed_recency_exclusion_
                    # for_presence's own fresh_count is computed over
                    # whatever id set it is given -- pooling every chip's ids
                    # into one set (the old `_artist_ids`) let a well-stocked
                    # chip's fresh tracks mask a thin chip's total starvation:
                    # Brian Eno (50 fresh) + Harold Budd (8, all played this
                    # week) pooled to fresh_count=50, so the re-admission
                    # early-returned and NONE of Budd's 8 were re-admitted,
                    # starving Budd's group to zero. Looping per chip and
                    # threading the progressively-relaxed set forward keeps
                    # the shared low-level function's signature/behavior
                    # completely unchanged (it is also used by the plain
                    # single-artist caller) -- a single-artist request has
                    # `_early_ma_names` empty, so this loop runs exactly once
                    # over `artist_name` with the SAME inputs the old single
                    # call used, byte-identical.
                    _running_excluded = set(seed_recency_excluded_ids)
                    for _recency_name in _recency_scope_names:
                        _name_indices = list(dict.fromkeys(_artist_indices_in_bundle(
                            bundle, _recency_name, include_collaborations=include_collaborations)))
                        if not _name_indices:
                            continue
                        _name_ids = {str(bundle.track_ids[i]) for i in _name_indices}
                        _name_rank = None
                        if popularity_values is not None:
                            _name_rank = [
                                str(bundle.track_ids[i]) for i in sorted(
                                    _name_indices, key=lambda i: float(popularity_values[i]), reverse=True)
                            ]
                        _running_excluded = seed_recency_exclusion_for_presence(
                            _name_ids, _running_excluded, target_pier_count,
                            readmit_rank=_name_rank,
                        )
                    _relaxed_excluded = _running_excluded or None
                    _readmitted = len(seed_recency_excluded_ids) - len(_relaxed_excluded or set())
                    if _readmitted:
                        logger.info(
                            "Seed presence: re-admitted %d recently-played track(s) across "
                            "%s (evaluated per chip) to fill target_piers=%d (fresh pool was short)",
                            _readmitted, _recency_scope_names, target_pier_count,
                        )

                # --- Tag-first pier member set M (authority on-tag; None => legacy) ---
                _M_ids = None       # track_ids to restrict clustering to (None = legacy full-artist)
                _tag_first_on = bool(_pb_cfg_dict.get("tag_first_pier_selection", True))
                _xgd_bundle = getattr(bundle, "X_genre_dense", None)
                if (
                    _tag_first_on
                    and steering_target is not None
                    and _xgd_bundle is not None
                    and popular_seeds_mode != "fire"
                ):
                    from src.playlist.tag_steering import (
                        resolve_artist_on_tag_membership,
                        build_tag_first_pier_members,
                    )
                    _t2r = {str(t): i for i, t in enumerate(bundle.track_ids)}
                    _membership = resolve_artist_on_tag_membership(
                        _steering_tag_list, artist_name,
                        metadata_db_path=resolve_database_path(self.config),
                        track_id_to_row=_t2r,
                    )
                    if _membership:
                        _combined = np.asarray(_xgd_bundle, dtype=np.float64) @ np.asarray(
                            steering_target, dtype=np.float64)
                        if sonic_tag_affinity is not None:
                            _combined = _combined + float(sonic_tag_weight) * np.asarray(
                                sonic_tag_affinity, dtype=np.float64)
                        _all_artist_idx = _artist_indices_in_bundle(
                            bundle, artist_name, include_collaborations=include_collaborations)
                        _M = build_tag_first_pier_members(
                            _membership, _combined, _all_artist_idx,
                            target_pier_count=target_pier_count,
                            cluster_k_min=int(style_cfg.cluster_k_min),
                            topup_mult=float(_pb_cfg_dict.get("tag_first_topup_mult", 2.0)),
                        )
                        if _M is not None:
                            _M_ids = {str(bundle.track_ids[i]) for i in _M}
                            logger.info(
                                "Tag-first piers: %d authority on-tag member(s) (+top-up to %d) for %s",
                                len(_membership), len(_M), artist_name,
                            )
                    else:
                        logger.info(
                            "Tag-first piers: %s has no authority on-tag tracks for %s — "
                            "legacy tag-skew pier selection.", artist_name, _steering_tag_list,
                        )
                elif _tag_first_on and steering_target is not None and _xgd_bundle is None:
                    logger.warning(
                        "Tag-first piers enabled but X_genre_dense absent — legacy pier selection.")

                # ── Multi-artist blend (spec 2026-07-29) ─────────────────────
                # Owns pier selection outright when 2+ artist groups survive
                # partition: the tag-steering pier-allocation branches and the
                # on-tag anchor injection below are skipped, so two pier
                # selectors never fight (logged below). select_multi_artist_piers
                # has three outcomes: None (fewer than two groups survived --
                # fall through to the unchanged single-artist path below,
                # nothing to explain), a MultiArtistPiers (success -- its piers
                # own ordered_medoids and its relaxations fold into this run's
                # warnings), or MultiArtistBlendFailed (2+ groups survived but
                # none could cluster -- caught explicitly below, its
                # relaxations surfaced, then fall back to single-artist
                # generation). A bare ValueError for a malformed artifact
                # (missing artist_keys/X_sonic) is a data problem, not a
                # "this pairing didn't work" problem -- it must never be
                # swallowed by the broad `except Exception` below, so it is
                # tagged here and re-raised; see that handler for the other
                # half of this contract.
                # Hard minimum-duration gate on PIER candidacy (not just the
                # bridge/candidate pool, which already enforces this via
                # _build_duration_exclusions_for_ds inside
                # _maybe_generate_ds_playlist). A sub-minimum pier -- an
                # interlude, outtake, intro, or skit -- infects the whole
                # segment built around it, so this matters MORE for piers than
                # for bridge tracks. Same config key the bridge side and genre
                # mode already read; no new knob. Enforced once, inside
                # cluster_artist_tracks itself (the single choke point both the
                # single-artist and multi-artist calls below route through),
                # so a future caller cannot bypass it by forgetting a pre-filter.
                _min_pier_duration_seconds = int(
                    self.config.get(
                        "playlists", "min_track_duration_seconds",
                        default=DEFAULT_MIN_TRACK_DURATION_SECONDS,
                    )
                )
                _ma_piers = None
                _multi_artist_relaxations: List[Dict[str, Any]] = []
                _ma_names = [n for n in (artist_names or []) if str(n).strip()]
                if len(_ma_names) >= 2:
                    from src.playlist.multi_artist import (
                        MultiArtistBlendFailed,
                        multi_artist_config_from_ds,
                        select_multi_artist_piers,
                    )
                    _ma_cfg = multi_artist_config_from_ds(ds_cfg)
                    if not _ma_cfg.enabled:
                        logger.warning(
                            "Multi-artist: %d artists requested but "
                            "playlists.ds_pipeline.multi_artist.enabled is false — "
                            "generating from '%s' alone.", len(_ma_names), artist_name,
                        )
                    else:
                        try:
                            _ma_piers = select_multi_artist_piers(
                                bundle=bundle,
                                artist_names=_ma_names,
                                style_cfg=style_cfg,
                                ma_cfg=_ma_cfg,
                                track_count=track_count,
                                max_artist_fraction=max_artist_fraction,
                                random_seed=cluster_seed,
                                include_collaborations=include_collaborations,
                                excluded_track_ids=_relaxed_excluded,
                                metadata_db_path=resolve_database_path(self.config),
                                min_pier_duration_seconds=_min_pier_duration_seconds,
                            )
                        except MultiArtistBlendFailed as _ma_exc:
                            logger.warning(
                                "Multi-artist: blend failed for %s — falling back to "
                                "single-artist generation from '%s': %s",
                                _ma_names, artist_name, _ma_exc,
                            )
                            _multi_artist_relaxations = list(_ma_exc.relaxations)
                            _ma_piers = None
                        except ValueError as _ma_ve:
                            # Malformed artifact -- must propagate loudly, never be
                            # folded into the generic artist-style fallback below.
                            _ma_ve._multi_artist_integrity_error = True
                            raise

                if _ma_piers is not None:
                    if steering_target is not None:
                        logger.info(
                            "Multi-artist owns pier selection — tag-steering pier "
                            "allocation and anchor injection are skipped this run "
                            "(the candidate-pool tag lever is unaffected).",
                        )
                    if popular_seeds_mode in {"on", "fire"}:
                        # Review Finding 9: select_multi_artist_piers has no
                        # popularity term and never receives popularity_values --
                        # a configured knob that cannot act must warn loudly, not
                        # silently no-op (project gotcha). Genuinely popularity-
                        # biased blend piers are a separate, optional enhancement;
                        # this is the required minimum.
                        logger.warning(
                            "Multi-artist: Popular Seeds mode '%s' has no effect on "
                            "blend pier selection — select_multi_artist_piers picks "
                            "piers by sonic/genre overlap only, with no popularity "
                            "term. This dial is a no-op while 2+ artists are blended.",
                            popular_seeds_mode,
                        )
                    ordered_medoids = list(_ma_piers.ordered_medoids)
                    _multi_artist_blocked_keys = _ma_piers.blocked_artist_keys
                    _multi_artist_relaxations = list(_ma_piers.relaxations)
                    # max_artist_fraction means EACH seed artist's share of the
                    # playlist (the same reading Task 5's total_pier_budget = n *
                    # base already applies to the pier budget) -- so the
                    # post-order per-artist cap must scale by the same n (every
                    # surviving group, joint included) or a legitimate N-artist
                    # pier allocation self-reports as "degraded" on every
                    # successful blend (human ruling, task-10 review).
                    #
                    # Review Finding 6: use the SEATED group count, not
                    # len(_ma_piers.groups) -- the latter also counts a group
                    # that survived partition but contributed zero piers
                    # (thin-cluster failure, or allocate_pier_budget's own
                    # want<=0 branch), over-relaxing the cap for a group that
                    # placed no structure at all. Falls back to len(groups)
                    # for a hand-built MultiArtistPiers (tests) that doesn't
                    # set the field.
                    _multi_artist_group_count = (
                        _ma_piers.seated_group_count
                        if _ma_piers.seated_group_count is not None
                        else len(_ma_piers.groups)
                    )

                    # Finding-1 fix (xhigh review): arc-aware terminal-avoidance
                    # is no longer a separate post-hoc reorder here. It used to
                    # run reorder_avoiding_low_support_terminal AFTER
                    # select_multi_artist_piers had already forced the highest
                    # safe artist alternation -- but that helper's preference is
                    # a greedy nearest-neighbour search, which clumps same-artist
                    # piers by construction (the exact reason the forced-
                    # interleaving rewrite exists), so it silently discarded the
                    # alternation just forced, on ~12.5% of two-artist runs. The
                    # preference now lives INSIDE select_multi_artist_piers's own
                    # order_with_alternation call (docs/superpowers/sdd/
                    # xhigh-review-fixes/finding-1-report.md), applied as a
                    # same-alternation-level tie-break, so _ma_piers.ordered_
                    # medoids already reflects it -- nothing left to do here.

                    # Review Finding 2: blend piers must pass the same title-
                    # exclusion filter the single-artist tail applies
                    # (self._filter_title_excluded_bundle_indices, below) --
                    # otherwise a blend medoid matching a user title-exclusion
                    # word seats as a pier and _post_order_validate_ds_output
                    # aborts the WHOLE generation later with no recovery path
                    # (exempt_pier_track_ids only covers the recency check).
                    ordered_medoids = self._filter_title_excluded_bundle_indices(
                        bundle, ordered_medoids, context="artist_style_piers",
                    )
                    if not ordered_medoids:
                        raise ValueError("Multi-artist style piers empty after title exclusions")

                    # Diagnostics-only stand-ins for the single-artist clustering
                    # locals style_summary / the ENABLED log below read: one
                    # "cluster" per artist group, its seated piers as members.
                    # Built AFTER the terminal-avoidance reorder and title filter
                    # above so they reflect the FINAL pier set, not the
                    # pre-adjustment one.
                    clusters = [list(g.indices) for g in _ma_piers.groups]
                    _ma_group_sets = [set(g.indices) for g in _ma_piers.groups]
                    medoids_by_cluster = [
                        [m for m in ordered_medoids if m in gs] for gs in _ma_group_sets
                    ]
                    _tag_anchor_ids = None
                else:
                    _multi_artist_blocked_keys = None
                    _multi_artist_group_count = 1

                if _ma_piers is None:
                    clusters, medoids, medoids_by_cluster, X_norm, support_by_index = cluster_artist_tracks(
                        bundle=bundle,
                        artist_name=artist_name,
                        cfg=style_cfg,
                        random_seed=cluster_seed,
                        medoid_top_k=medoid_top_k,
                        include_collaborations=include_collaborations,
                        excluded_track_ids=_relaxed_excluded,
                        popularity_values=popularity_values,
                        metadata_db_path=resolve_database_path(self.config),
                        steering_target=steering_target,
                        sonic_tag_affinity=sonic_tag_affinity,
                        sonic_tag_weight=sonic_tag_weight,
                        target_pier_count=target_pier_count,
                        restrict_to_track_ids=_M_ids,
                        min_pier_duration_seconds=_min_pier_duration_seconds,
                    )
                    _terminal_avoidance_support = (
                        support_by_index if style_cfg.pier_support_terminal_avoidance else None
                    )
                    # 🔥 Pure-hits piers: override cluster medoids with the artist's top-N
                    # most-popular tracks (selection only — order_clusters still sequences them).
                    if popular_seeds_mode == "fire" and popularity_values is not None:
                        _all_members = [i for _cluster in clusters for i in _cluster]
                        _fire_piers = select_popular_piers(_all_members, popularity_values, target_pier_count)
                        if _fire_piers:
                            logger.info(
                                "Popular Seeds 🔥: overriding %d cluster-medoid piers with top-%d popular tracks",
                                len(medoids), len(_fire_piers),
                            )
                            medoids = _fire_piers
                        else:
                            logger.warning(
                                "Popular Seeds 🔥: no popular piers resolved (uncached artist?) — "
                                "falling back to cluster-medoid piers",
                            )
                    if not medoids:
                        raise ValueError("Style clustering returned no medoids")
                    _xgd = getattr(bundle, "X_genre_dense", None)
                    # `clusters`/`_all_members` are already restricted to M when _M_ids was
                    # set (cluster_artist_tracks(restrict_to_track_ids=_M_ids)), so every
                    # branch below that scores/selects over `clusters` or `_all_members` is
                    # automatically "within M" without further filtering.
                    _all_members = [i for _cluster in clusters for i in _cluster]
                    _on_within_tag = (
                        _M_ids is not None
                        and popular_seeds_mode == "on"
                        and popularity_values is not None
                    )
                    if _on_within_tag:
                        # Tag-first piers (ON): most-popular WITHIN the on-tag member set M.
                        _tag_pop_piers = select_popular_piers(_all_members, popularity_values, target_pier_count)
                        if _tag_pop_piers:
                            logger.info(
                                "Tag-first piers (ON): top-%d popular WITHIN %d on-tag member(s)",
                                len(_tag_pop_piers), len(_all_members),
                            )
                            medoids = _tag_pop_piers
                        else:
                            logger.warning(
                                "Tag-first piers (ON): no popular piers resolved within on-tag "
                                "members — falling back to cluster-medoid piers",
                            )
                        ordered_medoids = _cap_order(
                            medoids, X_norm, target_pier_count, _terminal_avoidance_support
                        )
                    elif (
                        steering_target is not None
                        and popular_seeds_mode != "fire"
                        and _xgd is not None
                    ):
                        # Tag-weighted pier allocation: skew slots toward on-tag clusters
                        # (soft; floor 1 per cluster keeps the arc). Off-tag clusters
                        # (e.g. an artist's interludes) contribute fewer piers. When _M_ids
                        # is set, `clusters` already contains only on-tag members, so this
                        # is tag-first arc-over-M (OFF mode); when _M_ids is None (legacy /
                        # tag_first_pier_selection disabled / no on-tag tracks), this is the
                        # unchanged tag-skew allocation over the full artist catalog.
                        _xgd = np.asarray(_xgd, dtype=float)
                        _tgt = np.asarray(steering_target, dtype=float)
                        cluster_affinities = [
                            (float(np.mean(_xgd[members] @ _tgt))
                             + (sonic_tag_weight * float(np.mean(sonic_tag_affinity[members]))
                                if sonic_tag_affinity is not None else 0.0))
                            if len(members) else 0.0
                            for members in clusters
                        ]
                        pier_tag_skew = float(_pb_cfg_dict.get("pier_tag_skew", 0.6))
                        selected = allocate_piers_by_tag_affinity(
                            medoids_by_cluster, cluster_affinities, target_pier_count, pier_tag_skew,
                        )
                        ordered_medoids = order_clusters(selected, X_norm)
                        if _terminal_avoidance_support is not None:
                            ordered_medoids, _changed = reorder_avoiding_low_support_terminal(
                                ordered_medoids, _terminal_avoidance_support, X_norm
                            )
                            if _changed:
                                logger.info(
                                    "Arc-aware ordering: moved the lowest-support pier off the "
                                    "terminal seat (tag-steering allocation path)",
                                )
                        logger.info(
                            "Tag steering pier allocation: skew=%.2f cluster_affinities=%s selected=%d/%d",
                            pier_tag_skew,
                            [round(a, 3) for a in cluster_affinities],
                            len(selected), len(medoids),
                        )
                    else:
                        ordered_medoids = _cap_order(
                            medoids, X_norm, target_pier_count, _terminal_avoidance_support
                        )

                    ordered_medoids = self._filter_title_excluded_bundle_indices(
                        bundle,
                        ordered_medoids,
                        context="artist_style_piers",
                    )
                    if not ordered_medoids:
                        raise ValueError("Artist style piers empty after title exclusions")

                    # Tag steering on-tag ANCHORS (Phase B): inject representative on-tag tracks as
                    # piers so a sonically-peripheral clique is GUARANTEED to appear (bridges alone
                    # can't place them — see the bridge-side Phase A result). Selection is bridgeable
                    # + tag-central + diverse; gated on steering; capped so interiors aren't starved.
                    _tag_anchor_ids: Optional[Set[str]] = None
                    _anchor_max = int((ds_cfg.get("pier_bridge", {}) or {}).get("tag_steering_anchor_max", 3))
                    if steering_target is not None and _on_tag_track_ids and _anchor_max > 0:
                        from src.playlist.tag_steering import select_on_tag_anchors
                        _on_tag_rows = [_t2r[t] for t in _on_tag_track_ids if t in _t2r]
                        _existing = set(int(m) for m in ordered_medoids)
                        _on_tag_rows = [r for r in _on_tag_rows if r not in _existing]
                        _pbc = (ds_cfg.get("pier_bridge", {}) or {})
                        _anchors = select_on_tag_anchors(
                            on_tag_indices=_on_tag_rows,
                            pier_indices=list(ordered_medoids),
                            X_sonic=getattr(bundle, "X_sonic", None),
                            tag_centrality=sonic_tag_affinity,   # centered sonic affinity to the tag prototype (or None)
                            artist_keys=bundle.track_artists,
                            track_ids=bundle.track_ids,
                            max_anchors=_anchor_max,
                            min_bridge=float(_pbc.get("tag_steering_anchor_min_bridge", 0.35)),
                            per_artist=int(_pbc.get("tag_steering_anchor_per_artist", 1)),
                        )
                        if _anchors:
                            _cap = int(target_pier_count) + _anchor_max
                            ordered_medoids = (list(ordered_medoids) + _anchors)[:_cap]
                            logger.info(
                                "Tag steering on-tag anchors: injected %d on-tag pier(s) across %d artist(s): %s",
                                len(_anchors), len({str(bundle.track_artists[a]) for a in _anchors}),
                                [str(bundle.track_ids[a]) for a in _anchors],
                            )
                            # Hand the anchors' identity to the builder so it places them
                            # in gaps rather than re-ordering them as co-equal piers.
                            # Read back from ordered_medoids, NOT from _anchors: the
                            # `[:_cap]` truncation above can drop the tail.
                            _capped = set(int(m) for m in ordered_medoids)
                            _tag_anchor_ids = {
                                str(bundle.track_ids[a]) for a in _anchors if int(a) in _capped
                            }
                        else:
                            logger.info(
                                "Tag steering on-tag anchors: 0 bridgeable on-tag tracks (min_bridge=%.2f) — "
                                "no anchors injected (Phase-A bridges only).",
                                float(_pbc.get("tag_steering_anchor_min_bridge", 0.35)),
                            )

                # Global admission floor (same as DS candidate admission) --
                # kept as a diagnostic value (global_sonic_floor below) even
                # though it no longer gates a hand-built external pool: Phase 1
                # Task 8 deleted build_balanced_candidate_pool (the per-cluster
                # sonic-neighbor pool that used to hard-clamp Artist mode's
                # allowed_track_ids); corridor pooling's library-wide eligible
                # universe replaces it.
                min_sonic = get_min_sonic_similarity(ds_cfg.get("candidate_pool", {}), cohesion_mode_effective)
                artist_key_norm = normalize_artist_key(artist_name)

                genre_neighbor_pool: List[str] = []
                if style_cfg.genre_neighbor_pool_enabled:
                    genre_method_cfg = (
                        self.config.get("playlists", "genre_similarity", default={}) or {}
                    ).get("method", "ensemble")
                    genre_neighbor_pool = build_genre_neighbor_candidate_pool(
                        bundle=bundle,
                        pier_indices=ordered_medoids,
                        artist_key=artist_key_norm,
                        pool_size=style_cfg.genre_neighbor_pool_size,
                        min_similarity=style_cfg.genre_neighbor_min_similarity,
                        min_confidence=style_cfg.genre_neighbor_min_confidence,
                        compatible_threshold=style_cfg.genre_neighbor_compatible_threshold,
                        conflict_threshold=style_cfg.genre_neighbor_conflict_threshold,
                        genre_method=genre_method_cfg or "ensemble",
                        artist_name=artist_name,
                        include_collaborations=include_collaborations,
                    )
                # Internal connectors disabled for Artist mode - seed artist should ONLY appear as piers
                internal_connector_ids = []
                pier_ids = [str(bundle.track_ids[m]) for m in ordered_medoids]
                if steering_target is not None and getattr(bundle, "X_genre_dense", None) is not None:
                    _pier_aff = [
                        round(float(np.dot(bundle.X_genre_dense[m], steering_target)), 3)
                        for m in ordered_medoids
                    ]
                    logger.info("Tag steering piers: affinity per selected pier = %s", _pier_aff)
                if popular_seeds_mode in {"on", "fire"}:
                    # Diagnostic: log where each chosen pier sits on the artist's
                    # Last.fm popularity list (the cache is warm from the lazy fetch).
                    from src.analyze.popularity_runner import (
                        popularity_cache_db_path,
                        log_seed_popularity,
                    )
                    from src.playlist.artist_style import _load_albums_for_indices
                    _titles = getattr(bundle, "track_titles", None)
                    pier_titles = [
                        str(_titles[m]) if _titles is not None else "" for m in ordered_medoids
                    ]
                    # Albums so version preference can tell a live take from the
                    # studio cut -- most live recordings carry a clean title and
                    # declare themselves only in the album.
                    _pier_albums_by_idx = _load_albums_for_indices(
                        bundle, [int(m) for m in ordered_medoids],
                        resolve_database_path(self.config),
                    )
                    pier_albums = [
                        _pier_albums_by_idx.get(int(m), "") for m in ordered_medoids
                    ]
                    log_seed_popularity(
                        artist_name, pier_ids, pier_titles,
                        db_path=popularity_cache_db_path(), pier_albums=pier_albums,
                    )
                # Tag-steering membership rescue: guarantee the authority's on-tag tracks
                # are candidates even if the artist-genre gates (keyed on the SEED's genre
                # profile, not the requested tag) would exclude them. Downstream DS-pool
                # gates + the sonic pool lever then admit/rank within the universe.
                _rescued_on_tag = [
                    tid for tid in _on_tag_track_ids
                    if tid not in set(pier_ids + genre_neighbor_pool)
                ]
                if _rescued_on_tag:
                    logger.info(
                        "Tag steering allowed-set rescue: +%d authority on-tag tracks into the "
                        "candidate universe (bypassing the seed-artist genre gate).",
                        len(_rescued_on_tag),
                    )
                style_allowed_track_ids = list(dict.fromkeys(
                    pier_ids + genre_neighbor_pool
                    + _rescued_on_tag + list(internal_connector_ids or [])
                ))
                if not style_allowed_track_ids:
                    raise ValueError("Artist style allowed pool empty")
                # Phase 1 Task 8 fix: style_allowed_track_ids stays as the
                # gate/diagnostics value above (never empty once clustering
                # succeeds), but is NO LONGER passed as the DS call's
                # allowed_track_ids restriction -- doing so was an
                # unintended pool-starvation regression this task
                # introduced: restrict_bundle's hard clamp (core.py) runs
                # BEFORE corridor's eligible-universe build ever sees the
                # bundle, so a narrow style_allowed_track_ids (now missing
                # build_balanced_candidate_pool's deleted per-cluster
                # external pool, which used to be the bulk of this list)
                # amputated the manifold corridor is supposed to scan in
                # full -- exactly the M1 pattern
                # docs/archive/research/POOL_STARVATION_RESEARCH_2026-07-12.md diagnoses.
                # None = unrestricted; corridor's own eligible universe +
                # genre-mode-keyed relevance mask + duration/title hygiene
                # are the admission mechanism now. Piers still flow in via
                # style_seed_track_id/style_anchor_ids below, independently
                # of this.
                style_ds_allowed_track_ids = None

                style_seed_track_id = pier_ids[0]
                style_anchor_ids = pier_ids[1:]
                style_anchor_tracks = [
                    {
                        "rating_key": str(bundle.track_ids[m]),
                        "title": str(bundle.track_titles[m] or ""),
                        "artist": str(bundle.track_artists[m] or artist_name),
                    }
                    for m in ordered_medoids
                ]
                style_summary = {
                    "artist": str(artist_name),
                    "cohesion_mode": str(cohesion_mode_effective),
                    "sonic_variant": str(getattr(bundle, "sonic_variant", None)),
                    "seed_epoch": int(seed_epoch or 0),
                    "medoid_top_k": int(medoid_top_k),
                    "global_sonic_floor": float(min_sonic) if min_sonic is not None else None,
                    "clusters": [
                        {
                            "cluster_index": int(i),
                            "artist_track_count": int(len(members)),
                            "pier_track_ids": [str(bundle.track_ids[p]) for p in (medoids_by_cluster[i] if i < len(medoids_by_cluster) else [])],
                        }
                        for i, members in enumerate(clusters)
                    ],
                    "ordered_piers": [
                        {
                            "track_id": str(bundle.track_ids[m]),
                            "artist": str(bundle.track_artists[m] or artist_name),
                            "title": str(bundle.track_titles[m] or ""),
                        }
                        for m in ordered_medoids
                    ],
                    "allowed_ids_count": int(len(style_allowed_track_ids)),
                    "genre_neighbor_pool_count": int(len(genre_neighbor_pool)),
                    "internal_connectors_count": int(len(internal_connector_ids or [])),
                }
                center_transitions = bool(ds_cfg.get("center_transitions", False)) or bool(
                    ds_cfg.get("constraints", {}).get("center_transitions", False)
                )
                ds_defaults = default_ds_config(cohesion_mode_effective, playlist_len=track_count, overrides=ds_cfg)
                pb_tuning = resolve_pier_bridge_tuning(ds_cfg, cohesion_mode_effective)

                # Artist-style can override per-mode pier-bridge weights, but defaults
                # should follow the global pier-bridge tuning for the mode.
                weight_bridge = float(pb_tuning["weight_bridge"])
                weight_transition = float(pb_tuning["weight_transition"])
                weights_raw = style_cfg_raw.get("bridge_score_weights")
                if isinstance(weights_raw, dict):
                    by_mode = weights_raw.get(cohesion_mode_effective)
                    if isinstance(by_mode, dict):
                        weight_bridge = float(by_mode.get("bridge", weight_bridge))
                        weight_transition = float(by_mode.get("transition", weight_transition))
                    else:
                        weight_bridge = float(weights_raw.get("bridge", weight_bridge))
                        weight_transition = float(weights_raw.get("transition", weight_transition))

                genre_tiebreak_weight = float(
                    style_cfg_raw.get("genre_tiebreak_weight", pb_tuning["genre_tiebreak_weight"])
                )
                bridge_floor = float(pb_tuning["bridge_floor"])
                bridge_floor_raw = style_cfg_raw.get("bridge_floor")
                if isinstance(bridge_floor_raw, dict):
                    mode_val = bridge_floor_raw.get(cohesion_mode_effective)
                    if isinstance(mode_val, (int, float)):
                        bridge_floor = float(mode_val)
                elif isinstance(bridge_floor_raw, (int, float)):
                    bridge_floor = float(bridge_floor_raw)

                # Oops, All Bangers: three-stop popularity mode -> beam penalty strength.
                # Config-tunable (not in the GUI): playlists.bangers.strength_{on,oops}.
                # NOTE: this is the beam-penalty lever (re-ranks within the pool); the real
                # "only bangers" lever is the popularity admission gate (separate work).
                _bangers_cfg = self.config.get("playlists", "bangers", default={}) or {}
                _pop_strength = {
                    "off": 0.0,
                    "on": float(_bangers_cfg.get("strength_on", 0.25)),
                    "oops": float(_bangers_cfg.get("strength_oops", 0.60)),
                }.get(str(popularity_mode or "off"), 0.0)
                _pop_rank_cutoff = _resolve_popularity_rank_cutoff(popularity_mode, _bangers_cfg)

                pier_cfg = _build_artist_pier_config(
                    pb_tuning=pb_tuning,
                    ds_defaults=ds_defaults,
                    ds_cfg=ds_cfg,
                    weight_bridge=weight_bridge,
                    weight_transition=weight_transition,
                    genre_tiebreak_weight=genre_tiebreak_weight,
                    bridge_floor=bridge_floor,
                    popularity_penalty_strength=_pop_strength,
                    popularity_rank_cutoff=_pop_rank_cutoff,
                )
                # Roam corridors (Phase-1): the artist path builds PierBridgeConfig
                # explicitly, so it must apply the roam override itself (no-op if absent).
                pier_cfg = replace(
                    pier_cfg, **roam_kwargs_from_dict((ds_cfg.get("pier_bridge") or {}).get("roam"))
                )
                # Multi-artist blend (design spec §3.7): every chip artist is
                # disallowed in ALL interiors, not just a pier's own adjacent
                # segments -- disallow_pier_artists_in_interiors only covers the
                # latter. _build_artist_pier_config never threads
                # disallow_seed_artist_in_interiors (single-artist Artist mode
                # leaves it at the PierBridgeConfig default of False), so this
                # override is scoped to the multi-artist branch only and leaves
                # single-artist behavior untouched.
                if _multi_artist_blocked_keys:
                    pier_cfg = replace(pier_cfg, disallow_seed_artist_in_interiors=True)
                    logger.info(
                        "Multi-artist: disallow_seed_artist_in_interiors=True for %d "
                        "blocked artist key(s) — the chips are the structure, the fill "
                        "is everything else.",
                        len(_multi_artist_blocked_keys),
                    )

                using_artist_style = True
                pool_source = "artist_style"
                logger.info(
                    "Artist style mode ENABLED: artist=%s cohesion_mode=%s clusters=%d piers=%d allowed_ids=%d internal_connectors=%d",
                    artist_name,
                    cohesion_mode_effective,
                    len(clusters),
                    len(ordered_medoids),
                    len(style_allowed_track_ids),
                    len(internal_connector_ids or []),
                )
            except Exception as exc:
                if getattr(exc, "_multi_artist_integrity_error", False):
                    # Tagged above: a malformed artifact (missing artist_keys/
                    # X_sonic) is a data problem, not a "fall back to legacy"
                    # situation -- must propagate loudly, not be absorbed here.
                    raise
                logger.warning(
                    "Artist style mode fallback to legacy (reason=%s)",
                    exc,
                    exc_info=True,
                )
                using_artist_style = False
                pool_source = "legacy_fallback"

        fallback_used = False
        if using_artist_style and style_seed_track_id and style_allowed_track_ids:
            # Try with genre gating first, fallback to no-genre-gate mode if genre isolation detected
            try:
                ds_tracks = self._maybe_generate_ds_playlist(
                    seed_track_id=style_seed_track_id,
                    target_length=track_count,
                    mode_override=cohesion_mode_effective,
                    seed_artist=artist_name,
                    allowed_track_ids=style_ds_allowed_track_ids,
                    excluded_track_ids=excluded_ids or None,
                    anchor_seed_tracks=style_anchor_tracks,
                    anchor_seed_ids=style_anchor_ids,
                    pier_bridge_config=pier_cfg,
                    internal_connector_ids=internal_connector_ids,
                    internal_connector_max_per_segment=style_cfg.internal_connector_max_per_segment,
                    internal_connector_priority=style_cfg.internal_connector_priority,
                    artist_style_enabled=True,
                    artist_playlist=True,
                    pool_source=pool_source,
                    dry_run=bool(dry_run),
                    audit_context_extra={"style_summary": style_summary},
                    tag_anchor_track_ids=_tag_anchor_ids,
                    seed_artist_keys_override=_multi_artist_blocked_keys,
                    multi_artist_group_count=_multi_artist_group_count,
                )
            except ValueError as e:
                error_msg = str(e)
                # Catch any pool-too-small infeasibility: pool_after_gate N < interior_len M
                if "pool_after_gate" in error_msg and "interior_len" in error_msg:
                    logger.warning(
                        "❌ Candidate pool too small for '%s': %s",
                        artist_name, error_msg.split('\n')[0]
                    )
                    logger.info(
                        "🔄 Fallback: Retrying without genre gating (artist=%s, mode=%s)",
                        artist_name,
                        cohesion_mode_effective
                    )

                    # Disable genre gating via playlists.genre_similarity.enabled (the key
                    # _maybe_generate_ds_playlist actually reads).
                    gs_cfg = self.config.config.setdefault("playlists", {}).setdefault("genre_similarity", {})
                    original_gate_enabled = gs_cfg.get("enabled", True)
                    try:
                        gs_cfg["enabled"] = False

                        ds_tracks = self._maybe_generate_ds_playlist(
                            seed_track_id=style_seed_track_id,
                            target_length=track_count,
                            mode_override=cohesion_mode_effective,
                            seed_artist=artist_name,
                            allowed_track_ids=style_ds_allowed_track_ids,
                            excluded_track_ids=excluded_ids or None,
                            anchor_seed_tracks=style_anchor_tracks,
                            anchor_seed_ids=style_anchor_ids,
                            pier_bridge_config=pier_cfg,
                            internal_connector_ids=internal_connector_ids,
                            internal_connector_max_per_segment=style_cfg.internal_connector_max_per_segment,
                            internal_connector_priority=style_cfg.internal_connector_priority,
                            artist_style_enabled=True,
                            artist_playlist=True,
                            pool_source=pool_source,
                            dry_run=bool(dry_run),
                            audit_context_extra={"style_summary": style_summary},
                            tag_anchor_track_ids=_tag_anchor_ids,
                            seed_artist_keys_override=_multi_artist_blocked_keys,
                            multi_artist_group_count=_multi_artist_group_count,
                        )
                        fallback_used = True
                        logger.warning(
                            "✓ Fallback succeeded: Generated playlist for '%s' without genre filtering (quality may be lower)",
                            artist_name
                        )
                    finally:
                        gs_cfg["enabled"] = original_gate_enabled
                else:
                    # Different error, re-raise
                    raise
        else:
            logger.info("Artist style mode DISABLED: using legacy seed selection")
            for i, seed_track in enumerate(seed_tracks):
                seed_id = seed_track.get('rating_key')
                if not seed_id:
                    continue
                try:
                    ds_tracks = self._maybe_generate_ds_playlist(
                        seed_track_id=seed_id,
                        target_length=track_count,
                        mode_override=cohesion_mode_effective,
                        seed_artist=artist_name,
                        allowed_track_ids=allowed_track_ids or None,
                        excluded_track_ids=excluded_ids or None,
                        anchor_seed_tracks=seed_tracks,  # Pass full seed track info for title+artist resolution
                        anchor_seed_ids=anchor_seed_ids_override,
                        artist_style_enabled=False,
                        artist_playlist=True,
                        pool_source=pool_source,
                        dry_run=bool(dry_run),
                    )
                    if i > 0:
                        logger.info(f"Successfully used alternative seed #{i+1}: {seed_track.get('artist')} - {seed_track.get('title')}")
                    break  # Success!
                except ValueError as e:
                    if "not found in artifact" in str(e):
                        last_error = e
                        logger.debug(f"Seed #{i+1} not in artifact, trying next seed...")
                        continue
                    else:
                        raise  # Re-raise if it's a different error

        if ds_tracks is None:
            # All seeds failed - provide helpful error
            raise ValueError(
                f"None of the {len(seed_tracks)} seed tracks for '{artist_name}' were found in the current "
                f"sonic artifact. Two likely causes: (1) these tracks haven't been analyzed yet — run "
                f"'python scripts/analyze_library.py' (or click \"Analyze Library\" in the GUI) to extract "
                f"sonic features and rebuild the artifact; or (2) the artifact was rebuilt but this process "
                f"is still holding an older copy in memory — restart the GUI/worker to pick up the rebuild."
            )

        # Review Finding 5: fold pier-selection-time multi-artist relaxations
        # (dropped chips, thin-group failures, low-overlap notice) into this
        # run's relaxation list -- the same list the web GUI's
        # RelaxationNotice reads (worker.py filters playlist_stats.playlist.
        # warnings for type=="relaxation"). Deliberately placed here, at the
        # reconvergence point of the artist-style and legacy branches (both
        # set ds_tracks before the check above), rather than nested inside
        # `if using_artist_style ...:` -- MultiArtistBlendFailed's relaxations
        # are stashed at the point the blend fails, but generation continues
        # via the single-artist artist-style fallback in the SAME branch. If
        # that fallback then also raised (any exception, not just the
        # pool-too-small ValueError this branch already retries), the broad
        # `except Exception` around the artist-style block sets
        # using_artist_style=False and reruns through the `else:` legacy
        # branch instead -- merging only inside `if using_artist_style:` would
        # have discarded every relaxation collected so far the instant that
        # happened, silently defeating the exact plumbing that exists to
        # explain a blend failure to the user.
        if _multi_artist_relaxations and self._last_ds_report is not None:
            _pstats = self._last_ds_report.setdefault("playlist_stats", {})
            _playlist_stats = _pstats.setdefault("playlist", {})
            _playlist_stats["warnings"] = (
                list(_playlist_stats.get("warnings") or []) + _multi_artist_relaxations
            )
            logger.info(
                "Multi-artist: merged %d relaxation(s) into this run's warnings.",
                len(_multi_artist_relaxations),
            )

        # Skip seed insertion for pier-bridge mode - pier-bridge already handles seed placement
        # and only includes seeds that were found in the artifact bundle
        last_report = getattr(self, "_last_ds_report", None) or {}
        is_pier_bridge = (last_report.get("metrics") or {}).get("strategy") == "pier_bridge"

        # Post-order validation ONLY (no filtering/removal/reordering allowed).
        # Recency exclusions must be applied pre-order via DS `excluded_track_ids`.
        audit_path = None
        try:
            audit_path = (
                (getattr(self, "_last_ds_report", None) or {}).get("playlist_stats") or {}
            ).get("playlist", {}).get("audit_path")
        except Exception:
            audit_path = None

        pier_tracks_for_exemption = (
            style_anchor_tracks if (using_artist_style and style_anchor_tracks) else seed_tracks
        )
        exempt_pier_ids = {
            str(t.get("rating_key"))
            for t in (pier_tracks_for_exemption or [])
            if t.get("rating_key")
        }
        self._post_order_validate_ds_output(
            ordered_tracks=ds_tracks,
            expected_length=track_count,
            excluded_track_ids=set(excluded_ids or set()),
            exempt_pier_track_ids=exempt_pier_ids,
            audit_path=str(audit_path) if audit_path else None,
        )

        if is_pier_bridge:
            final_tracks = ds_tracks
            logger.debug("Pier-bridge mode: no post-order filtering (validation only).")
        else:
            final_tracks = self._ensure_seed_tracks_present(seed_tracks, ds_tracks, track_count)

        # Reuse final DS edges/identities when the order is unchanged; refresh
        # through the same canonical contract if content actually changed.
        if getattr(self, "_last_ds_report", None):
            finalize_playlist_report(
                self._last_ds_report, final_tracks, edge_scorer=self._compute_edge_scores_from_artifact, verbose=verbose,
            )
            if os.environ.get("PLAYLIST_DIAG_RECENCY"):
                logger.info("Recency diag: post-order filtering disabled; no edge diff computed.")
        title = f"Auto: {artist_name}"
        self._print_playlist_report(
            final_tracks, artist_name=artist_name, dynamic=dynamic, verbose_edges=verbose,
            seed_artist_names=[n for n in (artist_names or []) if str(n or "").strip()] or None,
        )

        _swap_log = (
            (self._last_ds_report.get("playlist_stats") or {})
            .get("playlist", {})
            .get("edge_repair_swap_log")
            if getattr(self, "_last_ds_report", None)
            else None
        )
        if _swap_log:
            from src.playlist.reporter import emit_edge_repair_log as _emit_repair_log
            _emit_repair_log(_swap_log)

        # Diagnostic: per-edge audit table (opt-in via emit_selected_edge_audit: true in config)
        if bool(getattr(self, "_last_ds_report", {}) and self._last_ds_report.get("emit_selected_edge_audit", False)):
            from src.playlist.reporter import emit_selected_edge_audit as _emit_edge_audit
            _beam_comps = (
                (self._last_ds_report.get("playlist_stats") or {})
                .get("playlist", {})
                .get("beam_edge_components")
            )
            _audit_rows = _build_edge_audit_rows(
                edge_scores_list=self._last_ds_report.get("edge_scores") or [],
                tracks=final_tracks,
                transition_floor=float(self._last_ds_report.get("transition_floor") or 0.20),
                beam_components=_beam_comps or None,
                artifact_path=self._last_ds_report.get("artifact_path"),
            )
            _emit_edge_audit(
                _audit_rows,
                transition_floor=float(self._last_ds_report.get("transition_floor") or 0.20),
            )

        # Add fallback info if genre-gating was bypassed
        result = {
            'title': title,
            'name': title,
            'artists': (artist_name,),
            'genres': [],
            'tracks': final_tracks,
            'track_ids': [str(t.get('rating_key') or t.get('track_id') or '') for t in final_tracks],
            'ds_report': getattr(self, "_last_ds_report", None),
            **self._invariant_result_fields(),
        }
        if fallback_used:
            result['genre_gate_fallback'] = True
            result['quality_warning'] = f"{artist_name}'s genres are isolated from your library - playlist generated without genre filtering"
        return result

    @staticmethod
    def _genre_pool_threshold(gp_cfg: dict, cohesion_mode: Optional[str]) -> float:
        """Similarity threshold for the genre bridge pool, keyed by cohesion mode."""
        key = f"similarity_threshold_{cohesion_mode or 'dynamic'}"
        default = {
            "strict": 0.50, "narrow": 0.42, "dynamic": 0.35, "discover": 0.20,
        }.get(cohesion_mode or "dynamic", 0.35)
        return float(gp_cfg.get(key, default))

    def _eligible_character_tracks(self, shortlist, db_path, ds_cfg):
        """Apply hard library and recency exclusions before choosing automatic anchors."""
        from src.playlist.live_albums import compute_live_ban, get_active_registry

        track_ids = shortlist.track_ids
        tracks = [
            track for start in range(0, len(track_ids), 900)
            for track in self.library.get_tracks_by_ids(list(track_ids[start:start + 900]))
        ]
        tracks = self._filter_title_excluded_tracks(tracks, context="genre_character_candidates")
        if (ds_cfg.get("candidate_pool") or {}).get("exclude_live_albums", True):
            banned = compute_live_ban(db_path, get_active_registry()).banned_track_ids
            tracks = [track for track in tracks if str(track["rating_key"]) not in banned]
        if self.lastfm and self.config.recently_played_filter_enabled:
            try:
                scrobbles = self._get_lastfm_scrobbles_raw(use_cache=True)
            except Exception as exc:
                logger.warning("Last.FM scrobble fetch failed; skipping genre recency filter (%s)", exc)
            else:
                excluded = self._compute_excluded_from_scrobbles(
                    tracks, scrobbles, self.config.recently_played_lookback_days, seed_id=None,
                )
                tracks = [track for track in tracks if str(track["rating_key"]) not in excluded]
        return tracks

    def _finish_genre_playlist(self, resolution, tracks, *, dynamic, verbose):
        logger.info("Generated %d tracks for genre '%s'", len(tracks), resolution.name)
        self._print_playlist_report(tracks, artist_name=None, dynamic=dynamic, verbose_edges=verbose)
        title = f"Auto: {resolution.name.title()}"
        return {
            "title": title,
            "name": title,
            "artists": tuple(set(t.get("artist") for t in tracks if t.get("artist"))),
            "genres": [resolution.name],
            "tracks": tracks,
            "track_ids": [str(t.get("rating_key") or t.get("track_id") or "") for t in tracks],
            "ds_report": self._last_ds_report,
            **self._invariant_result_fields(),
        }

    def create_playlist_for_genre(
        self,
        genre_name: Optional[str] = None,
        track_count: int = 30,
        dynamic: bool = False,
        dry_run: bool = False,
        verbose: bool = False,
        cohesion_mode_override: Optional[str] = None,
        genre: Optional[str] = None,
        num_tracks: Optional[int] = None,
        mode: Optional[str] = None,
        random_seed: Optional[int] = None,
        seed_epoch: int = 0,
        genre_strategy: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Create a single playlist for a specific genre without requiring listening history.

        Selects for the requested genre's sonic character by default. The
        related-genre strategy uses the taxonomy-similarity pool.

        Args:
            genre_name: Name of the genre to create playlist for
            track_count: Target number of tracks in playlist
            dynamic: Use dynamic mode (lower genre similarity threshold)
            dry_run: Preview mode (for testing)
            verbose: Enable verbose edge scoring output
            cohesion_mode_override: Override cohesion mode (strict/narrow/dynamic/discover)
            seed_epoch: Rotates each cluster's ranked pier candidates ("give me
                another one") while staying reproducible per (genre, epoch).
            genre_strategy: Optional per-request override, "character" or "related".

        Returns:
            Playlist dictionary with tracks and metadata, or None if unable to create
        """
        import re
        import sqlite3
        from contextlib import closing
        from pathlib import Path

        from src.analyze.popularity_runner import artist_prominence, popularity_cache_db_path
        from src.playlist import genre_mode
        from src.playlist.filtering import is_valid_duration
        from src.playlist.pier_bridge.taxonomy_steering import get_taxonomy_steering

        if genre_name is None:
            genre_name = genre
        if genre_name is None:
            raise ValueError("genre_name is required")
        if num_tracks is not None:
            track_count = num_tracks
        if mode is not None:
            cohesion_mode_override = mode
            dynamic = mode == "dynamic"
        if random_seed is not None:
            self.config.config.setdefault("playlists", {}).setdefault("ds_pipeline", {})["random_seed"] = random_seed

        # Resolve the effective cohesion mode ONCE, before anything derived from it
        # (the bridge-pool threshold below, and the DS/beam mode_override further
        # down) so the pool and the beam always agree. cohesion_mode_override is
        # None on a plain `--genre` CLI call with no `--cohesion-mode` flag, in
        # which case this falls back to the persisted playlists.cohesion_mode —
        # computing this fresh a second time later (from the raw override alone)
        # would silently re-diverge from that fallback for every non-dynamic
        # config, which is exactly the "configured knob that can't act" failure
        # mode this project treats as a bug, not a nit.
        playlists_cfg = self.config.config.get("playlists", {}) or {}
        cohesion_mode_effective = cohesion_mode_override or ("dynamic" if dynamic else resolve_cohesion_mode(playlists_cfg))

        gp_cfg = self.config.get("playlists", "genre_playlist", default={}) or {}
        ds_cfg = self.config.get('playlists', 'ds_pipeline', default={}) or {}
        db_path = resolve_database_path(self.config)
        strategy = genre_strategy or gp_cfg.get("strategy", "character")
        if strategy not in ("character", "related"):
            raise ValueError("playlists.genre_playlist.strategy must be 'character' or 'related'.")
        if track_count < 1:
            raise ValueError("A genre playlist needs a positive track count.")
        self._last_ds_report = None
        self._last_invariant_warnings = []
        min_duration = int(self.config.get(
            "playlists", "min_track_duration_seconds", default=DEFAULT_MIN_TRACK_DURATION_SECONDS,
        ))
        max_duration = int(self.config.get("playlists", "max_track_duration_seconds", default=720))
        threshold_used = None
        _sims = {}

        # Resolve the published family before any audio scoring.
        conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            resolution = genre_mode.resolve_genre_query(conn, genre_name)
            if resolution is None:
                logger.warning(
                    "Genre '%s' did not resolve to a canonical taxonomy genre.", genre_name
                )
                return None
            logger.info(
                "Creating playlist for genre: %s (canonical: %s / %s)",
                genre_name, resolution.name, resolution.genre_id,
            )

            # A track tagged `classic soul` IS soul: membership is the genre plus
            # its transitive is_a descendants, read from the YAML taxonomy (the
            # published tables lag it). Inert for leaf genres — they have no
            # children — so this cannot regress a genre that already worked.
            family_ids = genre_mode.genre_family_ids(conn, resolution.genre_id)
            logger.info(
                "stage=genre_seeds | genre=%s family=%d genre(s)%s",
                resolution.genre_id, len(family_ids),
                "" if len(family_ids) <= 1 else
                ": " + ", ".join(sorted(family_ids - {resolution.genre_id})[:12])
                + ("…" if len(family_ids) > 13 else ""),
            )

            seed_member_ids = genre_mode.seed_member_track_ids(conn, family_ids)
            if self.radio_excluded_track_ids:
                seed_member_ids = seed_member_ids - self.radio_excluded_track_ids
            if not seed_member_ids or (strategy == "related" and len(seed_member_ids) < 4):
                logger.warning(
                    "Genre '%s' has only %d published tracks for strategy=%s.",
                    resolution.name, len(seed_member_ids), strategy,
                )
                return None

            pool_ids = seed_member_ids
            if strategy == "related":
                pool_ids, _sims, threshold_used = genre_mode.resolve_pool_with_relaxation(
                    conn, get_taxonomy_steering(), family_ids, resolution.name,
                    start_threshold=self._genre_pool_threshold(gp_cfg, cohesion_mode_effective),
                    steps=gp_cfg.get("relaxation_steps", [0.35, 0.20, 0.10]),
                    min_tracks=max(int(track_count) * 8, 200),
                )
                if self.radio_excluded_track_ids:
                    pool_ids = pool_ids - self.radio_excluded_track_ids
        finally:
            conn.close()

        # --- Load the sonic artifact bundle (same accessor artist mode uses) ---
        artifact_path = ds_cfg.get("artifact_path")
        if not artifact_path:
            raise ValueError(
                "playlists.ds_pipeline.artifact_path is not configured; genre mode "
                "requires the sonic artifact to cluster and score seeds."
            )
        bundle = load_artifact_bundle(artifact_path)
        shortlist = None
        character_tracks = []
        if strategy == "character":
            from src.playlist.genre_character import CharacterSettings, load_character_profile
            from src.playlist.genre_character_order import order_short_genre

            settings = CharacterSettings.from_config(gp_cfg.get("character") or {})
            profile = load_character_profile(
                db_path, artifact_path, self.config.get("artifacts", "sonic_variant_override", default=None),
                family_ids, resolution.name, min_seconds=max(47, min_duration), max_seconds=max_duration,
            )
            shortlist = profile.shortlist(track_count, settings, excluded_track_ids=self.radio_excluded_track_ids)
            character_tracks = self._eligible_character_tracks(shortlist, db_path, ds_cfg)
            pool_ids = {str(t["rating_key"]) for t in character_tracks}
            seed_member_ids = pool_ids.intersection(shortlist.anchors(track_count))
            scope = shortlist.diagnostics(pool_ids)
            logger.info(
                "stage=genre_character | genre=%s refs=%d ref_artists=%d held_out_auc=%s"
                " pool=%d tagged=%d established_artist=%d discovery=%d fallback=%s",
                resolution.genre_id, profile.reference_tracks, profile.reference_artists, profile.validation_auc,
                len(pool_ids), scope["tagged"], scope["established_artist"], scope["discovery"], profile.fallback_reason,
            )
            if not pool_ids:
                logger.warning("Genre '%s' has no playable character candidates after filters.", resolution.name)
                return None

        def finish_character(tracks, *, short=False):
            if shortlist is not None:
                report = self._last_ds_report or {}
                stats = report.setdefault("playlist_stats", {}).setdefault("playlist", {})
                selected = shortlist.diagnostics(str(t["rating_key"]) for t in tracks)
                stats["genre_character"] = {
                    **selected, "short_playlist": short and len(tracks) < track_count, "requested": track_count,
                    "published_only": profile.fallback_reason is not None,
                }
                report["replacement_track_ids"] = [str(t["rating_key"]) for t in character_tracks]
                logger.info("stage=genre_character | genre=%s emitted=%d coverage=%s short=%s",
                            resolution.genre_id, len(tracks), selected, short)
                self._last_ds_report = report
            return self._finish_genre_playlist(resolution, tracks, dynamic=dynamic, verbose=verbose)

        def short_character():
            if shortlist is None:
                return None
            overrides = build_ds_overrides(ds_cfg)
            tracks, report = order_short_genre(
                bundle=bundle, candidates=character_tracks, target=min(settings.short_length, track_count),
                requested=track_count, artifact_path=artifact_path, db_path=db_path,
                cohesion_mode=cohesion_mode_effective,
                pace_mode=str(playlists_cfg.get("pace_mode") or "dynamic"), overrides=overrides,
                seed_epoch=int(seed_epoch or 0), seed_member_ids=seed_member_ids,
            )
            if not tracks:
                return None
            report["pier_seed_ids"] = anchor_ids_for_report(seed_member_ids)  # no pipeline run: the shortlist anchors
            self._last_ds_report = report
            self._last_invariant_warnings = []
            return finish_character(tracks, short=True)

        if shortlist is not None:
            thin = len(pool_ids) < track_count * 3 and scope["distinct_artists"] < track_count
            if thin or track_count < 3:
                return short_character()

        index_by_track_id = bundle.track_id_to_index
        member_indices = [
            index_by_track_id[t] for t in seed_member_ids if t in index_by_track_id
        ]
        # Genre-mode piers are ALGORITHM-selected (unlike a user-supplied artist/
        # seeds-mode seed, which keeps its duration exemption), so they must obey
        # the same duration window the bridge pool enforces below — otherwise an
        # outlier like a 77:42 DJ mix can seat as an anchor pier.
        _min_dur = min_duration
        _max_dur = max_duration
        member_indices, _dur_removed = genre_mode.filter_member_indices_by_duration(
            member_indices, bundle.durations_ms,
            min_seconds=_min_dur, max_seconds=_max_dur,
        )
        if _dur_removed:
            logger.info(
                "stage=genre_seeds | duration filter removed %d/%d pier candidate(s) "
                "outside [%ds, %ds]",
                _dur_removed, _dur_removed + len(member_indices), _min_dur, _max_dur,
            )
        if len(member_indices) < 4:
            logger.warning(
                "Genre '%s': only %d of %d published tracks are in the artifact; "
                "cannot seed.", resolution.name, len(member_indices), len(seed_member_ids),
            )
            return short_character()

        # --- Cluster the genre's exact members across artists (spec §3.2) ---
        style_cfg_raw = ds_cfg.get("artist_style", {}) or {}
        style_cfg = ArtistStyleConfig(
            enabled=bool(style_cfg_raw.get("enabled", False)),
            cluster_k_min=style_cfg_raw.get("cluster_k_min", 3),
            cluster_k_max=style_cfg_raw.get("cluster_k_max", 6),
            cluster_k_heuristic_enabled=style_cfg_raw.get("cluster_k_heuristic_enabled", True),
            piers_per_cluster=style_cfg_raw.get("piers_per_cluster", 1),
            internal_connector_priority=style_cfg_raw.get("internal_connector_priority", True),
            internal_connector_max_per_segment=style_cfg_raw.get("internal_connector_max_per_segment", 2),
            bridge_floor_strict=style_cfg_raw.get("bridge_floor", {}).get("strict", 0.10),
            bridge_floor_narrow=style_cfg_raw.get("bridge_floor", {}).get("narrow", 0.05),
            bridge_floor_dynamic=style_cfg_raw.get("bridge_floor", {}).get("dynamic", 0.02),
            bridge_weight=style_cfg_raw.get("bridge_score_weights", {}).get("bridge", 0.7),
            transition_weight=style_cfg_raw.get("bridge_score_weights", {}).get("transition", 0.3),
            genre_tiebreak_weight=style_cfg_raw.get("genre_tiebreak_weight", 0.05),
            genre_neighbor_pool_enabled=bool(style_cfg_raw.get("genre_neighbor_pool_enabled", False)),
            genre_neighbor_pool_size=int(style_cfg_raw.get("genre_neighbor_pool_size", 500)),
            genre_neighbor_min_similarity=float(style_cfg_raw.get("genre_neighbor_min_similarity", 0.25)),
            genre_neighbor_min_confidence=(
                None
                if style_cfg_raw.get("genre_neighbor_min_confidence") is None
                else float(style_cfg_raw.get("genre_neighbor_min_confidence", 0.50))
            ),
            genre_neighbor_compatible_threshold=float(style_cfg_raw.get("genre_neighbor_compatible_threshold", 0.35)),
            genre_neighbor_conflict_threshold=float(style_cfg_raw.get("genre_neighbor_conflict_threshold", 0.15)),
            medoid_energy_weight=float(style_cfg_raw.get("medoid_energy_weight", 0.0)),
            energy_feature=str(style_cfg_raw.get("energy_feature", "arousal_p50")),
            energy_slot_lo_pct=float(style_cfg_raw.get("energy_slot_lo_pct", 10.0)),
            energy_slot_hi_pct=float(style_cfg_raw.get("energy_slot_hi_pct", 90.0)),
            dedupe_versions=bool(style_cfg_raw.get("dedupe_versions", True)),
            medoid_popularity_weight=float(style_cfg_raw.get("medoid_popularity_weight", 0.0)),
            pier_bridgeability_enabled=bool(style_cfg_raw.get("pier_bridgeability_enabled", True)),
            pier_bridgeability_floor_t=float(style_cfg_raw.get("pier_bridgeability_floor_t", 0.30)),
            pier_bridgeability_k=int(style_cfg_raw.get("pier_bridgeability_k", 10)),
            pier_bridgeability_genre_floor=float(style_cfg_raw.get("pier_bridgeability_genre_floor", 0.30)),
            pier_support_enabled=bool(style_cfg_raw.get("pier_support_enabled", True)),
            pier_support_k=int(style_cfg_raw.get("pier_support_k", 10)),
            pier_support_demotion_strength=float(style_cfg_raw.get("pier_support_demotion_strength", 1.0)),
            pier_support_floor=float(style_cfg_raw.get("pier_support_floor", 0.50)),
            pier_support_terminal_avoidance=bool(style_cfg_raw.get("pier_support_terminal_avoidance", True)),
        )

        # Calculate medoid_top_k based on presence setting (max_artist_fraction),
        # same as the artist-mode call site (playlist_generator.py ~3145).
        max_artist_fraction = ds_cfg.get("candidate_pool", {}).get("max_artist_fraction", 0.125)
        target_pier_count = max(3, round(track_count * max_artist_fraction))

        # medoid_top_k controls how many per-cluster candidates reach the composite
        # score below. It must act as a pure VETO filter (bridgeability + duration/
        # support demotion), never a ranking cut -- the composite score is what
        # should rank candidates within a cluster, not cluster_artist_tracks's
        # internal sonic-centrality criteria. playlists.genre_playlist.
        # seed_candidate_pool_size (config.example.yaml) is sized well above any
        # real cluster's membership so this is effectively uncapped; see the
        # comment there and spec 2026-07-24-genre-mode-design.md.
        seed_candidate_pool_size = int(gp_cfg.get("seed_candidate_pool_size", 100000))
        clusters, medoids, medoids_by_cluster, X_norm, support_by_index = cluster_artist_tracks(
            bundle=bundle,
            artist_name=f"[genre:{resolution.genre_id}]",   # log label only
            cfg=style_cfg,
            random_seed=int(ds_cfg.get("random_seed", 0) or 0),
            member_indices=member_indices,
            medoid_top_k=seed_candidate_pool_size,
            target_pier_count=target_pier_count,
            metadata_db_path=db_path,
            # The veto's neighbour set is the GENRE POOL, not the library. The
            # default artist-scoped relevance mask is built from the member set's
            # own genre profile, so album-tag contamination makes it admit the
            # contaminants' neighbourhoods and certify them (spec §1.2). Measured
            # on reggae: that mask passed 8941/43547 rows and vetoed 0 of 206.
            bridgeability_eligible_mask=genre_mode.pool_membership_mask(bundle, pool_ids),
            # member_indices was already duration-filtered above (_min_dur, same
            # config key) before clustering, so this is belt-and-suspenders, not
            # load-bearing -- passed explicitly (the real live value, not the
            # function's own hardcoded default) rather than left to rely on
            # cluster_artist_tracks's fallback, so a future change to either the
            # pre-filter or the default can't quietly drift out of sync
            # (coordinator review 2026-07-30).
            min_pier_duration_seconds=_min_dur,
        )

        # --- Pier-bridgeability veto (spec §3.4, mechanism 1) ---
        # ALREADY APPLIED: cluster_artist_tracks runs the veto on medoid candidacy
        # internally (artist_style.py:910-972) using the member set we passed, so
        # medoids_by_cluster is the bridgeability-filtered candidate list. Do NOT
        # recompute it here — one veto, one place.
        X_raw = bundle.X_sonic
        candidate_lists = [
            list(cands)
            for cluster, cands in zip(clusters, medoids_by_cluster)
            if len(cluster) >= int(gp_cfg.get("min_cluster_size", 3)) and len(cands) > 0
        ]
        logger.info(
            "stage=genre_seeds | clusters=%d eligible_after_min_size_and_veto=%d",
            len(clusters), len(candidate_lists),
        )

        # --- Composite seed score (spec §3.2) ---
        artist_key_by_index = {i: str(bundle.artist_keys[i]) for i in member_indices}
        prominence = artist_prominence(
            popularity_cache_db_path(), set(artist_key_by_index.values())
        )
        investment_counts: Dict[str, int] = {}
        for ak in artist_key_by_index.values():
            investment_counts[ak] = investment_counts.get(ak, 0) + 1
        max_owned = max(investment_counts.values()) if investment_counts else 1
        investment = {k: v / max_owned for k, v in investment_counts.items()}

        canonicity = genre_mode.canonicity_by_index(
            bundle, member_indices, popularity_cache_db_path()
        )
        if not prominence and not canonicity:
            logger.warning(
                "stage=genre_seeds | no Last.fm popularity data for these artists; seeds are "
                "chosen without it. Analyze Library's popularity stage fetches it."
            )
        centrality = genre_mode.centrality_by_index(
            db_path, bundle, member_indices, family_ids
        )
        typicality = genre_mode.sonic_typicality(X_raw, member_indices)

        weights = genre_mode.SeedWeights(
            prominence=float(gp_cfg.get("seed_weight_prominence", 1.0)),
            canonicity=float(gp_cfg.get("seed_weight_canonicity", 0.5)),
            centrality=float(gp_cfg.get("seed_weight_centrality", 0.75)),
            typicality=float(gp_cfg.get("seed_weight_typicality", 0.75)),
            investment=float(gp_cfg.get("seed_weight_investment", 0.15)),
        )
        scores = genre_mode.score_seed_candidates(
            member_indices,
            artist_keys=artist_key_by_index,
            prominence_by_artist=prominence,
            canonicity_by_index=canonicity,
            centrality_by_index=centrality,
            typicality_by_index=typicality,
            investment_by_artist=investment,
            weights=weights,
        )

        # min_cluster_size and the veto were both applied when building
        # candidate_lists above, so they are neutral here.
        pier_indices = genre_mode.select_piers_from_clusters(
            candidate_lists, scores, artist_key_by_index,
            min_cluster_size=1,
            bridgeable=None,
            epoch=int(seed_epoch or 0),
        )
        # Same title-exclusion guard artist mode applies to its piers
        # (playlist_generator.py:3194) — an "Intro"/"Interlude"/"Skit"-flagged
        # track must never seat as a pier here either.
        pier_indices = self._filter_title_excluded_bundle_indices(
            bundle, pier_indices, context="genre_pier_selection",
        )
        if len(pier_indices) < 2:
            logger.warning(
                "Genre '%s': only %d eligible piers after clustering + veto.",
                resolution.name, len(pier_indices),
            )
            return short_character()

        pier_track_ids = [str(bundle.track_ids[i]) for i in pier_indices]
        seed_tracks = self.library.get_tracks_by_ids(pier_track_ids)
        if len(seed_tracks) < 2:
            logger.warning(
                "Genre '%s': only %d/%d piers resolved in the library after id lookup.",
                resolution.name, len(seed_tracks), len(pier_track_ids),
            )
            return short_character()
        for t in seed_tracks:
            t['play_count'] = 0

        pier_index_by_id = {tid: i for i, tid in zip(pier_indices, pier_track_ids)}
        # Cluster provenance: which sonic cluster each pier represents, and how big
        # that cluster was. A pier drawn from a tiny peripheral cluster is the
        # failure mode the alpha review identified, so it must be visible here.
        _cluster_of: Dict[int, int] = {}
        _cluster_size: Dict[int, int] = {}
        for _cid, _members in enumerate(clusters):
            for _m in _members:
                _cluster_of[int(_m)] = _cid
                _cluster_size[int(_m)] = len(_members)
        _pier_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            from src.genre.authority import display_genre_names_for_track
            for t in seed_tracks:
                i = pier_index_by_id.get(str(t.get("rating_key")))
                ak = artist_key_by_index.get(i, "") if i is not None else ""
                try:
                    _eff = display_genre_names_for_track(_pier_conn, str(t.get("rating_key")))
                except Exception:
                    _eff = []
                logger.info(
                    "stage=genre_pier | artist=%s | title=%s | idx=%s | score=%.3f "
                    "(prominence=%.3f canonicity=%.3f centrality=%.3f typicality=%.3f "
                    "investment=%.3f) | cluster=%s size=%s | dur=%ss | effective_genres=%s",
                    t.get("artist"), t.get("title"), i,
                    scores.get(i, 0.0) if i is not None else 0.0,
                    prominence.get(ak, genre_mode.UNCACHED_PROMINENCE),
                    canonicity.get(i, 0.0) if i is not None else 0.0,
                    centrality.get(i, 0.0) if i is not None else 0.0,
                    typicality.get(i, 0.0) if i is not None else 0.0,
                    investment.get(ak, 0.0),
                    _cluster_of.get(i, "?") if i is not None else "?",
                    _cluster_size.get(i, "?") if i is not None else "?",
                    # Read duration from the ARTIFACT, not the track dict — the
                    # library rows do not carry duration_ms, which logged 0s for
                    # every pier on the first attempt.
                    int(float(bundle.durations_ms[i]) / 1000) if i is not None else -1,
                    _eff[:8],
                )
        finally:
            _pier_conn.close()

        # --- DS candidate pool: the relaxed bridge pool, duration/title-filtered ---
        excluded_ids: Set[str] = set()
        pool_track_dicts = character_tracks
        if shortlist is None:
            pool_track_dicts = self.library.get_tracks_by_ids(list(pool_ids))
            pool_track_dicts = self._filter_title_excluded_tracks(
                [t for t in pool_track_dicts if is_valid_duration(t, min_seconds=47, max_seconds=720)],
                context="genre_pool_candidates",
            )
            scrobbles: List[Dict[str, Any]] = []
            if self.lastfm:
                try:
                    scrobbles = self._get_lastfm_scrobbles_raw(use_cache=True)
                except Exception as exc:
                    logger.warning("Last.FM scrobble fetch failed; skipping scrobble recency filter (%s)", exc)
            if scrobbles:
                excluded_ids = self._compute_excluded_from_scrobbles(
                    pool_track_dicts, scrobbles, lookback_days=self.config.recently_played_lookback_days,
                    seed_id=seed_tracks[0].get("rating_key"),
                )
                logger.info(
                    "stage=candidate_pool | Last.fm recency exclusions: before=%d after=%d excluded=%d",
                    len(pool_track_dicts), len(pool_track_dicts) - len(excluded_ids), len(excluded_ids),
                )

        allowed_track_ids = [
            t.get("rating_key") for t in pool_track_dicts
            if t.get("rating_key") and str(t.get("rating_key")) not in excluded_ids
        ]
        if not allowed_track_ids:
            logger.warning("Genre '%s' has no eligible bridge tracks after filtering.", resolution.name)
            return None

        if shortlist is None:
            try:
                with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as reader:
                    breakdown = genre_mode.pool_genre_breakdown(reader, set(_sims))
                logger.info(
                    "stage=genre_pool | target=%s threshold=%.3f pool_tracks=%d | "
                    "direct_core=%d (family of %d) neighbour_contrib=%d | top_genres=%s",
                    resolution.genre_id, threshold_used, len(pool_ids),
                    sum(n for g, n in breakdown if g in family_ids), len(family_ids),
                    sum(n for g, n in breakdown if g not in family_ids),
                    [f"{g}:{n}" for g, n in breakdown[:10]],
                )
            except Exception as exc:  # diagnostics must never break generation
                logger.debug("genre pool breakdown unavailable: %s", exc)
        logger.info("DS scope: genre (strategy=%s allowed_ids=%d)", strategy, len(allowed_track_ids))

        # cohesion_mode_effective was already resolved near the top of this method
        # (before the pool threshold was computed) so the pool and the beam agree.
        logger.info(f"Running pipeline with mode={cohesion_mode_effective}")

        def run_bridge(anchors, target, *, attempt=0):
            ids = [str(track["rating_key"]) for track in anchors]
            return self._maybe_generate_ds_playlist(
                seed_track_id=ids[0],
                target_length=target,
                mode_override=cohesion_mode_effective,
                allowed_track_ids=allowed_track_ids,
                excluded_track_ids=excluded_ids,
                anchor_seed_tracks=anchors,
                anchor_seed_ids=ids,
                artist_style_enabled=False,
                artist_playlist=False,
                pool_source="genre_mode",
                dry_run=bool(dry_run),
                audit_context_extra={
                    "genre": resolution.genre_id,
                    "seed_mode": "genre",
                    "genre_strategy": strategy,
                    "threshold": threshold_used,
                    "anchor_attempt": attempt,
                    "adjusted_target": target != track_count,
                },
                internal_connector_ids=None,
                internal_connector_max_per_segment=0,
                internal_connector_priority=False,
            )

        if shortlist is not None:
            # A bridge can breach spacing even with a deep pool. Try two
            # other sets of automatic anchors before falling back to a short set.
            by_id = {str(t["rating_key"]): t for t in character_tracks}
            tried = set()
            for attempt in range(3):
                anchors = seed_tracks
                if attempt:
                    indices = genre_mode.select_piers_from_clusters(
                        candidate_lists, scores, artist_key_by_index,
                        min_cluster_size=1, bridgeable=None, epoch=int(seed_epoch or 0) + attempt,
                    )
                    indices = self._filter_title_excluded_bundle_indices(
                        bundle, indices, context="genre_pier_retry",
                    )
                    anchors = [dict(by_id[str(bundle.track_ids[i])], play_count=0) for i in indices]
                anchor_ids = tuple(str(t["rating_key"]) for t in anchors)
                if len(anchor_ids) < 2 or anchor_ids in tried:
                    continue
                tried.add(anchor_ids)
                try:
                    tracks = run_bridge(anchors, track_count, attempt=attempt)
                except ValueError as exc:
                    if "length_mismatch" not in str(exc):
                        raise
                    logger.info("stage=genre_character | bridge attempt=%d length failure: %s", attempt, exc)
                    continue
                if tracks and not self._last_invariant_warnings:
                    return finish_character(tracks)
                logger.info("stage=genre_character | bridge attempt=%d warnings=%s",
                            attempt, self._last_invariant_warnings)
            return short_character()

        try:
            ds_tracks = run_bridge(seed_tracks, track_count)
        except ValueError as e:
            error_msg = str(e)
            if "length_mismatch" in error_msg and "final=" in error_msg:
                # Pier-bridge drops tracks for gap enforcement - accept if close enough
                match = re.search(r'final=(\d+)', error_msg)
                if match:
                    actual_length = int(match.group(1))
                    tolerance = max(3, int(track_count * 0.1))  # Within 3 tracks or 10%
                    min_acceptable = max(15, int(track_count * 0.5))  # At least 50% or 15 tracks

                    if actual_length < min_acceptable:
                        logger.error(
                            f"Genre '{resolution.name}' candidate pool too small: "
                            f"got {actual_length} tracks (minimum {min_acceptable}). "
                            f"Try --ds-mode dynamic or discover for larger pool."
                        )
                        raise

                    if actual_length >= track_count - tolerance:
                        # Close enough - retry with exact actual length to pass validation
                        logger.warning(
                            f"Genre mode: Pier-bridge produced {actual_length} tracks (target {track_count}), "
                            f"accepting result (within tolerance)"
                        )
                        ds_tracks = run_bridge(seed_tracks, actual_length)
                    else:
                        logger.error(
                            f"Genre '{resolution.name}': Pier-bridge produced {actual_length} tracks "
                            f"(target {track_count}, tolerance {tolerance}). "
                            f"Try --ds-mode dynamic or reduce --tracks to {actual_length}."
                        )
                        raise
                else:
                    raise  # Can't parse length, re-raise
            else:
                raise  # Not a length mismatch error, re-raise

        if not ds_tracks:
            logger.warning(f"DS pipeline returned no tracks for genre '{resolution.name}'")
            return None
        return self._finish_genre_playlist(resolution, ds_tracks, dynamic=dynamic, verbose=verbose)

    def _generate_playlist_title(self, artist1: str, artist2: str, genres: List[str]) -> str:
        """
        Generate playlist title based on artist(s) and configured format

        Args:
            artist1: First artist name (or only artist for single-artist playlists)
            artist2: Second artist name (empty string for single-artist playlists)
            genres: Combined genre tags

        Returns:
            Generated playlist title (without prefix)
        """
        name_format = self.config.get('playlists', 'name_format', 'artists')

        # Determine if single or paired artists
        is_single_artist = not artist2 or artist2 == ""

        if name_format == 'artists':
            # Format: Artist1 or Artist1 + Artist2
            if is_single_artist:
                return artist1
            else:
                return f"{artist1} + {artist2}"

        elif name_format == 'genres':
            # Format: Dominant Genre Style
            if genres:
                # Take first two genres
                genre_text = " & ".join(genres[:2]).title()
                return f"{genre_text} Mix"
            else:
                # Fallback to artist names if no genres
                if is_single_artist:
                    return artist1
                else:
                    return f"{artist1} + {artist2}"

        elif name_format == 'hybrid':
            # Format: Artist1 (Genre) or Artist1 + Artist2 (Genre)
            if genres:
                genre_text = genres[0].title()
                if is_single_artist:
                    return f"{artist1} ({genre_text})"
                else:
                    return f"{artist1} + {artist2} ({genre_text})"
            else:
                if is_single_artist:
                    return artist1
                else:
                    return f"{artist1} + {artist2}"

        else:
            # Default to artists
            if is_single_artist:
                return artist1
            else:
                return f"{artist1} + {artist2}"


    def _create_playlists_from_single_artists(
        self,
        artist_seeds: Dict[str, List[Dict[str, Any]]],
        history: List[Dict[str, Any]],
        dynamic: bool = False,
        pipeline_override: Optional[str] = None,
        cohesion_mode_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Create playlists from single artists with advanced requirements:
        - At least 1/8 of tracks must be by the seed artist
        - Tracks ordered by sequential sonic similarity
        - No artist plays twice in a row

        Args:
            artist_seeds: Dict mapping artist name to their seed tracks
            history: Play history for filtering
            dynamic: Enable dynamic mode (mix sonic + genre-based discovery)

        Returns:
            List of playlist dictionaries with tracks and metadata
        """
        logger.info(f"{'='*70}")
        logger.info("Generating playlists from single artists:")
        logger.info(f"{'='*70}\n")

        playlists = []

        # Hard minimum-duration gate on PIER candidacy (coordinator review
        # 2026-07-30): this history-mode path was found to be the one call
        # site into cluster_artist_tracks that the pier-duration-gate fix
        # left unguarded -- a sub-minimum fragment could still seat as a pier
        # here even though the single-artist and multi-artist Artist-mode
        # paths were already closed. Same config key those two paths read;
        # no new knob.
        _min_pier_duration_seconds = int(
            self.config.get(
                "playlists", "min_track_duration_seconds",
                default=DEFAULT_MIN_TRACK_DURATION_SECONDS,
            )
        )

        # Pre-order recency exclusions (applied via DS `excluded_track_ids`).
        # IMPORTANT: No recency filtering is allowed after DS ordering.
        excluded_ids_batch: Set[str] = set()
        recency_candidates: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()
        for t in history or []:
            tid = t.get("rating_key")
            if not tid:
                continue
            sid = str(tid)
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            recency_candidates.append(t)

        lookback_days = getattr(self.config, "recently_played_lookback_days", 0)
        scrobbles: List[Dict[str, Any]] = []
        if self.lastfm:
            try:
                scrobbles = self._get_lastfm_scrobbles_raw(use_cache=True)
            except Exception as exc:
                logger.warning(
                    "Last.FM scrobble fetch failed; skipping scrobble recency exclusions (%s)",
                    exc,
                    exc_info=True,
                )
        if scrobbles:
            excluded_ids_batch = self._compute_excluded_from_scrobbles(
                recency_candidates,
                scrobbles,
                lookback_days=lookback_days,
                seed_id=None,
            )
        elif history and getattr(self.config, "recently_played_filter_enabled", False):
            excluded_ids_batch = self._compute_excluded_from_history(
                recency_candidates,
                history,
                lookback_days=lookback_days,
                exempt_tracks=None,
            )

        for idx, (artist, seeds) in enumerate(artist_seeds.items(), 1):
            logger.info(f"Playlist {idx}: {artist}")

            for seed in seeds:
                logger.info(f"  Seed: {artist} - {seed.get('title')}")

            # Collect genres from seeds
            all_genres = []
            for seed in seeds:
                all_genres.extend(seed.get('genres', []))
            seen = set()
            unique_genres = [g for g in all_genres if not (g in seen or seen.add(g))]

            # DS pipeline override (if enabled)
            target_playlist_size = self.config.get('playlists', 'tracks_per_playlist', 30)
            ds_cfg = self.config.get('playlists', 'ds_pipeline', default={}) or {}
            style_cfg_raw = ds_cfg.get("artist_style", {}) or {}
            style_cfg = ArtistStyleConfig(
                enabled=bool(style_cfg_raw.get("enabled", False)),
                cluster_k_min=style_cfg_raw.get("cluster_k_min", 3),
                cluster_k_max=style_cfg_raw.get("cluster_k_max", 6),
                cluster_k_heuristic_enabled=style_cfg_raw.get("cluster_k_heuristic_enabled", True),
                piers_per_cluster=style_cfg_raw.get("piers_per_cluster", 1),
                # per_cluster_candidate_pool_size / pool_balance_mode: NOT
                # populated here any more (final-review minor,
                # corridor-phase1-pooling, 2026-07-18) -- see the identical
                # comment on this file's other ArtistStyleConfig construction
                # site.
                internal_connector_priority=style_cfg_raw.get("internal_connector_priority", True),
                internal_connector_max_per_segment=style_cfg_raw.get("internal_connector_max_per_segment", 2),
                bridge_floor_strict=style_cfg_raw.get("bridge_floor", {}).get("strict", 0.10),
                bridge_floor_narrow=style_cfg_raw.get("bridge_floor", {}).get("narrow", 0.05),
                bridge_floor_dynamic=style_cfg_raw.get("bridge_floor", {}).get("dynamic", 0.02),
                bridge_weight=style_cfg_raw.get("bridge_score_weights", {}).get("bridge", 0.7),
                transition_weight=style_cfg_raw.get("bridge_score_weights", {}).get("transition", 0.3),
                genre_tiebreak_weight=style_cfg_raw.get("genre_tiebreak_weight", 0.05),
                genre_neighbor_pool_enabled=bool(style_cfg_raw.get("genre_neighbor_pool_enabled", False)),
                genre_neighbor_pool_size=int(style_cfg_raw.get("genre_neighbor_pool_size", 500)),
                genre_neighbor_min_similarity=float(style_cfg_raw.get("genre_neighbor_min_similarity", 0.25)),
                genre_neighbor_min_confidence=(
                    None
                    if style_cfg_raw.get("genre_neighbor_min_confidence") is None
                    else float(style_cfg_raw.get("genre_neighbor_min_confidence", 0.50))
                ),
                genre_neighbor_compatible_threshold=float(style_cfg_raw.get("genre_neighbor_compatible_threshold", 0.35)),
                genre_neighbor_conflict_threshold=float(style_cfg_raw.get("genre_neighbor_conflict_threshold", 0.15)),
                medoid_energy_weight=float(style_cfg_raw.get("medoid_energy_weight", 0.0)),
                energy_feature=str(style_cfg_raw.get("energy_feature", "arousal_p50")),
                energy_slot_lo_pct=float(style_cfg_raw.get("energy_slot_lo_pct", 10.0)),
                energy_slot_hi_pct=float(style_cfg_raw.get("energy_slot_hi_pct", 90.0)),
                dedupe_versions=bool(style_cfg_raw.get("dedupe_versions", True)),
                medoid_popularity_weight=float(style_cfg_raw.get("medoid_popularity_weight", 0.0)),
                pier_bridgeability_enabled=bool(style_cfg_raw.get("pier_bridgeability_enabled", True)),
                pier_bridgeability_floor_t=float(style_cfg_raw.get("pier_bridgeability_floor_t", 0.30)),
                pier_bridgeability_k=int(style_cfg_raw.get("pier_bridgeability_k", 10)),
                pier_bridgeability_genre_floor=float(style_cfg_raw.get("pier_bridgeability_genre_floor", 0.30)),
                pier_support_enabled=bool(style_cfg_raw.get("pier_support_enabled", True)),
                pier_support_k=int(style_cfg_raw.get("pier_support_k", 10)),
                pier_support_demotion_strength=float(style_cfg_raw.get("pier_support_demotion_strength", 1.0)),
                pier_support_floor=float(style_cfg_raw.get("pier_support_floor", 0.50)),
                pier_support_terminal_avoidance=bool(style_cfg_raw.get("pier_support_terminal_avoidance", True)),
            )
            playlists_cfg = self.config.config.get("playlists", {}) or {}
            cohesion_mode_effective = cohesion_mode_override or ("dynamic" if dynamic else resolve_cohesion_mode(playlists_cfg))
            style_seed_track_id = seeds[0].get('rating_key') if seeds else None
            style_anchor_tracks = seeds
            style_anchor_ids = None
            allowed_track_ids = None
            ds_allowed_track_ids = None
            pier_cfg = None
            internal_connectors = None
            artifact_path = ds_cfg.get("artifact_path")
            pool_source = "legacy"
            using_artist_style = False
            logger.info(
                "Artist style mode %s: artist=%s cohesion_mode=%s",
                "ENABLED" if style_cfg.enabled else "DISABLED",
                artist,
                cohesion_mode_effective,
            )
            if style_cfg.enabled and artifact_path:
                try:
                    bundle = self._radio_eligible_anchor_bundle(artifact_path)

                    # Calculate medoid_top_k based on presence setting (max_artist_fraction)
                    max_artist_fraction = ds_cfg.get("candidate_pool", {}).get("max_artist_fraction", 0.125)
                    target_pier_count = max(3, round(target_playlist_size * max_artist_fraction))

                    # Predict number of clusters to calculate piers per cluster
                    artist_key_norm = normalize_artist_key(artist)
                    artist_track_count = sum(
                        1 for ak in bundle.artist_keys
                        if normalize_artist_key(str(ak)) == artist_key_norm
                    )
                    predicted_k = _select_k(artist_track_count, style_cfg)
                    medoid_top_k = max(1, math.ceil(target_pier_count / predicted_k))

                    logger.info(
                        "Artist presence pier calculation: max_artist_fraction=%.3f target_piers=%d "
                        "predicted_clusters=%d medoid_top_k=%d (track_count=%d)",
                        max_artist_fraction, target_pier_count, predicted_k, medoid_top_k, target_playlist_size
                    )

                    clusters, medoids, medoids_by_cluster, X_norm, support_by_index = cluster_artist_tracks(
                        bundle=bundle,
                        artist_name=artist,
                        cfg=style_cfg,
                        random_seed=ds_cfg.get("random_seed", 0),
                        medoid_top_k=medoid_top_k,
                        target_pier_count=target_pier_count,
                        min_pier_duration_seconds=_min_pier_duration_seconds,
                    )
                    if not medoids:
                        raise ValueError("Style clustering returned no medoids")
                    ordered_medoids = order_clusters(medoids, X_norm)

                    # Cap medoids to target_pier_count to avoid ceiling overshoot
                    # (e.g., 5 clusters × ceil(6/5)=2 per cluster = 10, but we want 6)
                    if len(ordered_medoids) > target_pier_count:
                        logger.info(
                            "Capping medoids from %d to target_pier_count=%d",
                            len(ordered_medoids), target_pier_count
                        )
                        ordered_medoids = ordered_medoids[:target_pier_count]

                    if style_cfg.pier_support_terminal_avoidance:
                        ordered_medoids, _changed = reorder_avoiding_low_support_terminal(
                            ordered_medoids, support_by_index, X_norm
                        )
                        if _changed:
                            logger.info(
                                "Arc-aware ordering: moved the lowest-support pier off the "
                                "terminal seat (single-artist-seeds path)",
                            )

                    ordered_medoids = self._filter_title_excluded_bundle_indices(
                        bundle,
                        ordered_medoids,
                        context="artist_style_piers",
                    )
                    if not ordered_medoids:
                        raise ValueError("Artist style piers empty after title exclusions")

                    artist_key = normalize_artist_key(artist)
                    # Phase 1 Task 8: build_balanced_candidate_pool (the
                    # per-cluster sonic-neighbor external pool) deleted --
                    # corridor pooling's library-wide eligible universe
                    # replaces it.
                    genre_neighbor_pool: List[str] = []
                    if style_cfg.genre_neighbor_pool_enabled:
                        genre_method_cfg = (
                            self.config.get("playlists", "genre_similarity", default={}) or {}
                        ).get("method", "ensemble")
                        genre_neighbor_pool = build_genre_neighbor_candidate_pool(
                            bundle=bundle,
                            pier_indices=ordered_medoids,
                            artist_key=artist_key,
                            pool_size=style_cfg.genre_neighbor_pool_size,
                            min_similarity=style_cfg.genre_neighbor_min_similarity,
                            min_confidence=style_cfg.genre_neighbor_min_confidence,
                            compatible_threshold=style_cfg.genre_neighbor_compatible_threshold,
                            conflict_threshold=style_cfg.genre_neighbor_conflict_threshold,
                            genre_method=genre_method_cfg or "ensemble",
                            artist_name=artist,
                        )
                    # Internal connectors disabled for Artist mode - seed artist should ONLY appear as piers
                    internal_connectors = []
                    pier_ids = [str(bundle.track_ids[m]) for m in ordered_medoids]
                    allowed_track_ids = list(dict.fromkeys(
                        pier_ids + genre_neighbor_pool + internal_connectors
                    ))
                    if not allowed_track_ids:
                        raise ValueError("Artist style allowed pool empty")
                    # Phase 1 Task 8 fix: same pool-starvation fix as
                    # create_playlist_for_artist above -- allowed_track_ids
                    # stays as the gate/diagnostics value (never empty once
                    # clustering succeeds), but the DS call below passes
                    # ds_allowed_track_ids=None (unrestricted) instead;
                    # corridor's own eligible universe is the admission
                    # mechanism now, not a hand-built clamp.
                    ds_allowed_track_ids = None
                    style_seed_track_id = pier_ids[0]
                    style_anchor_ids = pier_ids[1:]
                    style_anchor_tracks = [
                        {
                            "rating_key": str(bundle.track_ids[m]),
                            "title": str(bundle.track_titles[m] or ""),
                            "artist": str(bundle.track_artists[m] or artist),
                        }
                        for m in ordered_medoids
                    ]
                    center_transitions = bool(ds_cfg.get("center_transitions", False)) or bool(
                        ds_cfg.get("constraints", {}).get("center_transitions", False)
                    )
                    ds_defaults = default_ds_config(cohesion_mode_effective, playlist_len=target_playlist_size, overrides=ds_cfg)
                    pb_tuning = resolve_pier_bridge_tuning(ds_cfg, cohesion_mode_effective)

                    weight_bridge = float(pb_tuning["weight_bridge"])
                    weight_transition = float(pb_tuning["weight_transition"])
                    weights_raw = style_cfg_raw.get("bridge_score_weights")
                    if isinstance(weights_raw, dict):
                        by_mode = weights_raw.get(cohesion_mode_effective)
                        if isinstance(by_mode, dict):
                            weight_bridge = float(by_mode.get("bridge", weight_bridge))
                            weight_transition = float(by_mode.get("transition", weight_transition))
                        else:
                            weight_bridge = float(weights_raw.get("bridge", weight_bridge))
                            weight_transition = float(weights_raw.get("transition", weight_transition))

                    genre_tiebreak_weight = float(
                        style_cfg_raw.get("genre_tiebreak_weight", pb_tuning["genre_tiebreak_weight"])
                    )
                    bridge_floor = float(pb_tuning["bridge_floor"])
                    bridge_floor_raw = style_cfg_raw.get("bridge_floor")
                    if isinstance(bridge_floor_raw, dict):
                        mode_val = bridge_floor_raw.get(cohesion_mode_effective)
                        if isinstance(mode_val, (int, float)):
                            bridge_floor = float(mode_val)
                    elif isinstance(bridge_floor_raw, (int, float)):
                        bridge_floor = float(bridge_floor_raw)

                    pier_cfg = _build_artist_pier_config(
                        pb_tuning=pb_tuning,
                        ds_defaults=ds_defaults,
                        ds_cfg=ds_cfg,
                        weight_bridge=weight_bridge,
                        weight_transition=weight_transition,
                        genre_tiebreak_weight=genre_tiebreak_weight,
                        bridge_floor=bridge_floor,
                    )
                    # Roam corridors (Phase-1): apply the roam override on the explicit
                    # artist-path PierBridgeConfig (no-op if absent).
                    pier_cfg = replace(
                        pier_cfg, **roam_kwargs_from_dict((ds_cfg.get("pier_bridge") or {}).get("roam"))
                    )
                    using_artist_style = True
                    pool_source = "artist_style"
                    logger.info(
                        "Artist style mode ENABLED: artist=%s cohesion_mode=%s clusters=%d piers=%d allowed_ids=%d internal_connectors=%d",
                        artist,
                        cohesion_mode_effective,
                        len(clusters),
                        len(ordered_medoids),
                        len(allowed_track_ids),
                        len(internal_connectors),
                    )
                except Exception as exc:
                    logger.warning("Artist style clustering failed (%s); using default artist flow", exc, exc_info=True)
                    allowed_track_ids = None
                    ds_allowed_track_ids = None
                    pier_cfg = None
                    internal_connectors = None
                    using_artist_style = False
                    pool_source = "legacy_fallback"

            ds_tracks = self._maybe_generate_ds_playlist(
                seed_track_id=style_seed_track_id,
                target_length=target_playlist_size,
                pipeline_override=pipeline_override,
                mode_override=cohesion_mode_effective,
                seed_artist=artist,
                anchor_seed_tracks=style_anchor_tracks,  # Pass full seed track info for title+artist resolution
                allowed_track_ids=ds_allowed_track_ids,
                excluded_track_ids=excluded_ids_batch or None,
                anchor_seed_ids=style_anchor_ids,
                pier_bridge_config=pier_cfg,
                internal_connector_ids=internal_connectors if style_cfg.internal_connector_priority else None,
                internal_connector_max_per_segment=style_cfg.internal_connector_max_per_segment,
                internal_connector_priority=style_cfg.internal_connector_priority,
                artist_style_enabled=using_artist_style,
                artist_playlist=True,
                pool_source=pool_source,
            )

            last_report = getattr(self, "_last_ds_report", None) or {}
            is_pier_bridge = (last_report.get("metrics") or {}).get("strategy") == "pier_bridge"

            audit_path = None
            try:
                audit_path = (
                    (getattr(self, "_last_ds_report", None) or {}).get("playlist_stats") or {}
                ).get("playlist", {}).get("audit_path")
            except Exception:
                audit_path = None

            pier_tracks_for_exemption = style_anchor_tracks if using_artist_style else seeds
            exempt_pier_ids = {
                str(t.get("rating_key"))
                for t in (pier_tracks_for_exemption or [])
                if t.get("rating_key")
            }
            self._post_order_validate_ds_output(
                ordered_tracks=ds_tracks,
                expected_length=target_playlist_size,
                excluded_track_ids=set(excluded_ids_batch or set()),
                exempt_pier_track_ids=exempt_pier_ids,
                audit_path=str(audit_path) if audit_path else None,
            )

            if is_pier_bridge:
                final_tracks = ds_tracks
            else:
                final_tracks = self._ensure_seed_tracks_present(seeds, ds_tracks, target_playlist_size)

            title = self._generate_playlist_title(artist, "", unique_genres)
            self._print_playlist_report(final_tracks, artist_name=artist, dynamic=dynamic)
            playlists.append(
                {
                    'title': title,
                    'artists': (artist,),
                    'genres': unique_genres,
                    'tracks': final_tracks,
                    'ds_report': getattr(self, "_last_ds_report", None),
                }
            )
            logger.info(f"  Title: {title}")
            logger.info(f"  Final: {len(final_tracks)} tracks from {len(set(t.get('artist') for t in final_tracks))} artists")
            logger.info(f"  Seed artist ({artist}): {sum(1 for t in final_tracks if t.get('artist') == artist)} tracks\n")

        return playlists

    def create_playlist_from_seed_tracks(
        self,
        seed_tracks: List[str],
        *,
        track_count: int = 30,
        dynamic: bool = False,
        cohesion_mode_override: Optional[str] = None,
        seed_track_ids: Optional[List[str]] = None,
        popularity_mode: str = "off",
        seed_positions: Optional[Dict[str, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Create a playlist from explicit seed tracks without requiring an artist name.
        ``seed_positions`` ({seed track id: position in the final seed order}, 0 first,
        -1 last) pins those seeds; the rest float to the best order.
        Seed tracks should be provided in "Title - Artist" format (autocomplete default).
        If seed_track_ids are provided, they will be used for exact track matching.
        """
        if not seed_tracks:
            raise ValueError("No seed tracks provided.")

        # Oops, All Bangers: inject the popularity gate cutoff into the DS pipeline
        # config so core.generate_playlist_ds picks it up via pb_overrides (the seed
        # path calls _maybe_generate_ds_playlist with pier_bridge_config=None, so the
        # gate must be read from config). Do NOT force popular_seeds / override piers —
        # seed-mode piers are the user's explicitly chosen seeds.
        _bangers_cfg = self.config.get("playlists", "bangers", default={}) or {}
        _seed_cutoff = _resolve_popularity_rank_cutoff(popularity_mode, _bangers_cfg)
        self.config.config.setdefault("playlists", {}).setdefault("ds_pipeline", {}) \
            .setdefault("pier_bridge", {})["popularity_rank_cutoff"] = _seed_cutoff

        all_library_tracks = self.library.get_all_tracks()

        resolved_seeds: List[Dict[str, Any]] = []
        seen_keys: set[str] = set()

        # If track IDs are provided, use direct lookup for exact matching
        if seed_track_ids and len(seed_track_ids) == len(seed_tracks):
            logger.info("Using track IDs for exact seed track matching")
            for track_id, display_str in zip(seed_track_ids, seed_tracks):
                track = self.library.get_track_by_key(track_id)
                if not track:
                    logger.warning(
                        "Seed track ID '%s' (%s) not found in library; skipping",
                        track_id,
                        display_str,
                    )
                    continue
                key = str(track.get("rating_key") or track.get("track_id") or "")
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                track["play_count"] = 0
                resolved_seeds.append(track)
        else:
            # Fall back to display string parsing (legacy behavior)
            if seed_track_ids:
                logger.warning(
                    "Track ID count (%d) doesn't match seed count (%d); using display string parsing",
                    len(seed_track_ids),
                    len(seed_tracks),
                )

            def _parse_seed_entry(entry: str) -> tuple[str, str]:
                title = entry.strip()
                artist = ""
                if " - " in title:
                    title_part, artist_part = title.split(" - ", 1)
                    title = title_part.strip()
                    artist = artist_part.strip()
                    if " (" in artist:
                        artist = artist.split(" (", 1)[0].strip()
                return title, artist

            for entry in seed_tracks:
                title, artist = _parse_seed_entry(str(entry))
                if not title:
                    continue
                if not artist:
                    logger.warning(
                        "Seed entry '%s' missing artist; skipping.",
                        entry,
                    )
                    continue
                artist_key = normalize_artist_key(artist)
                artist_tracks = [
                    t for t in all_library_tracks if safe_get_artist_key(t) == artist_key
                ]
                if not artist_tracks:
                    logger.warning(
                        "No tracks found for seed artist '%s' (entry '%s')",
                        artist,
                        entry,
                    )
                    continue
                selected = self._select_canonical_track(artist_tracks, title)
                if not selected:
                    logger.warning(
                        "Seed track '%s' not found for artist '%s'",
                        title,
                        artist,
                    )
                    continue
                key = str(selected.get("rating_key") or selected.get("track_id") or "")
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                selected["play_count"] = 0
                resolved_seeds.append(selected)

        if not resolved_seeds:
            raise ValueError("No valid seed tracks resolved from selection.")

        self._assert_radio_seeds(t.get("rating_key") for t in resolved_seeds)

        seed_titles = [t.get("title") for t in resolved_seeds]
        logger.info("Seeds (%d): %s", len(resolved_seeds), ", ".join(seed_titles))

        scrobbles: List[Dict[str, Any]] = []
        if self.lastfm:
            try:
                scrobbles = self._get_lastfm_scrobbles_raw(use_cache=True)
            except Exception as exc:
                logger.warning(
                    "Last.FM scrobble fetch failed; skipping scrobble recency filter (%s)",
                    exc,
                    exc_info=True,
                )

        excluded_ids = set()
        if scrobbles:
            excluded_ids = self._compute_excluded_from_scrobbles(
                all_library_tracks,
                scrobbles,
                lookback_days=self.config.recently_played_lookback_days,
                seed_id=resolved_seeds[0].get("rating_key"),
            )
            if excluded_ids and len(all_library_tracks) - len(excluded_ids) <= 1:
                logger.warning(
                    "Recency exclusions would empty DS library candidate set; skipping recency exclusion."
                )
                excluded_ids = set()

        # Try generation with progressive fallback on insufficient pool
        ds_tracks = None
        fallback_attempts = []

        # Attempt 1: Normal generation
        try:
            ds_tracks = self._maybe_generate_ds_playlist(
                seed_track_id=resolved_seeds[0].get("rating_key"),
                target_length=track_count,
                mode_override=cohesion_mode_override,
                anchor_seed_tracks=resolved_seeds,
                anchor_seed_ids=[s.get("rating_key") for s in resolved_seeds if s.get("rating_key")],
                excluded_track_ids=excluded_ids or None,
                artist_playlist=False,
                pool_source="seeded",
                seed_locks=seed_positions,
            )
        except ValueError as e:
            error_msg = str(e)
            # Check if this is the specific "insufficient pool" error
            if "pool_after_gate" in error_msg and "interior_len" in error_msg:
                logger.warning("Initial generation failed due to insufficient pool: %s", error_msg)
                fallback_attempts.append(("normal", error_msg))

                # Attempt 2: Allow pier artists in interiors + reduce artist spacing
                logger.info("Fallback 1: Allowing pier artists in interiors, reducing artist spacing to 3")
                try:
                    original_disallow = self.config.config.get("playlists", {}).get("ds_pipeline", {}).get("pier_bridge", {}).get("disallow_pier_artists_in_interiors", True)
                    original_min_gap = self.config.config.get("playlists", {}).get("ds_pipeline", {}).get("artist_spacing_min_gap", 6)

                    # Temporarily relax constraints
                    self.config.config.setdefault("playlists", {}).setdefault("ds_pipeline", {}).setdefault("pier_bridge", {})["disallow_pier_artists_in_interiors"] = False
                    self.config.config["playlists"]["ds_pipeline"]["artist_spacing_min_gap"] = 3

                    ds_tracks = self._maybe_generate_ds_playlist(
                        seed_track_id=resolved_seeds[0].get("rating_key"),
                        target_length=track_count,
                        mode_override=cohesion_mode_override,
                        anchor_seed_tracks=resolved_seeds,
                        anchor_seed_ids=[s.get("rating_key") for s in resolved_seeds if s.get("rating_key")],
                        excluded_track_ids=excluded_ids or None,
                        artist_playlist=False,
                        pool_source="seeded",
                        seed_locks=seed_positions,
                    )
                    logger.info("✓ Fallback 1 succeeded (pier artists allowed, min_gap=3)")
                    try:
                        self.config.config["playlists"]["ds_pipeline"]["pier_bridge"]["disallow_pier_artists_in_interiors"] = original_disallow
                        self.config.config["playlists"]["ds_pipeline"]["artist_spacing_min_gap"] = original_min_gap
                    except Exception:
                        pass
                except ValueError as e2:
                    fallback_attempts.append(("allow_pier_gap3", str(e2)))
                    logger.warning("Fallback 1 failed: %s", e2)

                    # Attempt 3: Reduce artist spacing to 0
                    if ds_tracks is None:
                        logger.info("Fallback 2: Reducing artist spacing to 0")
                        try:
                            self.config.config["playlists"]["ds_pipeline"]["artist_spacing_min_gap"] = 0

                            ds_tracks = self._maybe_generate_ds_playlist(
                                seed_track_id=resolved_seeds[0].get("rating_key"),
                                target_length=track_count,
                                mode_override=cohesion_mode_override,
                                anchor_seed_tracks=resolved_seeds,
                                anchor_seed_ids=[s.get("rating_key") for s in resolved_seeds if s.get("rating_key")],
                                excluded_track_ids=excluded_ids or None,
                                artist_playlist=False,
                                pool_source="seeded",
                                seed_locks=seed_positions,
                            )
                            logger.info("✓ Fallback 2 succeeded (pier artists allowed, min_gap=0)")
                        except ValueError as e3:
                            fallback_attempts.append(("allow_pier_gap0", str(e3)))
                            logger.warning("Fallback 2 failed: %s", e3)

                    # Attempt 4: Reduce playlist length to 20 tracks
                    if ds_tracks is None and track_count > 20:
                        logger.info("Fallback 3: Reducing target length to 20 tracks")
                        try:
                            ds_tracks = self._maybe_generate_ds_playlist(
                                seed_track_id=resolved_seeds[0].get("rating_key"),
                                target_length=20,
                                mode_override=cohesion_mode_override,
                                anchor_seed_tracks=resolved_seeds,
                                anchor_seed_ids=[s.get("rating_key") for s in resolved_seeds if s.get("rating_key")],
                                excluded_track_ids=excluded_ids or None,
                                artist_playlist=False,
                                pool_source="seeded",
                                seed_locks=seed_positions,
                            )
                            logger.info("✓ Fallback 3 succeeded (20 tracks, pier artists allowed, min_gap=0)")
                        except ValueError as e4:
                            fallback_attempts.append(("shorter_20", str(e4)))
                            logger.warning("Fallback 3 failed: %s", e4)

                    # Attempt 5: Disable recency filter as last resort
                    if ds_tracks is None and excluded_ids:
                        logger.info("Fallback 4 (LAST RESORT): Disabling recency filter")
                        try:
                            ds_tracks = self._maybe_generate_ds_playlist(
                                seed_track_id=resolved_seeds[0].get("rating_key"),
                                target_length=min(20, track_count),
                                mode_override=cohesion_mode_override,
                                anchor_seed_tracks=resolved_seeds,
                                anchor_seed_ids=[s.get("rating_key") for s in resolved_seeds if s.get("rating_key")],
                                excluded_track_ids=None,  # Disable recency exclusions
                                artist_playlist=False,
                                pool_source="seeded",
                                seed_locks=seed_positions,
                            )
                            logger.info("✓ Fallback 4 succeeded (no recency filter, 20 tracks, pier artists allowed, min_gap=0)")
                        except ValueError as e5:
                            fallback_attempts.append(("no_recency", str(e5)))
                            logger.error("Fallback 4 failed: %s", e5)

                    # Restore original values
                    try:
                        self.config.config["playlists"]["ds_pipeline"]["pier_bridge"]["disallow_pier_artists_in_interiors"] = original_disallow
                        self.config.config["playlists"]["ds_pipeline"]["artist_spacing_min_gap"] = original_min_gap
                    except Exception:
                        pass

                # If all fallbacks failed, provide detailed error
                if ds_tracks is None:
                    fallback_summary = "\n".join([f"  - {mode}: {err[:100]}" for mode, err in fallback_attempts])
                    raise ValueError(
                        f"Unable to generate playlist even with progressive fallbacks.\n"
                        f"Seeds are too sonically/genre-isolated from your library.\n\n"
                        f"Attempts made:\n{fallback_summary}\n\n"
                        f"Suggestions:\n"
                        f"  - Try fewer seeds (2-3 instead of 4)\n"
                        f"  - Choose seeds that are more sonically similar to each other\n"
                        f"  - Add more music to your library in these genres"
                    )
            else:
                # Different error, re-raise
                raise

        if ds_tracks is None:
            raise ValueError("DS pipeline returned no tracks.")

        last_report = getattr(self, "_last_ds_report", None) or {}
        is_pier_bridge = (last_report.get("metrics") or {}).get("strategy") == "pier_bridge"

        audit_path = None
        try:
            audit_path = (last_report.get("playlist_stats") or {}).get("playlist", {}).get("audit_path")
        except Exception:
            audit_path = None

        exempt_pier_ids = {
            str(t.get("rating_key")) for t in resolved_seeds if t.get("rating_key")
        }
        # Use actual returned length for validation (may be shorter if fallback reduced target)
        actual_target_length = len(ds_tracks) if ds_tracks else track_count
        self._post_order_validate_ds_output(
            ordered_tracks=ds_tracks,
            expected_length=actual_target_length,
            excluded_track_ids=set(excluded_ids or set()),
            exempt_pier_track_ids=exempt_pier_ids,
            audit_path=str(audit_path) if audit_path else None,
        )

        if is_pier_bridge:
            final_tracks = ds_tracks
        else:
            final_tracks = self._ensure_seed_tracks_present(
                resolved_seeds,
                ds_tracks,
                track_count,
            )

        title = "Auto: Seeded"
        self._print_playlist_report(final_tracks, artist_name=None, dynamic=dynamic)

        _swap_log = (
            (self._last_ds_report.get("playlist_stats") or {})
            .get("playlist", {})
            .get("edge_repair_swap_log")
            if getattr(self, "_last_ds_report", None)
            else None
        )
        if _swap_log:
            from src.playlist.reporter import emit_edge_repair_log as _emit_repair_log
            _emit_repair_log(_swap_log)

        # Diagnostic: per-edge audit table (opt-in via emit_selected_edge_audit: true in config)
        if bool(getattr(self, "_last_ds_report", {}) and self._last_ds_report.get("emit_selected_edge_audit", False)):
            from src.playlist.reporter import emit_selected_edge_audit as _emit_edge_audit
            _beam_comps = (
                (self._last_ds_report.get("playlist_stats") or {})
                .get("playlist", {})
                .get("beam_edge_components")
            )
            _audit_rows = _build_edge_audit_rows(
                edge_scores_list=self._last_ds_report.get("edge_scores") or [],
                tracks=final_tracks,
                transition_floor=float(self._last_ds_report.get("transition_floor") or 0.20),
                beam_components=_beam_comps or None,
                artifact_path=self._last_ds_report.get("artifact_path"),
            )
            _emit_edge_audit(
                _audit_rows,
                transition_floor=float(self._last_ds_report.get("transition_floor") or 0.20),
            )

        # Add fallback info to report if fallbacks were used
        fallback_used = len(fallback_attempts) > 0
        if fallback_used:
            logger.info("✓ Playlist generated using fallback mode (relaxed constraints)")

        return {
            "title": title,
            "artists": tuple(sorted({t.get("artist") for t in resolved_seeds if t.get("artist")})),
            "genres": [],
            "tracks": final_tracks,
            "ds_report": getattr(self, "_last_ds_report", None),
            "fallback_mode_used": fallback_used,
            "fallback_attempts": fallback_attempts if fallback_used else None,
            **self._invariant_result_fields(),
        }

    def _get_additional_artist_tracks(self, artist: str, history: List[Dict[str, Any]],
                                      existing_tracks: List[Dict[str, Any]],
                                      count: int) -> List[Dict[str, Any]]:
        """
        Get additional tracks from the seed artist to meet quota

        Args:
            artist: Artist name
            history: Listening history
            existing_tracks: Tracks already in the playlist
            count: Number of additional tracks needed

        Returns:
            List of additional artist tracks
        """
        existing_keys = {t.get('rating_key') for t in existing_tracks}
        artist_tracks_from_history = [t for t in history if t.get('artist') == artist
                                      and t.get('rating_key') not in existing_keys]

        # Sort by play count
        artist_tracks_from_history.sort(key=lambda x: x.get('play_count', 0), reverse=True)

        # Return up to 'count' tracks
        return artist_tracks_from_history[:count]

    def _select_canonical_track(self, artist_tracks: List[Dict[str, Any]], target_title: str) -> Optional[Dict[str, Any]]:
        """
        Select a canonical track for a given artist/title by normalizing titles and
        preferring non-live/demo/remix variants.

        Phase 2: Delegates to utils.select_canonical_track()
        """
        return utils.select_canonical_track(
            artist_tracks=artist_tracks,
            target_title=target_title,
        )

    def _cluster_seeds_by_genre(self, seeds: List[Dict[str, Any]],
                                num_clusters: int) -> List[List[Dict[str, Any]]]:
        """
        Cluster seeds by genre similarity using stored metadata

        Args:
            seeds: List of seed tracks with genre tags
            num_clusters: Number of clusters (playlists) to create

        Returns:
            List of seed lists (one per cluster)
        """
        logger.info(f"Clustering {len(seeds)} seeds into {num_clusters} genre-similar groups...")

        seed_count_per_playlist = self.config.get('playlists', 'seed_count', default=5)

        # If we don't have enough seeds, just split evenly
        if len(seeds) < num_clusters * 2:
            logger.warning("Not enough seeds for proper clustering, using simple split")
            return self._simple_split_seeds(seeds, num_clusters, seed_count_per_playlist)

        # Build similarity matrix between all seeds
        logger.info("="*60)
        logger.info("Building artist similarity matrix using metadata genres...")
        logger.info("="*60)
        similarity_matrix = {}
        for i, seed1 in enumerate(seeds):
            for j, seed2 in enumerate(seeds):
                if i >= j:
                    continue
                similarity = self._calculate_artist_similarity(seed1, seed2)
                similarity_matrix[(i, j)] = similarity

        logger.info(f"\nSimilarity matrix complete - {len(similarity_matrix)} pairs calculated")
        logger.info("="*60)

        # Greedy clustering: Start with most similar seeds
        clusters = []
        assigned = set()

        # Sort seed pairs by similarity (highest first)
        sorted_pairs = sorted(similarity_matrix.items(), key=lambda x: x[1], reverse=True)

        logger.info("Starting greedy clustering (similarity threshold = 0.2):")
        logger.info("Top 10 most similar pairs:")
        for (i, j), sim in sorted_pairs[:10]:
            logger.info(f"  {seeds[i]['artist']} <-> {seeds[j]['artist']}: {sim:.2f}")

        # Build initial clusters from highly similar seeds
        for (i, j), similarity in sorted_pairs:
            if i in assigned or j in assigned:
                continue

            if similarity >= 0.2:  # Threshold for considering seeds similar
                # Find which cluster to add to, or create new one
                cluster_found = False
                for cluster_idx, cluster in enumerate(clusters):
                    if len(cluster) < seed_count_per_playlist:
                        # Check if both seeds are similar to existing cluster members
                        cluster_compatible = True
                        for existing_idx in cluster:
                            # Check compatibility with cluster
                            sim_i = similarity_matrix.get((min(i, existing_idx), max(i, existing_idx)), 0.0)
                            sim_j = similarity_matrix.get((min(j, existing_idx), max(j, existing_idx)), 0.0)
                            if sim_i < 0.2 or sim_j < 0.2:
                                cluster_compatible = False
                                break

                        if cluster_compatible:
                            logger.info(f"Adding pair to cluster {cluster_idx+1}: {seeds[i]['artist']} + {seeds[j]['artist']} (sim={similarity:.2f})")
                            cluster.append(i)
                            cluster.append(j)
                            assigned.add(i)
                            assigned.add(j)
                            cluster_found = True
                            break

                if not cluster_found and len(clusters) < num_clusters:
                    # Create new cluster
                    logger.info(f"Creating NEW cluster {len(clusters)+1} with: {seeds[i]['artist']} + {seeds[j]['artist']} (sim={similarity:.2f})")
                    clusters.append([i, j])
                    assigned.add(i)
                    assigned.add(j)

        # Fill remaining slots in clusters with compatible seeds
        logger.info("Filling remaining cluster slots with best-fit seeds:")
        for cluster_idx, cluster in enumerate(clusters):
            while len(cluster) < seed_count_per_playlist and len(assigned) < len(seeds):
                best_candidate = None
                best_avg_similarity = 0.0

                for idx in range(len(seeds)):
                    if idx in assigned:
                        continue

                    # Calculate average similarity to cluster members
                    similarities = []
                    for cluster_member_idx in cluster:
                        sim = similarity_matrix.get((min(idx, cluster_member_idx), max(idx, cluster_member_idx)), 0.0)
                        similarities.append(sim)

                    avg_sim = sum(similarities) / len(similarities) if similarities else 0.0
                    if avg_sim > best_avg_similarity:
                        best_avg_similarity = avg_sim
                        best_candidate = idx

                if best_candidate is not None:
                    cluster_members = [seeds[i]['artist'] for i in cluster]
                    logger.info(f"Adding to cluster {cluster_idx+1}: {seeds[best_candidate]['artist']} (avg_sim={best_avg_similarity:.2f} to {cluster_members[:2]}...)")
                    cluster.append(best_candidate)
                    assigned.add(best_candidate)
                else:
                    break

        # Create any remaining clusters with unassigned seeds
        unassigned = [i for i in range(len(seeds)) if i not in assigned]
        while unassigned and len(clusters) < num_clusters:
            new_cluster = []
            for _ in range(min(seed_count_per_playlist, len(unassigned))):
                if unassigned:
                    new_cluster.append(unassigned.pop(0))
            if new_cluster:
                clusters.append(new_cluster)

        # Convert indices back to seed objects
        seed_clusters = [[seeds[idx] for idx in cluster] for cluster in clusters]

        # Log cluster composition
        for i, cluster in enumerate(seed_clusters, 1):
            if cluster:
                cluster_genres = Counter()
                for seed in cluster:
                    for genre in seed.get('genres', ['unknown'])[:3]:
                        cluster_genres[genre] += 1
                logger.info(f"Cluster {i} genres: {dict(cluster_genres.most_common(5))}")
                logger.debug(f"Cluster {i} artists: {[s.get('artist') for s in cluster]}")

        return seed_clusters

    def _simple_split_seeds(self, seeds: List[Dict[str, Any]], num_clusters: int,
                           seeds_per_cluster: int) -> List[List[Dict[str, Any]]]:
        """Fallback: Simple split when not enough seeds for clustering"""
        clusters = []
        for i in range(0, len(seeds), seeds_per_cluster):
            cluster = seeds[i:i + seeds_per_cluster]
            if cluster:
                clusters.append(cluster)
            if len(clusters) >= num_clusters:
                break
        return clusters

    def _get_lastfm_history(self) -> List[Dict[str, Any]]:
        """
        Get listening history from Last.FM and match to library

        Returns:
            List of matched tracks with play counts
        """
        logger.info("Fetching Last.FM listening history")

        # Get history from Last.FM
        history_days = self.config.lastfm_history_days
        lastfm_tracks = self.lastfm.get_recent_tracks(days=history_days)

        if not lastfm_tracks:
            logger.warning("No Last.FM history found")
            return []

        logger.info(f"Retrieved {len(lastfm_tracks)} tracks from Last.FM")

        # Match to library
        matched_tracks: List[Dict[str, Any]] = []
        try:
            matched_tracks = self.matcher.match_lastfm_to_library(lastfm_tracks)
            logger.debug("Last.FM history match stats: raw=%d matched=%d", len(lastfm_tracks), len(matched_tracks))
        except Exception as exc:
            logger.warning("Last.FM history matching failed (%s); skipping matched history.", exc, exc_info=True)
            return []

        if not matched_tracks:
            logger.warning("No tracks could be matched to library")
            return []

        # Aggregate play counts
        aggregated = self.matcher.aggregate_play_counts(matched_tracks)

        return aggregated

    def _get_lastfm_scrobbles_raw(self, use_cache: bool = True) -> List[Dict[str, Any]]:
        """Get raw Last.FM scrobbles without library matching (for recency exclusion only).

        Returns nothing -- and makes no network call -- while the Freshness
        filter is disabled: these scrobbles have no other consumer, and a
        disabled filter must not reach Last.fm at all.
        """
        if not self.lastfm:
            return []
        if not self._freshness_enabled():
            logger.info(
                "Freshness filter disabled: skipping Last.fm scrobble fetch; no personal "
                "listening-history exclusions will be applied (stored %s kept, inactive)",
                self._freshness_settings_label(),
            )
            return []
        history_days = self.config.lastfm_history_days
        scrobbles = self.lastfm.get_recent_tracks(days=history_days, use_cache=use_cache)
        if not scrobbles:
            logger.info("No Last.FM scrobbles found for recency filtering")
            return []
        logger.info("Retrieved %d raw scrobbles from Last.FM for recency filtering", len(scrobbles))
        return scrobbles

    def _get_local_history(self) -> List[Dict[str, Any]]:
        """
        Get listening history from local library (fallback method)

        Returns:
            List of tracks from play history
        """
        logger.info("Fetching local listening history (Last.FM not available)")

        history_days = self.config.get('playlists', 'history_days', default=14)
        history = self.library.get_play_history(None, days=history_days)

        return history

    def _split_into_playlists(self, tracks: List[Dict[str, Any]],
                             count: int) -> List[List[Dict[str, Any]]]:
        """
        Split tracks into multiple playlists

        Args:
            tracks: Available tracks
            count: Number of playlists to create

        Returns:
            List of track lists
        """
        tracks_per_playlist = self.config.get('playlists', 'tracks_per_playlist', default=30)

        # Sort by weight (higher weight = more likely based on listening)
        sorted_tracks = sorted(tracks, key=lambda x: x.get('weight', 0), reverse=True)

        playlists = []

        for i in range(count):
            # Create playlist with different strategies
            if i == 0:
                # First playlist: Top weighted tracks
                playlist = sorted_tracks[:tracks_per_playlist]
            elif i == 1:
                # Second playlist: More diverse selection
                playlist = self._select_diverse(sorted_tracks, tracks_per_playlist)
            else:
                # Additional playlists: Random sampling
                population = sorted_tracks[:len(sorted_tracks)//2]
                sample_size = min(tracks_per_playlist, len(population))
                playlist = random.sample(population, sample_size) if sample_size > 0 else []

            if playlist:
                playlists.append(playlist)
                logger.info(f"Playlist {i+1}: {len(playlist)} tracks")

        return playlists

    def _select_diverse(self, tracks: List[Dict[str, Any]],
                       count: int) -> List[Dict[str, Any]]:
        """
        Select tracks ensuring artist diversity

        Args:
            tracks: Available tracks
            count: Number to select

        Returns:
            Diverse selection of tracks
        """
        selected = []
        used_artists = set()

        # First pass: one track per artist
        for track in tracks:
            artist = track.get('artist')
            if artist not in used_artists:
                selected.append(track)
                used_artists.add(artist)

                if len(selected) >= count:
                    break

        # Second pass: fill remaining slots
        if len(selected) < count:
            remaining = [t for t in tracks if t not in selected]
            needed = count - len(selected)
            selected.extend(remaining[:needed])

        return selected

    def _print_playlist_report(
        self,
        tracks: List[Dict[str, Any]],
        artist_name: str = None,
        dynamic: bool = False,
        verbose_edges: bool = False,
        seed_artist_names: Optional[List[str]] = None,
    ):
        """
        Print detailed track report showing how each track was selected

        Args:
            tracks: Final playlist tracks
            artist_name: Name of seed artist (if applicable)
            dynamic: Whether dynamic mode was used
            verbose_edges: Whether to print per-edge scores when available (DS)
            seed_artist_names: Every chip of a multi-artist blend, so the
                seed-share report covers all of them and not just the primary.
        """
        # The reporter must resolve artist identity the same way the generator
        # did, or its seed-share percentage describes a different run.
        ds_cfg = self.config.get("playlists", "ds_pipeline", default={}) or {}
        artist_identity_cfg = parse_artist_identity_config(
            (ds_cfg.get("constraints", {}) or {}).get("artist_identity", {})
        )
        # Phase 9: Delegate to reporter module
        reporter.print_playlist_report(
            tracks=tracks,
            artist_name=artist_name,
            dynamic=dynamic,
            verbose_edges=verbose_edges,
            last_ds_report=getattr(self, "_last_ds_report", None),
            seed_artist_names=seed_artist_names,
            artist_identity_cfg=artist_identity_cfg,
        )


# Example usage
if __name__ == "__main__":
    logger.info("Playlist Generator module loaded")
