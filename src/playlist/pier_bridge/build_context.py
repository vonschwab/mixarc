"""Records handed between the stages of ``build_pier_bridge_playlist``.

``BuildRequest`` carries the caller's arguments unchanged; every later record is
produced by one stage and read by the stages after it.  The records are frozen
because nothing changes them once their stage has returned.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.pier_bridge.eligible_universe import EligibleUniverse
from src.playlist.replacement_memory import ReplacementLean
from src.playlist.run_audit import InfeasibleHandlingConfig, RunAuditConfig, RunAuditEvent
from src.playlist.transition_metrics import TransitionMetricContext

if TYPE_CHECKING:
    from src.playlist.pier_bridge.taxonomy_steering import GenrePairSimProvider

# Fixed name: tests and saved-log recipes select on "src.playlist.pier_bridge_builder",
# so every stage module logs through this one logger rather than its own __name__.
logger = logging.getLogger("src.playlist.pier_bridge_builder")


@dataclass(frozen=True)
class BuildRequest:
    """The arguments of ``build_pier_bridge_playlist`` (except ``cfg``), as received."""

    # Seeds
    seed_track_ids: List[str]
    total_tracks: int
    seed_locks: Optional[Mapping[str, int]]
    seed_artist_keys_override: Optional[Sequence[str]]

    # Candidates and genre
    bundle: ArtifactBundle
    candidate_pool_indices: List[int]
    allowed_track_ids_set: Optional[set[str]]
    internal_connector_indices: Optional[Set[int]]
    internal_connector_max_per_segment: int
    internal_connector_priority: bool
    albums_by_index: Optional[Dict[int, str]]
    X_genre_smoothed: Optional[np.ndarray]
    genre_method: str
    genre_mode: Optional[str]
    sonic_mode: Optional[str]

    # Per-track features
    perceptual_bpm: Optional[np.ndarray]
    tempo_stability_arr: Optional[np.ndarray]
    onset_rate: Optional[np.ndarray]
    energy_matrix: Optional[np.ndarray]
    voice_prob: Optional[np.ndarray]
    popularity_values: Optional[np.ndarray]
    popularity_ranks: Optional[np.ndarray]
    popularity_rank_cutoff: Optional[int]
    replacement_lean: Optional[ReplacementLean]

    # Tag steering
    sonic_tag_affinity: Optional[np.ndarray]
    sonic_tag_beam_weight: float
    tag_steering_worst_edge_band: float
    tag_steering_relax_bridge_admission: bool
    on_tag_guarantee_ids: Optional[set[str]]
    on_tag_segment_guarantee_max: int
    on_tag_segment_guarantee_per_artist: int
    tag_anchor_track_ids: Optional[set[str]]
    tag_anchor_gap_insertion: bool
    tag_anchor_min_bridge: float
    tag_steering_waypoint_top_fraction: float

    # Limits
    min_gap: int
    deadline: Optional[float]
    artist_identity_cfg: Optional[ArtistIdentityConfig]
    infeasible_handling: InfeasibleHandlingConfig  # defaulted by the builder when the caller passed None

    # Audit
    audit_config: RunAuditConfig  # defaulted by the builder when the caller passed None
    audit_events: Optional[list[RunAuditEvent]]
    audit_enabled: bool  # audit_config.enabled and an events list was supplied
    top_k: int  # candidates kept per audit event; 0 when audit is off


@dataclass(frozen=True)
class ResolvedSeeds:
    """The seed tracks looked up in the bundle, duplicates removed, order kept."""

    indices: List[int]
    id_set: Set[str]
    count: int  # number of distinct seeds (len(indices))


@dataclass(frozen=True)
class TrackUniverse:
    """The tracks the segments may draw from, and the per-track arrays aligned to them."""

    universe: List[int]  # deduped candidate pool minus the seeds
    corridor: Optional[EligibleUniverse]  # library-wide eligible universe the corridor pools narrow per segment
    genre_dense: Optional[np.ndarray]  # dense genre rows of corridor.indices; None without a dense embedding
    artist_keys: List[str]  # identity artist key per corridor row ("" when it could not be computed)
    track_keys: List[Tuple[str, str]]  # identity track key per corridor row
    duration_penalty_values: Optional[np.ndarray]  # per-bundle-row long-track penalty for the beam; None = off
    duration_reference_ms: Optional[float]  # seed-median duration the penalty is measured from
    duration_penalty_weight: float
    on_tag_guarantee_indices: Optional[Set[int]]  # on-tag guarantee ids resolved to bundle rows
    pooling_mode: str  # always "corridor"; reported in the stats
    replacement_penalty: Optional[np.ndarray]  # per-bundle-row lean away from replaced tracks; None = inactive
    replacement_weight: float


@dataclass(frozen=True)
class ScoringSpaces:
    """The similarity spaces and genre material the beam and the reports score in."""

    X_full_norm: np.ndarray  # normalized sonic space for cosine similarity
    X_full_tr_norm: np.ndarray  # transition-space matrices from metric_context (start/mid/end may be None)
    X_start_tr_norm: Optional[np.ndarray]
    X_mid_tr_norm: Optional[np.ndarray]
    X_end_tr_norm: Optional[np.ndarray]
    metric_context: TransitionMetricContext  # the final one, carrying X_genre_norm; single source of transition scores
    X_genre_raw: Optional[np.ndarray]
    X_genre_smoothed: Optional[np.ndarray]  # the caller's matrix, else the bundle's
    X_genre_dense: Optional[np.ndarray]
    X_genre_norm: Optional[np.ndarray]  # row-normalized X_genre_smoothed
    X_genre_norm_idf: Optional[np.ndarray]  # IDF-weighted X_genre_norm; only with dj_bridging + IDF
    genre_idf: Optional[np.ndarray]
    # The genre vocabulary the dj_bridging "ladder" route loaded; None unless that route
    # ran and found a vocab. NOT bundle.genre_vocab: the beam must get this one.
    genre_vocab: Optional[np.ndarray]
    genre_graph: Optional[dict[str, list[tuple[str, float]]]]  # ladder similarity graph (YAML)
    genre_graph_arc: Optional[dict[str, list[tuple[str, float]]]]  # niche graph for genre-arc steering
    genre_track_counts: Optional[dict[str, int]]  # tracks per genre, for the taxonomy waypoint mass filter
    pair_sim_provider: Optional["GenrePairSimProvider"]  # tag-level pairwise genre-edge scorer
    allowed_set_indices: Optional[Set[int]]  # allowed_track_ids_set as bundle rows, seeds included


@dataclass(frozen=True)
class SeedPlan:
    """The pier sequence and the segment lengths between its piers."""

    ordered_seeds: List[int]  # piers in playlist order: seeds, placed tag anchors, mini-pier waypoints
    num_segments: int
    segment_lengths: List[int]  # nominal interior length per segment
    is_single_seed_arc: bool  # one seed: it is both the first and the last pier
    expected_seed_pier_count: int  # seed piers that should reach the final playlist (before waypoints)
    seeds_to_order: List[int]  # the artist piers that were ordered (tag anchors are placed afterwards)
    lock_slot_by_id: Dict[str, int]  # seed track id -> slot it is locked to
    lock_notices: List[str]  # lock problems for the listener; the final report appends to this same list
