"""Records handed between the stages of ``build_pier_bridge_playlist``.

``BuildRequest`` carries the caller's arguments unchanged; every later record is
produced by one stage and read by the stages after it.

Frozen, fixed once their stage has returned: ``BuildRequest``, ``ResolvedSeeds``,
``TrackUniverse``, ``ScoringSpaces``, ``SeedPlan``, ``BuildContext`` and
``SegmentSpec``.  Two lists inside them still grow: the run's ``warnings`` (appended
to by the spaces, seed-plan, length and fallback stages) and ``SeedPlan.lock_notices``
(appended to by the report stage).

Plain dataclasses that change: ``RunState`` is filled by the segment stages (length,
fallback, tail, record, commit) and only read by the finish and report stages;
``SegmentBuild`` is one segment's attempt: the fallback and tail stages set its
``path`` and the record stage sets ``full_segment``.  ``FinalPlaylist``
is built once by the finish stage and not changed afterwards.  The artist-cap ledger in
``ArtistRules`` also grows: the commit stage adds each segment's tracks to it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_identity_resolver import ArtistIdentityConfig
from src.playlist.pier_bridge.config import PierBridgeConfig, SegmentDiagnostics
from src.playlist.pier_bridge.eligible_universe import EligibleUniverse
from src.playlist.replacement_memory import ReplacementLean
from src.playlist.run_audit import InfeasibleHandlingConfig, RunAuditConfig, RunAuditEvent
from src.playlist.transition_metrics import TransitionMetricContext

if TYPE_CHECKING:
    from src.playlist.pier_bridge.artist_rules import ArtistRules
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


@dataclass
class RunState:
    """What the segment loop accumulates, segment by segment, over the whole build."""

    used_tracks: Set[int]  # bundle rows already placed (piers included); the same set every stage reads
    used_track_keys: Set[Tuple[str, str]]  # identity track keys already placed: no same song twice
    # Boundary context for cross-segment min_gap enforcement. Each segment's beam enforces
    # one-track-per-artist WITHIN the segment, but repeats across a segment boundary were
    # previously only blocked 1 position back (hardcoded), so e.g. an artist at the end of
    # segment N and the start of segment N+1 sat far closer than the configured min_gap.
    # The last `min_gap` placed artists are carried into the next segment's blocked set.
    # REASSIGNED after every committed segment: always read it through the record.
    recent_boundary_artists: List[str]
    warnings: List[Dict[str, Any]]  # the one list the earlier stages already appended to
    segments: List[List[int]]  # committed segments, each [pier_a, interior..., pier_b]
    beam_components: List[dict]  # flat per-edge component dicts for audit; repair/delete filter it into FinalPlaylist.beam_components
    diagnostics: List[SegmentDiagnostics]
    soft_genre_penalty_hits_total: int
    soft_genre_penalty_edges_scored_total: int
    local_sonic_penalty_hits_total: int
    local_sonic_edges_scored_total: int
    local_sonic_gate_rejected_total: int
    local_sonic_penalty_total: float
    bridge_floors_used: List[float]
    backoff_attempts_used: List[int]
    corridor_diags: List[Dict[str, Any]]  # one health entry per segment (corridor_segments in the stats)
    corridor_logged_segments: Set[int]  # segment indices whose health entry was already written
    # Edge-repair reseat (Task 5): accumulates every segment's FINAL corridor
    # membership (post-widening-ladder, i.e. the widened corridor if widening
    # fired -- the accepted attempt's candidates at each segment's acceptance
    # point, see build_segment in segment_length.py) across the whole generation.
    # repair_playlist_edges takes ONE candidate_indices for the entire repair
    # pass (confirmed: src/playlist/repair/edge_repair.py has no per-edge
    # scoping), so per the design spec §3 ("Repair stack ... candidate
    # universe becomes the segment's corridor, including widened material")
    # this union is the sanctioned corridor-mode substitute for the legacy
    # `universe` argument -- a repaired-in candidate is guaranteed to be a
    # member of AT LEAST ONE segment's corridor, not necessarily the specific
    # edge's own segment. Empty/unused on the legacy path.
    corridor_members_union: Set[int]
    tail_dp_attempted_segments: int  # tail-DP endgame (spec 2026-07-02) summary counters
    tail_dp_applied_segments: int
    flexed_segments: int  # segments whose length actually flexed (variable_bridge_length cap)
    build_start: float  # time.monotonic() when the segment loop started
    relaxation_budget_s: float  # wall-clock allowance for the relaxation tiers; inf without a deadline


@dataclass(frozen=True)
class BuildContext:
    """Everything a segment stage reads: the records so far, plus the run state it updates."""

    request: BuildRequest
    cfg: PierBridgeConfig
    seeds: ResolvedSeeds
    tracks: TrackUniverse
    spaces: ScoringSpaces
    plan: SeedPlan
    artists: "ArtistRules"
    state: RunState


@dataclass(frozen=True)
class SegmentSpec:
    """One segment of the loop: its piers and the settings fixed before any length is tried."""

    index: int
    pier_a: int
    pier_b: int
    pier_a_id: str
    pier_b_id: str
    nominal_length: int  # interior length from the even split; variable_bridge_length may add to it
    deadline_passed: bool  # the generation deadline had passed when the segment started
    allow_detours: bool  # dj_bridging: the pier pair is far apart and detours are allowed
    relaxation_enabled: bool  # dj_bridging relaxation attempts (ladder route shape) are on
    steering_source: str  # "taxonomy" or "dense": where the genre-arc targets come from


@dataclass
class SegmentBuild:
    """The accepted attempt of a segment at its chosen length; fallback, tail and record read and change it."""

    path: Optional[List[int]]  # interior tracks; None when no attempt found a path (an empty list is a valid path)
    interior_len: int  # the chosen length
    candidates: List[int]  # the accepted attempt's candidate pool
    candidate_artist_keys: Dict[int, str]
    pool_cache: Optional[Dict[str, Any]]
    failure_reason: Optional[str]
    bridge_floor: float
    backoff_attempts: List[float]
    backoff_used_count: int
    widened_search_used: bool
    expansions: int
    pool_size_initial: int
    pool_size_final: int
    beam_width_used: int
    soft_genre_penalty_hits: int
    soft_genre_penalty_edges_scored: int
    local_sonic_stats: Dict[str, Any]
    waypoint_stats: Dict[str, Any]
    pool_diag: Dict[str, Any]
    edge_components: List[dict]
    ladder_diag: Dict[str, Any]
    relaxation_attempts: List[Dict[str, Any]]
    relaxation_success_attempt: Optional[int]
    cfg_used: PierBridgeConfig  # the config the attempt ran with
    micro_pier_diag: Dict[str, Any] = field(default_factory=dict)  # filled by a micro-pier split
    full_segment: List[int] = field(default_factory=list)  # [pier_a, interior..., pier_b]; filled by record_segment


@dataclass
class FinalPlaylist:
    """The playlist after assembly, edge repair and edge delete."""

    indices: List[int]  # final track indices, in playlist order
    seed_positions: List[int]  # pier positions found while concatenating (not recomputed after the passes)
    beam_components: List[dict]  # per-edge components of the edges that survive the passes; the report reads this list
    repair_log: List[Dict[str, Any]]  # edge repair swap log
    delete_log: List[Dict[str, Any]]  # edge delete log
