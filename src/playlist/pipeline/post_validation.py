"""Post-order validation + failure diagnostic messages.

Extracted from pipeline.core.generate_playlist_ds (Tier-1.5 split).

Two responsibilities:
  * build_failure_diagnostic: classifies a pier-bridge failure into one of
    three user-facing root-cause buckets (genre isolation, sonic isolation,
    insufficient pool) and returns the diagnostic message + raw counters
    for audit emission.
  * run_post_order_validation: enforces the post-order DS contract — length
    must match, no recency-excluded ids may appear (except piers).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.features.artifacts import ArtifactBundle
from src.playlist.artist_aliases import sibling_links_configured
from src.playlist.spacing import sibling_tokens_for_index

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoolDiagnostics:
    """Bottleneck classification numbers from the candidate-pool stats."""
    admitted: int
    rejected_sonic: int
    rejected_genre: int
    total_considered: int


@dataclass(frozen=True)
class FailureDiagnostic:
    """User-facing failure message + structured counters for the audit."""
    failure_reason: str
    diagnostic_msg: str
    pool_diagnostics: PoolDiagnostics


def build_failure_diagnostic(
    pool_stats: Dict[str, Any],
    pb_failure_reason: Optional[str],
    *,
    pool_indices_count: int,
    seed_track_ids_for_pier_count: int,
    cfg_mode: str,
    cfg_genre_gate_min_similarity: float,
) -> FailureDiagnostic:
    """Classify a pier-bridge failure and produce the user-facing message.

    Three root-cause buckets, in priority order:
      1. GENRE ISOLATION — admitted=0 and any tracks were rejected by genre
      2. SONIC ISOLATION — admitted=0 and any tracks were rejected by sonic
      3. INSUFFICIENT CANDIDATE POOL — 0 < admitted < 10
    Otherwise the raw failure reason is returned unmodified.
    """
    failure_reason = str(pb_failure_reason or "pier-bridge failed")

    admitted = int(pool_stats.get("pool_size", pool_indices_count))
    rejected_sonic = int(pool_stats.get("below_sonic_similarity", 0))
    rejected_genre = int(pool_stats.get("below_genre_similarity", 0))
    total_considered = int(pool_stats.get("total_candidates_considered", 0))

    diagnostic_msg = failure_reason
    if admitted == 0 and rejected_genre > 0:
        # Genre gating eliminated all candidates
        passed_sonic = total_considered - rejected_sonic if total_considered > rejected_sonic else 0
        diagnostic_msg = (
            f"{failure_reason}\n\n"
            f"🔍 Root cause: GENRE ISOLATION\n"
            f"   - {passed_sonic} tracks passed sonic similarity\n"
            f"   - ALL {rejected_genre} were rejected by genre filter (min_similarity={cfg_genre_gate_min_similarity:.2f})\n"
            f"   - Zero candidates remained for playlist generation\n\n"
            f"💡 This artist's genres are too isolated from your library.\n"
            f"   Suggestions:\n"
            f"   - Reduce genre mode from {cfg_mode} to 'narrow' or 'dynamic'\n"
            f"   - Add more music in similar genres to your library\n"
            f"   - Use genre mode 'discover' to disable hard genre filtering"
        )
    elif admitted == 0 and rejected_sonic > 0:
        # Sonic similarity eliminated all candidates
        diagnostic_msg = (
            f"{failure_reason}\n\n"
            f"🔍 Root cause: SONIC ISOLATION\n"
            f"   - {rejected_sonic} of {total_considered} tracks rejected by sonic floor\n"
            f"   - Zero candidates remained for playlist generation\n\n"
            f"💡 This artist's sound is too sonically isolated from your library.\n"
            f"   Suggestions:\n"
            f"   - Reduce sonic mode from {cfg_mode} to 'narrow' or 'dynamic'\n"
            f"   - Add more sonically similar music to your library"
        )
    elif admitted > 0 and admitted < 10:
        # Small pool passed filters but not enough for bridging
        diagnostic_msg = (
            f"{failure_reason}\n\n"
            f"🔍 Root cause: INSUFFICIENT CANDIDATE POOL\n"
            f"   - Only {admitted} candidates passed all filters\n"
            f"   - Rejected: {rejected_sonic} sonic, {rejected_genre} genre\n"
            f"   - Need more candidates to bridge between {seed_track_ids_for_pier_count} seeds\n\n"
            f"💡 The candidate pool is too small for multi-seed bridging.\n"
            f"   Suggestions:\n"
            f"   - Use fewer seeds (1-2 instead of {seed_track_ids_for_pier_count})\n"
            f"   - Reduce filtering: set genre/sonic modes to 'discover'\n"
            f"   - Choose seeds that are more sonically/genre similar to each other"
        )

    return FailureDiagnostic(
        failure_reason=failure_reason,
        diagnostic_msg=diagnostic_msg,
        pool_diagnostics=PoolDiagnostics(
            admitted=admitted,
            rejected_sonic=rejected_sonic,
            rejected_genre=rejected_genre,
            total_considered=total_considered,
        ),
    )


@dataclass(frozen=True)
class PostOrderValidation:
    """Result of post-order validation — summary stats, errors, and warnings.

    ``errors`` make the caller RAISE (``pipeline/core.py``). ``warnings`` do not:
    they mark the run degraded so a hard-invariant breach is visible without
    turning a flawed playlist into no playlist. See
    ``docs/superpowers/specs/2026-07-25-genre-mode-pass1-invariants.md`` §4.2 —
    artist-gap violations move to ``errors`` once Pass 3 can reseed piers.
    """
    summary: Dict[str, int]
    errors: List[str]
    recency_overlap_ids: List[str]
    warnings: List[str] = field(default_factory=list)
    # Artist-identity picture of the final playlist (see
    # ``summarize_artist_identities``): total tracks, distinct identities, and
    # every duplicated identity with its positions and whether the user's own
    # seeds asked for it. Always populated, whatever the diversity mode.
    artist_report: Dict[str, Any] = field(default_factory=dict)


def find_artist_gap_violations(
    identity_key_sets, min_gap: int, *, pier_positions=None
) -> List[tuple]:
    """Pairs of tracks closer than ``min_gap`` whose identity key sets INTERSECT.

    Returns ``(pos_i, pos_j, shared_key, gap)`` with 1-indexed positions.

    Each element of ``identity_key_sets`` is one track's set of identity keys from
    ``resolve_artist_identity_keys`` — a collaboration contributes one key per
    participant. Conflict is set intersection, matching how the beam enforces
    min_gap: "Bill Evans" and "Bob Brookmeyer & Bill Evans" ARE the same artist
    for this purpose, and collapsing each track to a single string would silently
    miss that.

    ``pier_positions`` (0-indexed) marks the STRUCTURAL ANCHORS. A pair is skipped
    only when BOTH endpoints are piers, because min_gap never governed pier
    placement: the beam places piers unconditionally from the topology and applies
    min_gap to what it puts BETWEEN them (pier_bridge/artist_rules.py — "piers are placed
    unconditionally (never gated on novelty)"). In artist mode every pier is the
    seed artist by construction, so checking pier-vs-pier reported the seed artist
    against itself on every run. It was also unsatisfiable by arithmetic: P piers at
    min_gap G need (P-1)*G+1 slots, and a 30-track Cut Worms playlist with 6 piers
    and min_gap 9 would need 46. A guarantee no layout can meet is not a guarantee.

    Pier-vs-bridge is deliberately still checked — a bridge track sharing the pier
    artist inside an interior is a real ``disallow_pier_artists_in_interiors``
    breach, not a structural artifact. So is bridge-vs-bridge.

    ``shared_key`` is the lexicographically smallest intersecting key so output is
    deterministic. ``min_gap <= 0`` disables the check.
    """
    sets = [set(s) for s in identity_key_sets]
    gap = int(min_gap)
    if gap <= 0:
        return []
    piers = {int(p) for p in (pier_positions or ())}
    out: List[tuple] = []
    for i in range(len(sets)):
        for j in range(i + 1, min(i + gap, len(sets))):
            if i in piers and j in piers:
                continue
            shared = sets[i] & sets[j]
            if shared:
                out.append((i + 1, j + 1, min(shared), j - i))
    return out


def find_sibling_adjacent_violations(sibling_token_sets, *, pier_positions=None) -> List[tuple]:
    """Directly adjacent tracks that share a sibling group (one person, two names).

    Siblings may share a playlist; they may not be neighbours. Returns
    ``(pos_i, pos_j, shared_token)`` with 1-indexed positions, ``pos_j == pos_i + 1``.

    Each element is one track's ``sibling:<group>`` tokens
    (``spacing.sibling_tokens_for_index``). Sibling groups are deliberately not part
    of the artist identity keys, so ``find_artist_gap_violations`` cannot see them.
    The exemption matches that check: a pair is skipped only when BOTH tracks are
    piers (the user's own seeds), which is their request, not the generator's doing.
    """
    sets = [set(s) for s in sibling_token_sets]
    piers = {int(p) for p in (pier_positions or ())}
    out: List[tuple] = []
    for i in range(len(sets) - 1):
        if i in piers and (i + 1) in piers:
            continue
        shared = sets[i] & sets[i + 1]
        if shared:
            out.append((i + 1, i + 2, min(shared)))
    return out


def find_artist_cap_violations(
    identity_key_sets, max_per_artist: int, per_artist_overrides: Optional[Dict[str, int]] = None,
) -> List[tuple]:
    """Identity keys appearing in more than their cap's worth of tracks, as
    ``(key, count)`` ordered by count desc then key.

    Counts per PARTICIPANT: a collaboration counts toward every member's total,
    matching the beam's per-artist accounting. ``max_per_artist <= 0`` disables
    the check for every key with no entry in ``per_artist_overrides``.

    ``per_artist_overrides`` (default ``None``, every key uses ``max_per_artist``):
    a key present here uses ITS OWN cap instead of the global ``max_per_artist``.
    This is for the multi-artist blend (xhigh review Finding 6): a relaxed cap
    is only correct for the NAMED/seed artists (each of whom legitimately
    appears at every one of their own group's piers), never for an incidental
    non-seed identity that happens to show up as bridge fill -- applying the
    relaxed cap globally (the pre-fix behavior: scaling ``max_per_artist``
    itself for the whole call) silently disabled this hard diversity
    constraint for every OTHER artist in the playlist too. Every other caller
    (GENRE/SEEDS/HISTORY modes, and ARTIST mode's own single-seed case) passes
    ``None`` and is unaffected.
    """
    from collections import Counter

    cap = int(max_per_artist)
    overrides = {str(k): int(v) for k, v in (per_artist_overrides or {}).items()}
    if cap <= 0 and not overrides:
        return []
    counts: Counter = Counter()
    for s in identity_key_sets:
        for key in set(s):
            if key:
                counts[key] += 1

    def _cap_for(key: str) -> int:
        return overrides.get(key, cap)

    return sorted(
        ((a, n) for a, n in counts.items() if _cap_for(a) > 0 and n > _cap_for(a)),
        key=lambda t: (-t[1], t[0]),
    )


def _positions_by_identity(identity_key_sets) -> Dict[str, List[int]]:
    """identity key -> 0-indexed positions of every track carrying it."""
    out: Dict[str, List[int]] = {}
    for pos, keys in enumerate(identity_key_sets):
        for key in set(keys):
            if key:
                out.setdefault(str(key), []).append(pos)
    return out


def summarize_artist_identities(identity_key_sets, *, seed_positions=None) -> Dict[str, Any]:
    """What the final playlist looks like in artist-identity terms.

    Purely descriptive -- it makes no judgement about any policy. Returns::

        {"total_tracks": N,
         "distinct_artist_identities": K,
         "duplicates": [{"artist", "count", "positions", "seed_positions",
                         "generated_positions", "requested_by_seeds"}, ...]}

    Positions are 1-indexed. ``seed_positions`` (0-indexed) are the tracks the
    USER asked for; ``requested_by_seeds`` is True when every occurrence of the
    identity is one of those, i.e. the repeat is the user's own doing and not
    something the generator added.
    """
    sets = [set(s) for s in identity_key_sets]
    seeds = {int(p) for p in (seed_positions or ())}
    by_key = _positions_by_identity(sets)
    duplicates: List[Dict[str, Any]] = []
    for key, positions in sorted(by_key.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(positions) < 2:
            continue
        seed_pos = [p + 1 for p in positions if p in seeds]
        generated = [p + 1 for p in positions if p not in seeds]
        duplicates.append({
            "artist": key,
            "count": len(positions),
            "positions": [p + 1 for p in positions],
            "seed_positions": seed_pos,
            "generated_positions": generated,
            "requested_by_seeds": not generated,
        })
    return {
        "total_tracks": len(sets),
        "distinct_artist_identities": len(by_key),
        "duplicates": duplicates,
    }


def find_artist_diversity_violations(
    identity_key_sets, artist_cap: Optional[int], *, seed_positions=None
) -> List[Dict[str, Any]]:
    """Breaches of the playlist-wide artist cap ("One Each" = cap 1).

    Every track counts toward the cap, seeds included -- but seeds are the
    user's explicit request and are never themselves a breach. For each
    identity the generator may add at most ``max(0, cap - seed_count)`` tracks
    of its own; anything beyond that is a violation. So with cap 1:

      * a seed artist appearing again in a bridge  -> violation
      * two seeds by one artist, nothing else      -> fine (requested)
      * two seeds by one artist plus a bridge pick -> violation
      * one bridge artist used twice               -> violation

    ``artist_cap`` of None or <= 0 disables the check. Positions are 1-indexed;
    results are ordered by artist key.
    """
    if artist_cap is None or isinstance(artist_cap, bool) or int(artist_cap) <= 0:
        return []
    cap = int(artist_cap)
    sets = [set(s) for s in identity_key_sets]
    seeds = {int(p) for p in (seed_positions or ())}
    out: List[Dict[str, Any]] = []
    for key, positions in sorted(_positions_by_identity(sets).items()):
        seed_pos = [p + 1 for p in positions if p in seeds]
        generated = [p + 1 for p in positions if p not in seeds]
        allowed = max(0, cap - len(seed_pos))
        if len(generated) > allowed:
            out.append({
                "artist": key,
                "count": len(positions),
                "positions": [p + 1 for p in positions],
                "seed_positions": seed_pos,
                "generated_positions": generated,
                "allowed_generated": allowed,
            })
    return out


def _resolve_artist_identities(
    bundle: ArtifactBundle, ordered_track_ids: List[str], cfg
) -> List[set]:
    """One identity key SET per ordered track, matching how the beam compares artists.

    Mirrors the beam's gate (``artist_identity_cfg is not None and cfg.enabled``):
    when identity resolution is on, use ``resolve_canonical_artist_keys`` (the
    beam's own resolver) so a collaboration yields one key per participant and
    alias-linked names collapse to one identity; when off, fall back to the
    bundle's own artist key (alias-resolved) as a single-element set.
    Unresolvable tracks get an empty set, which by construction never conflicts
    with anything.
    """
    from src.playlist.artist_aliases import resolve_alias

    use_identity = cfg is not None and getattr(cfg, "enabled", False)
    resolver = None
    if use_identity:
        from src.playlist.artist_identity_resolver import resolve_canonical_artist_keys

        resolver = resolve_canonical_artist_keys

    out: List[set] = []
    for tid in ordered_track_ids:
        idx = bundle.track_id_to_index.get(str(tid))
        if idx is None:
            out.append(set())
            continue
        try:
            artist = ""
            if bundle.track_artists is not None:
                artist = str(bundle.track_artists[int(idx)])
            if resolver is not None and artist:
                out.append(set(resolver(artist, cfg)))
                continue
            if bundle.artist_keys is not None:
                out.append({resolve_alias(str(bundle.artist_keys[int(idx)]).strip().lower())})
            else:
                out.append({resolve_alias(artist.strip().lower())} if artist else set())
        except Exception:
            out.append(set())
    return out


def run_post_order_validation(
    *,
    bundle: ArtifactBundle,
    ordered_track_ids: List[str],
    expected_length: int,
    excluded_track_ids: Optional[set],
    seed_track_ids_for_pier: List[str],
    artist_identity_cfg: Any = None,
    min_gap: int = 0,
    max_tracks_per_artist: int = 0,
    max_tracks_per_artist_overrides: Optional[Dict[str, int]] = None,
    pier_ratio_target: float = 0.0,
    pier_ratio_tolerance: float = 0.0,
    playlist_artist_cap: Optional[int] = None,
) -> PostOrderValidation:
    """Run the post-order DS contract checks.

    Hard checks (appended to ``errors``; the caller raises):
      * No track in ``excluded_track_ids`` may appear (piers are exempt).

    Soft checks (appended to ``warnings``; the run is marked degraded but still
    returns a playlist — see spec 2026-07-25-genre-mode-pass1-invariants.md §4.2):
      * Artist gap: same-identity tracks closer than ``min_gap``.
      * Sibling adjacency: tracks by sibling-linked artists (one person, two
        names) directly next to each other, unless both are seeds -- see
        ``find_sibling_adjacent_violations``.
      * Per-artist cap: an identity appearing more than ``max_tracks_per_artist``
        times. Pass the beam's DERIVED cap, not the raw config literal.
        ``max_tracks_per_artist_overrides`` (xhigh review Finding 6) lets
        specific identity keys (the multi-artist blend's named/seed/joint
        artists) use a relaxed cap of their own while every other identity
        stays on the unscaled ``max_tracks_per_artist`` -- see
        ``find_artist_cap_violations``.
      * Pier ratio: piers/total must stay within ``pier_ratio_tolerance`` of
        ``pier_ratio_target``.
      * Artist diversity ("One Each"): with ``playlist_artist_cap`` set (the
        run's ``pier_bridge.max_non_seed_tracks_per_artist``), no identity may
        have more generator-added tracks than the cap leaves after the user's
        own seeds -- see ``find_artist_diversity_violations``. Repeated
        explicit seeds are reported, never flagged.

    Independently of any policy, the artist-identity picture of the final
    playlist (total / distinct / every duplicate with positions and whether the
    seeds asked for it) is logged at INFO and returned as ``artist_report``.

    Length is deliberately NOT checked. Variable-bridge mode flexes interior
    length to lift the worst edge (approved 2026-06-28), so totals intentionally
    land in a band — exact-N is not a goal. Track count is arbitrary anyway given
    tracks vary in duration; the meaningful invariant is the pier-to-bridge ratio,
    checked above.

    All new checks default to disabled so existing callers are unaffected.

    Returns a ``PostOrderValidation`` carrying the summary dict (for audit
    emission), error strings, and warning strings.
    """
    excluded_ids_set = {str(t) for t in (excluded_track_ids or set())}
    pier_ids_set = {str(t) for t in seed_track_ids_for_pier}
    recency_overlap_ids = [
        tid for tid in ordered_track_ids if (tid in excluded_ids_set and tid not in pier_ids_set)
    ]
    summary = {
        "recency_overlap_count": int(len(recency_overlap_ids)),
        "final_size": int(len(ordered_track_ids)),
        "expected_size": int(expected_length),
    }

    errors: List[str] = []
    warnings: List[str] = []

    # Length is informational only — the band is deliberate (see docstring).
    if expected_length > 0 and len(ordered_track_ids) != expected_length:
        logger.info(
            "post_order_validation: length_in_band final=%d requested=%d "
            "(variable-bridge flex; exact-N is not a goal)",
            len(ordered_track_ids),
            expected_length,
        )

    identities = _resolve_artist_identities(bundle, ordered_track_ids, artist_identity_cfg)

    # Structural anchors. Computed here, never left to the caller: min_gap governs
    # what the beam places BETWEEN piers, so a pier-vs-pier pair is not a breach —
    # see find_artist_gap_violations. Forgetting this is what made artist mode
    # report the seed artist against its own piers on every run.
    pier_positions = [
        i for i, tid in enumerate(ordered_track_ids) if str(tid) in pier_ids_set
    ]

    gap_violations = find_artist_gap_violations(
        identities, min_gap, pier_positions=pier_positions
    )
    if gap_violations:
        by_artist: Dict[str, List[int]] = {}
        for i, j, artist, _g in gap_violations:
            positions = by_artist.setdefault(artist, [])
            for p in (i, j):
                if p not in positions:
                    positions.append(p)
        for artist, positions in sorted(by_artist.items()):
            msg = (
                f"artist_gap_violation: artist={artist} positions={sorted(positions)} "
                f"configured_min_gap={int(min_gap)}"
            )
            warnings.append(msg)
            logger.warning("post_order_validation: %s", msg)

    sibling_violations: List[tuple] = []
    if sibling_links_configured():
        sibling_tokens = []
        for tid in ordered_track_ids:
            idx = bundle.track_id_to_index.get(str(tid))
            sibling_tokens.append(
                frozenset() if idx is None
                else sibling_tokens_for_index(bundle, int(idx), artist_identity_cfg)
            )
        sibling_violations = find_sibling_adjacent_violations(
            sibling_tokens, pier_positions=pier_positions
        )
    for i, j, token in sibling_violations:
        msg = (
            f"sibling_adjacent_violation: group={token.removeprefix('sibling:')} "
            f"positions={[i, j]}"
        )
        warnings.append(msg)
        logger.warning("post_order_validation: %s", msg)

    cap_violations = find_artist_cap_violations(
        identities, max_tracks_per_artist, max_tracks_per_artist_overrides,
    )
    for artist, count in cap_violations:
        msg = (
            f"artist_cap_violation: artist={artist} count={count} "
            f"configured_max={int(max_tracks_per_artist)}"
        )
        warnings.append(msg)
        logger.warning("post_order_validation: %s", msg)

    # Always RECORD the pier ratio; only WARN when a target band is supplied.
    # Callers currently pass no target: the obvious candidate, max_artist_fraction_final,
    # is a per-artist cap fraction, not a pier-ratio target, and mini-piers legitimately
    # add structural anchors beyond the derived base pier count — so comparing against it
    # fires on nearly every run (measured: reggae 6 piers / 28 tracks = 0.214 vs 0.125).
    # Recording it makes the ratio observable so a real band can be chosen from evidence
    # rather than invented.
    if ordered_track_ids:
        pier_hits = sum(1 for tid in ordered_track_ids if str(tid) in pier_ids_set)
        actual_ratio = pier_hits / float(len(ordered_track_ids))
        summary["pier_count"] = int(pier_hits)
        summary["pier_ratio_milli"] = int(round(actual_ratio * 1000))
        if pier_ratio_target > 0.0 and abs(actual_ratio - pier_ratio_target) > pier_ratio_tolerance:
            msg = (
                f"pier_ratio_out_of_band: actual={actual_ratio:.3f} "
                f"target={pier_ratio_target:.3f} tolerance={pier_ratio_tolerance:.3f}"
            )
            warnings.append(msg)
            logger.warning("post_order_validation: %s", msg)

    summary["artist_gap_violations"] = int(len(gap_violations))
    summary["artist_cap_violations"] = int(len(cap_violations))
    summary["sibling_adjacent_violations"] = int(len(sibling_violations))

    # Artist-identity report + the playlist-wide artist cap ("One Each").
    # `pier_positions` are the user's seeds (seed_track_ids_for_pier), not the
    # generated mini-pier waypoints -- a waypoint is a generator pick and is
    # judged like any bridge track.
    artist_report = summarize_artist_identities(identities, seed_positions=pier_positions)
    diversity_violations = find_artist_diversity_violations(
        identities, playlist_artist_cap, seed_positions=pier_positions
    )
    for violation in diversity_violations:
        msg = (
            f"artist_diversity_violation: artist={violation['artist']} "
            f"positions={violation['positions']} "
            f"seed_positions={violation['seed_positions']} "
            f"generated_positions={violation['generated_positions']} "
            f"configured_max_per_artist={int(playlist_artist_cap or 0)} "
            f"allowed_generated={violation['allowed_generated']}"
        )
        warnings.append(msg)
        logger.warning("post_order_validation: %s", msg)
    duplicates = artist_report["duplicates"]
    requested = [d for d in duplicates if d["requested_by_seeds"]]
    artist_report["playlist_artist_cap"] = (
        int(playlist_artist_cap) if playlist_artist_cap else None
    )
    artist_report["diversity_violations"] = diversity_violations
    summary["distinct_artist_identities"] = int(artist_report["distinct_artist_identities"])
    summary["duplicate_artist_identities"] = int(len(duplicates))
    summary["duplicates_requested_by_seeds"] = int(len(requested))
    summary["artist_diversity_violations"] = int(len(diversity_violations))
    logger.info(
        "post_order_validation: artists | total_tracks=%d distinct_artist_identities=%d "
        "(every credited artist, collaborators included, so it can exceed total_tracks; "
        "the playlist's distinct_artists counts primary credits only) "
        "duplicate_identities=%d (requested_by_seeds=%d) artist_cap=%s diversity_violations=%d "
        "sibling_adjacent_violations=%d",
        int(artist_report["total_tracks"]),
        int(artist_report["distinct_artist_identities"]),
        len(duplicates),
        len(requested),
        (int(playlist_artist_cap) if playlist_artist_cap else "none"),
        len(diversity_violations),
        len(sibling_violations),
    )
    for dup in duplicates:
        logger.info(
            "post_order_validation: duplicate artist=%s positions=%s seed_positions=%s "
            "generated_positions=%s requested_by_seeds=%s",
            dup["artist"], dup["positions"], dup["seed_positions"],
            dup["generated_positions"], dup["requested_by_seeds"],
        )

    if recency_overlap_ids:
        offenders: List[str] = []
        for tid in recency_overlap_ids[:10]:
            idx = bundle.track_id_to_index.get(str(tid))
            if idx is None:
                offenders.append(str(tid))
                continue
            artist = ""
            title = ""
            try:
                if bundle.track_artists is not None:
                    artist = str(bundle.track_artists[int(idx)])
                elif bundle.artist_keys is not None:
                    artist = str(bundle.artist_keys[int(idx)])
                if bundle.track_titles is not None:
                    title = str(bundle.track_titles[int(idx)])
            except Exception:
                artist = ""
                title = ""
            offenders.append(f"{tid} ({artist} - {title})")
        errors.append(f"recency_overlap={len(recency_overlap_ids)} offenders={offenders}")

    return PostOrderValidation(
        summary=summary,
        errors=errors,
        recency_overlap_ids=recency_overlap_ids,
        warnings=warnings,
        artist_report=artist_report,
    )
