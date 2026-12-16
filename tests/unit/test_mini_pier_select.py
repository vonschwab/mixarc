# tests/unit/test_mini_pier_select.py
import numpy as np
from src.playlist.pier_bridge.mini_pier_select import select_waypoint

def _unit(M):
    M = np.asarray(M, float)
    return M / np.linalg.norm(M, axis=1, keepdims=True)

def test_picks_between_and_off_center():
    # A and B piers; c1 is central-to-both (blur), c2 is between but more distinctive,
    # c3 is a distant outlier (must be excluded by the smoothness floor).
    X = _unit([
        [1, 0, 0, 0],    # 0 pier A
        [0, 1, 0, 0],    # 1 pier B
        [1, 1, 0, 0],    # 2 c1: max between (the blur center)
        [1, 1, 0.6, 0],  # 3 c2: between + a distinctive component
        [0, 0, 1, 1],    # 4 c3: distant outlier
    ])
    got = select_waypoint(0, 1, [2, 3, 4], X, margin=0.12, k_broad=3)
    assert got in (2, 3)          # never the distant outlier c3
    assert got == 3               # among the smooth pair, the less-central one wins

def test_excludes_pier_and_excluded_indices():
    X = _unit(np.eye(6))
    assert select_waypoint(0, 1, [0, 1], X) is None          # only piers -> nothing
    assert select_waypoint(0, 1, [2, 3], X, exclude=frozenset({2, 3})) is None

def test_returns_none_on_empty_pool():
    X = _unit(np.eye(4))
    assert select_waypoint(0, 1, [], X) is None


from src.playlist.pier_bridge.mini_pier_select import plan_pier_sequence

def test_no_split_when_segments_short():
    X = _unit(np.eye(10))
    # 3 seeds, 30 tracks -> interior 27 / 2 segs ~13; but max_interior huge -> no split
    seq = plan_pier_sequence([0, 1, 2], 30, list(range(3, 10)), X,
                             max_interior=99, margin=0.12, k_broad=5,
                             exclude_base=frozenset(), max_waypoints=3)
    assert seq == [0, 1, 2]

def test_splits_longest_until_under_K():
    # 2 seeds, long interior -> must insert waypoints so each segment interior <= K.
    X = _unit(np.random.default_rng(0).normal(size=(60, 8)))
    seq = plan_pier_sequence([0, 1], 20, list(range(2, 60)), X,
                             max_interior=5, margin=0.20, k_broad=30,
                             exclude_base=frozenset(), max_waypoints=5)
    assert seq[0] == 0 and seq[-1] == 1     # original piers stay at the ends
    assert len(seq) > 2                      # at least one waypoint inserted
    # every segment's even-split interior is <= K
    n_seg = len(seq) - 1
    interior = 20 - len(seq)
    base = interior // n_seg
    assert base <= 5

def test_respects_max_waypoints_cap():
    X = _unit(np.random.default_rng(1).normal(size=(60, 8)))
    seq = plan_pier_sequence([0, 1], 40, list(range(2, 60)), X,
                             max_interior=3, margin=0.30, k_broad=30,
                             exclude_base=frozenset(), max_waypoints=2)
    assert len(seq) - 2 <= 2                  # never more than max_waypoints inserted


# --- Tag steering: waypoints lean toward the steered tags (a nudge, not a gate) ---

def _steering_fixture():
    # Piers A and B; candidates 2-5 all sit smoothly between them, 6 is a distant
    # outlier. Affinity ranks 4 > 2 > 3 > 5, and gives the outlier the highest
    # affinity of all, so only the smoothness floor keeps it out.
    X = _unit([
        [1, 0, 0, 0],       # 0 pier A
        [0, 1, 0, 0],       # 1 pier B
        [1, 1, 0.0, 0],     # 2 the blur center
        [1, 1, 0.6, 0],     # 3 the unsteered pick (least central)
        [1, 1, 0.2, 0],     # 4
        [1, 1, 0.1, 0],     # 5
        [0, 0, 1, 1],       # 6 distant outlier
    ])
    affinity = np.array([0.0, 0.0, 0.8, 0.2, 0.9, 0.1, 5.0])
    return X, affinity


def test_steering_picks_from_the_most_tag_like_smooth_candidates():
    X, affinity = _steering_fixture()
    cands = [2, 3, 4, 5, 6]
    assert select_waypoint(0, 1, cands, X, margin=0.12, k_broad=5) == 3
    # Top half of the four smooth candidates by affinity = {4, 2}; the usual
    # anti-center pick is then made among those two, so the winner is the
    # less central 2 and not simply the highest-affinity 4.
    got = select_waypoint(0, 1, cands, X, margin=0.12, k_broad=5,
                          prefer_score=affinity, prefer_top_fraction=0.5)
    assert got == 2


def test_steering_never_admits_a_candidate_below_the_smoothness_floor():
    X, affinity = _steering_fixture()
    for fraction in (0.01, 0.25, 0.5):
        got = select_waypoint(0, 1, [2, 3, 4, 5, 6], X, margin=0.12, k_broad=5,
                              prefer_score=affinity, prefer_top_fraction=fraction)
        assert got != 6, f"the off-floor outlier won at fraction={fraction}"
    # The narrowest setting is the single most tag-like smooth candidate.
    assert select_waypoint(0, 1, [2, 3, 4, 5, 6], X, margin=0.12, k_broad=5,
                           prefer_score=affinity, prefer_top_fraction=0.01) == 4


def test_steering_at_full_fraction_or_without_a_score_is_the_unsteered_pick():
    X, affinity = _steering_fixture()
    cands = [2, 3, 4, 5, 6]
    unsteered = select_waypoint(0, 1, cands, X, margin=0.12, k_broad=5)
    assert select_waypoint(0, 1, cands, X, margin=0.12, k_broad=5,
                           prefer_score=affinity, prefer_top_fraction=1.0) == unsteered
    assert select_waypoint(0, 1, cands, X, margin=0.12, k_broad=5,
                           prefer_score=None, prefer_top_fraction=0.25) == unsteered


def test_plan_passes_steering_to_every_waypoint_it_places():
    rng = np.random.default_rng(0)
    X = _unit(rng.normal(size=(60, 8)) + np.array([3, 0, 0, 0, 0, 0, 0, 0]))
    affinity = rng.normal(size=60)
    plain = plan_pier_sequence([0, 1], 20, list(range(2, 60)), X,
                               max_interior=5, margin=0.12, k_broad=150)
    steered = plan_pier_sequence([0, 1], 20, list(range(2, 60)), X,
                                 max_interior=5, margin=0.12, k_broad=150,
                                 prefer_score=affinity, prefer_top_fraction=0.1)
    assert len(steered) == len(plain) > 2          # same structure, only the picks move
    way = lambda seq: [i for i in seq if i not in (0, 1)]  # noqa: E731
    assert float(np.mean(affinity[way(steered)])) > float(np.mean(affinity[way(plain)]))
