"""Seed locks: slot resolution and ordering with pinned seeds."""
import itertools
import logging

import numpy as np
import pytest

from src.playlist.pier_bridge.seed_locks import (
    apply_locks_to_fixed_order,
    resolve_seed_slots,
    violated_locks,
)
from src.playlist.pier_bridge.seeds import _order_seeds_by_bridgeability


def _unit_rows(n, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _score(order, X, min_bottleneck=False):
    pairs = [float(X[a] @ X[b]) for a, b in zip(order, order[1:])]
    return min(pairs) if min_bottleneck else sum(pairs)


def _best_with_locks(seeds, X, locked, min_bottleneck=False):
    best, best_order = -np.inf, None
    for perm in itertools.permutations(seeds):
        if any(perm[slot] != idx for idx, slot in locked.items()):
            continue
        sc = _score(perm, X, min_bottleneck)
        if sc > best:
            best, best_order = sc, list(perm)
    return best, best_order


def _order(seeds, X, locked=None, **kw):
    return _order_seeds_by_bridgeability(
        seeds, X, weight_sonic=1.0, weight_genre=0.0, weight_bridge=0.0,
        locked_slots=locked, **kw,
    )


# --- ordering ------------------------------------------------------------

@pytest.mark.parametrize("locked", [{2: 0}, {2: 4}, {2: 0, 4: 4}, {3: 2}, {1: 1, 3: 3}])
@pytest.mark.parametrize("min_bottleneck", [False, True])
def test_locked_order_is_exact_optimum(locked, min_bottleneck):
    X = _unit_rows(5, seed=3)
    seeds = [0, 1, 2, 3, 4]
    order = _order(seeds, X, locked, min_bottleneck=min_bottleneck)
    for idx, slot in locked.items():
        assert order[slot] == idx
    assert sorted(order) == seeds
    best, _ = _best_with_locks(seeds, X, locked, min_bottleneck)
    assert abs(_score(order, X, min_bottleneck) - best) < 1e-9


def test_exact_path_handles_more_than_six_seeds():
    X = _unit_rows(8, seed=5)
    seeds = list(range(8))
    locked = {5: 0, 1: 7}
    order = _order(seeds, X, locked)
    assert order[0] == 5 and order[-1] == 1
    best, _ = _best_with_locks(seeds, X, locked)
    assert abs(_score(order, X) - best) < 1e-9


def test_many_seeds_use_greedy_fill_and_honor_locks():
    n = 16
    X = _unit_rows(n, seed=7)
    seeds = list(range(n))
    locked = {9: 0, 4: n - 1, 11: 6}
    order = _order(seeds, X, locked)
    assert sorted(order) == seeds
    assert order[0] == 9 and order[-1] == 4 and order[6] == 11


def test_all_seeds_locked_is_just_the_locks():
    X = _unit_rows(3)
    assert _order([0, 1, 2], X, {2: 0, 0: 1, 1: 2}) == [2, 0, 1]


def test_no_locks_is_identical_to_today():
    X = _unit_rows(6, seed=11)
    seeds = list(range(6))
    assert _order(seeds, X, None) == _order(seeds, X, {}) == _order(seeds, X)


def test_fixed_order_with_locks_keeps_relative_order_of_the_rest():
    assert apply_locks_to_fixed_order([0, 1, 2, 3, 4], {3: 0}) == [3, 0, 1, 2, 4]
    assert apply_locks_to_fixed_order([0, 1, 2, 3, 4], {0: 4, 4: 0}) == [4, 1, 2, 3, 0]
    assert apply_locks_to_fixed_order([0, 1, 2], {}) == [0, 1, 2]


# --- slot resolution -----------------------------------------------------

IDS = ["a", "b", "c", "d"]


def test_first_last_and_negative_positions():
    slots, notices = resolve_seed_slots({"a": 0, "d": -1}, IDS)
    assert slots == {"a": 0, "d": 3} and notices == []
    slots, _ = resolve_seed_slots({"b": -2}, IDS)
    assert slots == {"b": 2}


def test_empty_or_missing_means_all_float():
    assert resolve_seed_slots(None, IDS) == ({}, [])
    assert resolve_seed_slots({}, IDS) == ({}, [])


def test_single_seed_ignores_locks_quietly():
    assert resolve_seed_slots({"a": 0}, ["a"]) == ({}, [])


def test_conflicts_range_and_unknown_ids_are_dropped_with_notices():
    slots, notices = resolve_seed_slots(
        {"a": 0, "b": 0, "c": 9, "ghost": 1, "d": -5, "zz": "x"}, IDS
    )
    assert slots == {"a": 0}
    assert len(notices) == 5
    assert any("same slot" in n for n in notices)
    assert any("outside" in n for n in notices)
    assert any("not one of the seeds" in n for n in notices)


def test_violated_locks():
    assert violated_locks(["a", "b", "c"], {"a": 0, "c": 2}) == []
    assert violated_locks(["b", "a", "c"], {"a": 0, "c": 2}) == ["a"]
    assert violated_locks(["a"], {"c": 2}) == ["c"]


def test_logging_smoke(caplog):
    caplog.set_level(logging.INFO)
    X = _unit_rows(4)
    _order([0, 1, 2, 3], X, {1: 0})
    assert any("Seed ordering" in r.message for r in caplog.records)
