"""Seed locks: pin individual seeds to a slot in the final seed order.

Request shape (seeds mode): ``{track_id: position}`` where position 0 is the first
seed, 1 the second, and -1 the last (other negative values count from the end).
"Seed order" means the order of the seed piers themselves -- generated bridge
tracks, mini-pier waypoints and tag anchors are not seeds and never shift a
seed's slot, but they are only ever inserted BETWEEN seeds, so a seed locked
first is track 1 of the playlist and a seed locked last is its final track.

Bad input never fails a run: ``resolve_seed_slots`` honors what it can and returns
a plain-language notice for everything it could not.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


def slot_name(slot: int, n: int) -> str:
    if slot == 0:
        return "first"
    if slot == n - 1:
        return "last"
    return f"slot {slot + 1} of {n}"


def resolve_seed_slots(
    seed_locks: Optional[Mapping[Any, Any]],
    seed_ids: Sequence[str],
    *,
    label_of: Optional[Callable[[str], str]] = None,
) -> Tuple[Dict[str, int], List[str]]:
    """Validate ``seed_locks`` against the ordered unique ``seed_ids``.

    Returns ``({seed_id: absolute_slot}, notices)``. Locks that are out of range,
    collide with an earlier lock on the same slot, or name something that is not a
    seed are dropped with a notice. With fewer than two seeds there is nothing to
    order and locks are ignored quietly.
    """
    if not seed_locks:
        return {}, []
    ids = [str(s) for s in seed_ids]
    n = len(ids)
    if n < 2:
        return {}, []
    label = label_of or (lambda sid: sid)
    known = set(ids)
    slots: Dict[str, int] = {}
    taken: Dict[int, str] = {}
    notices: List[str] = []
    for raw_id, raw_pos in seed_locks.items():
        sid = str(raw_id)
        if sid not in known:
            notices.append(
                f"Seed lock ignored: {label(sid)} is not one of the seeds used for this "
                "playlist (it may have been removed, blacklisted or duplicated)."
            )
            continue
        if isinstance(raw_pos, bool) or not isinstance(raw_pos, (int, float)) or int(raw_pos) != raw_pos:
            notices.append(
                f"Seed lock ignored: {label(sid)} has an invalid position ({raw_pos!r})."
            )
            continue
        pos = int(raw_pos)
        if pos < -n or pos >= n:
            notices.append(
                f"Seed lock ignored: position {pos} for {label(sid)} is outside the "
                f"{n} seeds (valid: 0 to {n - 1}, or -1 to {-n})."
            )
            continue
        slot = pos if pos >= 0 else n + pos
        if slot in taken:
            notices.append(
                f"Seed lock ignored: {label(sid)} asked for the same slot "
                f"({slot_name(slot, n)}) as {label(taken[slot])}."
            )
            continue
        taken[slot] = sid
        slots[sid] = slot
    return slots, notices


def describe_seed_locks(
    slots: Mapping[str, int], n: int, label_of: Optional[Callable[[str], str]] = None
) -> str:
    label = label_of or (lambda sid: sid)
    parts = [
        f"{slot_name(slot, n)}={label(sid)}"
        for sid, slot in sorted(slots.items(), key=lambda kv: kv[1])
    ]
    return ", ".join(parts) if parts else "none"


def apply_locks_to_fixed_order(order: Sequence[int], locked_slots: Mapping[int, int]) -> List[int]:
    """Fixed (user) order with locked seeds moved to their slots; the unlocked
    seeds keep their relative order in the remaining slots."""
    n = len(order)
    result: List[Optional[int]] = [None] * n
    for idx, slot in locked_slots.items():
        result[slot] = int(idx)
    free = iter(int(i) for i in order if int(i) not in locked_slots)
    return [r if r is not None else next(free) for r in result]


def violated_locks(final_seed_ids: Sequence[str], slots: Mapping[str, int]) -> List[str]:
    """Locked ids not sitting at their slot in the realized seed sequence."""
    ids = [str(s) for s in final_seed_ids]
    return [
        sid for sid, slot in slots.items()
        if slot >= len(ids) or ids[slot] != sid
    ]
