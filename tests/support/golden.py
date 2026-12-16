"""Shared golden-file handling for snapshot tests.

A golden that is missing must FAIL: auto-creating it and skipping reads as green in CI
while comparing nothing. Regeneration is explicit (``--generate-golden``) and the
regenerating run skips, because comparing a file with what was just written proves
nothing; the diff in version control is the review.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def load_golden(request, golden_path: Path, snapshot: dict) -> dict:
    """Return the stored golden for comparison; fail if absent; regenerate on request."""
    if request.config.getoption("--generate-golden", default=False):
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(
            json.dumps(snapshot, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        pytest.skip(f"Regenerated {golden_path}; review the diff, then rerun without --generate-golden.")
    if not golden_path.exists():
        pytest.fail(f"Golden file missing: {golden_path}. Run with --generate-golden to create it, then review it.")
    return json.loads(golden_path.read_text(encoding="utf-8"))
