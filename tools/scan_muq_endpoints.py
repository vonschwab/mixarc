"""Run the checkpointed MuQ endpoint scanner independently of Analyze Library."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

from src.analyze.muq_endpoint_scan import scan_catalog, write_json
from src.analyze.track_paths import load_paths


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/artifacts/muq_endpoints_10s"
PAIR_SOURCES = {
    "round_1": ROOT / "test-results/muq-transition-pilot-final/muq-transition-pilot-rf_f3l7c/blind-listening/scoring-key.json",
    "round_2": ROOT / "test-results/transition-round-2/blind-listening/scoring-key.json",
}


def load_pairs() -> list[dict]:
    pairs = []
    for name, path in PAIR_SOURCES.items():
        if path.is_file():
            for item in json.loads(path.read_text(encoding="utf-8")):
                pairs.append({"round": name, **{k: item[k] for k in ("pair", "from_track_id", "to_track_id")}})
    return pairs


def write_pair_scores(conn, path: Path, pairs: list[dict], done: set[str]) -> None:
    scores = []
    for pair in pairs:
        a, b = pair["from_track_id"], pair["to_track_id"]
        if a not in done or b not in done:
            continue
        out = conn.execute("SELECT outro FROM endpoints WHERE track_id=?", (a,)).fetchone()[0]
        intro = conn.execute("SELECT intro FROM endpoints WHERE track_id=?", (b,)).fetchone()[0]
        similarity = float(np.dot(np.frombuffer(out, dtype="<f4"), np.frombuffer(intro, dtype="<f4")))
        scores.append({**pair, "outro_to_intro_cosine": max(-1.0, min(similarity, 1.0))})
    write_json(path, {"planned_pairs": len(pairs), "scored_pairs": len(scores), "pairs": scores})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-db", type=Path, default=ROOT / "data/metadata.db")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    output = args.output_dir.resolve()
    metadata = args.metadata_db.resolve()
    checkpoint = output / "endpoints.sqlite3"
    if checkpoint.resolve() == metadata or (checkpoint.exists() and metadata.exists() and checkpoint.samefile(metadata)):
        parser.error("the endpoint sidecar must be separate from the metadata database")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    catalog = load_paths(metadata)
    if not catalog:
        parser.error("the catalog contains no audio file paths")

    pairs = load_pairs()
    priority = {pair[key] for pair in pairs for key in ("from_track_id", "to_track_id")}

    def audition_progress(conn, done, status):
        if pairs and (status["state"] != "running" or status["processed_this_run"] <= len(priority) + 60):
            write_pair_scores(conn, output / "audition-pair-scores.json", pairs, done)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    try:
        result = scan_catalog(catalog, output, torch_threads=args.torch_threads, priority_ids=priority,
                              on_status=audition_progress)
    except KeyboardInterrupt:
        return 130
    return int(bool(result["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
