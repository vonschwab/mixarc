"""The selected-edge audit keeps what the builder knew about each edge that still exists.

Final edges are rescored by the reporter, which has no BPM data, and the builder
discarded every beam component whenever a repair or deletion changed the order.
Both left the audit printing bpm=n/a / bridge=n/a on every edge. Fields are kept
per edge, keyed by the pair of tracks, so an edge the beam never scored is the
only one left at n/a.
"""
import numpy as np

from src.features.artifacts import load_artifact_bundle
from src.playlist.final_metrics import finalize_playlist_report
from src.playlist.reporter import (
    carry_over_edge_fields,
    compute_edge_scores_from_artifact,
    surviving_edge_components,
)
from src.playlist_generator import _build_edge_audit_rows


def test_carry_over_copies_missing_fields_to_the_same_pair_only():
    old = [
        {"prev_id": "a", "cur_id": "b", "T": 0.9, "bpm_a": 90.0, "bpm_b": 100.0, "bpm_log_dist": 0.1},
        {"prev_id": "b", "cur_id": "c", "T": 0.8, "bpm_a": 100.0, "bpm_b": 120.0, "bpm_log_dist": 0.2},
    ]
    new = [
        {"prev_id": "a", "cur_id": "b", "T": 0.7},
        {"prev_id": "b", "cur_id": "x", "T": 0.6},   # a pair the builder never saw
    ]
    out = carry_over_edge_fields(new, old)
    assert out[0]["bpm_a"] == 90.0 and out[0]["bpm_log_dist"] == 0.1
    assert out[0]["T"] == 0.7  # recomputed values are never overwritten
    assert "bpm_a" not in out[1]


def test_reporter_rescoring_keeps_the_builders_bpm_fields(tmp_path):
    n, dim = 4, 8
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    artifact = tmp_path / "a.npz"
    ids = [f"t{i}" for i in range(n)]
    np.savez(
        artifact, track_ids=ids, artist_keys=ids, X_sonic=X, X_genre_raw=np.ones((n, 1)),
        X_genre_smoothed=np.ones((n, 1)), genre_vocab=["jazz"],
    )
    load_artifact_bundle.cache_clear()
    tracks = [{"rating_key": t} for t in ids]
    previous = [{"prev_id": "t1", "cur_id": "t2", "bpm_a": 80.0, "bpm_b": 96.0, "bpm_log_dist": 0.18}]

    edges = compute_edge_scores_from_artifact(
        tracks=tracks, artifact_path=str(artifact), previous_edges=previous,
    )

    assert [e["bpm_a"] for e in edges if "bpm_a" in e] == [80.0]
    assert edges[1]["prev_id"] == "t1" and edges[1]["bpm_log_dist"] == 0.18
    assert "bpm_a" not in edges[0]


def test_finalization_keeps_fields_when_the_order_changed():
    tracks = [{"rating_key": "a", "artist": "A"}, {"rating_key": "b", "artist": "B"}, {"rating_key": "c", "artist": "C"}]
    report = {
        "track_ids_ordered": ["a", "b", "x"],
        "playlist_stats": {"playlist": {"edge_scores": [
            {"prev_id": "a", "cur_id": "b", "T": 0.5, "bpm_a": 70.0, "bpm_b": 75.0, "bpm_log_dist": 0.07},
            {"prev_id": "b", "cur_id": "x", "T": 0.5, "bpm_a": 75.0, "bpm_b": 90.0, "bpm_log_dist": 0.18},
        ]}},
    }

    def scorer(tracks, artifact, **kwargs):
        return [{"prev_id": "a", "cur_id": "b", "T": 0.6}, {"prev_id": "b", "cur_id": "c", "T": 0.7}]

    finalize_playlist_report(report, tracks, edge_scorer=scorer)

    edges = report["edge_scores"]
    assert edges[0]["bpm_a"] == 70.0 and edges[0]["T"] == 0.6
    assert "bpm_a" not in edges[1]


def test_surviving_components_are_those_whose_pair_is_still_adjacent():
    components = [
        {"from_idx": 0, "to_idx": 1, "bridge_score": 0.5},
        {"from_idx": 1, "to_idx": 2, "bridge_score": 0.4},
        {"from_idx": 2, "to_idx": 3, "bridge_score": 0.3},
    ]
    assert surviving_edge_components(components, [0, 2, 3]) == [components[2]]
    assert surviving_edge_components(components, [0, 1, 2, 3]) == components
    assert surviving_edge_components([], [0, 1]) == []


def test_audit_rows_attach_beam_fields_by_pair_not_by_position():
    edges = [
        {"prev_idx": 0, "cur_idx": 2, "prev_id": "a", "cur_id": "c", "T": 0.5},  # never beam-scored
        {"prev_idx": 2, "cur_idx": 3, "prev_id": "c", "cur_id": "d", "T": 0.6},
    ]
    tracks = [{"artist": "A", "title": "a"}, {"artist": "C", "title": "c"}, {"artist": "D", "title": "d"}]
    components = [{"from_idx": 2, "to_idx": 3, "bridge_score": 0.33, "trans_score_in_beam": 0.61}]

    rows = _build_edge_audit_rows(edges, tracks, beam_components=components)

    assert rows[0]["bridge_score"] is None
    assert rows[1]["bridge_score"] == 0.33
    assert rows[1]["trans_score_in_beam"] == 0.61
