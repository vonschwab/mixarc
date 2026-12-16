"""The selected-edge audit shows the pair similarity the beam's genre floor reads, next to G.

G is the cosine of smoothed genre vectors; the beam acts on tag-level taxonomy
similarity. A genre jump can sit at G 0.7 and pair similarity 0.0, so G alone hides it.
"""
import numpy as np

from src.features.artifacts import load_artifact_bundle
from src.playlist.reporter import edge_genre_pair_sims, emit_selected_edge_audit
from src.playlist_generator import _build_edge_audit_rows

_VOCAB = ["shoegaze", "dream pop", "funk"]
_G = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
_SMOOTHED = np.array([[0.9, 0.3, 0.2], [0.3, 0.9, 0.2], [0.3, 0.2, 0.9]])  # all alike: G stays high


def _artifact(tmp_path):
    ids = ["t0", "t1", "t2"]
    path = tmp_path / "a.npz"
    np.savez(
        path, track_ids=ids, artist_keys=ids, X_sonic=np.eye(3), X_genre_raw=_G,
        X_genre_smoothed=_SMOOTHED, genre_vocab=_VOCAB,
    )
    load_artifact_bundle.cache_clear()
    return str(path)


def _edges():
    return [
        {"prev_idx": 0, "cur_idx": 1, "prev_id": "t0", "cur_id": "t1", "T": 0.8, "G": 0.55},
        {"prev_idx": 1, "cur_idx": 2, "prev_id": "t1", "cur_id": "t2", "T": 0.8, "G": 0.5},
    ]


def test_pair_sims_come_from_the_taxonomy_the_beam_uses(tmp_path):
    sims = edge_genre_pair_sims(_artifact(tmp_path), _edges())
    assert sims[(0, 1)] > 0.5            # shoegaze ~ dream pop
    assert sims[(1, 2)] < 0.1            # dream pop ~ funk: a genre jump the vector cosine G hides


def test_pair_sims_degrade_to_empty_with_a_warning_when_unavailable(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        assert edge_genre_pair_sims(str(tmp_path / "missing.npz"), _edges()) == {}
    assert "pair similarity" in caplog.text


def test_audit_rows_and_log_line_carry_the_pair_similarity(tmp_path, caplog):
    tracks = [{"artist": "A", "title": "a"}, {"artist": "B", "title": "b"}, {"artist": "C", "title": "c"}]
    rows = _build_edge_audit_rows(_edges(), tracks, artifact_path=_artifact(tmp_path))
    assert rows[0]["genre_pair_sim"] > 0.5 and rows[1]["genre_pair_sim"] < 0.1
    with caplog.at_level("INFO"):
        emit_selected_edge_audit(rows)
    assert "G=0.550 pair_sim=" in caplog.text
    assert "G=0.500 pair_sim=0.0" in caplog.text


def test_rows_without_an_artifact_show_na():
    rows = _build_edge_audit_rows(_edges(), [{"artist": "A", "title": "a"}] * 3)
    assert rows[0]["genre_pair_sim"] is None
