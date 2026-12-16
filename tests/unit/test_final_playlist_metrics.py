import pytest

from src.playlist.final_metrics import finalize_playlist_report
from src.playlist.reporter import print_playlist_report
from src.playlist_web.schemas import PlaylistOut


def test_finalization_preserves_pipeline_identity_counts_and_percentiles(caplog):
    tracks = [
        {"rating_key": "a", "artist": "Cate le Bon"},
        {"rating_key": "b", "artist": "Cate Le Bon"},
        {"rating_key": "c", "artist": "Stephen Steinbrink"},
    ]
    report = {
        "track_ids_ordered": ["a", "b", "c"], "transition_floor": .2,
        "metrics": {"artist_counts": {"cate le bon": 2, "stephen steinbrink": 1}, "distinct_artists": 2},
        "playlist_stats": {"playlist": {"edge_scores": [{"T": .1}, {"T": .9}]}},
    }

    def must_reuse(*args, **kwargs):
        pytest.fail("Unchanged emitted order should reuse final DS edges")

    finalize_playlist_report(report, tracks, edge_scorer=must_reuse)
    assert report["metrics"]["distinct_artists"] == 2
    assert report["metrics"]["artist_counts"] == {"cate le bon": 2, "stephen steinbrink": 1}
    assert report["metrics"]["p10_transition"] == pytest.approx(.18)
    assert report["metrics"]["p90_transition"] == pytest.approx(.82)
    public = PlaylistOut.from_worker({"metrics": report["metrics"]}).model_dump(mode="json")
    assert public["metrics"]["distinct_artists"] == 2
    assert public["metrics"]["p10_transition"] == pytest.approx(.18)
    with caplog.at_level("INFO"):
        print_playlist_report(tracks=tracks, last_ds_report=report)
    assert "Unique artists: 2" in caplog.text


def test_changed_tracks_refresh_edges_and_canonical_counts():
    tracks = [{"rating_key": "a", "artist": "Cate Le Bon"}, {"rating_key": "b", "artist": "Cate le Bon"}]
    report = {"track_ids_ordered": ["old"], "metrics": {"artist_counts": {"old": 1}},
              "playlist_stats": {"playlist": {"transition_floor": .2}}, "transition_centered": True,
              "transition_weights": [.2, .5, .3], "transition_endpoint_calib": [.31, .07]}
    seen = {}

    def scorer(tracks, artifact, **kwargs):
        seen.update(kwargs)
        return [{"T": .7}]

    finalize_playlist_report(report, tracks, edge_scorer=scorer)
    assert report["metrics"]["artist_counts"] == {"cate le bon": 2}
    assert report["metrics"]["distinct_artists"] == 1
    assert report["metrics"]["p90_transition"] == .7
    assert seen["transition_weights"] == [.2, .5, .3]
    # The shown T must use the same outro->intro sigmoid the search used.
    assert seen["transition_endpoint_calib"] == [.31, .07]
    assert report["track_ids_ordered"] == ["a", "b"]
