"""The tracklist header names the real cohesion mode; seeds-mode runs print no placeholder seed artist."""
from src.playlist.reporter import print_playlist_report

TRACKS = [{"rating_key": "a", "artist": "A", "title": "x"}, {"rating_key": "b", "artist": "B", "title": "y"}]


def test_header_shows_the_cohesion_mode_the_run_used(caplog):
    report = {"cohesion_mode": "narrow", "playlist_stats": {"playlist": {}}, "edge_scores": []}
    with caplog.at_level("INFO"):
        print_playlist_report(tracks=TRACKS, last_ds_report=report)
    assert "PLAYLIST TRACKLIST  (pipeline=ds | mode=narrow)" in caplog.text


def test_no_seed_artist_line_without_a_seed_artist(caplog):
    with caplog.at_level("INFO"):
        print_playlist_report(tracks=TRACKS, artist_name=None, last_ds_report=None)
    assert "Seed artist" not in caplog.text
