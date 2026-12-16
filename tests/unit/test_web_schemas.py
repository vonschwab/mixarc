"""Pydantic schemas for web API request/response serialization."""

import pytest

from src.playlist_gui.policy import resolve_dial_axes
from src.playlist_web.schemas import (
    GenerateRequestBody,
    PlaylistOut,
    ReplaceSuggestionsResponse,
)


def test_request_body_maps_to_generate_request():
    body = GenerateRequestBody(
        mode="artist", artist="Acetone", tracks=20,
        range_dial="close", pace_dial="natural",
    )
    axes = resolve_dial_axes(body.range_dial, body.flow_dial, body.pace_dial)
    req = body.to_request(axes)
    assert req.mode == "artist"
    assert req.artist == "Acetone"
    assert req.tracks == 20
    assert req.genre_mode == "narrow"
    assert req.validation_error() is None
    args = req.to_worker_args()
    assert args["mode"] == "artist"
    assert args["artist"] == "Acetone"


def test_request_body_validation_error_surfaces():
    body = GenerateRequestBody(mode="artist", artist="", tracks=10)
    axes = resolve_dial_axes(body.range_dial, body.flow_dial, body.pace_dial)
    assert body.to_request(axes).validation_error() == "Enter an artist before generating."


def test_playlist_out_parses_worker_result():
    raw = {
        "name": "Generated Playlist",
        "track_count": 1,
        "tracks": [{
            "position": 0, "rating_key": "k1", "artist": "Acetone",
            "title": "Sundown", "album": "Cindy", "duration_ms": 200000,
            "file_path": "/x.flac", "sonic_similarity": 0.91,
            "genre_similarity": 0.8, "genres": ["slowcore"],
        }],
        "metrics": {"mean_transition": 0.88, "min_transition": 0.81, "distinct_artists": 18},
    }
    out = PlaylistOut.from_worker(raw)
    assert out.track_count == 1
    assert out.tracks[0].title == "Sundown"
    assert out.metrics.distinct_artists == 18


def test_playlist_out_carries_relaxations():
    """PlaylistOut.from_worker must surface relaxation warnings from the worker payload."""
    raw = {
        "name": "x",
        "track_count": 0,
        "tracks": [],
        "metrics": {},
        "relaxations": [
            {
                "segment_index": 1,
                "bridge": "A -> B",
                "relaxed": ["all guideline gates (terminal greedy placement)"],
                "severity": "invariant",
            }
        ],
    }
    out = PlaylistOut.from_worker(raw)
    assert len(out.relaxations) == 1
    assert out.relaxations[0]["bridge"] == "A -> B"
    assert out.relaxations[0]["severity"] == "invariant"


def test_replacement_candidate_preserves_file_path():
    # The Plex/M3U exporters resolve each track by file_path first (plex_exporter
    # _lookup_track_key, m3u_exporter). A replacement candidate's file_path must
    # survive serialization, or the GUI cannot stamp the new track's identity onto
    # the playlist and the export keeps the OLD track.
    raw = [{
        "rating_key": "t123",
        "title": "New Song",
        "artist": "New Artist",
        "album": "New Album",
        "genres": ["dreampop"],
        "mean_t": 0.87,
        "duration_ms": 210000,
        "file_path": "/music/new_artist/new_song.flac",
    }]
    resp = ReplaceSuggestionsResponse.from_worker_candidates(3, raw)
    cand = resp.candidates[0]
    assert cand.track_id == "t123"
    assert cand.fit_score == pytest.approx(0.87)
    assert cand.file_path == "/music/new_artist/new_song.flac"
    assert cand.duration_ms == 210000


def test_bpm_reaches_tracks_and_replacement_candidates():
    """The browser recomputes the Pace figure after a swap, so it needs BPM on both sides."""
    from src.playlist_web.schemas import PlaylistOut, ReplaceSuggestionsResponse

    playlist = PlaylistOut.from_worker({"tracks": [{"position": 0, "bpm": 121.5}, {"position": 1}]})
    assert [t.bpm for t in playlist.tracks] == [121.5, None]
    response = ReplaceSuggestionsResponse.from_worker_candidates(1, [{"track_id": "a", "perceptual_bpm": 98.0}, {"track_id": "b"}])
    assert [c.bpm for c in response.candidates] == [98.0, None]
