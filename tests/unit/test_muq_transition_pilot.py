import io

import numpy as np
import soundfile

from src.analyze.muq_runner import MUQ_CLIP_SECONDS, MUQ_SAMPLE_RATE, _read_endpoint_waveforms
from src.features.sonic_centering import SonicCentering
from tools.muq_transition_pilot import audition_edges, compare_playlists, summarize_results


def _wav(samples):
    buffer = io.BytesIO()
    soundfile.write(buffer, samples, MUQ_SAMPLE_RATE, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return buffer


def test_read_distinct_first_and_last_ten_seconds():
    window = MUQ_SAMPLE_RATE * MUQ_CLIP_SECONDS
    mono = np.linspace(-0.75, 0.75, window * 3, dtype=np.float32)
    stereo = np.stack((mono, mono * 0.5), axis=-1)

    start, end = _read_endpoint_waveforms(_wav(stereo))

    np.testing.assert_allclose(start, mono[:window] * 0.75)
    np.testing.assert_allclose(end, mono[-window:] * 0.75)


def test_short_clip_is_padded_away_from_each_boundary():
    short = np.linspace(0.1, 0.9, MUQ_SAMPLE_RATE, dtype=np.float32)
    start, end = _read_endpoint_waveforms(_wav(short))

    assert len(start) == len(end) == MUQ_SAMPLE_RATE * MUQ_CLIP_SECONDS
    np.testing.assert_array_equal(start[:len(short)], short)
    np.testing.assert_array_equal(end[-len(short):], short)
    assert not start[len(short):].any()
    assert not end[:-len(short)].any()


def test_comparison_preserves_direction_and_skips_missing_edges():
    # Same direction as a's intro but not the same vector: an intro/outro row identical to the
    # whole-track row means "not scanned" and is scored on the middle (2026-12-15).
    middle = np.array([[2, 0], [2, 0]], dtype=np.float32)
    zero = np.zeros((1, 2), dtype=np.float32)
    reference = SonicCentering(zero, zero, zero, zero, 2)
    playlists = [{"seed": "test", "track_ids": ["a", "b", "missing", "b", "a"]}]
    endpoints = {"a": ([1, 0], [0, 1]), "b": ([0, 1], [-1, 0])}

    results = compare_playlists(playlists, middle, {"a": 0, "b": 1}, reference, endpoints)

    assert results[0]["edge_count"] == 4
    assert results[0]["compared_edges"] == 2
    assert [e["position"] for e in results[0]["edges"]] == [1, 4]
    assert [e["middle_cosine"] for e in results[0]["edges"]] == [1, 1]
    assert [e["endpoint_cosine"] for e in results[0]["edges"]] == [1, -1]
    assert results[0]["weakest_by_endpoints"] == [4, 1]
    pairs = audition_edges(results + results)
    assert sorted((e["from_track_id"], e["to_track_id"]) for e in pairs) == [("a", "b"), ("b", "a")]
    summary = summarize_results(results)
    assert summary["compared_edges"] == 2
    assert summary["fully_compared_playlists"] == 0
    assert summary["playlists_with_a_different_weakest_edge"] == 1
