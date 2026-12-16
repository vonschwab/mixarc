"""A generation reports how many handoffs were scored on outro -> intro, and warns when it fell back."""
from types import SimpleNamespace

import pytest

from src.features.muq_endpoints import EndpointCoverage
from src.playlist import reporter
from src.playlist_generator import PlaylistGenerator


def _edges(scored, fallback):
    return [{"T": 0.8, "endpoint_scored": True}] * scored + [{"T": 0.8, "endpoint_scored": False}] * fallback


def _loaded(scanned=45000, total=45500):
    return EndpointCoverage("loaded", total, scanned=scanned, in_export=scanned, reason="500 tracks are not in the scan file")


def test_summary_counts_scored_handoffs_of_the_final_edges():
    summary = reporter.summarize_endpoint_scoring(_edges(7, 3), _loaded())
    assert (summary["scored"], summary["total"], summary["library_status"]) == (7, 10, "loaded")
    assert reporter.summarize_endpoint_scoring([{"T": 0.8}], _loaded()) is None


def test_a_muq_library_with_no_scan_file_warns_and_names_the_stage():
    # A normal Analyze Library run (its muq stage) writes the scan file, so absence is not a finished state.
    absent = EndpointCoverage("absent", 45500, reason="scan file not found")
    summary = reporter.summarize_endpoint_scoring(_edges(0, 29), absent)
    assert (summary["scored"], summary["total"]) == (0, 29)
    text = reporter.endpoint_scoring_warning(summary)
    assert "middle of each song only" in text and "muq" in text and "Analyze Library" in text
    assert "endpoint" not in text.lower() and "->" not in text


def test_no_warning_when_intro_outro_scoring_is_not_in_use():
    assert reporter.endpoint_scoring_warning(
        reporter.summarize_endpoint_scoring(_edges(0, 29), EndpointCoverage("disabled", 45500))
    ) is None


def test_no_warning_when_every_handoff_was_scored():
    assert reporter.endpoint_scoring_warning(reporter.summarize_endpoint_scoring(_edges(29, 0), _loaded())) is None


def test_stray_fallbacks_are_logged_but_do_not_warn_the_listener():
    assert reporter.endpoint_scoring_warning(reporter.summarize_endpoint_scoring(_edges(27, 2), _loaded())) is None


def test_many_fallbacks_with_a_scanned_library_warn_in_plain_language():
    text = reporter.endpoint_scoring_warning(reporter.summarize_endpoint_scoring(_edges(20, 9), _loaded()))
    assert text.startswith("Only 20 of 29 transitions were matched on how one song ends")
    assert "Analyze Library" in text
    assert "endpoint" not in text.lower() and "->" not in text


def test_an_unusable_scan_file_warns_even_though_every_handoff_fell_back():
    unreadable = EndpointCoverage("unreadable", 45500, reason="ValueError: stale")
    text = reporter.endpoint_scoring_warning(reporter.summarize_endpoint_scoring(_edges(0, 29), unreadable))
    assert "could not be used" in text


def test_report_logs_and_stores_the_count_and_the_result_carries_the_warning(monkeypatch, caplog):
    monkeypatch.setattr(
        reporter, "load_artifact_bundle", lambda path: SimpleNamespace(endpoint_coverage=_loaded()),
    )
    tracks = [{"rating_key": str(i), "artist": f"a{i}", "title": f"t{i}"} for i in range(11)]
    edges = [{"prev_id": str(i), "cur_id": str(i + 1), **e} for i, e in enumerate(_edges(6, 4))]
    report = {"artifact_path": "x.npz", "edge_scores": edges, "playlist_stats": {"playlist": {}}}

    with caplog.at_level("INFO"):
        reporter.print_playlist_report(tracks=tracks, last_ds_report=report)

    assert report["playlist_stats"]["playlist"]["endpoint_scoring"]["scored"] == 6
    assert "6 of 10 handoffs scored on outro->intro" in caplog.text

    generator = SimpleNamespace(_last_invariant_warnings=["artist cap"], _last_ds_report=report)
    fields = PlaylistGenerator._invariant_result_fields(generator)
    assert fields["degraded"] is True
    assert fields["warnings"][0] == "artist cap"
    assert fields["warnings"][1].startswith("Only 6 of 10 transitions")


def test_a_clean_generation_carries_no_endpoint_warning():
    report = {"playlist_stats": {"playlist": {"endpoint_scoring": {"scored": 10, "total": 10, "library_status": "loaded"}}}}
    generator = SimpleNamespace(_last_invariant_warnings=[], _last_ds_report=report)
    assert PlaylistGenerator._invariant_result_fields(generator) == {"warnings": [], "degraded": False}
    assert PlaylistGenerator._invariant_result_fields(
        SimpleNamespace(_last_invariant_warnings=[], _last_ds_report=None)
    ) == {"warnings": [], "degraded": False}


def test_report_for_a_library_without_a_scan_file_stores_the_count_and_warns(monkeypatch):
    monkeypatch.setattr(
        reporter, "load_artifact_bundle", lambda path: SimpleNamespace(endpoint_coverage=EndpointCoverage("absent", 100)),
    )
    report = {"artifact_path": "x.npz", "playlist_stats": {"playlist": {}}}
    reporter.record_endpoint_scoring(report, _edges(0, 5))
    assert reporter.endpoint_scoring_warning(report["playlist_stats"]["playlist"]["endpoint_scoring"])


@pytest.mark.parametrize("status", ["disabled"])
def test_report_when_scan_scoring_is_not_in_use_stores_the_count_without_warning(monkeypatch, status):
    monkeypatch.setattr(
        reporter, "load_artifact_bundle", lambda path: SimpleNamespace(endpoint_coverage=EndpointCoverage(status, 100)),
    )
    report = {"artifact_path": "x.npz", "playlist_stats": {"playlist": {}}}
    summary = reporter.record_endpoint_scoring(report, _edges(0, 5))
    assert summary["scored"] == 0
    assert reporter.endpoint_scoring_warning(report["playlist_stats"]["playlist"]["endpoint_scoring"]) is None
