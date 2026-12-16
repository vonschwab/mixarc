"""The regular artifact loader can opt in to recorded intro/outro embeddings."""

import json

import numpy as np

from src.analyze.muq_runner import MODEL_NAME
from src.features.artifacts import load_artifact_bundle
from src.features.muq_endpoints import muq_endpoints_path
from src.features.sonic_centering import apply_center_l2
from src.playlist.transition_metrics import build_transition_metric_context, score_transition_edge


def _artifact(path):
    whole = np.eye(512, dtype=np.float32)[:3]
    mean = np.full(512, 0.01, dtype=np.float32)
    np.savez(
        path, track_ids=["a", "b", "unscanned"], artist_keys=["one", "two", "three"],
        X_sonic_muq=whole, X_sonic_muq_start=whole, X_sonic_muq_mid=whole, X_sonic_muq_end=whole,
        X_sonic_variant="muq", muq_model=MODEL_NAME, muq_transform_mean=mean,
        X_genre_raw=np.ones((3, 1)), X_genre_smoothed=np.ones((3, 1)), genre_vocab=["jazz"],
    )
    return whole, mean


def _endpoints(path, *, seconds=10):
    basis = np.eye(512, dtype=np.float32)
    intro = basis[[4, 5, 6]]
    outro = basis[[7, 4, 8]]
    signature = {"schema": 1, "model": MODEL_NAME, "duration_seconds": seconds, "sample_rate": 24000, "dimensions": 512}
    np.savez(path, track_ids=["b", "a", "outside-artifact"], intro=intro, outro=outro, signature=json.dumps(signature))
    return intro, outro


def test_normal_loader_uses_measured_segments_and_reloads_new_companion(tmp_path):
    artifact = tmp_path / "library.npz"
    whole, mean = _artifact(artifact)
    legacy = load_artifact_bundle(artifact, sonic_variant_override="muq")
    np.testing.assert_array_equal(legacy.X_sonic_start, whole)

    sidecar = muq_endpoints_path(artifact)
    intro, outro = _endpoints(sidecar)
    loaded = load_artifact_bundle(artifact, sonic_variant_override="muq")
    assert loaded is load_artifact_bundle(artifact, sonic_variant_override="muq")
    np.testing.assert_array_equal(loaded.X_sonic, legacy.X_sonic)
    np.testing.assert_array_equal(loaded.X_sonic_mid, legacy.X_sonic_mid)
    np.testing.assert_array_equal(loaded.X_genre_smoothed, legacy.X_genre_smoothed)
    for matrix, raw in ((loaded.X_sonic_start, intro), (loaded.X_sonic_end, outro)):
        np.testing.assert_allclose(matrix[:2], apply_center_l2(raw[[1, 0]], mean, np.ones(2, dtype=bool)))
        np.testing.assert_array_equal(matrix[2], whole[2])

    context = build_transition_metric_context(
        X_sonic=loaded.X_sonic, X_start=loaded.X_sonic_start, X_end=loaded.X_sonic_end,
    )
    forward = score_transition_edge(context, 0, 1)
    reverse = score_transition_edge(context, 1, 0)
    assert forward["T_centered_cos"] > 0.99
    assert reverse["T_centered_cos"] < 0.1

    ablation = load_artifact_bundle(artifact, sonic_variant_override="muq", use_muq_endpoints=False)
    np.testing.assert_array_equal(ablation.X_sonic_end, whole)
    sidecar.unlink()
    restored = load_artifact_bundle(artifact, sonic_variant_override="muq")
    np.testing.assert_array_equal(restored.X_sonic_end, whole)


def test_incompatible_endpoint_companion_keeps_legacy_matrices(tmp_path, caplog):
    artifact = tmp_path / "library.npz"
    whole, _ = _artifact(artifact)
    _endpoints(muq_endpoints_path(artifact), seconds=20)

    loaded = load_artifact_bundle(artifact, sonic_variant_override="muq")

    np.testing.assert_array_equal(loaded.X_sonic_start, whole)
    np.testing.assert_array_equal(loaded.X_sonic_end, whole)
    assert "expected a matching 10-second MuQ endpoint export" in caplog.text


def test_bundle_records_how_many_rows_have_real_endpoints_and_why_not(tmp_path, caplog):
    artifact = tmp_path / "library.npz"
    _artifact(artifact)
    _endpoints(muq_endpoints_path(artifact))

    with caplog.at_level("WARNING"):
        loaded = load_artifact_bundle(artifact, sonic_variant_override="muq")

    coverage = loaded.endpoint_coverage
    assert (coverage.status, coverage.total, coverage.in_export, coverage.scanned) == ("loaded", 3, 2, 2)
    assert "1 tracks are not in the scan file" in coverage.reason
    # Two of three rows is far below the passing level: the load says so.
    assert "2/3 tracks have a real intro and outro" in caplog.text
    assert coverage.verdict()[0] == "fail"


def test_missing_companion_is_recorded_as_absent_and_not_warned(tmp_path, caplog):
    artifact = tmp_path / "library.npz"
    _artifact(artifact)

    with caplog.at_level("WARNING"):
        loaded = load_artifact_bundle(artifact, sonic_variant_override="muq")

    assert (loaded.endpoint_coverage.status, loaded.endpoint_coverage.scanned) == ("absent", 0)
    assert not loaded.endpoint_coverage.has_endpoint_file
    assert caplog.text == ""


def test_unusable_companion_is_recorded_with_its_reason(tmp_path):
    artifact = tmp_path / "library.npz"
    _artifact(artifact)
    _endpoints(muq_endpoints_path(artifact), seconds=20)

    coverage = load_artifact_bundle(artifact, sonic_variant_override="muq").endpoint_coverage

    assert (coverage.status, coverage.scanned) == ("unreadable", 0)
    assert coverage.has_endpoint_file
    assert "expected a matching 10-second MuQ endpoint export" in coverage.reason
    assert coverage.verdict()[0] == "fail"


def test_ablation_load_reports_endpoints_disabled(tmp_path):
    artifact = tmp_path / "library.npz"
    _artifact(artifact)
    _endpoints(muq_endpoints_path(artifact))

    coverage = load_artifact_bundle(
        artifact, sonic_variant_override="muq", use_muq_endpoints=False,
    ).endpoint_coverage

    assert coverage.status == "disabled"


def test_a_row_whose_endpoints_equal_its_whole_track_vector_counts_as_unscanned():
    from src.features.muq_endpoints import describe_endpoint_gap, endpoint_scanned_rows

    whole = np.eye(4, dtype=np.float32)
    start, end = whole.copy(), whole.copy()
    start[0], end[0] = whole[1], whole[2]   # real intro and outro
    start[1] = whole[3]                     # intro only: still unscanned
    assert endpoint_scanned_rows(start, end, whole).tolist() == [True, False, False, False]
    assert describe_endpoint_gap(4, 4, 1) == "3 scanned tracks have an intro/outro identical to the whole track"
