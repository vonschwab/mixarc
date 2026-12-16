from types import SimpleNamespace

import numpy as np


def test_replacement_context_keeps_effective_weights_and_explicit_centering(monkeypatch, synthetic_artifact):
    from src.features import artifacts
    from src.playlist import bpm_loader, reporter, transition_metrics
    from src.playlist_gui import worker

    path, bundle = synthetic_artifact
    monkeypatch.setattr(artifacts, "load_artifact_bundle", lambda _: bundle)
    monkeypatch.setattr(bpm_loader, "load_bpm_arrays", lambda *_args, **_kwargs: {})
    tracks = [{"rating_key": "t0"}, {"rating_key": "t1"}, {"rating_key": "t2"}]
    weights = [.2, .5, .3]
    generator = SimpleNamespace(_last_ds_report={
        "artifact_path": str(path), "transition_centered": True,
        "playlist_stats": {"playlist": {"transition_centered": False, "transition_weights": weights}},
    })
    worker._populate_last_generation_cache(
        generator=generator, playlist_result={"name": "weights", "tracks": tracks}, db_path="fake.db",
    )
    context = worker._LAST_GENERATION_CACHE.transition_metric_context
    assert context.center_transitions is False
    assert (context.weight_end_start, context.weight_mid_mid, context.weight_full_full) == tuple(weights)
    monkeypatch.setattr(reporter, "load_artifact_bundle", lambda _: bundle)
    edges = reporter.compute_edge_scores_from_artifact(
        tracks=tracks, artifact_path=str(path), transition_weights=weights, center_transitions=False,
    )
    assert edges[0]["T"] == transition_metrics.score_transition_edge(context, 0, 1)["T"]


def test_replacement_cache_uses_ds_candidate_pool_track_ids(monkeypatch):
    from src.playlist_gui import worker
    import src.features.artifacts as artifacts
    import src.playlist.bpm_loader as bpm_loader
    import src.playlist.transition_metrics as transition_metrics

    track_ids = np.array([f"t{i}" for i in range(6)], dtype=object)
    bundle = SimpleNamespace(
        track_ids=track_ids,
        artist_keys=np.array([f"a{i}" for i in range(6)], dtype=object),
        X_sonic=np.eye(6, dtype=float),
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        X_genre_smoothed=np.eye(6, dtype=float),
        genre_vocab=np.array([f"g{i}" for i in range(6)], dtype=object),
        track_id_to_index={str(tid): idx for idx, tid in enumerate(track_ids)},
    )

    monkeypatch.setattr(artifacts, "load_artifact_bundle", lambda _path: bundle)
    monkeypatch.setattr(
        bpm_loader,
        "load_bpm_arrays",
        lambda _track_ids, db_path: {
            "perceptual_bpm": np.full(6, np.nan),
            "tempo_stability": np.full(6, np.nan),
        },
    )
    monkeypatch.setattr(
        transition_metrics,
        "build_transition_metric_context",
        lambda **_kwargs: None,
    )

    generator = SimpleNamespace(
        _last_ds_report={
            "artifact_path": "fake.npz",
            "playlist_stats": {
                "candidate_pool": {
                    "seed_sonic_sim_track_ids": {
                        "t1": 0.9,
                        "t3": 0.8,
                        "t5": 0.7,
                    }
                },
                "playlist": {"transition_floor": 0.2},
            },
        }
    )
    playlist_result = {
        "name": "test",
        "tracks": [
            {"rating_key": "t1"},
            {"rating_key": "t2"},
            {"rating_key": "t3"},
        ],
    }

    worker._populate_last_generation_cache(
        generator=generator,
        playlist_result=playlist_result,
        db_path="metadata.db",
    )

    assert set(worker._LAST_GENERATION_CACHE.candidate_pool_indices.tolist()) == {1, 3, 5}


def test_replacement_uses_requested_job_and_current_neighbors(monkeypatch, synthetic_artifact):
    from src.features import artifacts
    from src.playlist import bpm_loader, replacement
    from src.playlist_gui import worker

    path, bundle = synthetic_artifact
    older, edited, latest = ["t0", "t1", "t2", "t3"], ["t0", "t1", "t4", "t3"], ["t3", "t4", "t5"]
    monkeypatch.setattr(worker, "_REPLACEMENT_JOBS", worker.OrderedDict())
    monkeypatch.setattr(worker, "_REPLACEMENT_CONTEXT", None)
    monkeypatch.setattr(artifacts, "load_artifact_bundle", lambda _: bundle)
    monkeypatch.setattr(bpm_loader, "load_bpm_arrays", lambda *_args, **_kwargs: {})
    generator = SimpleNamespace(_last_ds_report={"artifact_path": str(path)})
    for job_id, ids in (("older", older), ("latest", latest)):
        worker._populate_last_generation_cache(
            generator=generator, playlist_result={"tracks": [{"rating_key": tid} for tid in ids]},
            db_path="unused.db", job_id=job_id,
        )

    received = []
    output = []

    def score(**kwargs):
        received.append(kwargs)
        return []

    monkeypatch.setattr(replacement, "find_replacement_candidates", score)
    monkeypatch.setattr(worker, "emit_result", lambda _, result: output.append(result))
    monkeypatch.setattr(worker, "emit_done", lambda *_args: None)
    monkeypatch.setattr(worker, "_fetch_replacement_display_rows", lambda *_args: {})
    worker.handle_find_replacement_suggestions({
        "source_job_id": "older", "position": 1, "playlist_track_ids": edited,
    })
    assert output[0]["prev_track_id"] == "t0"
    assert output[0]["next_track_id"] == "t4"
    assert received[0]["playlist_indices"] == [bundle.track_id_to_index[tid] for tid in edited]


def _suggest(monkeypatch, synthetic_artifact, *, cap, min_gap, playlist, position, bpm=None):
    """Real cache + real handler; the toy artifact has 10 artists (track i -> artist i % 10)."""
    from src.features import artifacts
    from src.playlist import bpm_loader
    from src.playlist_gui import worker

    path, bundle = synthetic_artifact
    monkeypatch.setattr(worker, "_REPLACEMENT_JOBS", worker.OrderedDict())
    monkeypatch.setattr(worker, "_REPLACEMENT_CONTEXT", None)
    monkeypatch.setattr(artifacts, "load_artifact_bundle", lambda _: bundle)
    monkeypatch.setattr(
        bpm_loader, "load_bpm_arrays",
        lambda *_a, **_k: {} if bpm is None else {"perceptual_bpm": bpm},
    )
    config = {"playlists": {"ds_pipeline": {
        "pier_bridge": {"max_non_seed_tracks_per_artist": cap}, "constraints": {"min_gap": min_gap},
    }}}
    generator = SimpleNamespace(
        config=SimpleNamespace(config=config),
        _last_ds_report={"artifact_path": str(path), "transition_floor": 1e-9},
    )
    result = {"tracks": [{"rating_key": tid} for tid in playlist]}
    worker._populate_last_generation_cache(
        generator=generator, playlist_result=result, db_path="unused.db", job_id="job",
    )
    output = []
    monkeypatch.setattr(worker, "emit_result", lambda _, payload: output.append(payload))
    monkeypatch.setattr(worker, "emit_done", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "_fetch_replacement_display_rows", lambda *_a: {})
    worker.handle_find_replacement_suggestions({
        "source_job_id": "job", "position": position, "top_k": 50, "playlist_track_ids": playlist,
    })
    artists = {int(c["track_id"][1:]) % 10 for c in output[0]["candidates"]}
    return artists, result["tracks"], output[0]["candidates"]


def test_replacements_keep_one_each_across_the_whole_playlist(monkeypatch, synthetic_artifact):
    playlist = ["t0", "t1", "t2", "t3", "t4", "t5"]
    artists, _, _ = _suggest(monkeypatch, synthetic_artifact, cap=1, min_gap=1, playlist=playlist, position=1)
    # Artist 1 is the one being replaced, so another of its tracks is fine.
    assert artists and artists <= {1, 6, 7, 8, 9}


def test_replacements_keep_the_artist_gap_without_a_cap(monkeypatch, synthetic_artifact):
    playlist = ["t0", "t1", "t2", "t3", "t4", "t5"]
    artists, _, _ = _suggest(monkeypatch, synthetic_artifact, cap=None, min_gap=2, playlist=playlist, position=1)
    assert 3 not in artists  # two slots away
    assert 5 in artists      # four slots away


def test_tracks_and_candidates_carry_bpm(monkeypatch, synthetic_artifact):
    bpm = np.arange(50, dtype=float) + 100.0
    bpm[2] = np.nan
    playlist = ["t0", "t1", "t2", "t3"]
    _, tracks, candidates = _suggest(
        monkeypatch, synthetic_artifact, cap=1, min_gap=1, playlist=playlist, position=1, bpm=bpm,
    )
    assert [t["bpm"] for t in tracks] == [100.0, 101.0, None, 103.0]
    assert all(c["perceptual_bpm"] == 100.0 + int(c["track_id"][1:]) for c in candidates)
