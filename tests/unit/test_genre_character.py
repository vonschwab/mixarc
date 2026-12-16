from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from pydantic import ValidationError

from src.playlist import genre_character as character
from src.playlist.genre_character_order import _best_path, order_short_genre
from src.playlist_gui.worker import _replacement_pool_indices_from_report
from src.playlist_web.schemas import GenerateRequestBody


def _candidate(name, artist, *, tagged=False, share=0.0, sound=0.0, discovery=False):
    track = character._Track(name, f"album-{name}", artist, name, 180_000)
    return character._Candidate(track, tagged, share, sound, discovery)


def test_shortlist_prefers_genre_artists_and_caps_acoustic_discoveries():
    candidates = (
        _candidate("genre-artist", 1, tagged=True, share=0.8, sound=0.87),
        _candidate("high-fit", 2, sound=0.96, discovery=True),
        _candidate("second-discovery", 3, sound=0.88, discovery=True),
        _candidate("generic", 4, sound=0.70),
    )
    profile = character.CharacterProfile(candidates, 20, 60, 0.83)
    shortlist = profile.shortlist(4, character.CharacterSettings())

    assert shortlist.track_ids == ("genre-artist", "high-fit")
    assert shortlist.anchors(4) == ("genre-artist",)
    assert shortlist.diagnostics(shortlist.track_ids)["discovery"] == 1
    assert profile.shortlist(4, character.CharacterSettings(discovery_fraction=0)).track_ids == ("genre-artist",)


def test_publish_only_fallback_never_adds_a_neighbor(monkeypatch):
    tracks = tuple(_candidate(name, artist).track for artist, name in enumerate(("one", "two", "neighbor")))
    catalog = character._Catalog(
        tracks,
        np.eye(3, dtype=np.float32),
        np.arange(3),
        {"album-one": {"slowcore"}, "album-two": {"slowcore"}, "album-neighbor": {"indie_rock"}},
        {},
        np.ones(3, dtype=bool),
    )
    monkeypatch.setattr(character, "_read_catalog", lambda _: catalog)
    profile = character._fit_profile.__wrapped__(None, frozenset({"slowcore"}), "slowcore", 47, 720)
    shortlist = profile.shortlist(10, character.CharacterSettings())

    assert profile.fallback_reason == "too few reference artists"
    assert shortlist.track_ids == ("one", "two")
    assert shortlist.diagnostics(shortlist.track_ids)["discovery"] == 0


def test_short_order_keeps_distinct_artist_identities():
    ids = np.array(["a", "b", "c"])
    bundle = SimpleNamespace(
        track_ids=ids,
        track_id_to_index={tid: i for i, tid in enumerate(ids)},
        track_artists=np.array(["Bedhead", "Bedhead", "Low"]),
        track_titles=np.array(["First", "Second", "Third"]),
        artist_keys=np.array(["bedhead", "bedhead", "low"]),
        X_sonic=np.ones((3, 3)),
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        sonic_variant="muq",
        sonic_centering=None,
    )
    tracks, report = order_short_genre(
        bundle=bundle,
        candidates=[{"rating_key": tid} for tid in ids],
        target=3,
        requested=20,
        artifact_path="artifact.npz",
        db_path="unused",
        cohesion_mode="dynamic",
        pace_mode="off",
        overrides={},
    )

    assert {track["rating_key"] for track in tracks} == {"a", "c"}
    assert report["requested_len"] == 20
    assert report["metrics"]["distinct_artists"] == 2
    assert len(report["playlist_stats"]["playlist"]["edge_scores"]) == 1


def _short_order(tmp_path, tracks, *, target, voice=None, instrumental=True, seed_epoch=0, seed_member_ids=(), extra_overrides=None):
    """Run the short fallback over ``(track_id, artist)`` rows, in shortlist order."""
    ids = np.array([tid for tid, _ in tracks])
    artists = np.array([artist for _, artist in tracks])
    bundle = SimpleNamespace(
        track_ids=ids,
        track_id_to_index={tid: i for i, tid in enumerate(ids)},
        track_artists=artists,
        track_titles=ids,
        artist_keys=np.char.lower(artists),
        X_sonic=np.ones((len(ids), 3)),
        X_sonic_start=None,
        X_sonic_mid=None,
        X_sonic_end=None,
        sonic_variant="muq",
        sonic_centering=None,
    )
    if voice is not None:
        (tmp_path / "instrumental").mkdir(exist_ok=True)
        np.savez(tmp_path / "instrumental" / "instrumental_sidecar.npz",
                 track_ids=np.array(list(voice)), voice_prob=np.array(list(voice.values())))
    chosen, report = order_short_genre(
        bundle=bundle, candidates=[{"rating_key": tid} for tid in ids], target=target, requested=20,
        artifact_path=str(tmp_path / "artifact.npz"), db_path="unused", cohesion_mode="dynamic", pace_mode="off",
        overrides={"pier_bridge": {"instrumental_enabled": instrumental}, **(extra_overrides or {})}, seed_epoch=seed_epoch,
        seed_member_ids=seed_member_ids,
    )
    return {track["rating_key"] for track in chosen}, report["playlist_stats"]["playlist"]


SHORT_POOL = [("bedhead-sung", "Bedhead"), ("bedhead-inst", "Bedhead"), ("low-sung", "Low"), ("labradford-inst", "Labradford")]
SHORT_VOICE = {"bedhead-sung": 0.95, "bedhead-inst": 0.04, "low-sung": 0.97, "labradford-inst": 0.03}


def test_short_order_instrumental_prefers_instrumental_tracks_and_artists(tmp_path):
    chosen, stats = _short_order(tmp_path, SHORT_POOL, target=2, voice=SHORT_VOICE)
    assert chosen == {"bedhead-inst", "labradford-inst"}
    assert stats["instrumental"]["enabled"] and stats["instrumental"]["admitted_count"] == 0

    # Still a preference: a vocal track fills the playlist when nothing else can, and is reported.
    chosen, stats = _short_order(tmp_path, SHORT_POOL, target=3, voice=SHORT_VOICE)
    assert chosen == {"bedhead-inst", "low-sung", "labradford-inst"}
    assert stats["instrumental"]["admitted_count"] == 1


def test_short_order_instrumental_survives_regenerating(tmp_path):
    for epoch in range(4):
        chosen, _ = _short_order(tmp_path, SHORT_POOL, target=3, voice=SHORT_VOICE, seed_epoch=epoch)
        assert "bedhead-inst" in chosen


def test_short_order_reports_an_instrumental_lean_that_cannot_act(tmp_path):
    plain, plain_stats = _short_order(tmp_path, SHORT_POOL, target=2, instrumental=False)
    assert plain == {"bedhead-sung", "low-sung"} and "instrumental" not in plain_stats
    chosen, stats = _short_order(tmp_path, SHORT_POOL, target=2)
    assert chosen == plain
    assert not stats["instrumental"]["enabled"] and stats["instrumental"]["inactive_reason"]


def test_short_order_checks_weakest_join_before_total():
    # 0, 1, 2 has a larger total, but 0, 2, 1 avoids its poor final join.
    scores = np.array([[-np.inf, 0.99, 0.55], [-np.inf, -np.inf, 0.20], [-np.inf, 0.55, -np.inf]])
    assert _best_path(scores) == (0, 2, 1)


def test_related_strategy_and_replacement_scope_are_preserved():
    body = GenerateRequestBody(mode="genre", genre="slowcore", genre_strategy="related")
    assert body.to_request({}).to_worker_args()["genre_strategy"] == "related"
    bundle = SimpleNamespace(track_id_to_index={"member": 1, "elsewhere": 2})
    report = {
        "replacement_track_ids": ["member"],
        "candidate_pool": {"seed_sonic_sim_track_ids": {"elsewhere": 0.8}},
    }
    assert _replacement_pool_indices_from_report(bundle=bundle, ds_report=report, playlist_indices=set()).tolist() == [
        1
    ]


def test_web_generation_queues_genre_strategy(monkeypatch, tmp_path):
    from src.playlist_web import app as web

    config = tmp_path / "config.yaml"
    config.write_text("library: {}\n", encoding="utf-8")
    monkeypatch.setattr(web, "DB_PATH", web.DB_PATH)
    monkeypatch.setattr(web, "SIDECAR_DB_PATH", web.SIDECAR_DB_PATH)
    monkeypatch.setattr(web, "configured_tidal_export", lambda *_a, **_k: None)
    submit = AsyncMock()
    monkeypatch.setattr(web.WorkerBridge, "submit", submit)
    app = web.create_app(config_path=str(config))

    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/generate")
    queued = endpoint(GenerateRequestBody(mode="genre", genre="slowcore", genre_strategy="related"))
    with pytest.raises(StopIteration) as completed:
        queued.send(None)  # The submit mock completes without suspending the route.
    assert completed.value.value["job_id"]
    submit.assert_awaited_once()
    assert submit.await_args.args[0]["args"]["genre_strategy"] == "related"
    with pytest.raises(ValidationError):
        GenerateRequestBody.model_validate({"mode": "genre", "genre": "slowcore", "genre_strategy": "unknown"})


def test_short_order_leans_away_from_a_track_the_listener_replaced(tmp_path):
    """Replacement memory in the short genre fallback: the shortlist anchors are this run's seeds,
    a replaced track at full strength loses its artist's seat to the other track, and an anchor
    is never penalized."""
    from src.playlist import replacement_memory as rm
    from tests.support.replacement_store import make_store, row

    store = tmp_path / "saved_playlists.db"
    make_store(store, [row("bedhead-sung", ["labradford-inst"], artist="Bedhead", title="sung")])
    rm.set_store_path_for_testing(store)

    base, _ = _short_order(tmp_path, SHORT_POOL, target=2, instrumental=False)
    assert "bedhead-sung" in base                                   # control: it is the natural pick
    # a rank step inside an artist's two tracks is 0.5 here, so a lean must outweigh that to flip it
    heavy = {"replacement_memory": {"weight": 0.9}}
    leaned, stats = _short_order(tmp_path, SHORT_POOL, target=2, instrumental=False,
                                 seed_member_ids=("labradford-inst",), extra_overrides=heavy)
    assert "bedhead-sung" not in leaned and "bedhead-inst" in leaned
    assert stats["replacement_memory"]["leaned"] == 1
    # the replaced track is itself an anchor: the listener asked for it, never penalized
    seeded, _ = _short_order(tmp_path, SHORT_POOL, target=2, instrumental=False,
                             seed_member_ids=("bedhead-sung",), extra_overrides=heavy)
    assert "bedhead-sung" in seeded
