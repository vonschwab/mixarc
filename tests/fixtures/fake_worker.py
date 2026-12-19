"""Minimal NDJSON worker stub for tests. Reads commands on stdin, emits events on stdout.

It stands in for ``src.playlist_gui.worker``. ``COMMANDS`` must name exactly the
commands the real worker routes, and the playlist payload must carry every field of
``PlaylistOut``/``TrackOut``; ``tests/unit/test_fake_worker_contract.py`` enforces both
so the stub cannot drift from the worker unnoticed.
"""
import json
import os
import sys

FAKE_WORKER_CMD = [sys.executable, __file__]

# Matches worker.PROTOCOL_VERSION; the real worker reports it in its pong.
PROTOCOL_VERSION = 1

_TRACKS = [
    {"position": 0, "rating_key": "k0", "artist": "Acetone", "artist_key": "acetone",
     "title": "Sundown", "album": "Cindy", "duration_ms": 200000, "file_path": "/0.flac",
     "sonic_similarity": 0.91, "genre_similarity": 0.8,
     "sonic_similarity_components": None, "genre_similarity_components": None,
     "genres": ["slowcore"], "transition_score": 0.62, "popularity_rank": None, "bpm": None,
     "is_seed": True, "energy": -0.4},
    {"position": 1, "rating_key": "k1", "artist": "Mazzy Star", "artist_key": "mazzy star",
     "title": "Taxi", "album": "So Tonight", "duration_ms": 210000, "file_path": "/1.flac",
     "sonic_similarity": 0.87, "genre_similarity": 0.7,
     "sonic_similarity_components": None, "genre_similarity_components": None,
     "genres": ["dreampop"], "transition_score": None, "popularity_rank": None, "bpm": None,
     "is_seed": True, "energy": 0.6},
]

# Live-album marks survive across commands like the real worker's yaml file does.
_LIVE_ALBUMS = [
    {"artist": "Talking Heads", "album": "Stop Making Sense", "source": "manual", "marked": "2026-08-11"},
]


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _ids(rid, jid):
    return {"request_id": rid, "job_id": jid}


def _result(result_type, rid, jid, **fields):
    emit({"type": "result", "result_type": result_type, **_ids(rid, jid), **fields})


def _done(name, rid, jid, ok=True, detail=None, **fields):
    event = {"type": "done", "cmd": name, "ok": ok, **fields, **_ids(rid, jid)}
    if detail is not None:
        event["detail"] = detail
    emit(event)


def _percentile(sorted_values, q):
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _metrics(tracks):
    """Playlist metrics computed from the tracks' own edge scores, like the real worker's."""
    edges = sorted(t["transition_score"] for t in tracks if t["transition_score"] is not None)
    return {
        "mean_transition": sum(edges) / len(edges),
        "min_transition": edges[0],
        "p10_transition": _percentile(edges, 0.10),
        "p90_transition": _percentile(edges, 0.90),
        "distinct_artists": len({t["artist"] for t in tracks}),
    }


def _playlist():
    tracks = [dict(t) for t in _TRACKS]
    # FAKE_WORKER_PLAYLIST_TRACKS=N makes a longer list so a test has interior slots to
    # replace. Unset, the playlist is the two-track one the front-end specs expect.
    for i in range(len(tracks), int(os.environ.get("FAKE_WORKER_PLAYLIST_TRACKS", "0"))):
        tracks.append({**_TRACKS[1], "position": i, "rating_key": f"k{i}", "artist": f"Artist {i}",
                       "artist_key": f"artist {i}", "title": f"Song {i}", "file_path": f"/{i}.flac",
                       "transition_score": round(0.5 + i / 100, 2),
                       "is_seed": False, "energy": round(((i * 37) % 21 - 10) / 10, 1)})
    metrics = _metrics(tracks)
    return {
        "name": "Fake Playlist", "track_count": len(tracks), "tracks": tracks,
        "metrics": metrics,
        "relaxations": [],
        "receipt": {
            "range": {"pool": 120, "considered": 480},
            "flow": {"worst": metrics["min_transition"], "mean": metrics["mean_transition"]},
            "pace": {"bpm_mean": 96.0, "bpm_std": 12.0, "n": len(tracks), "total": len(tracks)},
            "notes": [],
        },
        "history_status": {"source": "cache", "complete": True, "stale": False},
        "radio_channel": None,
        "radio_programming": None,
        "warnings": [],
        "degraded": False,
    }


# ---------------------------------------------------------------- tracked commands

def cmd_ping(cmd, rid, jid):
    emit({"type": "result", "result_type": "pong", "protocol_version": PROTOCOL_VERSION,
          "request_id": rid, "job_id": jid})
    _done("ping", rid, jid)


def cmd_generate_playlist(cmd, rid, jid):
    emit({"type": "log", "level": "INFO", "msg": "fake: starting", "request_id": rid, "job_id": jid})
    emit({"type": "progress", "stage": "beam", "current": 50, "total": 100, "detail": "searching",
          "request_id": rid, "job_id": jid})
    _result("playlist", rid, jid, playlist=_playlist())
    emit({"type": "progress", "stage": "complete", "current": 100, "total": 100, "detail": "Done",
          "request_id": rid, "job_id": jid})
    _done("generate_playlist", rid, jid, detail="Generated 2 tracks")


def cmd_find_replacement_suggestions(cmd, rid, jid):
    name = "find_replacement_suggestions"
    pos = cmd.get("position")
    ids = cmd.get("playlist_track_ids")
    # The real worker refuses the first AND last slot (the piers) and anything out of range.
    # The last slot is only known when the client sends the displayed order.
    last = len(ids) - 1 if ids else None
    if pos is None or pos == 0 or (last is not None and pos == last):
        detail = "Cannot replace pier track"
    elif pos < 0 or (last is not None and pos > last):
        detail = "Position out of range"
    else:
        detail = None
    if detail:
        emit({"type": "error", "message": detail, **_ids(rid, jid)})
        _done(name, rid, jid, ok=False, detail=detail)
        return
    if ids:
        current, prev, nxt = str(ids[pos]), str(ids[pos - 1]), str(ids[pos + 1])
    else:
        current, prev, nxt = f"k{pos}", f"k{pos - 1}", f"k{pos + 1}"
    _result("replacement_suggestions", rid, jid, position=pos, mode="best",
            candidates=[
                {"index": 7, "track_id": "k9", "rating_key": "k9", "artist_key": "band",
                 "title": "Fall Like Rain", "artist": "Acetone", "album": "Cindy",
                 "genres": ["slowcore"], "mean_t": 0.74, "t_prev": 0.75, "t_next": 0.73,
                 "duration_ms": 200000, "file_path": "/9.flac"},
            ],
            current_track_id=current, prev_track_id=prev, next_track_id=nxt)
    _done(name, rid, jid, detail="Found 1")


def cmd_blacklist_fetch(cmd, rid, jid):
    tracks = [{"track_id": "t1", "title": "Harvest", "artist": "Neil Young", "album": "Harvest"}]
    _result("blacklist", rid, jid, tracks=tracks, count=len(tracks))
    _done("blacklist_fetch", rid, jid, detail=f"Fetched {len(tracks)} blacklisted tracks")


def cmd_blacklist_set(cmd, rid, jid):
    tids = cmd.get("track_ids", []) or []
    _result("blacklist_set", rid, jid, track_ids=tids, value=cmd.get("value", True), updated=len(tids))
    _done("blacklist_set", rid, jid, detail=f"Updated {len(tids)}")


def cmd_blacklist_fetch_scopes(cmd, rid, jid):
    _result("blacklist_scopes", rid, jid,
            artists=[{"artist_key": "nick drake", "artist_name": "Nick Drake"}],
            albums=[{"artist_key": "nick drake", "album_key": "pink moon",
                     "artist_name": "Nick Drake", "album_name": "Pink Moon"}],
            tracks=[{"track_id": "t1", "title": "Harvest", "artist": "Neil Young", "album": "Harvest"}])
    _done("blacklist_fetch_scopes", rid, jid, detail="3 entries")


def cmd_blacklist_scope_set(cmd, rid, jid):
    _result("blacklist_scope_set", rid, jid, scope=cmd.get("scope"), value=cmd.get("value"),
            enabled=cmd.get("enabled", True), track_ids=[])
    _done("blacklist_scope_set", rid, jid, detail="scope set")


def cmd_live_albums_fetch(cmd, rid, jid):
    _result("live_albums", rid, jid, entries=list(_LIVE_ALBUMS), count=len(_LIVE_ALBUMS))
    _done("live_albums_fetch", rid, jid, detail=f"Fetched {len(_LIVE_ALBUMS)} live-album mark(s)")


def cmd_live_album_set(cmd, rid, jid):
    artist, album = str(cmd.get("artist") or ""), str(cmd.get("album") or "")
    if not artist.strip() or not album.strip():
        emit({"type": "error", "message": "artist and album are required", **_ids(rid, jid)})
        _done("live_album_set", rid, jid, ok=False, detail="artist and album are required")
        return
    key = (artist.casefold(), album.casefold())
    _LIVE_ALBUMS[:] = [e for e in _LIVE_ALBUMS if (e["artist"].casefold(), e["album"].casefold()) != key]
    enabled = bool(cmd.get("enabled", True))
    if enabled:
        _LIVE_ALBUMS.append({"artist": artist, "album": album, "source": "manual", "marked": "2026-08-11"})
    _done("live_album_set", rid, jid, detail=f"{'Marked' if enabled else 'Unmarked'} live: {artist} — {album}")


def cmd_edit_genres(cmd, rid, jid):
    genres = cmd.get("genres", []) or []
    _result("edit_genres", rid, jid, artist=cmd.get("artist"), album=cmd.get("album"),
            resolved=sorted(genres), unknown=[], added=sorted(genres), removed=[], no_change=False)
    _done("edit_genres", rid, jid, detail="ok")


def cmd_refresh_genre_artifact(cmd, rid, jid):
    _result("refresh_genre_artifact", rid, jid, n_tracks=1, n_genres=1, backup="x.npz.bak")
    _done("refresh_genre_artifact", rid, jid, detail="ok")


def cmd_analyze_library(cmd, rid, jid):
    # Mirrors STAGE_ORDER_DEFAULT in scripts/analyze_library.py — the
    # real default pipeline the worker runs when no stage subset is given.
    stages = cmd.get("stages") or [
        "scan", "genres", "discogs", "lastfm", "sonic", "muq",
        "adjudicate", "apply", "publish", "genre-sim", "artifacts",
        "energy", "voice", "popularity", "genre-embedding", "verify",
    ]
    emit({"type": "log", "level": "INFO", "msg": "fake: analyze starting", "request_id": rid, "job_id": jid})
    emit({"type": "progress", "stage": "analyze_library", "current": 50, "total": 100,
          "detail": "scanning", "request_id": rid, "job_id": jid})
    _result("analyze_library", rid, jid, summary="Analyze complete (fake)",
            stages=[{"name": s, "decision": "ran", "duration_ms": 10, "errors": 0} for s in stages],
            out_dir="/tmp")
    _done("analyze_library", rid, jid, detail=f"Done ({len(stages)} stages)")


def _stage_command(name, progress_stage, result_type, result_fields, summary):
    """A long-running library command: one progress tick, one result, a summary on done."""
    def handler(cmd, rid, jid):
        emit({"type": "progress", "stage": progress_stage, "current": 50, "total": 100,
              "detail": "working", "request_id": rid, "job_id": jid})
        _result(result_type, rid, jid, **result_fields)
        _done(name, rid, jid, detail=summary, summary=summary)
    return handler


def cmd_doctor(cmd, rid, jid):
    _result("doctor", rid, jid, checks=[
        {"name": "config_path", "ok": True, "detail": "config.yaml"},
        {"name": "config_load", "ok": True, "detail": "Loaded"},
        {"name": "database", "ok": True, "detail": "2 tracks"},
        {"name": "artifacts", "ok": True, "detail": "data/artifacts/data_matrices_step1.npz"},
    ])
    _done("doctor", rid, jid, detail="Doctor complete")


def cmd_enrich_artist(cmd, rid, jid):
    artist = cmd.get("artist", "")
    if not artist:
        emit({"type": "error", "message": "enrich_artist requires 'artist' field", **_ids(rid, jid)})
        _done("enrich_artist", rid, jid, ok=False, detail="artist required")
        return
    _result("enrich_artist", rid, jid, ok=True, artist=artist, releases=1, applied=3, failed=0, failures=[])
    _done("enrich_artist", rid, jid, detail=artist)


def cmd_enrich_genres(cmd, rid, jid):
    scope = cmd.get("scope", "all_unenriched")
    emit({"type": "log", "level": "INFO", "msg": "fake: enrich starting", "request_id": rid, "job_id": jid})
    emit({"type": "progress", "stage": "enrich_genres", "current": 50, "total": 100,
          "detail": "enriching", "request_id": rid, "job_id": jid})
    _result("enrich_genres", rid, jid, ok=True, scope=scope, releases=5, genres_applied=12)
    _done("enrich_genres", rid, jid, detail="Enriched 5 releases")


def cmd_scan_genre_review(cmd, rid, jid):
    _result("scan_genre_review", rid, jid, releases_scanned=1, new_terms=1, pruned_terms=0, pending_terms=1)
    _done("scan_genre_review", rid, jid, detail="Scanned 1 releases", summary="1 terms pending review")


def cmd_publish_decided(cmd, rid, jid):
    _result("publish_decided", rid, jid, graph_albums=3325, legacy_albums=81, total_albums=3428, collisions=31)
    _done("publish_decided", rid, jid)


def cmd_adjudicate_taxonomy_term(cmd, rid, jid):
    # Tracked job: emit with job_id so the verdict lands in tool_result.
    _result("adjudicate_taxonomy_term", rid, jid, verdict="add", term=cmd.get("term"),
            proposal={"name": "vaporwave", "kind": "genre", "status": "active",
                      "specificity_score": 0.62,
                      "parent_edges": [{"target": "electronic", "edge_type": "family_context",
                                        "weight": 0.5, "confidence": 0.8}],
                      "similar_to": [], "alias_variants": ["vapor wave"],
                      "term_kind_confirm": "genre", "rationale": "fake",
                      "facet_type": None, "canonical_target": None})
    _done("adjudicate_taxonomy_term", rid, jid, detail=cmd.get("term"))


def cmd_apply_taxonomy_decisions(cmd, rid, jid):
    emit({"type": "progress", "stage": "apply_taxonomy_decisions", "current": 1, "total": 3,
          "detail": "validating + writing", "request_id": rid, "job_id": jid})
    _result("apply_taxonomy_decisions", rid, jid, ok=True, added=1, aliased=0, rejected=0,
            deferred_edges=[], backup="data/layered_genre_taxonomy.yaml.bak.x",
            new_version="0.9.0-gui-20260627-grown", applied_terms=["vaporwave"])
    _done("apply_taxonomy_decisions", rid, jid, detail="Applied 1 decisions")


# -------------------------------------------------------------- untracked commands
# These answer the request by id and never carry the job id (a job id would let the
# result land on whatever tracked job is running).

def cmd_cancel(cmd, rid, jid):
    # The real worker only logs; it emits no done for a cancel.
    emit({"type": "log", "level": "INFO", "msg": f"Cancel request_id {rid} - no active request"})


def cmd_set_logging_level(cmd, rid, jid):
    emit({"type": "log", "level": "INFO", "msg": f"Logging level changed to {str(cmd.get('level', 'INFO')).upper()}"})


def cmd_get_genre_review_queue(cmd, rid, jid):
    _result("genre_review_queue", rid, None,
            releases=[{"release_key": "slowdive::souvlaki", "artist": "slowdive", "album": "souvlaki",
                       "pending": [{"term": "shoegaze", "confidence": 0.9, "basis": "layered_taxonomy",
                                    "sources": ["file"], "reason": "fake", "status": "pending"}],
                       "decided": []}],
            pending_releases=1, pending_terms=1, pending_published_terms=0, pending_coverage_terms=1,
            decided_releases=0, decided_terms=0)
    _done("get_genre_review_queue", rid, None, detail="1 pending")


def cmd_get_genre_review_completed(cmd, rid, jid):
    _result("genre_review_completed", rid, None,
            releases=[{"release_key": "slowdive::souvlaki", "artist": "slowdive", "album": "souvlaki",
                       "pending": [],
                       "decided": [{"term": "shoegaze", "confidence": 0.9, "basis": "layered_taxonomy",
                                    "sources": ["file"], "reason": "fake", "status": "accepted"}]}],
            decided_releases=1, decided_terms=1)
    _done("get_genre_review_completed", rid, None, detail="1 decided")


def cmd_apply_genre_review_decision(cmd, rid, jid):
    status = {"accept": "accepted", "reject": "rejected", "revert": "pending"}.get(cmd.get("decision"), "pending")
    _result("genre_review_decision", rid, None, release_key=cmd.get("release_key"),
            term=cmd.get("term"), decision=cmd.get("decision"), status=status)
    _done("apply_genre_review_decision", rid, None, detail=f"{cmd.get('term')}: {status}")


def cmd_get_escalation_queue(cmd, rid, jid):
    _result("escalation_queue", rid, None,
            escalations=[{"album_id": "a1", "artist": "Slowdive", "album": "Souvlaki",
                          "prior_observed_leaf": ["indie rock"],
                          "proposed_genres": [{"term": "shoegaze", "confidence": 0.9}],
                          "escalate_reason": "sparse", "dropped_file_tags": [],
                          "status": "pending", "decision_genres": None}],
            pending_albums=1, decided_albums=0)
    _done("get_escalation_queue", rid, None)


def cmd_get_escalation_completed(cmd, rid, jid):
    _result("escalation_completed", rid, None,
            escalations=[{"album_id": "a1", "artist": "Slowdive", "album": "Souvlaki",
                          "prior_observed_leaf": ["indie rock"],
                          "proposed_genres": [{"term": "shoegaze", "confidence": 0.9}],
                          "escalate_reason": "sparse", "dropped_file_tags": [],
                          "status": "accepted", "decision_genres": ["shoegaze"]}],
            pending_albums=0, decided_albums=1)
    _done("get_escalation_completed", rid, None)


def cmd_apply_escalation_decision(cmd, rid, jid):
    _result("escalation_decision", rid, None, album_id=cmd.get("album_id"), status="accepted")
    _done("apply_escalation_decision", rid, None)


def cmd_get_taxonomy_queue(cmd, rid, jid):
    _result("taxonomy_queue", rid, None,
            terms=[{"term": "vaporwave", "raw_term": "Vaporwave",
                    "album_frequency": 7, "cooccurring_tags": ["synthwave"],
                    "examples": ["Macintosh Plus — Floral Shoppe"],
                    "variants": ["vapor wave"], "source": "growth",
                    "decision": None}],
            untriaged_terms=1, decided_terms=0)
    _done("get_taxonomy_queue", rid, None, detail="1 untriaged")


def cmd_get_taxonomy_completed(cmd, rid, jid):
    _result("taxonomy_completed", rid, None,
            terms=[{"term": "slowcore", "raw_term": "slowcore",
                    "album_frequency": 4, "cooccurring_tags": [],
                    "examples": [], "variants": [], "source": "growth",
                    "decision": {"verdict": "add", "status": "pending"}}],
            untriaged_terms=0, decided_terms=1)
    _done("get_taxonomy_completed", rid, None, detail="1 decided")


def cmd_record_taxonomy_decision(cmd, rid, jid):
    _result("taxonomy_decision", rid, None, term=cmd.get("term"), status=cmd.get("verdict"))
    _done("record_taxonomy_decision", rid, None, detail=f"{cmd.get('term')}: {cmd.get('verdict')}")


def cmd_validate_taxonomy_proposal(cmd, rid, jid):
    proposal = cmd.get("proposal") if isinstance(cmd.get("proposal"), dict) else {}
    _result("taxonomy_validate", rid, None, errors=[])
    _done("validate_taxonomy_proposal", rid, None, detail=f"{proposal.get('name', '')}: 0 error(s)")


def cmd_list_artist_links(cmd, rid, jid):
    _result("artist_links", rid, None, groups=[{"type": "sibling", "members": ["Smog", "Bill Callahan"]}])
    _done("list_artist_links", rid, None)


def cmd_save_artist_links(cmd, rid, jid):
    groups = cmd.get("groups") or []
    # mimic the real validation: a group with <2 members is rejected
    bad = any(len([m for m in (g.get("members") or []) if str(m).strip()]) < 2 for g in groups)
    if bad:
        emit({"type": "error", "message": "group needs at least 2 members", "request_id": rid, "job_id": None})
        _done("save_artist_links", rid, None, ok=False, detail="invalid")
    else:
        _result("artist_links_saved", rid, None, count=len(groups))
        _done("save_artist_links", rid, None)


# Every command the real worker routes (TRACKED_COMMAND_HANDLERS + UNTRACKED_COMMAND_HANDLERS).
COMMANDS = {
    "ping": cmd_ping,
    "generate_playlist": cmd_generate_playlist,
    "analyze_library": cmd_analyze_library,
    "scan_library": _stage_command(
        "scan_library", "scan", "scan",
        {"stats": {"total": 2, "new": 0, "updated": 0}}, "Indexed 2 files (new 0, updated 0)"),
    "update_genres": _stage_command(
        "update_genres", "genres", "genres",
        {"stats": {"updated": 2}}, "Updated genres for 2 tracks"),
    "update_sonic": _stage_command(
        "update_sonic", "sonic", "sonic",
        {"stats": {"analyzed": 2}}, "Analyzed 2 tracks"),
    "build_artifacts": _stage_command(
        "build_artifacts", "artifacts", "artifacts",
        {"output_path": "data/artifacts/data_matrices_step1.npz", "sidecar_path": "data/artifacts/sidecar.npz"},
        "Artifacts built"),
    "doctor": cmd_doctor,
    "find_replacement_suggestions": cmd_find_replacement_suggestions,
    "blacklist_fetch": cmd_blacklist_fetch,
    "blacklist_fetch_scopes": cmd_blacklist_fetch_scopes,
    "blacklist_set": cmd_blacklist_set,
    "blacklist_scope_set": cmd_blacklist_scope_set,
    "live_albums_fetch": cmd_live_albums_fetch,
    "live_album_set": cmd_live_album_set,
    "enrich_artist": cmd_enrich_artist,
    "enrich_genres": cmd_enrich_genres,
    "edit_genres": cmd_edit_genres,
    "refresh_genre_artifact": cmd_refresh_genre_artifact,
    "scan_genre_review": cmd_scan_genre_review,
    "publish_decided": cmd_publish_decided,
    "apply_taxonomy_decisions": cmd_apply_taxonomy_decisions,
    "adjudicate_taxonomy_term": cmd_adjudicate_taxonomy_term,
    "cancel": cmd_cancel,
    "set_logging_level": cmd_set_logging_level,
    "get_genre_review_queue": cmd_get_genre_review_queue,
    "get_genre_review_completed": cmd_get_genre_review_completed,
    "apply_genre_review_decision": cmd_apply_genre_review_decision,
    "get_escalation_queue": cmd_get_escalation_queue,
    "get_escalation_completed": cmd_get_escalation_completed,
    "apply_escalation_decision": cmd_apply_escalation_decision,
    "list_artist_links": cmd_list_artist_links,
    "save_artist_links": cmd_save_artist_links,
    "get_taxonomy_queue": cmd_get_taxonomy_queue,
    "get_taxonomy_completed": cmd_get_taxonomy_completed,
    "record_taxonomy_decision": cmd_record_taxonomy_decision,
    "validate_taxonomy_proposal": cmd_validate_taxonomy_proposal,
}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        rid = cmd.get("request_id")
        jid = cmd.get("job_id")
        name = cmd.get("cmd")
        handler = COMMANDS.get(name)
        if handler is None:
            emit({"type": "error", "message": f"unknown cmd {name}", "request_id": rid, "job_id": jid})
            emit({"type": "done", "cmd": name or "?", "ok": False, "request_id": rid, "job_id": jid})
        else:
            handler(cmd, rid, jid)


if __name__ == "__main__":
    main()
