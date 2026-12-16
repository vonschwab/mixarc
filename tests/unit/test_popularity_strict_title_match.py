"""Last.fm -> local popularity matching is STRICT on titles (2026-09-23).

The old loose matcher stripped any version parenthetical / dash suffix / "with ..."
clause, so a Last.fm entry credited a *different* recording: Horse Jumper of Love's
"I Am an Ugly Brunette... I Want to Have a Lonely Child" became a 🔥 pier via the
local "(1st Demo)" take, remixes credited originals, studio hits credited live
takes, and "The One With the Tambourine" credited "The One With the Wurlitzer".

Rule (Dylan's ruling): titles must match after case/punctuation/whitespace
normalization only. The sole exceptions are remaster and mix (NOT remix) suffixes,
e.g. "(remastered)", "(2010 Remaster)", "(2026 Mix)".
"""
import pytest

import src.analyze.popularity_runner as pr
from src.analyze.popularity_runner import resolve_top_tracks_to_rank


def _rank(lastfm_name: str, local_title: str) -> dict:
    top = [{"name": lastfm_name, "mbid": "", "rank": 0}]
    local = [{"track_id": "t", "title": local_title, "musicbrainz_id": "", "album": "A"}]
    return resolve_top_tracks_to_rank(top, local)


def test_hjol_demo_does_not_inherit_the_lastfm_entry():
    assert _rank(
        "I Am an Ugly Brunette… I Want to Have a Lonely Child",
        "I am an Ugly Brunette... I Want to Have a Lonely Child (1st Demo)",
    ) == {}


def test_different_songs_sharing_a_with_clause_do_not_merge():
    assert _rank("The One With the Tambourine", "The One With the Wurlitzer") == {}


@pytest.mark.parametrize("lastfm_name, local_title", [
    ("Song (Vocal Remix)", "Song"),
    ("Song - Edit", "Song"),
    ("Song (Live)", "Song"),
    ("Song", "Song (Live)"),
    ("Song - demo", "Song"),
    ("Song", "Song (Demo)"),
    ("Song (Instrumental)", "Song"),
    ("Song feat. Somebody", "Song"),
    ("Song [Explicit]", "Song"),
    ("Song (Alternate Take)", "Song"),
    ("Song (Re-Mix)", "Song"),
    ("Song (Live Remastered)", "Song"),
])
def test_other_version_suffixes_do_not_match(lastfm_name, local_title):
    assert _rank(lastfm_name, local_title) == {}


@pytest.mark.parametrize("variant", [
    "Song (remastered)",
    "Song (2010 Remaster)",
    "Song - 2011 Remaster",
    "Song (2009 - Remaster)",
    "Song (2006 Digital Remaster)",
    "Song (Remastered 2012)",
    "Song - Remastered",
    "Song [2015 Remaster]",
    "Song (2026 Mix)",
    "Song - Stereo Mix",
    "Song (Mono Mix)",
    "Song (2026 Mix) [2010 Remaster]",
])
def test_remaster_and_mix_variants_match_in_both_directions(variant):
    assert _rank("Song", variant) == {"t": 0}
    assert _rank(variant, "Song") == {"t": 0}


def test_punctuation_and_case_still_normalize():
    assert _rank("Today’s Iconoclast", "Today's Iconoclast") == {"t": 0}
    assert _rank("heart-shaped box", "Heart-Shaped Box") == {"t": 0}


def test_bangers_playlist_annotation_uses_the_same_strict_rule(monkeypatch):
    monkeypatch.setattr(pr, "get_artist_top_tracks_cached", lambda db, key: [
        {"name": "Song", "rank": 0},
        {"name": "Other", "rank": 1},
    ])
    tracks = [
        {"artist": "A", "title": "Song (Live)"},
        {"artist": "A", "title": "Other (2010 Remaster)"},
    ]
    pr.annotate_and_log_playlist_popularity(tracks, db_path="unused")
    assert tracks[0]["popularity_rank"] is None
    assert tracks[1]["popularity_rank"] == 2
