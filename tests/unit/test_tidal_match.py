from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from src.playlist_web.tidal_match import (
    Candidate, CatalogueUnavailable, _LocalTrack, _match, preview_matches,
)


@pytest.fixture
def library(tmp_path: Path) -> Path:
    path = tmp_path / "library.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("""
            CREATE TABLE tracks (
                track_id TEXT PRIMARY KEY, title TEXT, artist TEXT, album TEXT,
                duration_ms INTEGER, musicbrainz_id TEXT, file_path TEXT
            )
        """)
        db.executemany(
            "INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("1", "Signal", "Artist", "Release", 180_000, "some-mbid", "X:/audio/signal"),
                ("2", "Signal (Live at Hall)", "Artist", "Live at Hall", 180_000, None, None),
                ("3", "Signal", "Artist feat. Guest", "Release", 180_000, None, None),
                ("4", "Signal", "Artist", "Release (2024 Remaster)", 181_000, None, None),
                ("5", "Find Me", "Artist", "", 203_000, None, None),
                ("6", "Signal", "Artist", "Release", None, None, None),
                ("7", "Untitled", "Unknown Artist", "Release", 180_000, None, None),
                ("8", "Mantra Is Repeated", "The Spirit Of The Beehive", "Hypnic Jerks", 200_003, None, None),
                ("9", "Slamming On The Brakes", "Spencer Radcliffe & everyone else", "Enjoy The Great Outdoors",
                 202_440, None, None),
                ("10", "Winter Garden", "Eraldo Bernocchi, Harold Budd & Robin Guthrie", "Winter Garden",
                 285_973, None, None),
                ("11", "Easy Way Out", "Elliott Smith", "Figure 8 (Deluxe Edition)", 164_226, None, None),
                ("12", "Suicide Policeman", "Yuck", "Yuck", 195_373, None, None),
                ("13", "Backyard", "Frankie Broyles", "Slow Return (EP)", 214_856, None, None),
            ],
        )
        db.commit()
    return path


_STUDIO = Candidate("101", "Signal", ("Artist",), "Release", duration_ms=180_400)
_LIVE = Candidate(
    "102", "Signal", ("Artist",), "Live at Hall", version="Live at Hall", duration_ms=180_000,
)


def test_preview_preserves_positions_and_uses_only_catalogue_identity(library: Path):
    calls = []
    before = library.read_bytes()

    def lookup(title: str, artist: str) -> tuple[Candidate, ...]:
        calls.append((title, artist))
        if "Live" in title:
            return (_STUDIO, _LIVE)
        return (_LIVE, replace(_STUDIO, id="999", artists=("Cover Artist",)), _STUDIO)

    rows = preview_matches(library, ["2", "1", "2", "stale-track-id", None, "7"], lookup)
    assert calls == [("Signal (Live at Hall)", "Artist"), ("Signal", "Artist")]
    assert [row.position for row in rows] == [1, 2, 3, 4, 5, 6]
    assert [row.match.id for row in rows if row.match] == ["102", "101", "102"]
    assert [row.status for row in rows] == ["matched"] * 3 + ["missing"] * 3
    assert library.read_bytes() == before


def test_same_isrc_alternates_are_corroborated_individually(library: Path):
    remaster = replace(
        _STUDIO, id="103", album="Release (2024 Remaster)", version="2024 Remaster",
        isrc="USAAA2300001",
    )
    studio = replace(_STUDIO, isrc=remaster.isrc)
    rows = preview_matches(library, ["1"], lambda *_: (remaster, studio))
    assert rows[0].match == preview_matches(library, ["1"], lambda *_: (studio,))[0].match
    assert rows[0].match and rows[0].match.id == studio.id


@pytest.mark.parametrize(
    "candidate",
    [
        _LIVE,
        replace(_STUDIO, title="Signal - Northeast Remix"),
        replace(_STUDIO, version="Radio Edit"),
        replace(_STUDIO, version="Rerecorded"),
        replace(_STUDIO, version="Instrumental"),
        replace(_STUDIO, album="A Different Release (Live)"),
        replace(_STUDIO, album="Release: The Remixes"),
        replace(_STUDIO, duration_ms=165_000),
        replace(_STUDIO, album="A Different Release", duration_ms=185_000),
    ],
)
def test_alternate_versions_or_conflicting_evidence_are_ambiguous(
    library: Path, candidate: Candidate,
):
    row = preview_matches(library, ["1"], lambda *_: (candidate,))[0]
    assert row.status == "ambiguous"
    assert row.match is None
    assert [alternative.id for alternative in row.candidates] == [candidate.id]


def test_repeat_listings_of_one_recording_resolve_to_the_closest(library: Path):
    def chosen(*replies: Candidate) -> str | None:
        row = preview_matches(library, ["1"], lambda *_: replies)[0]
        return row.match.id if row.match else None

    assert chosen(_STUDIO, replace(_STUDIO, id="189")) == "101"
    compilation = replace(_STUDIO, id="190", album="Best Of")
    assert chosen(compilation, _STUDIO) == "101"
    # Unlabelled takes can share an album, so the runtime decides between them.
    assert chosen(replace(_STUDIO, id="191", duration_ms=174_000), _STUDIO) == "101"
    # A clean edit carries the same title and runtime as the original.
    assert chosen(_STUDIO, replace(_STUDIO, id="192", explicit=True)) == "192"


def test_conflicting_documents_for_same_remote_id_are_ambiguous(library: Path):
    row = preview_matches(
        library, ["1"], lambda *_: (_STUDIO, replace(_STUDIO, version="Remaster")),
    )[0]
    assert row.status == "ambiguous" and row.match is None
    assert row.candidates == ()


def test_same_primary_artist_does_not_corroborate_guest_credits(library: Path):
    with_guest = replace(_STUDIO, id="444", artists=("Artist", "Guest"))
    row = preview_matches(library, ["3"], lambda *_: (_STUDIO, with_guest))[0]
    assert row.match and row.match.id == "444"
    assert row.match.artist == "Artist, Guest"
    # A leader-only credit needs the release as well as the runtime.
    leader_only = preview_matches(library, ["3"], lambda *_: (_STUDIO,))[0]
    assert leader_only.status == "matched" and "Alternate artist credit" in leader_only.reason
    elsewhere = replace(_STUDIO, album="Another Release")
    unsupported = preview_matches(library, ["3"], lambda *_: (elsewhere,))[0]
    assert unsupported.status == "ambiguous" and unsupported.match is None
    assert [candidate.id for candidate in unsupported.candidates] == ["101"]


@pytest.mark.parametrize(("key", "candidate"), [
    ("8", Candidate("1", "mantra is repeated", ("SPIRIT OF THE BEEHIVE",), "Hypnic Jerks", duration_ms=200_000)),
    ("9", Candidate("2", "Slamming On The Brakes", ("Spencer Radcliffe",), "Enjoy The Great Outdoors",
                    duration_ms=202_000)),
])
def test_credit_variants_match_the_same_release_and_never_a_live_version(library: Path, key: str, candidate: Candidate):
    row = preview_matches(library, [key], lambda *_: (candidate,))[0]
    assert row.status == "matched" and row.match and row.match.id == candidate.id
    live = replace(candidate, version="Live")
    assert preview_matches(library, [key], lambda *_: (live,))[0].status == "ambiguous"


@pytest.mark.parametrize("credits", [
    ("Eraldo Bernocchi, Harold Budd, Robin Guthrie",),
    ("Eraldo Bernocchi", "Harold Budd", "Robin Guthrie"),
])
def test_three_artist_credits_can_mix_commas_and_conjunctions(library: Path, credits: tuple[str, ...]):
    candidate = Candidate("10708638", "Winter Garden", credits, "Winter Garden", duration_ms=285_000)
    row = preview_matches(library, ["10"], lambda *_: (candidate,))[0]
    assert row.status == "matched" and row.match and row.match.id == "10708638"
    different_credits = replace(candidate, artists=("Eraldo Bernocchi, Harold Budd, Another Artist",))
    assert preview_matches(library, ["10"], lambda *_: (different_credits,))[0].status == "ambiguous"
    different_release = replace(candidate, album="Winter Garden (Live)")
    assert preview_matches(library, ["10"], lambda *_: (different_release,))[0].status == "ambiguous"


def test_one_available_corroborator_can_be_used_when_the_other_is_missing(library: Path):
    def lookup(title: str, _artist: str) -> tuple[Candidate, ...]:
        if title == "Find Me":
            return (Candidate("201", "Find Me", ("Artist",), "Release", duration_ms=201_000),)
        return (replace(_STUDIO, duration_ms=None),)

    rows = preview_matches(library, ["5", "6"], lookup)
    assert [row.status for row in rows] == ["matched", "matched"]


def test_missing_album_relies_on_runtime_unless_the_other_release_is_live(library: Path):
    with_unknown_album = replace(_STUDIO, album="", duration_ms=180_000)
    assert preview_matches(library, ["4"], lambda *_: (with_unknown_album,))[0].status == "matched"
    live_album = replace(with_unknown_album, albums=("Live at Hall",))
    row = preview_matches(library, ["5"], lambda *_: (replace(live_album, title="Find Me", duration_ms=203_000),))[0]
    assert row.status == "ambiguous" and row.match is None


def test_any_listed_release_can_corroborate(library: Path):
    conflicting = replace(_STUDIO, album="", albums=("Release (Live)", "Release: The Remixes"))
    row = preview_matches(library, ["1"], lambda *_: (conflicting,))[0]
    assert row.status == "ambiguous" and row.match is None
    assert "Release (Live)" in row.candidates[0].album

    supported = replace(conflicting, albums=("Release (Live)", "Release"))
    row = preview_matches(library, ["1"], lambda *_: (supported,))[0]
    assert row.status == "matched" and row.match is not None


_FIGURE_8 = Candidate("2528089", "Easy Way Out", ("Elliott Smith",), "Figure 8", duration_ms=164_000)


@pytest.mark.parametrize(("key", "candidate"), [
    ("11", _FIGURE_8),
    ("12", Candidate("36694941", "Suicide Policeman", ("Yuck",), "Yuck (Deluxe)", duration_ms=195_000)),
    ("13", Candidate("73747770", "Backyard", ("Frankie Broyles",), "Slow Return", duration_ms=215_000)),
])
def test_single_candidate_can_match_across_album_packaging(library: Path, key: str, candidate: Candidate):
    row = preview_matches(library, [key], lambda *_: (candidate,))[0]
    assert row.status == "matched" and row.match and row.match.id == candidate.id


def test_packaging_fallback_leaves_conflicting_recordings_for_review(library: Path):
    for candidates in (
        (replace(_FIGURE_8, album="Figure 8 (Live)"),),
        (replace(_FIGURE_8, version="Live"),),
        (replace(_FIGURE_8, duration_ms=175_000),),
        (_FIGURE_8, replace(_FIGURE_8, version="Remastered")),
    ):
        row = preview_matches(library, ["11"], lambda *_: candidates)[0]
        assert row.status == "ambiguous" and row.match is None


def test_clean_miss_remains_distinct_from_cached_lookup_failure(library: Path):
    calls = []

    def lookup(title: str, artist: str) -> tuple[Candidate, ...]:
        calls.append((title, artist))
        if "Live" in title:
            raise CatalogueUnavailable
        return ()

    rows = preview_matches(library, ["2", "1", "2"], lookup)
    assert len(calls) == 2
    assert [row.status for row in rows] == ["unavailable", "missing", "unavailable"]


def test_absent_database_is_unavailable_without_creating_it(tmp_path: Path):
    path = tmp_path / "absent.db"

    def lookup(*_args: str) -> tuple[Candidate, ...]:
        raise AssertionError("No catalogue lookups are expected without local metadata")

    rows = preview_matches(path, ["1"], lookup)
    assert rows[0].status == "unavailable"
    assert not path.exists()


_BLUE_NOTE_75 = "Blue Note 75 (75th Anniversary MQS Collection)"
_MILES = ("Miles Davis", "John Coltrane", "Cannonball Adderley", "Red Garland", "Paul Chambers", "Philly Joe Jones")
_MILES_TITLE = (
    "Two Bass Hit (feat. John Coltrane, Cannonball Adderley, Red Garland, Paul Chambers & Philly Joe Jones)"
)


def _jazz(title: str, artist: str, album: str, duration_ms: int, *replies: Candidate):
    local = _LocalTrack(title, artist, album, duration_ms)
    return _match(1, "jazz", local, replies)


def _hit(identifier: str, title: str, artists: str | tuple[str, ...], album: str, seconds: int, version: str = "", **extra):
    credits = (artists,) if isinstance(artists, str) else artists
    return Candidate(identifier, title, credits, album, version, seconds * 1000, albums=(album,), **extra)


# Local tags from a real export, each with the replies TIDAL gave for it.
@pytest.mark.parametrize(("local", "replies", "expected"), [
    pytest.param(
        ("Moon River", "Vince Guaraldi Trio", "Jazz Impressions Of Black Orpheus (2002 AP Hybrid SACD)", 320_973),
        (_hit("259849931", "Moon River", "Vince Guaraldi", "Jazz Impressions Of Black Orpheus (Deluxe Expanded Edition)", 319),
         _hit("4508113", "Moon River", "Vince Guaraldi",
              "Jazz Impressions Of Black Orpheus [Original Jazz Classics Remasters] (OJC Remaster)", 321, "Album Version")),
        "4508113", id="ensemble-suffix-and-sacd-label"),
    pytest.param(
        ("Dedication", "Andrew Hill", _BLUE_NOTE_75, 400_927),
        (_hit("1381786", "Dedication", "Andrew Hill", "Point Of Departure (The Rudy Van Gelder Edition)", 405,
              "Rudy Van Gelder Edition/1999 Remaster"),
         _hit("77634799", "Dedication", "Andrew Hill", "Point Of Departure", 401),
         _hit("79149095", "Dedication", "Andrew Hill", "Point Of Departure", 401),
         _hit("1381789", "Dedication (Alternate Take)", "Andrew Hill", "Point Of Departure (The Rudy Van Gelder Edition)", 423,
              "Alternate Take/Rudy Van Gelder Edition/1999 Remaster")),
        "77634799", id="box-set-with-repeat-listings"),
    pytest.param(
        ("Blues on the Corner", "McCoy Tyner", _BLUE_NOTE_75, 363_169),
        (_hit("1294848", "Blues On The Corner", "McCoy Tyner", "Supertrios", 391),
         _hit("1381511", "Blues On The Corner", "McCoy Tyner", "The Real McCoy (Remastered / Rudy Van Gelder Edition)", 360)),
        "1381511", id="box-set-beside-a-later-recording"),
    pytest.param(
        ("Flight to Denmark", "Duke Jordan Trio", "Flight to Denmark", 348_646),
        (_hit("56221377", "Flight to Denmark", "Duke Jordan", "Flight to Denmark", 348),),
        "56221377", id="leader-without-trio"),
    pytest.param(
        ("Birds' Eye", "Sonny Stitt", "Sonny Stitt with the New Yorkers (HD Remastered)", 253_204),
        (_hit("329974113", "Birds\u2019 Eye (2016 Remaster)", "Sonny Stitt", "Sonny Stitt with The New Yorkers", 258),),
        "329974113", id="remaster-of-the-same-album"),
    pytest.param(
        ("Who Cares? (Bonus Track)", "Ahmad Jamal", "Happy Moods (Bonus Track Version)", 193_106),
        (_hit("93708314", "Who Cares?", "Ahmad Jamal Quintet", "The Complete Ahmad Jamal Trio Argo Sessions 1956-62", 193),),
        "93708314", id="bonus-track-label"),
    pytest.param(
        ("Two Bass Hit (alternate take)", "Miles Davis", "Milestones", 272_879),
        (_hit("1318707", "Two Bass Hit", "Miles Davis", "The Complete Miles Davis Featuring John Coltrane", 198, "alternate take"),
         _hit("1741466", _MILES_TITLE, _MILES, "Milestones", 311),
         _hit("1741469", _MILES_TITLE, _MILES, "Milestones", 270, "Alternate Take")),
        "1741469", id="whole-band-credit-on-the-alternate-take"),
    pytest.param(
        ("Sam Sack", "Milt Jackson And Wes Montgomery", "Bags Meets Wes!", 366_840),
        (_hit("1629961", "Sam Sack", ("Milt Jackson", "Wes Montgomery"), "Bags Meets Wes [Keepnews Collection]", 367),),
        "1629961", id="album-punctuation-and-series-label"),
    pytest.param(
        ("Satin Doll", "Red Garland", "Red Garland Trio at the Prelude CD1", 564_613),
        (_hit("359759732", "Satin Doll", "Red Garland", "Rediscovered Masters, Vol. 2", 589),
         _hit("3909132", "Satin Doll", "Red Garland", "At The Prelude", 564,
              "Previously Unissued / Live At The Prelude, New York, NY / October 2, 1959"),
         _hit("3909144", "Satin Doll", "Red Garland", "At The Prelude", 376, "Live")),
        "3909132", id="live-label-missing-from-local-tags"),
    pytest.param(
        ("I Love You", "Duke Pearson", "Tender Feelin's [RVG Japan 1999]", 274_000),
        (_hit("87759914", "I Love You", "Duke Pearson", "Tender Feelin's", 274),),
        "87759914", id="reissue-label"),
    pytest.param(
        ("Blue Friday", "Kenny Dorham, Tommy Flanagan, Paul Chambers, Art Taylor", "Quiet Kenny", 526_946),
        (_hit("3969114", "Blue Friday", "Kenny Dorham", "Quiet Kenny", 524, "Rudy Van Gelder Remaster"),),
        "3969114", id="whole-band-in-local-tags"),
    pytest.param(
        ("Stella By Starlight", "Ryo Fukui", "A Letter From Slowboat", 226_172),
        (_hit("159659502", "Stella by Starlight", ("Ryo Fukui", "\u798f\u5c45\u826f"), "A Letter from Slowboat", 225),
         _hit("458394434", "Stella by Starlight", "Ryo Fukui", "Ryo Fukui Trio at the Slowboat 2004", 1023)),
        "159659502", id="same-artist-in-two-scripts"),
    pytest.param(
        ("Alice In Wonderland (Take 2 / Live At The Village Vanguard / 1961)", "Bill Evans Trio",
         "Sunday At The Village Vanguard", 517_900),
        (_hit("a1", "Alice In Wonderland", "Bill Evans Trio", "Sunday At The Village Vanguard [Keepnews Collection]", 516,
              "Take 1 / Live At The Village Vanguard, NYC; 6/25/1961"),
         _hit("a2", "Alice In Wonderland", "Bill Evans Trio", "Sunday At The Village Vanguard [Keepnews Collection]", 515,
              "Take 2 / Live At The Village Vanguard, NYC; 6/25/1961")),
        "a2", id="numbered-live-take"),
    pytest.param(
        ("I'm Getting Sentimental Over You", "Bill Evans & Jim Hall", "Undercurrent", 257_200),
        (_hit("153025", "I'm Gettin' Sentimental Over You", ("Bill Evans", "Jim Hall"), "Undercurrent", 257),),
        "153025", id="dropped-g"),
    pytest.param(
        ("Samba de Uma Nota S\u00f3", "Stan Getz & Charlie Byrd", "Jazz Samba", 373_200),
        (_hit("s1", "Samba De Uma Nota So", ("Stan Getz", "Charlie Byrd"), "Jazz Samba", 373),),
        "s1", id="accent-in-title"),
])
def test_jazz_credits_and_reissues_match_the_same_recording(local, replies, expected):
    row = _jazz(*local, *replies)
    assert row.status == "matched", row.reason
    assert row.match and row.match.id == expected


@pytest.mark.parametrize(("local", "reply"), [
    pytest.param(("Lazy Bird", "John Coltrane", "Blue Train", 428_800),
                 _hit("x", "Lazy Bird", "John Coltrane", "Blue Train (Expanded Edition)", 428,
                      "Alternate Take / Remastered 2003/Rudy Van Gelder Edition"), id="alternate-take"),
    pytest.param(("Linus and Lucy", "Vince Guaraldi Trio", "A Charlie Brown Christmas", 185_500),
                 _hit("x", "Linus And Lucy", "Vince Guaraldi", "A Charlie Brown Christmas", 185, "2022 Mix"), id="new-mix"),
    pytest.param(("Scentless Apprentice (Live In Seattle, January 7, 1994)", "Nirvana", "In Utero", 253_600),
                 _hit("x", "Scentless Apprentice (Live In Seattle, December 13, 1993)", "Nirvana", "In Utero", 253),
                 id="another-night"),
    pytest.param(("You Are Too Beautiful", "John Coltrane", "Ballads", 336_300),
                 _hit("x", "You Are Too Beautiful", ("John Coltrane", "Johnny Hartman"), "Another Album", 336),
                 id="shorter-credit-on-another-album"),
])
def test_a_different_performance_is_left_for_review(local, reply):
    row = _jazz(*local, reply)
    assert row.status == "ambiguous" and row.match is None
    assert [candidate.id for candidate in row.candidates] == ["x"]


@pytest.mark.parametrize("title", [
    "Signal feat. Guest (Live)", "Signal featuring Guest - Live", "Signal feat. Guest & Other [Live] (2019 Remaster)",
    "Signal (Live) feat. Guest", "Signal (feat. Guest) (Live)",
])
def test_a_live_label_beside_a_guest_credit_is_kept(title):
    studio, live = ("Signal", "Artist", "Release", 200_000), ("Signal (Live)", "Artist", "Release", 200_000)
    reply = _hit("x", title, "Artist", "Release", 200)
    assert _jazz(*studio, reply).status == "ambiguous"
    assert _jazz(*live, reply).status == "matched"


@pytest.mark.parametrize("title", [
    "Signal feat. Guest", "Signal featuring Guest & Other", "Signal feat. Guest (Remastered 2019)",
    "Signal - Remastered feat. Guest", "Signal feat. Guest (of The Others)", "Signal (feat. Take 6)",
])
def test_a_guest_credit_alone_does_not_change_the_version(title):
    assert _jazz("Signal", "Artist", "Release", 200_000, _hit("x", title, "Artist", "Release", 200)).status == "matched"


@pytest.mark.parametrize(("title", "album", "reply"), [
    pytest.param("Signal", "Live at Hall A", ("Signal", "Live at Hall B"), id="two-venues"),
    pytest.param("Signal", "Live at Hall A", ("Signal", "Signal: The Acoustic Versions"), id="live-and-acoustic"),
    pytest.param("Signal (Live)", "Live at Hall A", ("Signal (Live)", "Live at Hall B"), id="two-venues-labelled-live"),
    pytest.param("Signal", "Release (Live at Hall A) [Deluxe]", ("Signal", "Release (Live at Hall B)"),
                 id="two-venues-in-album-labels"),
])
def test_different_performance_albums_are_not_matched_on_runtime_alone(title, album, reply):
    row = _jazz(title, "Artist", album, 200_000, _hit("x", reply[0], "Artist", reply[1], 200))
    assert row.status == "ambiguous" and [candidate.id for candidate in row.candidates] == ["x"]


@pytest.mark.parametrize(("title", "album", "reply"), [
    pytest.param("Signal", "Live at Hall A", ("Signal", "Live at Hall A (Deluxe Edition)"), id="same-album"),
    pytest.param("Swamp (Live)", "Stop Making Sense (Deluxe Edition) (Live)",
                 ("Swamp (Live)", "Stop Making Sense (Live) [Deluxe Edition]"), id="album-labels-in-another-order"),
    pytest.param("Signal", "Live at Hall A", ("Signal (Live)", "Live at Hall A"), id="label-on-one-side"),
    pytest.param("Signal (Live)", "Live at Hall A", ("Signal (Live)", "Best Of"), id="compilation"),
    pytest.param("Signal (Live at Hall A)", "Live Tracks: In Concert", ("Signal (Live at Hall A)", "Live Box"),
                 id="both-titles-name-the-venue"),
    pytest.param("Signal (Northeast Remix)", "Signal Remixes", ("Signal (Northeast Remix)", "All The Remixes"),
                 id="both-titles-name-the-remix"),
])
def test_the_same_performance_still_matches_across_its_releases(title, album, reply):
    row = _jazz(title, "Artist", album, 200_000, _hit("x", reply[0], "Artist", reply[1], 200))
    assert row.status == "matched", row.reason


def test_the_closest_runtime_wins_among_listings_of_one_release():
    def chosen(*replies):
        row = _jazz("Signal", "Artist", "Release", 200_000, *replies)
        return row.match and row.match.id

    exact = _hit("exact", "Signal", "Artist", "Release", 200)
    near = _hit("near", "Signal", "Artist", "Release", 201)
    assert chosen(near, exact) == "exact"
    assert chosen(replace(near, explicit=True), exact) == "exact"
    assert chosen(near, replace(exact, artists=("Artist", "Guest"))) == "exact"
    assert chosen(replace(exact, id="unknown", duration_ms=None), near) == "near"


def test_misspelled_credits_are_offered_for_review_when_nothing_else_fits():
    right = _hit("99351705", "The Sleeper", "Cannonball Adderley", "Cannonball Adderley Quintet In Chicago", 432)
    cover = _hit("c", "The Sleeper", "Somebody Else", "Covers", 435)
    tags = ("The Sleeper", "John Coltrane & Cannonball Adderly", "Quintet In Chicago & Mating Call (2014 RM)", 435_106)
    row = _jazz(*tags, cover, right)
    assert row.status == "ambiguous" and row.match is None
    assert [candidate.id for candidate in row.candidates] == ["99351705"]
    assert "different artist credit" in row.reason
    assert _jazz(*tags, cover).status == "missing"


def test_review_candidates_start_with_the_closest_runtime():
    far = _hit("far", "Solar", "Bill Evans Trio", "Other", 400, "Live")
    near = _hit("near", "Solar", "Bill Evans Trio", "Other", 538, "Live")
    row = _jazz("Solar", "Bill Evans Trio", "Explorations", 539_200, far, near)
    assert [candidate.id for candidate in row.candidates] == ["near", "far"]


def test_a_plainer_search_runs_only_when_the_first_one_does_not_match(library: Path):
    calls = []
    live = replace(_STUDIO, id="7", version="Live", album="Live at Hall")

    def lookup(title: str, artist: str) -> tuple[Candidate, ...]:
        calls.append((title, artist))
        if title == "Signal (Live at Hall)":
            return (_STUDIO,)
        return (live,) if title == "signal" else (_STUDIO,)

    rows = preview_matches(library, ["2", "2", "1"], lookup)
    assert calls == [("Signal (Live at Hall)", "Artist"), ("signal", "artist"), ("Signal", "Artist")]
    assert [row.match.id for row in rows if row.match] == ["7", "7", "101"]


def test_a_failed_second_search_keeps_the_first_result(library: Path):
    def lookup(title: str, _artist: str) -> tuple[Candidate, ...]:
        if title == "signal":
            raise CatalogueUnavailable
        return (_STUDIO,)

    row = preview_matches(library, ["2"], lookup)[0]
    assert row.status == "ambiguous" and [candidate.id for candidate in row.candidates] == ["101"]
