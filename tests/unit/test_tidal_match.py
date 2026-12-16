from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from src.playlist_web.tidal_match import Candidate, CatalogueUnavailable, preview_matches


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
        replace(_STUDIO, title="Signal (2011 Remastered)"),
        replace(_STUDIO, album="A Different Release"),
        replace(_STUDIO, duration_ms=165_000),
    ],
)
def test_alternate_versions_or_conflicting_evidence_are_ambiguous(
    library: Path, candidate: Candidate,
):
    row = preview_matches(library, ["1"], lambda *_: (candidate,))[0]
    assert row.status == "ambiguous"
    assert row.match is None
    assert [alternative.id for alternative in row.candidates] == [candidate.id]


def test_multiple_indistinguishable_releases_are_ambiguous(library: Path):
    duplicate = replace(_STUDIO, id="189")
    row = preview_matches(library, ["1"], lambda *_: (_STUDIO, duplicate))[0]
    assert row.status == "ambiguous" and row.match is None
    assert [candidate.id for candidate in row.candidates] == ["101", "189"]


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
    different_credits = preview_matches(library, ["3"], lambda *_: (_STUDIO,))[0]
    assert different_credits.status == "ambiguous" and different_credits.match is None
    assert [candidate.id for candidate in different_credits.candidates] == ["101"]


@pytest.mark.parametrize(("key", "candidate"), [
    ("8", Candidate("1", "mantra is repeated", ("SPIRIT OF THE BEEHIVE",), "Hypnic Jerks", duration_ms=200_000)),
    ("9", Candidate("2", "Slamming On The Brakes", ("Spencer Radcliffe",), "Enjoy The Great Outdoors",
                    duration_ms=202_000)),
])
def test_confirmed_credit_variants_require_the_title_release_and_runtime(library: Path, key: str, candidate: Candidate):
    row = preview_matches(library, [key], lambda *_: (candidate,))[0]
    assert row.status == "matched" and row.match and row.match.id == candidate.id
    assert "Alternate artist credit" in row.reason
    for wrong in [replace(candidate, album="Other Album"), replace(candidate, duration_ms=None)]:
        assert preview_matches(library, [key], lambda *_: (wrong,))[0].status == "missing"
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
    assert preview_matches(library, ["10"], lambda *_: (different_credits,))[0].status == "missing"
    different_release = replace(candidate, album="Winter Garden (Live)")
    assert preview_matches(library, ["10"], lambda *_: (different_release,))[0].status == "ambiguous"


def test_one_available_corroborator_can_be_used_when_the_other_is_missing(library: Path):
    def lookup(title: str, _artist: str) -> tuple[Candidate, ...]:
        if title == "Find Me":
            return (Candidate("201", "Find Me", ("Artist",), "Release", duration_ms=201_000),)
        return (replace(_STUDIO, duration_ms=None),)

    rows = preview_matches(library, ["5", "6"], lookup)
    assert [row.status for row in rows] == ["matched", "matched"]


def test_missing_album_cannot_confirm_a_labelled_release_variant(library: Path):
    with_unknown_album = replace(_STUDIO, album="", duration_ms=181_000)
    row = preview_matches(library, ["4"], lambda *_: (with_unknown_album,))[0]
    assert row.status == "ambiguous" and row.match is None


def test_known_album_editions_do_not_fall_back_to_duration(library: Path):
    conflicting = replace(_STUDIO, album="", albums=("Release (2024 Remaster)", "Another Release"))
    row = preview_matches(library, ["1"], lambda *_: (conflicting,))[0]
    assert row.status == "ambiguous" and row.match is None
    assert "Release (2024 Remaster)" in row.candidates[0].album

    supported = replace(conflicting, albums=("Another Release", "Release"))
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
    assert "album label differs by edition" in row.reason


def test_packaging_fallback_leaves_conflicting_recordings_for_review(library: Path):
    for candidates in (
        (replace(_FIGURE_8, album="Figure 8 (2017 Remaster)"),),
        (replace(_FIGURE_8, version="Live"),),
        (replace(_FIGURE_8, duration_ms=None),),
        (replace(_FIGURE_8, duration_ms=169_000),),
        (_FIGURE_8, replace(_FIGURE_8, id="other")),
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
