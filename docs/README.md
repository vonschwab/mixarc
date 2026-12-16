# Documentation Index

Overview of the Playlist Generator docs. `README.md` (repo root) is the listener-facing feature
catalog; [`ARCHITECTURE.md`](ARCHITECTURE.md) is the orientation map, and
[`TECHNICAL_PLAYLIST_GENERATION_FLOW.md`](TECHNICAL_PLAYLIST_GENERATION_FLOW.md) is the
implementation walkthrough (by file and function name).

---

## Getting started
- **[GOLDEN_COMMANDS.md](GOLDEN_COMMANDS.md)** — command reference (analyze pipeline, generate, serve)
- **[CONFIG.md](CONFIG.md)** — configuration key reference
- **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** — common issues

## Architecture & generation
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — system architecture overview (the orientation layer)
- **[TECHNICAL_PLAYLIST_GENERATION_FLOW.md](TECHNICAL_PLAYLIST_GENERATION_FLOW.md)** — end-to-end, code-level generation walkthrough
- **[DJ_BRIDGE_ARCHITECTURE.md](DJ_BRIDGE_ARCHITECTURE.md)** — pier-bridge / beam-search deep-dive
- **[BEAM_CONTRACT.md](BEAM_CONTRACT.md)** — the beam's invariants, each with the test that enforces it
- **[PLAYLIST_ORDERING_TUNING.md](PLAYLIST_ORDERING_TUNING.md)** — knob-by-knob ordering/tuning guide
- **[WIRING_STATUS.md](WIRING_STATUS.md)** — what is live, off, partial or removed, row by row
- **[MUQ_TRANSITION_HANDOFF_2026-12-15.md](MUQ_TRANSITION_HANDOFF_2026-12-15.md)** — the evidence behind the 20% outro-to-intro transition score
- **[TIME_OPTIMIZATION.md](TIME_OPTIMIZATION.md)** — deferred generation-speed backlog

## Why & current state
- **[DESIGN_RATIONALE.md](DESIGN_RATIONALE.md)** — the "why" canon: what was tried, what won, what was rejected, with evidence

## Sonic
The current sonic space is **MuQ** (contrastive, sole embedding) — see `ARCHITECTURE.md`
§"Sonic feature space" and `DESIGN_RATIONALE.md` §"Sonic embedding". (Historical MERT/tower-era
investigations — neighbour QA, 2DFTM harmony — are retained locally under `docs/archive/`, not shipped.)

## Genre (authority + taxonomy graph + enrichment)
- **[AI_GENRE_ENRICHMENT.md](AI_GENRE_ENRICHMENT.md)** — enrichment usage
- **[LAYERED_GENRE_GRAPH_SPEC.md](LAYERED_GENRE_GRAPH_SPEC.md)** — SP3a layered taxonomy graph spec
- The `genre-data-authority` skill is the map of which layer to read/write (the authority is `release_effective_genres` via `src/genre/authority.py`).

## Export
- **[TIDAL_EXPORT.md](TIDAL_EXPORT.md)** — direct TIDAL export from the browser

## Interface
- **[UI_UX_DISCIPLINE.md](UI_UX_DISCIPLINE.md)** — GUI design rules and the mobile audit

## Release & development
- **[TODO.md](TODO.md)** — live backlog
- **[CLEANUP_LIST.md](CLEANUP_LIST.md)** — parked and superseded items to revive or delete
- **[PLAYLIST_AUDIT_FIXES_2026-10-30.md](PLAYLIST_AUDIT_FIXES_2026-10-30.md)**, **[PLAYLIST_AUDIT_FIXES_2026-11-01.md](PLAYLIST_AUDIT_FIXES_2026-11-01.md)** — fixes that followed two playlist log reviews
- **[../CHANGELOG.md](../CHANGELOG.md)** — release notes (repo root; the authoritative changelog)
- **[LOGGING.md](LOGGING.md)** — logging standards
- Historical design specs, implementation plans, audits, findings, and handoffs are retained
  locally under `docs/archive/` (not shipped in the public repo).

---

## Key concepts

**Generation:** seeds become fixed "piers" (in seeds mode a seed can be pinned First or Last); a
beam search bridges each adjacent pair through the **MuQ** sonic space, scoring each handoff 20% on
outro-to-intro similarity and 80% on whole-track similarity, with anti-sag scoring (anti-center,
mini-piers) and a post-beam weak-edge recovery cascade. Four independent axes — `cohesion_mode` (beam tightness) plus `genre_mode` /
`sonic_mode` / `pace_mode` (pool composition).

**Sonic:** a single learned **MuQ** embedding (`MuQ-MuLan-large`, 512-d, contrastive). There is
no runtime variant choice; MERT and the hand-built towers were removed (archived).

**Pace:** BPM + onset-rate log-distance hard bands plus a soft rhythm penalty (DB features, so
embedding-independent) — not a sonic-embedding axis.

**Genre:** the authority is `release_effective_genres` (metadata.db, written only by the
enrichment publish stage, read via `src/genre/authority.py`), resolved against the layered
taxonomy graph and baked into the artifact (`genre_source: graph`). **Tag-steering** lets a user
softly lean toward genres: the seed artist's own in artist mode, the staged seeds' in seeds mode.

---

**Note:** `docs/archive/` and `docs/run_audits/` are gitignored working areas, not shipped docs.
There is a second, older `docs/CHANGELOG.md` — the repo-root `CHANGELOG.md` above is authoritative.
