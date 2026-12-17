# Codex Project Instructions

These instructions apply to Codex work in this repository. `CLAUDE.md` is the full project guide;
read it first. This file repeats the rules that protect data and shared state, because the safety
hooks configured in `.claude/` run only for Claude Code. Nothing enforces them for you: follow them
yourself.

## Review Stance

@codex review for security regressions, authz/authn, and error-handling edge cases. Be thorough and list all findings you can.

@codex review focusing on: correctness, test gaps, and backward compatibility. If something is ambiguous, ask me questions in-thread.

@codex review for performance concerns (hot paths, allocations) and concurrency/thread-safety.

## Project Context

- Use `README.md` for the listener-facing feature catalog.
- `docs/TECHNICAL_PLAYLIST_GENERATION_FLOW.md` is the implementation walkthrough; `docs/PLAYLIST_ORDERING_TUNING.md` is the knob reference; `docs/BEAM_CONTRACT.md` states the beam invariants.
- For AI genre enrichment work, read `docs/AI_GENRE_ENRICHMENT.md` before planning or editing code, and `.claude/skills/genre-data-authority/SKILL.md` for which table holds the published genres. The original design is archived in `docs/archive/genre_adjudication/`.
- Use `audit/07-roadmap.md` for active roadmap and audit references; do not re-derive already-cited findings.
- Python 3.11+ is required. Install with `pip install -e .[web]` for users and `pip install -e .[web,dev]` for contributors.
- The GUI is a browser app (React + TypeScript + Vite over FastAPI), launched with `python tools/serve_web.py` (default port 8770). The PySide6 desktop GUI was removed; references to PySide6/PyQt are stale.

## Data Safety (hooks do not protect you here)

- **`data/metadata.db` is irreplaceable; treat it like production.** A full re-analysis takes days. Never write to, migrate, or alter it without explicit user instruction followed by a second confirmation. Back it up atomically before any approved write: `python tools/copy_db_safe.py <dest>` or `src.db_backup.backup_database` (online-backup snapshot plus `integrity_check`). Never `cp` / `Copy-Item` an open database: a torn WAL copy silently corrupts an index, and an earlier incident propagated a desynced index into every backup. Diagnosis queries open the database read-only. When in doubt, stop and ask.
- **Music library files are permanently read-only.** Audio files on disk are never written, moved, renamed, or deleted. Read access only, no exceptions.
- **The MERT archive is irreplaceable.** `data/archive/mert_2026/` (`mert_shards/`, `mert_sidecar.npz` with its `.bak.*` files, `mert_transform_calibration.npz`) is retired rollback data, about 55 hours of CPU to regenerate. Never delete, move, or overwrite anything in it.
- **The MuQ sidecar is expensive to regenerate.** `data/artifacts/beat3tower_32k/muq_sidecar.npz` and the intro/outro companion `data_matrices_step1_muq_endpoints_10s.npz` take many CPU hours to rebuild. Never delete or overwrite them by hand. The analyze stages (`src/analyze/muq_runner.py`, `src/analyze/muq_endpoint_scan.py`) write them atomically and back up first; let those stages do the writing.
- **`config.yaml` is gitignored and holds credentials.** Never print, quote, commit, or force-add it. Copy keys from `config.example.yaml` by hand. A long-lived `config.yaml` does not receive updates; remove retired keys rather than silencing the startup warning that names them.
- Do not touch the owner's running server (port 8770) while testing: use another port.

## Git In The Shared Checkout

The canonical checkout (this directory) is shared by several sessions at once. Stage and commit explicit paths only.

- Never `git add -A`, `git add -u`, or `git add .`, and never a bare `git commit`: both sweep other sessions' in-flight work out of the shared index.
- Use `git add <paths>`, then `git commit --only -m "msg" -- <paths>`, and check `git diff --cached --name-only` first. `-m` and the message must come before `--`; everything after `--` is a pathspec.
- For a multi-line message, or one containing backticks or `$`, pass it with a single-quoted heredoc (`git commit --only -F - -- <paths> <<'EOF'`). Inside a double-quoted string the shell command-substitutes backticks and drops the text silently.
- Treat unexpected modified files, or commits that appear under you, as another session's work: leave them out, leave them alone, and derive your groupings from the live diff.
- Do not stash, reset, restore, clean, or check out over a dirty shared tree. Ask before destroying state you did not create.
- Satellite clones (`C:\Users\Dylan\Desktop\PG3_SAT1`, `PG3_SAT2`) are private working trees for feature branches off `origin/master`. Run `git fetch origin` first. Data-writing pipeline stages (`analyze_library.py`, folds, MuQ extraction) run in the canonical checkout only. If a satellite behaves oddly, run `python tools/doctor.py` there first.
- Pushing to origin is a deliberate act: ask first.

## Current Methods

- The only sonic space is **MuQ** (`X_sonic_muq`, 512-dim, `sonic_variant_override: muq`). The rhythm/timbre/harmony towers and MERT were removed; do not reintroduce tower weights, PCA decompositions, or MERT code paths. Pace (tempo and rhythmic density) is a separate axis that reads BPM and onset-rate features from the database, independent of the embedding.
- **Pier-bridge with beam search** is the playlist topology: seeds are piers, a beam fills each segment between them.
- The transition score blends two terms: 20% outro-to-intro cosine on its own sigmoid and 80% whole-track cosine. Seed ordering and tag-anchor placement use whole-track similarity only, because piers are never adjacent in the playlist. Knob reference: `docs/PLAYLIST_ORDERING_TUNING.md` Knob 3b.
- **Taxonomy-graph genre steering** routes the per-segment genre arc through the taxonomy graph. The older `dj_bridging` vector mode (IDF, coverage bonus) is off and superseded; it survives only as an opt-in code path.
- The genre authority is `release_effective_genres`, read through `src/genre/authority.py`. The `track_genres`, `album_genres`, `artist_genres` and `track_effective_genres` tables are raw pipeline inputs; do not read them as "the genre for a track".
- Four independent axes: `cohesion_mode` (beam tightness: strict, narrow, dynamic, discover), `genre_mode` (strict, narrow, dynamic, discover, off), `sonic_mode` (strict, narrow, dynamic, discover, off), `pace_mode` (strict, narrow, dynamic, off). Per-mode pier-bridge knobs are keyed by `cohesion_mode`.
- Recency filtering lives in candidate-pool construction, never after ordering.
- The app is local-first: Last.fm, MusicBrainz, Discogs, Plex and similar services enrich offline and export at the end; they never gate runtime generation.

## Product Principles

- Playlists should feel intentional and curated, not random, and have an arc across energy, mood, texture, era, or density.
- The listener's own library, seeds, and history are the source of truth. Discovery should surprise without disorienting.
- The worst transition matters; optimize for no broken moments, not for good averages.
- Preserve multi-genre signatures; do not collapse them into one broad label. Weight rare taste signals above generic labels.
- Computed artist identity (ensemble suffixes, collaborations, "The" prefixes, manual aliases) drives diversity, dedupe, and seed-artist exclusion. Enforce diversity as a hard constraint.

## Engineering Discipline

- **Activate fixes; never default to legacy.** A fix that is validated becomes the live default. Keep it configurable in `config.yaml` for tuning and rollback, but do not default to the old path. Do not merge an inactive fix: if it cannot be activated and validated yet, hold the branch. Delete the legacy path once the fix is the default. Do not write "opt-in and backward-compatible by default"; this is a single-user app and that policy only leaves fixes switched off.
- **A configured knob that cannot act is a startup error, not a silent no-op.** When adding a gate or knob, make the missing-data path warn loudly or raise.
- Every fallback that loses something is visible: a WARNING in the log and, where the result reaches the GUI, a message to the listener.
- Prefer continuous gradients over hard cliffs. Diagnostic logging is part of the feature: a scoring component that cannot be measured does not ship. Every generation reports transition stats (min, mean, p10, p90), the weakest edges, and the distinct-artist count.
- Prefer tunable config over hardcoded behavior; document new knobs and a tuning recipe. Pre-compute heavy work; N+1 SQL and repeated artifact decodes are bugs. Edge cases get graceful fallbacks and actionable errors.
- Do not relax lint or type gates by broadening ignores without flagging it. `[[tool.mypy.overrides]]` is for clean modules that stay clean.

## Testing

- `pytest` markers: `smoke`, `integration`, `golden`, `slow`. Use `-m "not slow"` for fast feedback.
- Never pipe pytest through `tail` or `head`, and always bound the run with a timeout. Run `python -m pytest -q -m "not slow"` directly.
- Do not claim that failures are isolated to one area until the full suite has run, and quote the real pass and fail counts you saw.
- Generation tests mirror production: multi-pier seeds through `tests/support/gui_fidelity.py`, never hand-built overrides or single-seed topology.
- GUI test results are useful but not sufficient evidence by themselves; exercise important GUI behavior directly. Check process state first: a stale `serve_web.py`, an unbuilt `web/dist`, or a cached artifact explains most "the fix did not work" reports.
- To explain why a playlist came out the way it did, read the per-generation log in `logs/playlists/`, not summary metrics.

## Local Command Discipline

- On this Windows workspace, do not probe multiple Python launch variants. `python` is not on PATH in the Codex shell.
- When PowerShell process creation fails, use `cmd.exe` directly instead of retrying PowerShell variants.
- Use `py` for Python commands, and if sandbox execution returns `Access is denied`, request escalation once with a clear reason instead of trying alternate launchers.
- For AI genre enrichment commands, use explicit database paths:
  `--metadata-db C:\Users\Dylan\Desktop\PLAYLIST_GENERATOR_V3\data\metadata.db --sidecar-db C:\Users\Dylan\Desktop\PLAYLIST_GENERATOR_V3\data\ai_genre_enrichment.db`
- When giving the user commands, make them copy-pasteable from the intended checkout. Include the `cd` command when location matters.

## Hotspots

Read these carefully before editing; prefer extracting helpers over adding to the monoliths:

- `src/playlist/pier_bridge_builder.py` - pier-bridge entry point; the stages it calls live in `src/playlist/pier_bridge/`.
- `src/playlist_generator.py` - top-level orchestration.
- `src/playlist/pipeline/` - the DS pipeline package (`core.py` is the entry).
- `src/playlist_gui/worker.py` - NDJSON worker spawned by the web app.
