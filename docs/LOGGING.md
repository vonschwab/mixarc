# Logging Standards

The logging policy for this codebase: what goes at each level, how loggers are named, how the
CLI controls verbosity, and how secrets stay out of log output. This doc is deliberately
**sonic/genre-independent** — it doesn't change with the embedding or genre-scoring stack. For
the system it's instrumenting, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

All of the machinery below lives in `src/logging_utils.py` — the single module every entrypoint
imports from.

---

## Levels policy

| Level | When to use | Examples |
|-------|-------------|----------|
| `ERROR` | Operation failed, requires attention | DB connection failed, API error after retries |
| `WARNING` | Recoverable issue, degraded operation | Missing optional config, skipped item, paused stage |
| `INFO` | Milestones and summaries only | Stage start/complete, final counts, run recap |
| `DEBUG` | Per-item details, diagnostic data | Per-track processing, per-candidate scoring, per-edge weights |

1. **INFO is for humans scanning logs.** A typical run should produce a manageable number of
   lines, not a stream.
2. **Never log per-item at INFO.** Per-track, per-artist, per-edge, per-album logs belong at
   DEBUG — the real code follows this: MBID/Discogs per-item failures (`scripts/analyze_library.py`)
   log at `logger.debug(...)`, only the stage totals log at `logger.info(...)`.
3. **Summaries replace streams.** Log "Processed 500/500 tracks", not each of the 500.

```python
# BAD - per-item at INFO
for track in tracks:
    logger.info(f"Processing: {track.title}")

# GOOD - detail at DEBUG, summary at INFO
for track in tracks:
    logger.debug(f"Processing: {track.title}")
logger.info(f"Processed {len(tracks)} tracks")
```

---

## Logger naming

Every module gets its own logger via `__name__`, so the hierarchy mirrors the package tree
(`src.playlist.pipeline.core`, `src.playlist.pier_bridge_builder`, `src.playlist_web.app`, ...).
The pier-bridge stage modules are the deliberate exception: they all log through one logger,
`src.playlist.pier_bridge_builder` (defined in `pier_bridge/build_context.py`), so log filters and
saved-log recipes that select on that name keep working.

```python
# CORRECT
logger = logging.getLogger(__name__)

# AVOID - breaks the hierarchy, can't be filtered by package
logger = logging.getLogger("my_custom_name")
```

Standalone scripts are the one deliberate exception — they name the logger after the script so
log lines are legible without a package prefix, e.g. `scripts/scan_library.py` uses
`logging.getLogger('scan_library')` and `scripts/analyze_library.py` re-fetches
`logging.getLogger("analyze_library")` after `configure_logging()` runs.

---

## Message format and run IDs

```
%(asctime)s | %(levelname)-5s | %(name)s | %(message)s
```

is the console default. `configure_logging()` injects a `run_id` (a `RunIdFilter` on the root
logger, defaulting to `-` when none is set) but **console output omits it by default** —
it only appears when the console level is `DEBUG` or `--show-run-id` is passed:

```
10:30:45 | INFO  | src.playlist.pipeline.core | Starting playlist generation
10:30:45 | DEBUG | src.playlist.pipeline.core | run_id=3f2a9c1e | Candidate pool: 812 tracks
```

File output always includes `run_id` **and** `funcName:lineno` — the file format is strictly
more detailed than console, never less:

```
%(asctime)s | %(levelname)-5s | %(name)s | %(funcName)s:%(lineno)d | run_id=%(run_id)s | %(message)s
```

### Message guidelines

1. Start with an action verb — "Processing...", "Found...", "Completed...".
2. Include counts — "Found 150 candidates", not "Found candidates".
3. Include timing for stages — "Completed in 1.2s".
4. No trailing punctuation.
5. Truncate long lists (`truncate_list()` in `logging_utils.py`) — "rock, pop, jazz (+5 more)".
6. For structured data, use `key=value` pairs, pipe-delimited. This is the real convention in
   `scripts/analyze_library.py`, not a hypothetical style:
   ```
   run_id=3f2a9c1e | stage=sonic | decision=ran | reason=fingerprint_changed | processed=142 | elapsed_s=38.40 | throughput=3.7/s | errors=0 | top_error_categories=-
   ```

---

## CLI controls

Every entrypoint calls `add_logging_args(parser)` from `logging_utils.py`, which adds these
flags uniformly:

| Flag | Effect |
|------|--------|
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | Console level (default `INFO`) |
| `--debug` | Shortcut for `--log-level DEBUG`; wins over `--quiet` |
| `--quiet` | Shortcut for `--log-level WARNING` |
| `--log-file PATH` | Also write full-detail logs to this file (`main_app.py` defaults it to `playlist_generator.log` in the working directory) |
| `--show-run-id` | Include `run_id` in console output even below DEBUG |

`resolve_log_level(args)` applies the precedence (`--debug` > `--quiet` > `--log-level`).

> **Not every flag is wired at every entrypoint.** `--verbose` exists on `main_app.py`,
> `scripts/analyze_library.py`, and `scripts/scan_library.py`, but means something different at
> each: on `main_app.py` it's a blanket `log_level = 'DEBUG'`; on the two analyze-side scripts it
> also flips `ProgressLogger` into per-item DEBUG mode (see below). The
> `--progress` / `--no-progress` / `--progress-interval` / `--progress-every` flags exist **only**
> on `scripts/analyze_library.py` and `scripts/scan_library.py` — `main_app.py` has no progress
> flags (a single generation run doesn't have a meaningful progress bar). On
> `main_app.py`, `--show-run-id` is forwarded to `configure_logging()`; the log file always
> includes `run_id` either way.

### Implementation

```python
from src.logging_utils import add_logging_args, resolve_log_level, configure_logging

parser = argparse.ArgumentParser()
add_logging_args(parser)
args = parser.parse_args()

level = resolve_log_level(args)
configure_logging(level=level, log_file=args.log_file)
```

---

## Single setup rule

**Logging is configured exactly once, at the entrypoint.** Library modules only ever call
`logging.getLogger(__name__)` — never `configure_logging()`, never `logging.basicConfig()`.

```python
# main_app.py (entrypoint)
from src.logging_utils import configure_logging
configure_logging(level=log_level, log_file=log_file, show_run_id=args.show_run_id)

# src/playlist/pipeline/core.py (library module)
import logging
logger = logging.getLogger(__name__)  # get a logger, never configure one
```

`configure_logging()` is itself idempotent without `force=True` — a second call is a no-op, so an
accidental double-call from a library module can't silently duplicate handlers (verified by
`tests/unit/test_logging_config_idempotent.py`). A repo-wide test
(`test_no_basicconfig_in_src_scripts`) greps every file under `src/` and `scripts/` for a literal
`basicConfig(` call and fails the suite if one exists — this is enforced, not just convention.

The browser-GUI worker (`src/playlist_gui/worker.py`, a separate subprocess) is the one place
that legitimately reconfigures the root logger itself, via its own `setup_worker_logging()` —
it *is* an entrypoint (its own process), just not one that goes through `configure_logging()`.
See "Browser GUI / worker logging" below.

### What NOT to do

```python
# BAD - module configures its own logging
import logging
logging.basicConfig(level=logging.DEBUG)

# BAD - re-configuring in a __main__ block of a library module
if __name__ == "__main__":
    logging.basicConfig(...)
```

---

## Progress + ETA

`ProgressLogger` (`logging_utils.py`) is the shared mechanism for long-running stages —
currently used by `scripts/analyze_library.py` and `scripts/scan_library.py`, not by
`main_app.py` (a single playlist generation doesn't run long enough to need one).

- Default: periodic **INFO** summaries every `interval_s` (15s) or `every_n` items (500),
  whichever comes first. Each summary includes rate and, when a total is known, percent and ETA.
- `--verbose` switches a stage into `verbose_each=True`: **DEBUG** per item. `_should_emit()`
  (`logging_utils.py`) doesn't reference `verbose_each` at all, and `update()` re-checks it in the
  verbose branch ("Still emit summaries periodically") — so a verbose run gets DEBUG-per-item
  *plus* the same periodic INFO summaries as the default path, plus a final `finish()` summary.
  No dead branch here.
- `finish()` always emits a final summary regardless of interval/count timing — this one path is
  unconditional in both modes.
- `--no-progress` disables the periodic summaries; `WARNING`/`ERROR` still emit.

Real output shapes (from `ProgressLogger._progress_msg` / `.finish()`):

```
INFO  stub_scan: 1,250/3,210 (38.9%) | 82.3 items/s | ETA 25s
INFO  stub_scan complete: 3,210 items | elapsed 1m02s | avg 51.6 items/s
DEBUG stub_scan item 125/3210: Artist - Title (song.flac)
```

---

## Analyze library logging

`scripts/analyze_library.py` (`run_pipeline`) is the most heavily instrumented entrypoint —
every stage's decision is auditable from the log alone. This is the actual, verified format
(pinned down by `tests/unit/test_analyze_library_logging.py`), not an aspirational example:

```
INFO  Analyze run start | run_id=3f2a9c1e | db=data/metadata.db | out_dir=data/artifacts/beat3tower_32k | stages=scan, sonic, artifacts, verify
INFO    config_hash=a91f... | git=d48bae9
INFO    progress=on interval=15.0s every=500 verbose_each=False
INFO    pending_estimates: sonic=142 tracks
INFO  run_id=3f2a9c1e | stage=sonic | decision=ran | reason=fingerprint_changed | pending=142
INFO  run_id=3f2a9c1e | stage=sonic | decision=ran | reason=fingerprint_changed | processed=142 | elapsed_s=38.40 | throughput=3.7/s | errors=0 | top_error_categories=-
INFO  Wrote run report to data/artifacts/beat3tower_32k/analyze_run_report.json
INFO  RUN RECAP | run_id=3f2a9c1e | config_hash=a91f... | report=...analyze_run_report.json
INFO    verify_issues=none
INFO    stage=sonic | decision=ran | reason=fingerprint_changed | pending_before=142 | processed=142 | elapsed=38.40s | rate=3.70/s | errors=0 | top_error_categories=-
INFO  Total elapsed: 41.20s
```

Key mechanics:

- **Startup line** includes `run_id`, `db`, `out_dir`, `stages`, `config_hash`, the current git
  commit, and the progress settings in effect.
- **Every stage logs a decision** before and after it runs: `decision` is one of
  `skipped` / `ran` / `forced` / `paused`; `reason` explains why (`fingerprint_same`,
  `fingerprint_changed`, `required`, `forced`, or a pause reason). A skip due to an unchanged
  fingerprint is logged explicitly — it is never a silent no-op.
- **`scan` gets an extra breakdown line** (`  scan modified breakdown: stat_changed=12, ...`);
  with `--verbose` it also logs per-reason example paths at DEBUG.
- **The run ends with a written JSON report** (`analyze_run_report.json`) plus a `RUN RECAP` line
  and a per-stage recap table at INFO, so a human can read the whole run's outcome without
  opening the JSON.
- **Pre-run backup.** Before the first stage that writes `metadata.db`, the run logs `Backing up
  ... before stage '<stage>' writes to it` and then `metadata.db backed up (integrity ok) -> <path>`.
  If the backup fails the run logs `Pre-run metadata.db backup failed; stopping before any write`
  and stops.
- **Failed external lookups.** A stage that asks MusicBrainz logs a WARNING such as `Artist genres:
  N of M artists failed ...` when requests failed; those rows are stored as `failed` and retried
  next run.
- **Cancellation is checked between stages** (`cancellation_check`), and the web worker calls
  `run_pipeline(args, console_logging=False)` to suppress stdout duplication while still writing
  the log file — the NDJSON handler (see below) is the console for that path instead.

Each Analyze Library run also writes its own full-DEBUG file, `logs/analyze/<YYYY-MM-DD_HHMMSS>_<run id>.log`
(settings: `logging.analyze_logs.*`, default kept 30 days).

---

## Per-playlist log files

Every generation (CLI or browser) writes one file, `logs/playlists/<YYYY-MM-DD_HHMMSS>_<mode>_<id>.log`,
at full DEBUG regardless of the console or GUI level, and ends it with `Playlist request finished:
status=... elapsed_s=...`. This is the first place to look when a playlist comes out wrong.
Settings: `logging.playlist_logs.{enabled,dir,retention_days,level}`; files older than
`retention_days` (default 30) are removed after each generation.

---

## Timings and metrics: available helpers vs. what's actually used

`logging_utils.py` ships two general-purpose helpers:

```python
from src.logging_utils import stage_timer

with stage_timer("Candidate generation", logger=logger):
    candidates = generate_candidates(anchor)
# DEBUG "Candidate generation starting...", INFO "Candidate generation completed in 2.3s"
```

```python
from src.logging_utils import RunSummary

summary = RunSummary("Genre Update")
summary.add("artists_processed", 150)
summary.increment("api_calls")
summary.log()
# INFO block: "GENRE UPDATE SUMMARY" / "  Artists Processed: 150" / ... / "  Total Time: 12.3s"
```

Both are unit-tested (`tests/unit/test_logging_utils.py`) and safe to reach for in new code.
**Neither is currently called by a production entrypoint.** `main_app.py` and
`scripts/analyze_library.py` each have their own bespoke summary format instead — the analyze
pipeline's `RUN RECAP` block above is the real production pattern for that entrypoint. Don't
assume `stage_timer`/`RunSummary` output appears somewhere in a real log just because they exist
in the module.

---

## Corridor / CorridorWiden health lines (Phase 1, 2026-07)

`src.playlist.pier_bridge_builder` (the logger of every pier-bridge stage module), INFO level. Every pier-bridge generation (corridor pooling is
the sole path since Task 8) emits these per segment — read them, not summary metrics alone, per
CLAUDE.md's session-discipline rule ("to explain WHY a playlist came out the way it did, read the
generation logs"). See `docs/TECHNICAL_PLAYLIST_GENERATION_FLOW.md` §5.0 for the mechanism these
lines describe.

**The per-segment health line (contract F7 — exactly one per segment index):**

```
Corridor[seg 2]: size=248 width=0.97 widened=0 support_a=0.15 support_b=0.55 threshold=0.507 capped=False
```

- `size` — final corridor member count for this segment (post-`segment_pool_max` cap).
- `width` — the resolved `width_percentile` actually used for the **accepted** attempt (may differ
  from the initial `sonic_mode`-resolved width if the widening ladder fired).
- `widened` — how many widen attempts it took to reach the accepted result (`0` = the initial,
  un-widened width already cleared `transition_floor`).
- `support_a`/`support_b` — fraction of the corridor closer to pier A / pier B respectively
  (`anchor_support_a`/`anchor_support_b`); near-0 or near-1 on one side signals a lopsided corridor
  worth investigating.
- `threshold` — the actual min-sim cutoff `quantile(min_sims, width)` resolved to for this segment
  (self-calibrating per anchor pair, not a fixed global number).
- `capped` — whether `segment_pool_max` truncated the ranked (non-`force_include`) portion.

**Diagnostics-fidelity gap (Task 9 finding, fixed by the Task-9-followup):** when
`variable_bridge_length` flexes a segment's interior length across multiple candidate lengths
(`choose_segment_length` in `var_bridge.py`), each candidate length runs its **own** widening-ladder
invocation. Through Task 9, the once-per-segment gate on this health line latched onto the
**first** attempt tried — not necessarily the length var-bridge ultimately picked — so the line
could describe a different corridor (different `width`/`threshold`) than the one that actually
supplied the segment's emitted tracks. Fixed: `run_corridor_widening_ladder` (`pier_bridge/segment_search.py`) no longer logs/records
the health line itself; it attaches its stats to the returned attempt, and `build_segment` in
`pier_bridge/segment_length.py` emits the line exactly once, **after** `choose_segment_length` has picked
the accepted length, from that accepted attempt's own stats. The line (and `corridor_segments` in
the playlist stats) now always describes the corridor that actually supplied the segment's emitted
tracks, including under variable-bridge-length re-entry — see
`tests/integration/test_corridor_pooling.py`'s
`test_corridor_widening_ladder_health_line_survives_variable_bridge_reentry`.

**The widening-ladder lines**, emitted only when the quality trigger (`min_edge_T <
transition_floor`) fires:

```
CorridorWiden[seg 0]: attempt 1 — widening width -> 0.92 (prior min_edge_T=0.067, floor=0.200)
CorridorWiden[seg 0]: recovered at attempt 1 (width=0.92 min_edge_T=0.609 >= floor=0.200)
```

or, when the ladder can't recover before exhausting `corridor_widen_attempts`:

```
CorridorWiden[seg 0] EXHAUSTED after 2 widen attempt(s) (initial width=0.97, final width=0.87):
best min_edge_T=None vs floor=0.200 — accepting best-effort path; below-floor reporting + repair
stack proceed unchanged.
```

`EXHAUSTED` is a WARNING (not an error) — the run always completes, handing the best-seen path to
the below-floor reporter and repair stack unchanged. A corpus with frequent `EXHAUSTED` lines is
the signal to widen the base `corridor_width_percentile_<mode>` rather than chase it purely via
`corridor_widen_attempts`/`corridor_widen_step` — see `PLAYLIST_ORDERING_TUNING.md`'s corridor
knob section for the tuning recipe.

---

## Relative repair-trigger lines (Phase 2 Task 2, 2026-07)

`src.playlist.pier_bridge_builder`. Tail-DP and edge repair each resolve their effective trigger
floor via `compute_relative_trigger_floor` (`src/playlist/pier_bridge/repair_triggers.py`) — see
`docs/TECHNICAL_PLAYLIST_GENERATION_FLOW.md` §6.3 and `PLAYLIST_ORDERING_TUNING.md` Knob 4 for the
mechanism. Every invocation logs the resolved floor at DEBUG, whether or not the pass ends up
firing (so a near-miss is visible even when nothing triggers):

```
Tail-DP seg 2: trigger floor=0.540 (source=relative, base=0.30, relative_threshold=0.540, segment_mean_T=0.790)
Edge repair: trigger floor=0.563 (source=relative, base=0.30, relative_threshold=0.563, playlist_mean_T=0.813)   [DEBUG]
```

- `source` — `"relative"` when `reference_mean - relative_epsilon` beat the absolute floor;
  `"absolute"` when the absolute floor won (including the `relative_epsilon <= 0` legacy-rollback
  case, and exact ties, which always resolve to `"absolute"` deterministically).
- `base` — the raw `tail_dp_floor` / `edge_repair_t_floor` config value (0.30 by default).
- `relative_threshold` — `reference_mean - relative_epsilon`, logged even when `source=absolute` so
  you can see how close a segment/playlist came to tripping the relative arm.
- `segment_mean_T` / `playlist_mean_T` — the reference level the relative arm measures against
  (pre-swap segment mean for tail-DP; pre-repair playlist mean for edge repair), same `T` currency
  as the beam and reporter.

**Whether the pass actually fired** is stated in INFO lines. Tail-DP states the window change and
trigger; edge repair logs one line per swap and a summary when any edge triggered:

```
Tail-DP seg 2: window min 0.240 -> 0.810 (swapped [...] -> [...]) [trigger=relative floor=0.540]
Edge repair: pos=1 swapped 8f2c01 -> 3ab7e9, worst-T 0.452 -> 0.730
Edge repair summary: triggered=2 repaired=1 left_alone=1 (t_floor=0.30 trigger=relative relative_threshold=0.563)
```

If `trigger=relative` never appears (every fired pass shows `trigger=absolute`), the relative arm
adds nothing beyond the absolute floor on that library; check `relative_epsilon` if you expected
it to bind. Set `PLAYLIST_DIAG_REPAIR_REFUSALS=1` to log every edge-repair refusal.

## Pier-support demotion + arc-aware ordering lines (Phase 2 Task 3, 2026-07)

`src.playlist.artist_style` / `src.playlist_generator`, artist mode only (medoid clustering path).
See `docs/TECHNICAL_PLAYLIST_GENERATION_FLOW.md` §3.1/3.3 and `PLAYLIST_ORDERING_TUNING.md`'s pier
quality section for the mechanism.

```
Pier support: cluster 2 has NO candidate with typical support (best=0.481, all below diagnostic floor=0.50, keeping the best-available candidate, no candidates excluded: [...]
```

A WARNING, not an error — fires when every candidate in a cluster sits below `pier_support_floor`
(diagnostic-only; this never filters, the best-available candidate is always kept). Frequent
warnings on one artist mean that artist's own catalog is stylistically scattered (no track reads as
clearly "typical") — not necessarily a bug, but a signal that pier selection for that artist is
working with thin support data.

```
Arc-aware ordering: moved the lowest-support pier off the terminal seat (support=0.873) via an
alternate sonic-order start
```

An INFO line — fires only when `pier_support_terminal_avoidance` actually changed the pier order
(the lowest-support pier was seated at a terminal position and an alternate walk avoided it). Its
absence does not mean the mechanism is off; it may simply have had nothing to do (the lowest-support
pier was already interior, or `<3` piers, or no alternate walk avoided the terminal seat — all
silent no-ops by design).

---

## Effective-constraint and radio-programming lines (2026-12)

Every generation states which constraints are configured and which are actually active, once
at the start and once at final validation. Grep these before concluding a rule did or did not
apply.

| Line prefix | Logger | When | What it proves |
|---|---|---|---|
| `Effective constraints \| artist diversity:` | `src.playlist.constraint_report` | generation start | The configured cap and how it is enforced (playlist-wide, seeds counted). |
| `Effective constraints \| artist gap:` | same | start | The min-gap in force. |
| `Effective constraints \| freshness: ENABLED/DISABLED` | same | start | Whether personal Last.fm exclusions are active. `DISABLED` keeps the stored window and play-count but marks them inactive. |
| `Effective constraints \| skip recent seeds:` | same | start | Independent of the Freshness switch. |
| `Effective constraints \| radio history:` | same | start | The radio channel whose history is applied (`channel=...`), or `no channel selected`. |
| `Effective constraints \| seed locks:` | same | start, Seeds mode | Which seeds are locked first or last, and any lock dropped (unused seed, bad position, slot clash). |
| `Effective constraints \| radio channel:` / `artist rotation:` / `track cooldown:` / `seed overrides:` | same | start, radio runs only | Channel and episode number, each rule's state, the episodes it draws on, and how many identities and library tracks it excludes. |
| `Freshness filter disabled: skipping Last.fm scrobble fetch` | `src.playlist_generator` | start | No scrobbles were fetched; `Last.fm recency exclusions:` must not appear in the same run. |
| `Radio seed override \|` (WARNING) | `src.radio_programming` | start | An explicit seed conflicts with a channel rule and was kept on purpose; names the earlier episode. |
| `Artist diversity policy:` | `src.playlist.pier_bridge_builder` | build start | The cap the beam enforces and how many piers were counted against it. |
| `post_order_validation: artists \|` | `src.playlist.pipeline.post_validation` | final validation | `distinct_artist_identities`, `duplicate_identities` (and how many were requested by seeds), `diversity_violations`. |
| `stage=post_order_validation \| ... freshness=... radio_history_exclusions=...` | `src.playlist_generator` | final validation | The same effective settings the pool was built with. |
| `Radio programming validation \| ... artist_overlap= track_overlap= intentional_overrides= unexpected_violations=` | `src.radio_programming` | final validation | An authorized editorial decision is an `intentional override`; a programming fault is an `unexpected violation` and also surfaces as a `radio_<rule>_violation` invariant warning. |

## Other generation lines worth grepping

| Line | Level | Meaning |
|---|---|---|
| `Transition scoring: N of M handoffs scored on outro->intro` | INFO | How many of the playlist's handoffs used the exact outro-to-intro match. The rest were scored on the middle of the tracks only. It becomes a WARNING, with the library scan status appended, when 10% or more of the handoffs fall back: rescan with `python scripts/analyze_library.py` (the `muq` stage). `python tools/doctor.py` reports library-wide scan coverage. |
| `Instrumental lean: N of M tracks have no voice data; treated as the library mean (x)` | INFO | Instrumental checkbox on; tracks without a stored voice probability get the library mean. |
| `Instrumental lean ON but ...; the lean does nothing this run` | WARNING | The weight is 0 or no voice data exists (run the `energy` stage). |
| `duration_penalty_enabled=True but ...; the long-track penalty and cutoff do not act this run` | WARNING | The library has no durations or the seeds have no known duration. |
| `Config key '...' is RETIRED (...). Remove it from config.yaml.` | WARNING | A retired key is still in `config.yaml`; printed once per worker process. See [`CONFIG.md`](CONFIG.md). |
| `genre_steering_enabled=True supersedes dj_bridging_enabled; disabling dj_bridging for this run.` | INFO | Expected whenever genre steering is on. |

---

## Redaction policy

### Never log

- API keys, tokens, or passwords
- Full file paths containing usernames
- Database connection strings with credentials
- Config contents wholesale — log a hash (`config_hash` in the analyze recap above) or a redacted
  render instead

### Output credential protection and explicit privacy redaction

`CredentialRedactingFormatter` in `src/logging_utils.py` protects the CLI, shared
file, per-playlist file, and worker logging handlers. It redacts credentials after
message interpolation and exception formatting, including API-key URL parameters,
quoted values, CLI flags, and Bearer/Basic credentials. It preserves ordinary paths
and non-sensitive query fields needed for local diagnostics. This protects file
output independently of the GUI event redactor.

Both entry points also call `quiet_http_logging()` so urllib3/request-detail DEBUG
messages do not reach playlist logs. Redaction remains active if a dependency later
explicitly re-enables its HTTP logger. Existing retained logs are not rewritten.

Two explicit redaction utilities serve additional purposes:

1. **`src.logging_utils.redact()`** — regex-based, redacts API-key/token/secret/password
   patterns, Windows/Unix home directories, and email addresses; accepts extra `keys=[...]` for
   dict-shaped text. It remains an explicit privacy utility rather than an automatic
   path anonymizer. Use it when a message also needs path/email
   redaction; formatter-level credential protection does not anonymize local paths.
2. **`src.playlist_gui.utils.redaction.redact_text()` / `redact_mapping()`** — the GUI/worker
   equivalent, covering API keys, `Authorization: Bearer`, URL query tokens, and CLI-flag-style
   secrets. This one **is** on every production path: `src/playlist_gui/worker.py` calls
   `redact_text()` inside `emit_log()` and `emit_error()`, so every NDJSON log/error event sent
   to the browser GUI is redacted before it leaves the worker process.

```python
# CLI / analyze side — available, call it explicitly
from src.logging_utils import redact
logger.info(f"Config loaded from {redact(config_path)}")

# GUI worker side — already wired, redacts every emitted log line
from src.playlist_gui.utils.redaction import redact_text
emit_log("INFO", redact_text(msg))  # worker.py does this inside emit_log() itself
```

### Path redaction

Prefer relative or basename paths over absolute ones in any log line a user might paste
somewhere public:

```python
# Avoid
logger.info(f"Scanning: C:/Users/dylan/Music/library")

# Prefer
logger.info(f"Scanning: {path.relative_to(library_root)}")
```

---

## Console vs. file output

There is no color/ANSI formatting in either handler — `configure_logging()` uses a plain
`logging.Formatter` for both. The two handlers differ in **level and detail**, not styling:

| | Console | File (`--log-file`) |
|---|---------|----------------------|
| Level | Configured level (`--log-level`, default INFO) | Always `DEBUG` and above (`file_level` param) |
| `run_id` | Omitted unless level is DEBUG or `--show-run-id` | Always included |
| `funcName:lineno` | Never | Always |

```python
configure_logging(
    level='INFO',           # console shows INFO+
    log_file='run.log',     # file captures everything
    file_level='DEBUG',     # file gets DEBUG+ regardless of console level
)
```

This means `--log-file` is the right answer whenever you need full detail without cluttering the
console — the file always has more than the screen, never less.

---

## Browser GUI / worker logging

Playlist logs include elapsed times for library reads, artifact loading and restriction,
embedding, candidate pooling, per-segment corridor and beam attempts, and edge repair.
Repair summaries show all refusal counts. DEBUG logs show one refusal example per reason
by default. Set `PLAYLIST_DIAG_REPAIR_REFUSALS=1` before starting MixArc when every
candidate refusal is needed for a diagnosis.

The worker (`src/playlist_gui/worker.py`, spawned once by `src/playlist_web/app.py` — see
[`ARCHITECTURE.md`](ARCHITECTURE.md) "Browser GUI wiring") is a separate process with its own
logging setup, `setup_worker_logging()`:

- It replaces the root logger's handlers with a single `WorkerLogHandler` that emits every log
  record as an NDJSON `{"type": "log", "level": ..., "msg": ...}` event over stdout, rather than
  formatting to a stream — the browser (not a terminal) is the console here.
- The handler uses `CredentialRedactingFormatter`; `emit_log()` also runs every
  message through `redact_text()` before NDJSON serialization (see Redaction above).
  The per-playlist file handler has its own credential-safe formatter.
- The GUI can change the worker's live log level at runtime via the `set_logging_level` command
  (`handle_set_logging_level` → `logging_utils.set_log_level()`), without restarting the worker
  subprocess.
- When the worker drives `scripts/analyze_library.py`'s `run_pipeline()` for the Tools panel, it
  passes `console_logging=False` so the analyze pipeline's own stdout logging doesn't fight with
  the NDJSON stream; a separate `AnalyzeLibraryProgressLogHandler` bridges analyze's log records
  into worker progress events instead.

---

## Migration checklist

When touching logging in an existing module:

1. Remove any `logging.basicConfig()` call (there should be none — see "Single setup rule").
2. Replace `print()` with `logger.info/debug/warning/error`.
3. Move per-item logging from INFO to DEBUG.
4. Add a summary log at INFO for anything that loops.
5. Use `logging.getLogger(__name__)`.
6. Add timing for anything that could plausibly take >1s (`stage_timer` or a manual
   `time.perf_counter()` pair).
7. Check for secrets or raw absolute paths in any new log line; redact if a user is likely to
   paste the log somewhere (see "Redaction policy" — know which redaction path actually applies
   to your entrypoint).
