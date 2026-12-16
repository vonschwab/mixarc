# Configuration Reference

Key-by-key reference for `config.yaml`. For the system-level picture (what each subsystem *is*
and how the pieces fit), see [`ARCHITECTURE.md`](ARCHITECTURE.md); for tuning recipes and worked
examples, see [`PLAYLIST_ORDERING_TUNING.md`](PLAYLIST_ORDERING_TUNING.md).

> **Reading the defaults in this doc.** Three layers set behavior.
> (1) **Dataclass defaults** (mostly `src/playlist/pier_bridge/config.py`) are the fallback when a
> key is absent; an experimental lever defaults `False`/`off` there. (2) **`config.example.yaml`**
> is the *shipped default*: the validated stack, turned on (what a fresh install copies). Beam
> width, roam corridors, edge repair and the per-mode weights ship in it. (3) **`config.yaml`**
> (gitignored) is the live config on one machine and can drift from the template; a stale key in
> it is named by a startup warning (see "Retired keys"). This doc documents the shipped default
> for every key and names the dataclass fallback where a key is a lever worth knowing how to
> disable.

---

## `library`

| Key | Shipped default | What it does |
|---|---|---|
| `music_directory` | `/path/to/music` (placeholder) | Root directory the `scan` stage walks. |
| `database_path` | `data/metadata.db` | SQLite track DB — the irreplaceable authority store (see `ARCHITECTURE.md` "Key data stores"). |

---

## `analyze`

Configuration for the offline analyze pipeline (`scripts/analyze_library.py`). Stage order and
list are canonical in `src/playlist/request_models.py::ANALYZE_LIBRARY_STAGE_ORDER` — this
section only covers stages with tunable config.

### `analyze.muq`

MuQ is the sole sonic embedding (see `artifacts.sonic_variant_override` below and
`ARCHITECTURE.md`'s Sonic feature space section). `stage_muq` → `src/analyze/muq_runner.py` →
`muq_sidecar.npz` → auto-fold at the end of `artifacts`.

Analyze Library's MuQ stage also checks a separate checkpoint for each track's first and last
10 seconds. A middle embedding alone never satisfies the endpoint check. The endpoint checkpoint
is keyed by track ID, file path, size, and modification time, so unchanged successful pairs are
reused and missing, changed, or failed pairs are queued. On completion the stage publishes the
endpoint companion alongside the playlist artifact. A middle-only `--force` refresh still reuses
valid endpoint pairs.

| Key | Shipped default | What it does |
|---|---|---|
| `device` | `cpu` | `cpu` \| `cuda` — device for MuQ-MuLan extraction. |
| `torch_threads` | `0` | `0` = use all available CPU threads. |
| `fold_into_artifact` | `true` | After every `artifacts` rebuild, fold the MuQ sidecar back in and set `X_sonic_variant=muq`. Set `false` to keep whatever variant the artifact already declares. |

### `analyze.energy`

Sets up the Essentia environment shared by two stages: `energy` (arousal/valence/danceability)
and `voice` (the vocal scan behind the Instrumental checkbox). It is WSL-only, because Essentia has
no native Windows wheel. The energy sidecar is the data source for the `pace_mode` axis's
energy-rescue and (currently off) energy-arc levers.

When one run asks for both stages, a track that needs both is decoded and embedded once (the two
models read the same embedding) in a single WSL pass run by the `energy` stage. Each stage keeps its own
checkpoint and sidecar, a track that needs only one gets only that head, and the run report lists `voice`
with the reason `scanned_with_energy`. Either stage alone, or `voice` after `energy` is skipped, scans on its own;
`--force` with both redoes each track once.

| Key | Shipped default | What it does |
|---|---|---|
| `distro` | `Ubuntu-22.04` | WSL distro hosting the Essentia venv. |
| `python` | `/opt/ess/bin/python` | Interpreter inside that distro. |
| `models_dir` | `/opt/ess/models` | Essentia model directory (preflight-checked before the stage runs). |
| `workers` | `14` | Parallel decode workers for both stages; `--energy-workers` CLI flag overrides. |

### `analyze.pace`

| Key | Shipped default | What it does |
|---|---|---|
| `energy_features` | `["arousal_p50"]` | Which energy sidecar columns feed pace/energy scoring. `danceability`, `arousal_p10`, `arousal_p90` are also available. |

### `analyze.preflight`

`true` (default) tests each *configured* external service (Last.fm, Discogs, the enrichment LLM) before any
stage runs and stops fast with a fix hint if one is unreachable; a service that is not configured is
skipped. `false` skips the check (the only bypass for GUI runs; the CLI also takes `--no-preflight`).

### Analyze Library and `metadata.db`

Before the first stage that can write `data/metadata.db` (`scan`, `mbid`, `genres`, `discogs`,
`sonic`, `publish`), Analyze Library takes one integrity-checked backup beside the database, named
`metadata.db.analyze_prerun.<YYYYmmdd_HHMMSS>.db`, and keeps the newest three it made. If the backup
fails or the snapshot is not clean, the run stops before writing anything. A dry run and a run of
stages that do not write the database take no backup. `--stages` is sorted to canonical stage
order whatever order it is typed in.

The `genres` stage asks MusicBrainz for artist and album genres. A failed request (503, timeout,
connection error, bad response) is stored as `failed` and retried on the next run; only a real
"nothing found" answer is stored as `no_match`. Rows written as `no_match` by older versions during
an outage can be found with `python scripts/reset_mb_503_no_match.py` (a dry run: it reads the
analyze logs and reports the rows). `--apply` takes a backup and then writes to `metadata.db`; run it
only deliberately.

---

## `discogs` / `lastfm` / `plex`

Offline enrichment + export credentials. None of these gate runtime generation (local-first —
Layer 2 commitment #14).

| Key | Shipped default | What it does |
|---|---|---|
| `discogs.token` | `''` | Discogs API token (`discogs.com/settings/developers`); needed for the `discogs` analyze stage. |
| `lastfm.api_key` | `''` | Last.fm API key; feeds the `lastfm` analyze stage (tag fetch), the `popularity` stage (top-tracks), and recency filtering. |
| `lastfm.username` | `''` | Last.fm username for scrobble-history recency filtering. |
| `lastfm.preflight_timeout_s` | `15.0` | Total connectivity-check budget in seconds (positive, finite). Uses at most two bounded user-info requests, retrying network timeouts, connection failures, HTTP 408/429, and server errors once. Invalid credentials still fail. Increase to `30` for a slow connection; use `5` for the previous outer deadline. Independent of runtime history refresh. |
| `lastfm.history_days` | `90` | Days of Last.fm scrobble history to fetch. |
| `lastfm.history_refresh_budget_s` | `5.0` | Soft deadline for runtime history refresh, including request retries. Uses available cached/partial history and logs a freshness warning on exhaustion. `0` disables the deadline. Incomplete pagination never advances the persistent checkpoint; bounded backfills resume within the worker process. |
| `lastfm.history_cache_ttl_s` | `60.0` | A complete history cache younger than this skips network refresh. `0` always checks. Independent of the recency exclusion lookback. |
| `lastfm.defer_history_refresh` | `true` | Browser generation with an existing cache starts a refresh in the background and shows a notice when the history used was stale. The first fetch without a usable cache still uses the bounded foreground refresh. Browser history is written to a companion database such as `metadata.lastfm_history.db` and can read a legacy cache from the metadata database. Set this to `false` to wait for a refresh on each stale-cache request. |
| `lastfm.artist_top_tracks_limit` | `50` | Top tracks fetched per artist (`popularity` stage). |
| `lastfm.recheck_miss_days` | `30` | An album with no Last.fm tags is skipped this many days before one retry (tags accrue over time); `0` disables the miss-cache (re-fetch every miss, every run). |
| `plex.enabled` | `false` | Turns on the Plex exporter. |
| `plex.base_url` | `http://localhost:32400` | Plex server URL. |
| `plex.token` | `''` | Plex auth token. |
| `plex.music_section` | `Music` | Plex library section name. |
| `plex.verify_ssl` | `true` | TLS verification for the Plex API. |
| `plex.replace_existing` | `true` | Overwrite a same-named Plex playlist instead of erroring. |
| `plex.path_map` | `[]` | Path-translation pairs (e.g. Docker container paths vs host paths). |

---

## `ai_genre`

Backend for the genre enrichment/adjudication stages (`adjudicate`, `apply`, and the opt-in
`enrich`). See [`AI_GENRE_ENRICHMENT.md`](AI_GENRE_ENRICHMENT.md).

| Key | Shipped default | What it does |
|---|---|---|
| `provider` | `zero_touch` | `zero_touch` (deterministic, free APIs, no LLM, no account) \| `claude_code` (Claude Code subscription auth) \| `anthropic_api` (needs `ANTHROPIC_API_KEY`) \| `openai` (needs `OPENAI_API_KEY`) \| `skip` (no enrichment). The `PG_AI_PROVIDER` environment variable overrides it. With the key absent from `config.yaml` the code uses `claude_code`. |
| `claude_model` | `haiku` | Model alias for `claude_code` / `anthropic_api` calls: `haiku` \| `sonnet` \| `opus`. The `adjudicate` stage takes its own `--adjudicate-model` flag (default `sonnet`); this key governs the `enrich` stage and other ad hoc calls. |

---

## `playlists` — top-level scalars

| Key | Shipped default | What it does |
|---|---|---|
| `count` | `8` | Playlists generated per batch run (history mode). |
| `tracks_per_playlist` | `30` | Target track count. |
| `seed_count` | `5` | Seeds drawn per playlist (history mode). |
| `name_prefix` | `'Auto:'` | Prefix for generated playlist names. |
| `name_format` | `artists` | Naming scheme (`artists` or `genres`). |
| `export_m3u` | `true` | Write `.m3u` files. |
| `m3u_export_path` | `/path/to/playlists` (placeholder) | M3U output directory. |
| `history_days` | `14` | Listening-history window for history-mode seeds. |
| `max_age_days` | `14` | Max age for "recently generated" bookkeeping. |
| `min_track_duration_seconds` / `max_track_duration_seconds` | `46` / `720` | Per-track duration admission window. **`min_track_duration_seconds` is also a HARD gate on PIER candidacy** (2026-07-30), not just bridge/candidate-pool fill — see the callout below. |
| `pipeline` | `ds` | Pipeline selector. `ds` (pier-bridge) is the only path; the key is not a fork. |
| `recently_played_filter.enabled` | `true` | Recency ("Freshness") switch — **the only thing that turns personal listening-history exclusions on or off**. When `false`, no Last.fm scrobble is fetched and no track is excluded for having been played, whatever `lookback_days` / `min_playcount_threshold` hold (they stay stored, inactive). Radio-channel history exclusions are a separate mechanism and are unaffected. |
| `recently_played_filter.lookback_days` | `30` | Recency window. Applied **pre-order**, during candidate-pool construction, never post-order — see the "Don't re-introduce post-order recency filtering" gotcha in the project `CLAUDE.md`. |
| `recently_played_filter.min_playcount_threshold` | `0` | Minimum number of plays **inside the lookback window** before a track counts as "recently played" (the GUI's "plays ≥"). `0` and `1` both mean any play. Applies to Last.fm scrobbles and local history alike. |

**Pier duration floor (2026-07-30).** `min_track_duration_seconds` (shipped `46`) was a bridge/
candidate-pool filter only until a real case slipped through it: `Brian Eno & David Byrne - Vocal
Outtakes` (0:36) seated as a **pier** — the structural anchor a whole bridge segment is built
around — because pier selection (`cluster_artist_tracks`) had no duration gate of its own. It is
now a hard pre-clustering filter inside `cluster_artist_tracks` itself (`src/playlist/artist_style.py`),
exposed as that function's `min_pier_duration_seconds` parameter and applied at all four call sites
that select piers: single-artist (`create_playlist_for_artist`), multi-artist
(`select_multi_artist_piers`'s per-group call), genre mode (`create_playlist_for_genre`), and
history mode (`_create_playlists_from_single_artists`) — one choke point, so a future fifth caller
can't bypass it by forgetting its own pre-filter. The fallback when the config key is absent is
`src/config_loader.py::DEFAULT_MIN_TRACK_DURATION_SECONDS` (`46`) — a single source of truth added
because the same fallback had quietly drifted to three different literals (47/46/90) across
readers, inert only because the shipped config always pins the key explicitly. Unknown/zero
duration is **kept, not excluded** (mirrors `genre_mode.filter_member_indices_by_duration` — missing
metadata must never silently shrink the pier pool). If the gate starves an artist below the minimum
cluster size, it logs a **WARNING naming the artist and the removed-track count**, then falls
through to that path's existing thin-artist handling (single-artist: propagates to the artist-style
fallback; multi-artist: the per-group relaxation catch) — it never crashes and never silently
relaxes the floor.

---

## The four mode axes

`cohesion_mode` drives the beam; `genre_mode` / `sonic_mode` / `pace_mode` gate the candidate
pool. All four default to `dynamic`. Full behavioral description in `ARCHITECTURE.md`; this is
the config-key view.

| Axis | Key | Levels | What it maps to |
|---|---|---|---|
| Cohesion | `playlists.cohesion_mode` | `strict` / `narrow` / `dynamic` / `discover` | Per-mode `bridge_floor_<mode>`, `weight_bridge_<mode>` / `weight_transition_<mode>` under `pier_bridge`. |
| Genre | `playlists.genre_mode` | `strict` / `narrow` / `dynamic` / `discover` / `off` | `genre_similarity.weight`/`sonic_weight`/`min_genre_similarity`, plus `candidate_pool.min_sonic_similarity_<mode>` fallback and the `genre_admission_percentile_<mode>` / `genre_arc_floor_<mode>` pier-bridge floors. |
| Sonic | `playlists.sonic_mode` | `strict` / `narrow` / `dynamic` / `off` | `candidate_pool.similarity_floor`, `sonic_admission_percentile_<mode>`. |
| Pace | `playlists.pace_mode` | `strict` / `narrow` / `dynamic` / `off` | BPM/onset bridge-band widths + soft-penalty strengths; energy-rescue `k`. Pace is embedding-independent — it reads BPM/onset from the DB directly, so it survives any sonic-embedding change. |

`cohesion_mode: dynamic` is set in `config.example.yaml`; the other three are commented out
(the mode-preset block is documented inline at the top of `playlists:`) — uncomment to pin a mode
instead of the `dynamic` code default. **Only the web GUI path routes mode strings through the policy layer**
(`src/playlist_gui/policy.py::derive_runtime_config`); the CLI sets these strings directly. A
test/harness that bypasses policy will see modes as inert — the `playlist-testing` skill's
"mirror real use case" rule exists because of this trap.

**GUI dial layer (2026-07-04).** The browser GUI doesn't expose these four axis strings
directly — it exposes three intent dials, Range / Flow / Pace, which compile down to the four
engine axis modes via `src/playlist_gui/policy.py::DIAL_TO_AXES` (`resolve_dial_axes`). Range
drives `sonic_mode` + `genre_mode` together, Flow drives `cohesion_mode`, and the dial named
Pace drives `pace_mode`. The dials are GUI-only — there is no `config.yaml` key or CLI flag for
them; `config.yaml` and the CLI keep speaking the raw axis vocabulary (`strict` / `narrow` /
`dynamic` / `discover` / `off`) documented above.

### Other GUI request settings

These ride the request through `src/playlist_gui/policy.py`; the config keys they write are policy-owned,
so a value in `config.yaml` does not override the control.

| Control | What it does | Config key it writes |
|---|---|---|
| **Artist diversity: One Each** | At most one track per artist across the whole playlist; seed artists count toward the limit. Unchecked, diversity is weighted only. | `pier_bridge.max_non_seed_tracks_per_artist` (`1`) |
| **Artist gap** | Minimum tracks between two tracks by one artist (loose 3, normal 6, strong 9, very strong 12). | `constraints.min_gap` |
| **Freshness** | Excludes recently played tracks before ordering (window and play-count threshold). Off = no listening-history exclusions. | `recently_played_filter.*` |
| **Seed locks** (Seeds mode: **First** / **Last** on a seed) | Pins that seed to open or close the playlist. At most one seed holds each slot; the other seeds are ordered for the smoothest sequence around them. Generated bridge tracks only go between seeds. A lock for a seed that is not used, a bad position or a slot clash is dropped with a plain-language notice and the run continues; with fewer than two seeds locks are ignored quietly. | request field `seed_positions` (`{track_id: 0 \| -1}`); the generation log's `Effective constraints \| seed locks:` line shows what was applied |
| **Instrumental** | Adds a soft penalty, `instrumental_penalty_weight * voice_prob`, to bridge candidates in the pool and the beam. A preference, not a filter. | `pier_bridge.instrumental_enabled` |
| **Exclude live** | Bans live-album versions of a song when a studio version exists (live-only songs stay). | `candidate_pool.exclude_live_albums` |

**Instrumental, measured.** Over 11 seed sets of 30 tracks, the share of added tracks with voice
probability above 0.5 was 45% with the checkbox off, 38% at weight `0.6` and 28% at the shipped `1.5`;
mean and worst transitions stayed about the same on average. It is a preference: with mostly sung seeds
about half the added tracks still had vocals, and the voice model reads quiet or heavily processed
singing as instrumental. Raise `instrumental_penalty_weight` for less singing; lower it if transitions
suffer. Voice probabilities come from `data/artifacts/beat3tower_32k/instrumental/instrumental_sidecar.npz`
(built by Analyze Library's `voice` stage, which scans only tracks that have no result yet). Tracks
with no stored probability count as the library mean, so they are neither favored nor punished; with
no sidecar at all the checkbox does nothing and the log says so.

---

## `playlists.genre_playlist`

Named-genre requests default to `strategy: character`. The model uses published release genres,
their taxonomy descendants, and track-level sonic embeddings. Each track is scored with a model
that excludes its artist from training. Range, Flow, and Pace still shape the engine's search
within the candidates admitted for the named genre. Choose `strategy: related` to use the
taxonomy-similarity thresholds and their relaxation steps.

| Character setting | Default | Effect |
|---|---:|---|
| `pool_per_track` | 8 | Increase to give the sequencing engine more qualified catalog choices. |
| `discovery_fraction` | 0.25 | Caps the number of outside candidates relative to requested length. Set to 0 to disable that route. |
| `artist_weight` | 0.20 | Increase to give more preference to artists with a history of releases in the genre. |
| `release_weight` | 0.08 | Increase to favor tracks on a release published in the genre family. |
| `short_length` | 10 | Upper bound for the artist-distinct short fallback. |

Start with the defaults. If a well-represented genre produces repetitive playlists or weak
transitions, increase `pool_per_track` and compare weakest transitions and distinct-artist counts.
If candidates from outside the genre still appear too often, lower `discovery_fraction`.

## `playlists.ds_pipeline`

The pier-bridge engine's configuration root (`playlists.ds_pipeline` in the file; every key
below is nested under it unless stated otherwise).

| Key | Shipped default | What it does |
|---|---|---|
| `artifact_path` | `data/artifacts/beat3tower_32k/data_matrices_step1.npz` | The generation artifact (sonic + genre + energy matrices). |
| `genre_source` | `legacy` | `legacy` (raw track/album/artist genre tables) \| `enriched` \| `graph` (published `release_effective_genres` authority — **the current production genre source**, live config runs `graph`) \| `hybrid_shadow`. Shipped default is `legacy` because a genuinely fresh clone has no publish history yet; flip to `graph` once `publish` has run. Changing this requires an `artifacts` + `genre-embedding` rebuild. |
| `genre_similarity.source` | `cooccurrence` | `cooccurrence` (Jaccard over library tag co-occurrence) \| `graph` (derived from `data/layered_genre_taxonomy.yaml`). Same bootstrap reasoning as `genre_source` — live runs `graph`. Flipping forces a similarity-matrix rebuild. |
| `random_seed` | `0` | Seeds the pipeline's random generator; `0` is itself a fixed seed. Set another int to vary it. |
| `enable_logging` | `true` | Per-run DS pipeline logging. |
| `embedding.sonic_weight` / `.genre_weight` | `0.60` / `0.40` | Weights of the hybrid embedding read only by `scripts/diagnose_candidate_scores.py`; generation does not use them. |

### `candidate_pool`

| Key | Shipped default | What it does |
|---|---|---|
| `similarity_floor` | `0.20` | Minimum hybrid similarity to seed track. |
| `min_sonic_similarity_narrow` / `_dynamic` | `0.10` / `0.00` | Mode-specific hard sonic floor before genre/hybrid blending. |
| `max_artist_fraction` | `0.125` | Max fraction of the pool from one artist. |
| `duration_penalty_enabled` / `_weight` | `true` / `0.60` | Soft geometric penalty on candidates much longer than the median seed duration. It also acts when the run excludes tracks (recent plays, a live-album ban, One Each). If the penalty is on but the library has no durations or the seeds have no reference duration, the log warns and the penalty does nothing. |
| `duration_cutoff_multiplier` | `2.5` | Hard exclusion multiplier vs. median seed duration. |
| `exclude_live_albums` | `true` | Drops tracks from albums marked live in `data/live_albums.yaml` when a non-live version of the song exists; live-only songs stay. The GUI "Exclude live" checkbox sets it per run. |
| `title_exclusion_enabled` / `_words` | `true` / `["interlude", "skit"]` | Hard-drop candidates whose title is (or contains, per the matcher) one of these standalone words. |
| `genre_rescue_k` | `40` | Re-admit the top-K sonic-nearest tracks rejected only by the genre hard gate, so tight genre modes keep sonic connectors. `0` = off. |

### `constraints`

| Key | Shipped default | What it does |
|---|---|---|
| `min_gap` | `6` | Minimum tracks between two tracks by one artist (the GUI "Artist gap" setting overrides it). |
| `transition_floor` | `0.2` | Weak-edge threshold. A segment whose worst edge falls below it triggers corridor widening, and the run report counts edges below it. Add `transition_floor_<mode>` (for example `transition_floor_narrow`) to override it per cohesion mode. |
| `center_transitions` | `true` | Center the start/end matrices before scoring transitions. |
| `hard_floor` | `true` | Parsed into the config; nothing in the pier-bridge path acts on it. |
| `artist_identity.*` | on | Artist identity normalization (ensemble suffixes, collaboration splitting via `split_delimiters`, "The"-prefix). It underpins `min_gap` and every diversity count. |

`scoring.alpha*` and `repair.*` belong to the greedy constructor, which pier-bridge replaced; leave
them alone. `pier_bridge.edge_repair` (below) is the repair pass that runs.

---

## `playlists.ds_pipeline.pier_bridge`

The beam search that builds every segment between piers. Per-segment score = transition + bridge
(harmonic-mean similarity to both piers) + soft genre/pace/energy penalties, kept to the top
`initial_beam_width` (`40`, doubling toward `max_beam_width` `200` when a segment finds no path —
a global setting, not per-mode; the dataclass fallback is `20` / `100`). The per-segment candidate
pool grows the same way: `segment_pool_max` `800` doubling toward `max_segment_pool_max` `2400`.

### The collapse-prevention stack

Long bridges tend to **sag** into the dense, genre-blurred "average" region instead of
representing the seeds' own character (see `DESIGN_RATIONALE.md` §"Collapse prevention" for the
full experimental history). `config.example.yaml` turns the structural/scoring core **on**, with
the dataclass rollback **off** for two of the three:

| Lever | Key(s) | Shipped value | Dataclass rollback | What it does |
|---|---|---|---|---|
| Variable bridge length | `variable_bridge_length` | `true` | `False` | A segment flexes its interior length (deterministic flex cap `variable_bridge_max_flex_segments`, soft total band) to lift the worst edge instead of padding to a rigid count. ~2.5-3x generation cost on a playlist with a weak segment. |
| No-path probe stop | `variable_bridge_stop_on_no_path` (`bool`) | `true` | `True` | Stops probing longer interior lengths once one returns no path at all — a no-path build is the most expensive kind, and longer lengths are strictly harder to fill. Set `false` to restore exhaustive probing. |
| Anti-center (SP2) | `seed_character_mode`, `seed_character_strength` | `anti_center`, `2.0` | `"off"`, `0.0` | Demotes bridge-interior candidates that sit closer to the local pool centroid than to their own piers — the direct anti-sag *score*. The alternative `hubness` mode was deleted (weaker, non-scaling); only `off`\|`anti_center` exist now. |
| Mini-piers (SP3) | `mini_pier_enabled`, `mini_pier_max_interior`, `mini_pier_smoothness_margin` | `true`, `5`, `0.12` | `False`, `5`, `0.12` | Splits an over-long segment by pinning a high-character waypoint as an extra pier — a *structural* guarantee the beam can't sag past it. Fixes the residual sag anti-center alone plateaus on (dreampop 103%→63%). |

> Anti-center is a scoring fix; mini-piers is a structural fix — they compose. `DESIGN_RATIONALE.md`
> also records the abandoned "density-floor" lever (6 formulations tried, none worked): dense is
> on-character for roughly half of seeds, so a pre-gen proxy can't tell sag from legitimate
> convergence.

Two more collapse-adjacent levers ship **on** in the template but are **last-mile / endgame**
passes rather than beam-time scoring:

| Lever | Key(s) | Shipped value | Dataclass default | What it does |
|---|---|---|---|---|
| Transition scoring | `transition_scoring.endpoint_weight`, `.endpoint_calib_center`, `.endpoint_calib_scale` | `0.20`, `0.20`, `0.10` | `0.20` weight; sigmoid from the sonic variant's table | Share of each handoff's `T` given to the exact outro->intro match (10 s endpoint scan) and that term's own sigmoid; the rest of `T` is middle-of-track similarity. Unscanned tracks are scored on the middle only. Recipe: `PLAYLIST_ORDERING_TUNING.md` Knob 3b. |
| Tail-DP | `tail_dp.enabled`, `.epsilon`, `.floor` | `true`, `0.02`, `0.3` | `True` (already on — one of the few levers whose code-level rollback is *not* off) | After a segment's beam + var-bridge finalizes, re-opens the last `min(2, interior)` slots and exactly maximizes the window min-edge over the segment's own pool. Never-worse; falls back to the original tail on any internal error. |
| Edge-delete | `edge_delete.enabled`, `.floor`, `.max_deletions` | `true`, `0.3`, `4` | `True` (also already on) | Remove-only last resort: after break-glass repair, if an edge is *still* below floor, deletes the interior track whose removal merges the two edges — only if the merge strictly lifts the worst edge, and never a pier/seed. |

Two more ship **on** and sit outside the beam:

| Lever | Key(s) | Shipped value | Dataclass default | What it does |
|---|---|---|---|---|
| Roam corridors | `roam.enabled`, `.width_sonic`, `.worst_edge_minimax` | `true`, `1.0`, `true` | `roam_corridors_enabled: False` | Scores each segment against a corridor around the strongest-link path through the sonic nearest-neighbor graph between its piers, and ranks beam paths by their weakest edge first. `width_sonic` is how far a track may stray (0 hugs the path). `enabled: false` removes the corridor penalty. `roam.genre_pair_floor` is not read (genre-edge floors are the per-mode `genre_pair_floor_*` keys), and `roam.genre_gate_percentile` is overridden by the `genre_mode` admission percentile. |
| Edge repair | `edge_repair.enabled`, `.centered_cos_floor`, `.margin`, `.t_floor`, `.relative_epsilon`, `.variety_guard.*` | `true`, `-0.5`, `0.05`, `0.3`, `0.25`, `enabled: false` | `edge_repair_enabled: False` | Break-glass single-interior-track swap on an edge whose transition `T` is below `max(t_floor, playlist mean T - relative_epsilon)` or whose raw centered cosine is below `centered_cos_floor`. Accepts a swap only if the worst `T` improves by at least `margin`. `relative_epsilon: 0` uses the absolute floor only. Logs `Edge repair: pos=...` per swap and an `Edge repair summary:` line. |
| Local sonic edge penalty | `local_sonic_edge_penalty_enabled`, `_threshold`, `_strength` | `true`, `0.2`, `0.5` | off | Soft penalty `strength * (threshold - cosine)` on edges whose raw sonic cosine is below the threshold. |

**Generation budget.** `generation_budget_s` bounds a whole generation with one shared deadline
computed at generation start and threaded into every segment loop. Dataclass default `60.0`;
**shipped default `0`** = disabled: every lever (beam, variable bridges, mini-piers) runs to
completion. A positive value re-arms the budget when optimizing for speed.

### Tag steering

Artist-mode GUI feature: soft genre lean toward chips the user picks from the artist's own
published genres — never a gate, and inert (byte-identical to legacy) when no tags are supplied.

| Key | Shipped default | What it does |
|---|---|---|
| `tag_steering_pool_blend` | `0.5` | POOL lever: blends the tag target into the dense admission centroid (`0` = ignore tags / legacy, `1` = pool centroid is the pure tag target). Forces `genre_admission_aggregate: centroid` when tags are supplied. Active regardless of `artist_style.enabled` — it operates on the candidate pool, not on pier selection. |
| `tag_steering_pier_weight` | `0.3` | PIER lever: on-tag bonus added to medoid (pier) scoring in artist-style clustering. Acts only while `artist_style.enabled` is `true` (the shipped value). |
| `tag_steering_pool_guarantee_max` / `_per_artist` | `30` / `3` | Force-admit up to N on-tag tracks into the pool (at most M per artist). `0` = off. |
| `tag_steering_sonic_weight` / `_sonic_blend` | `0.5` / `0.35` | Weight of the tag's sonic prototype in pier scoring, and its blend into the pool's sonic admission (the binding lever). |
| `tag_steering_sonic_beam_weight` / `_worst_edge_band` | `0.0` / `0.0` | Artist-mode beam bonus for tag-like tracks and the worst-edge slack it may spend. Off. |
| `tag_steering_relax_bridge_admission` | `true` | While steering, admit stepping stones near either pier. |
| `tag_steering_segment_guarantee_max` / `_per_artist` | `8` / `2` | Per-segment on-tag tracks admitted past the bridge floor. |
| `tag_steering_anchor_max` / `_min_bridge` / `_per_artist` / `_gap_insertion` | `3` / `0.35` / `1` / `true` | On-tag tracks injected as extra piers (inserted into gaps without displacing seeds). |
| `tag_steering_waypoint_top_fraction` | `0.25` | Generated waypoints come from the most tag-like fraction of the smooth candidates; `1.0` is tag-blind. |
| `tag_steering_seed_beam_weight` / `_seed_worst_edge_band` | `0.5` / `0.05` | Seeds mode only: beam bonus for tag-like bridge tracks and the worst-edge quality a segment may give up for it. |
| `tag_steering_prototype_min_support` / `_min_cohesion` | `25` / `0.15` | A tag needs at least this many library tracks and this much sonic cohesion to get a sonic prototype; otherwise only the genre vector steers. |

A per-request tag list arrives via the policy override `tag_steering_tags` (web-only, capped at
3 chips); the resolver `src/playlist/tag_steering.py::resolve_tag_steering_target` treats an
unmapped tag / missing dense-genre sidecar / zero-norm result as a loud warning, inert for that
run — never a silent no-op.

### `artist_style`

Style-aware pier selection for `--artist` playlists: clusters the artist's catalog into `k`
style groups (`cluster_k_min`/`cluster_k_max`, heuristic-picked unless disabled) and takes one
medoid per cluster as a pier, instead of picking piers by the legacy heuristic.

| Key | Shipped default | What it does |
|---|---|---|
| `enabled` | `true` | Master switch. `false` falls back to the legacy seed-selection pier path and leaves the tag-steering pier lever dormant. |
| `cluster_k_min` / `cluster_k_max` | `3` / `6` | Cluster count bounds. |
| `cluster_k_heuristic_enabled` | `true` | Auto-pick `k` within bounds vs. a fixed value. |
| `piers_per_cluster` | `1` | Piers drawn per style cluster. |
| ~~`per_cluster_candidate_pool_size`~~ | ~~`400`~~ | **RETIRED 2026-07** (corridor Phase 1 Task 8): fed `build_balanced_candidate_pool` (deleted); corridor pooling's library-wide eligible universe replaces the artist-mode external pool. Warns loudly if still set. |
| ~~`pool_balance_mode`~~ | ~~`equal`~~ | **RETIRED 2026-07** (corridor Phase 1 Task 8), same reason. `proportional_capped` was never implemented anyway. |
| `internal_connector_priority` / `_max_per_segment` | `true` / `2` | Prefer the artist's own tracks as bridge connectors, up to this cap. |
| `bridge_floor.{strict,narrow,dynamic}` | `0.10` / `0.05` / `0.02` | Per-cohesion-mode floor for style-cluster bridges. |
| `bridge_score_weights.{dynamic,narrow}` | `{bridge:0.6,transition:0.4}` / `{bridge:0.7,transition:0.3}` | Per-mode edge-score weights for artist-style bridges. **Shadows** the global `pier_bridge.weight_bridge_<mode>` / `weight_transition_<mode>` keys for artist playlists — two sources, one wins silently. |
| `medoid_energy_weight` | `0.0` | Off. Biases each cluster's medoid toward an evenly-spaced arousal slot (artist energy-spread; validated as the winning lever over "popularity," still opt-in). |
| `energy_feature` | `arousal_p50` | `arousal_p10` \| `arousal_p50` \| `arousal_p90` \| `danceability`. |
| `energy_slot_lo_pct` / `_hi_pct` | `10.0` / `90.0` | Robust-percentile span for arousal slot targets. |
| `dedupe_versions` | `true` | Collapse to one canonical version per song before clustering (studio/remaster preferred over live/demo) so duplicate releases don't multiply as seeds. |
| `medoid_popularity_weight` | `0.0` | Off. Within-slot bias toward Last.fm-popular tracks. |
| `popular_seeds_mode` | `"off"` | Pier selection from the artist's most-popular tracks: `off` (cluster medoids) / `on` (popularity-weighted) / `fire` (pure hits). Also settable per-CLI-run via `--popular-seeds` (flag overrides this key). **NOTE: the browser GUI sends its own per-request checkbox value and does NOT read this key, so setting it changes CLI runs only.** **NOTE: `popularity_mode: "oops"` forces `"fire"` regardless of this setting** (see `_resolve_popular_seeds_mode`, `playlist_generator.py:193-194`). |
| `toptracks_min_artist_tracks` | `8` | Minimum local tracks before fetching Last.fm top-tracks for popularity scoring — independent of `enabled`. |

### `multi_artist`

Artist mode with 2+ chips: every pier is drawn from the sonic/genre territory the named artists
share (Brian Eno + Harold Budd skews ambient; Brian Eno + David Bowie skews art rock), instead of
the playlist traveling from one artist's territory to the other's. Inert below two chips —
single-artist requests take the unmodified legacy path. Soft bias only: it re-ranks pier
candidates, it never gates or excludes, and a pairing with no shared ground still generates (see
`PLAYLIST_ORDERING_TUNING.md`'s multi-artist blend knob for the full mechanism and tuning recipe).

| Key | Shipped default | What it does |
|---|---|---|
| `enabled` | `true` | Master switch — live by default (principle 22). `false` with 2+ chips requested warns loudly and generates from the first artist alone, never a silent no-op. |
| `overlap_weight` | `0.6` | Strength of the pull toward the other artist(s)' prototype in per-group medoid ranking. Raise it for piers to sit deeper in the shared region; `0.0` is a valid, explicit rollback to per-artist-characteristic piers (each group clusters as if solo). |
| `genre_share` | `0.25` | Split within the overlap-affinity term — `(1 - genre_share)` MuQ cosine + `genre_share` dense-genre similarity. Sonic-dominant by default, consistent with genre being a nudge everywhere else in the engine. Renormalizes to pure-sonic (with a loud WARNING) if `X_genre_dense` is unavailable. |
| `max_artists` | `4` | Ceiling on chips accepted; extra names are dropped with a WARNING naming them. Uncalibrated — revisit after listening to a 3+ chip blend. |
| `joint_pier_min_budget` | `3` | Minimum total pier budget before the jointly-credited group (tracks credited to 2+ chips) is guaranteed a seat. Below this the joint group still exists but competes for surplus like any other group. |
| `low_overlap_threshold` | `0.15` | Mean seated-pier affinity below this reports a relaxation notice ("these artists share little ground; piers stayed characteristic") — cosmetic only, never blocks generation. Placeholder pending a read of real affinity distributions across known-distant pairings. |

**Pier ordering (2026-07-30 forced-interleaving rewrite).** `order_with_alternation` FORCES the
theoretical maximum artist alternation the group sizes allow (not `n - 1` — a majority group forces
`2*m - n - 1` repeats), picking the minimax-best order among those that reach it. There is no
config key for this any more — `alternation_bonus` was a scored preference over a candidate set
(`order_clusters`' own greedy walks) that structurally could never contain an interleaved order in
the first place, so the bonus weight had nothing to buy; it is deleted, and a leftover value in
config.yaml is caught and warned on loudly at startup
(`src.playlist_gui.worker._RETIRED_MULTI_ARTIST_KEYS`).

Alternation yields by a **ladder**, not a cliff: the search takes the best order at each alternation
level from the theoretical maximum downward, and keeps the HIGHEST level whose pier-to-pier worst
edge clears `pier_adjacency_floor` (`multi_artist.pier_adjacency_floor`, default `0.08`). Only if
no level clears it does it fall back to the unconstrained best order — which by construction can
never be less alternating than that same order, since every level above was tried first. An earlier
all-or-nothing valve regressed a real pairing (Eno+Bowie) to *less* interleaving than before the
rewrite; the ladder exists because of that.

Note that `0.08` measures **pier-to-pier adjacency**, a different and naturally much lower quantity
than `ABSOLUTE_MIN_TRANSITION_FLOOR` (`0.40`), which measures the **final playlist's**
`min_transition` after the beam has bridged the gaps between piers. Conflating the two fired the
valve far too eagerly. Both floors are live and independent. See `PLAYLIST_ORDERING_TUNING.md`
Knob 13 for the full mechanism and measured examples.

**Pier budget.** Total piers for a blend use the single-artist formula:
`max(3, round(tracks * max_artist_fraction))`, split across the groups (`max_artist_fraction` is
the Artist-presence dial, the seed artists' share of the whole playlist), and never fewer than one
per group (`src/playlist/multi_artist.py::total_pier_budget`). There is no cap. When bridges come
out thin (few tracks per segment) the log says so; the dial is not clamped.

**Per-artist cap scaling.** The single-artist per-artist cap (`candidate_pool.max_artist_fraction`)
is scaled by the number of surviving artist groups (**the joint group counts** — Eno+Budd is 3
groups, not 2) whenever the multi-artist branch produces piers, via
`multi_artist_group_count` threaded into `max_artist_fraction_final`. Without this, a legitimate
N-artist pier allocation self-reported as `artist_cap_violation` / `degraded` in the GUI on every
successful blend, because the cap was sized for one seed artist while the blend deliberately gives
each group its own allocation.

**Worst-edge acceptance bar.** A blend is not held to single-artist smoothness — it spans two
artists' territory by design. The guard is an absolute `min_transition` floor of `0.40`
(`multi_artist.ABSOLUTE_MIN_TRANSITION_FLOOR` — no config key, but a single named constant shared by
`order_with_alternation`'s own safety valve and the acceptance test
`test_worst_edge_stays_above_an_absolute_floor`, so the two can never drift apart), well clear of
ordinary blend roughness (~0.55) and well above this project's break-glass edge-repair trigger
(`T < 0.30`). See `PLAYLIST_ORDERING_TUNING.md` Knob 13 for the full calibration table (re-measured
2026-07-30 after the forced-interleaving rewrite) and per-pairing `mean_affinity`.

**Known limitations.** Full detail, with measured examples, lives in
`PLAYLIST_ORDERING_TUNING.md` Knob 13 — summary:
- **Popular Seeds (`popular_seeds_mode: on`/`fire`) has no effect on blend pier selection.** The
  blend owns pier selection outright once 2+ groups survive; it warns loudly rather than silently
  no-opping, but the dial does nothing to blend piers.
- **Tag steering's pier-allocation and anchor injection are skipped on blends**, for the same
  reason (the blend owns pier selection). The candidate-pool tag lever is unaffected.
- **A chameleon artist (diffuse catalog, low prototype cohesion) blends poorly, and the system
  says so** rather than silently producing a bad blend — see the Eno+Bowie example in the tuning
  doc.
- **Pier interleaving (A/B/A/B) is FORCED to the highest level that keeps a healthy pier edge.**
  `order_with_alternation` computes the true max achievable alternation for the group sizes, then
  walks a ladder down from it, keeping the highest level whose pier-to-pier worst edge clears
  `pier_adjacency_floor` (`0.08`). Measured 2026-07-30, alternation before the rewrite →
  after: Vegyn + Black Moth Super Rainbow 1/5 → **5/5**; Brian Eno + Harold Budd → **4/5**;
  Brian Eno + David Bowie 2/5 → **5/5**. See `PLAYLIST_ORDERING_TUNING.md` Knob 13.

### Genre steering (`genre_steering_*`)

The beam routes a per-segment genre arc toward the next pier, in addition to (not instead of) the
sonic beam objective.

| Key | Shipped default | What it does |
|---|---|---|
| `genre_steering_enabled` | `true` | Master switch. |
| `genre_steering_source` | `taxonomy` | `taxonomy` (route through `data/layered_genre_taxonomy.yaml`, scored with hub-damped taxonomy similarity on in-artifact `X_genre_raw` — rebuild-robust, needs no per-track taxonomy assignments) \| `dense` (legacy 64-dim PMI-SVD co-occurrence embedding; **raises at generation time** if its sidecar is unavailable rather than silently steering on nothing — a knob that can't act is an error). |
| `genre_admission_aggregate` | `per_seed` | `per_seed` (union of per-seed neighborhoods — fixes pool starvation on diverse seed sets) \| `centroid` (one mean-of-seeds centroid). Tag steering forces `centroid` for runs that carry tags. |
| `segment_pool_genre_weight` | `0.25` | `0.0` = pure sonic re-ranking of the segment pool; `>0` blends genre harmonic-mean into the re-rank without adding a new hard gate. |
| `weight_genre_{strict,narrow,dynamic,discover}` | `0.30`/`0.20`/`0.0`/`0.06` | Per-mode weight of the genre-arc vote inside the edge score (renormalized with `weight_bridge`/`weight_transition`). The vote is off in `dynamic`; set `0.12` to turn it on. |
| `genre_arc_floor_{strict,narrow,dynamic,discover}` | `0.50`/`0.40`/`0.25`/`0.10` | Absolute-fallback floor for the genre-arc vote. |
| `genre_arc_floor_percentile_{strict,narrow,dynamic,discover}` | `0.90`/`0.85`/`0.80`/`0.50` | Distribution-relative floor version (used when calibrated). |
| `genre_admission_percentile_{strict,narrow,dynamic,discover}` | `0.92`/`0.90`/`0.85`/`0.70` | Adaptive percentile admission floor for the candidate pool. |
| `genre_pair_floor_{strict,narrow,dynamic,discover}` | `0.15`/`0.10`/`0.10`/`0.05` | Per-mode floor for the taxonomy-graph pairwise genre-edge check (adjacent tracks). Below floor → **soft demotion**, never a hard reject (a hard gate here detonates the relaxation cascade). |
| `genre_pair_penalty` | `0.5` | Score subtracted from a below-`genre_pair_floor` edge (global, not per-mode). |
| `soft_genre_penalty_threshold_{strict,narrow,dynamic,discover,off}` | `0.82`/`0.70`/`0.73`/`0.20`/`0.20` | A second, independent soft-penalty mechanism: below this per-mode genre-similarity threshold, `final_edge_score *= (1 - strength)`. |
| `soft_genre_penalty_strength_{strict,narrow,dynamic,discover,off}` | `0.40`/`0.30`/`0.15`/`0.10`/`0.10` | Strength for the penalty above. |
| `genre_tiebreak_weight` | `0.05` | Small genre tie-breaker; never rescues a hard-gated candidate. |
| `dj_route_shape` | `ladder` | Route shape of the genre arc (`ladder`, `arc`, `linear`). `dj_bridging.route_shape` overrides it when set. |

> **`max` is the only genre-edge metric shipped.** A soft-cosine alternative
> (`SoftGenrePairSimProvider`) was built and evaluated, then **rejected** — once the sonic space
> dominates selection, `max`'s coarse "share a close tag?" catches egregious disjoint edges just
> as well, and the soft metric's wins didn't replicate. There is no `metric: max|soft` config
> switch anywhere in the code; don't add one without re-reading
> `docs/archive/findings/GENRE_SOFT_METRIC_FINDINGS_2026-06-26.md` first (archived, local-only).

### `dj_bridging` (legacy, default off)

The older genre-waypoint routing (waypoint pooling, IDF-weighted ladder routing, connector bias).
Genre steering supersedes it: with `genre_steering_enabled` the run logs "genre_steering_enabled=True
supersedes dj_bridging_enabled; disabling dj_bridging for this run", the GUI policy owns
`dj_bridging.enabled`, and its waypoint and pooling settings do not act. `dj_bridging.route_shape`
still sets the arc shape. The `dj_union` pooling strategy and the `pooling.k_*`, `step_stride` and
`debug_compare_baseline` keys are retired. Design record:
[`DJ_BRIDGE_ARCHITECTURE.md`](DJ_BRIDGE_ARCHITECTURE.md).

### Other pier-bridge knobs worth knowing

| Key | Shipped default | What it does |
|---|---|---|
| `bridge_floor_{strict,narrow,dynamic}` | `0.10`/`0.05`/`0.02` | Bridge-local gate: `min(sim_to_pier_A, sim_to_pier_B) >= floor`. |
| `weight_bridge_{dynamic,narrow}` / `weight_transition_{dynamic,narrow}` | `0.4`/`0.7` and `0.6`/`0.3` | Edge-score weights: bridge (whole-track fit toward the next pier) vs. transition (the immediate end-of-A/start-of-B "gel"). |
| `segment_pool_max` / `max_segment_pool_max` | `800` / `2400` | Per-segment candidate cap and its ceiling when a segment widens. |
| `corridor_width_percentile_{strict,narrow,dynamic,discover}` | `0.985`/`0.975`/`0.95`/`0.94` | Keyed by `sonic_mode`: the sonic-similarity percentile a track must reach to enter the corridor pool. Higher = narrower. `sonic_mode: off` admits the whole eligible universe. |
| `sonic_admission_percentile_{strict,narrow,dynamic,discover}` | `0.75`/`0.60`/`0.40`/`0.20` | Keyed by `cohesion_mode`: the legacy candidate-pool sonic gate (a near-dead path under corridor pooling). |
| `variable_bridge_length` / `variable_bridge_flex` / `_min_edge` / `_max_flex_segments` | `true` / `2` / `0.30` / `3` | See the collapse-prevention table; the last three are commented in the template. |
| `pier_bridgeability_enabled` / `_floor_t` / `_k` / `_genre_floor` | `true` / `0.30` / `10` / `0.30` | Artist mode: a track seats as a pier only with at least `k` non-seed-artist library neighbors at calibrated `T` >= `floor_t` whose genre cosine to the seed artist's profile is >= `genre_floor`. Clusters whose members all fail contribute no piers; their slots reallocate. |
| `pier_support_enabled` / `_k` / `_demotion_strength` / `_floor` / `_terminal_avoidance` | `true` / `10` / `1.0` / `0.50` / `true` | A pier candidate whose neighborhood within its own artist's catalog is sparse is demoted, never vetoed. `_floor` is diagnostic only. `_terminal_avoidance` avoids seating the lowest-support pier first or last when another order allows it. |
| `instrumental_penalty_weight` | `1.5` | Weight of the Instrumental checkbox's penalty (`weight * voice_prob`). See "Other GUI request settings". |
| `edge_repair.relative_epsilon` | `0.25` | See Edge repair above. |
| `disallow_pier_artists_in_interiors` | `true` | Pier/seed artists never appear inside their own bridge segments. **Segment-local**: it covers a pier's two adjacent bridges only. Keeping an artist out of the *whole* playlist is `max_non_seed_tracks_per_artist`. |
| `max_non_seed_tracks_per_artist` | `null` | Playlist-wide artist cap. The GUI's **Artist diversity: One Each** sets it to `1`; `null` = no cap (weighted diversity only). Every track counts toward it — **explicit seeds, piers and mini-pier waypoints included** (the `non_seed` in the name is historical). Seeds are never dropped to satisfy it: two seeds by one artist both stay, and the generator adds no further track by that artist. Identity is canonical (alias groups merged, a collaboration counts for every participant). Enforced in every selection/recovery path (corridor pool, widening ladder, variable bridge length, tail-DP, edge repair, mini-piers, last-resort greedy) and checked again by final validation (`artist_diversity_violation` → "Playlist degraded"). |
| `disallow_seed_artist_in_interiors` | `false` (file default) — **artist mode always disallows regardless of this key** | Whether the seed artist can appear in bridge interiors for multi-seed mode. |
| `progress.enabled` / `.monotonic_epsilon` / `.penalty_weight` | `true` / `0.05` / `0.15` | Penalizes "teleporting"/bouncing via projection onto the pier-A→pier-B direction. |
| `progress_arc.enabled` | `false` | Optional progress-arc shaping (linear/arc target curve), layered on `progress`; off, no clear win found. |
| `duration_penalty.enabled` / `.weight` | `true` / `0.30` | Geometric penalty on bridge candidates much longer than the pier tracks (separate from the candidate-pool duration penalty, which runs earlier in the pipeline). |
| `infeasible_handling.guarantee_feasible` / `.greedy_genre_weight` | live | Terminal last-resort placement. The rest of `infeasible_handling` is retired (see "Retired keys"); the corridor widening ladder (`corridor_widen_step`, `corridor_widen_attempts`, `corridor_widen_improvement_epsilon`, plus beam and pool doubling) is the only per-segment recovery. |
| `audit_run.enabled` | `false` | Opt-in markdown run-audit report under `docs/run_audits/` (`--audit-run` CLI flag also enables it). |
| `emit_selected_edge_audit` | not set (default `false`) | Diagnostic per-edge log block (`T`, `T_centered_cos`, `bridge`, `trans_beam`, etc.) — see `PLAYLIST_ORDERING_TUNING.md` for how to read it. |

---

## `playlists.genre_similarity` (top level)

Distinct from `ds_pipeline.genre_similarity.source` above — this block feeds the mode presets
and the legacy hybrid-embedding weighting.

| Key | Shipped default | What it does |
|---|---|---|
| `enabled` | `true` | Master switch. |
| `weight` / `sonic_weight` | `0.50` / `0.50` | Genre vs. sonic weight in the hybrid score; overwritten by `genre_mode`/`sonic_mode` presets when those are set. |
| `min_genre_similarity` | `0.35` | Absolute floor — rollback path; inert while `admission_percentile` > 0. |
| `admission_percentile` | preset per `genre_mode` (strict 0.75 / narrow 0.60 / dynamic 0.40 / discover 0.20) | Adaptive floor over the POSITIVE genre-sim mass (admit top 1-p of genre-affine tracks); the live gate since 2026-07-04. Set explicitly to override the preset. |
| `method` | `ensemble` | Similarity method. |
| `broad_filters` | long list (decades, `rock`/`pop`/`indie`/..., vocalist/nationality tags, `live`/`demo`/`remix`/... quality tags) | Tags excluded from genre matching/gating — the corpus-wide "too common to be signal" list (Layer 2 commitment #12, "rare > common"). |

---

## `logging`

Console and file levels are not config keys: use `--log-level` / `--debug` / `--quiet` / `--log-file`
on the CLI, or the `LOG_LEVEL` and `LOG_FILE` environment variables. `logging.level` and
`logging.file` are retired. See [`LOGGING.md`](LOGGING.md).

| Key | Shipped default | What it does |
|---|---|---|
| `playlist_logs.enabled` | `true` | One log file per generation under `playlist_logs.dir`, full DEBUG detail regardless of console level. `false` writes none. |
| `playlist_logs.dir` | `logs/playlists` | Per-playlist log directory. |
| `playlist_logs.retention_days` | `30` | Files older than this are removed after each generation. |
| `playlist_logs.level` | `DEBUG` | Level captured in the per-playlist file. |
| `analyze_logs.enabled` / `.dir` / `.retention_days` / `.level` | `true` / `logs/analyze` / `30` / `DEBUG` | The same for Analyze Library: one file per run. |

---

## Retired keys

Settings that no code reads any more are named in a warning when the browser worker loads the
config: `Config key '...' is RETIRED (...). Remove it from config.yaml.` It prints once per
process. The fix is to delete the keys from `config.yaml`; the template does not carry them. A
long-lived `config.yaml` does not get template updates, so old keys linger there. The retired set
(`src/playlist_gui/worker.py`):

- `candidate_pool`: `candidates_per_artist`, `target_artists`, `max_pool_size`, `min_pool_size`, `seed_artist_bonus`.
- `pier_bridge`: `min_pool_size` (and the per-mode variants), `pooling`, `collapse_segment_pool_by_artist`, `segment_pool_strategy`, and every `infeasible_handling` key except `guarantee_feasible` and `greedy_genre_weight`.
- `pier_bridge.dj_bridging.pooling`: `step_stride`, `debug_compare_baseline`, `k_local`, `k_toward`, `k_genre`, `k_union_max`, and the value `strategy: dj_union`.
- `artist_style`: `per_cluster_candidate_pool_size`, `pool_balance_mode`. `multi_artist.alternation_bonus`. `scoring.gamma`. `embedding.sonic_components`, `embedding.genre_components`.
- `playlists`: `max_tracks_per_artist`, `artist_window_size`, `max_artist_per_window`, `min_seed_artist_ratio`, `min_duration_minutes`, `similar_per_seed`, `dynamic_mode`, `similarity`, `limits`, `similar_artists`, `duration_match`.
- `logging.level`, `logging.file`.

Some keys are still read into the effective-config dump at an inert default (for example
`collapse_segment_pool_by_artist: true`); nothing acts on them. A few more are parsed but have no
effect: `pier_bridge.initial_neighbors_m`, `max_neighbors_m`, `initial_bridge_helpers`,
`max_bridge_helpers`, and `pier_bridge.roam.genre_pair_floor`.

---

## Environment variables

| Variable | Effect |
|---|---|
| `MIXARC_HOME` | Directory holding `config.yaml` and `data/` for an installed app. Order of precedence: `--config` flag, `MIXARC_HOME`, the repo's `config.yaml`, then the per-user config and data directories. |
| `MIXARC_LAN_PASSWORD` | Password (HTTP Basic, user `mixarc`) for the web server. Required to listen on any non-loopback `--host`. |
| `MIXARC_LAN_ADDRESS` | A private IPv4 address; adds a second listener there for phone access while the main one stays on `127.0.0.1`. Needs `MIXARC_LAN_PASSWORD`; ignored with another `--host`. |
| `MIXARC_TIDAL_CLIENT_ID`, `_CLIENT_SECRET`, `_REDIRECT_URI`, `_LAN_REDIRECT_URI`, `_COUNTRY_CODE` | Tidal export credentials (country code defaults to `US`). |
| `MIXARC_MIXCLOUD_ACCESS_TOKEN` | Mixcloud access token for radio features. |
| `PG_WEB_WORKER_CMD` | Command the web server spawns as its worker. |
| `PG_AI_PROVIDER` | Overrides `ai_genre.provider`. |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | Keys for the `anthropic_api` and `openai` enrichment providers. |
| `LASTFM_API_KEY`, `LASTFM_USERNAME`, `DISCOGS_TOKEN`, `PLEX_TOKEN` | Take precedence over the matching `config.yaml` value. |
| `LOG_LEVEL`, `LOG_FILE` | Console level and log file path. |
| `PLAYLIST_DIAG_RECENCY`, `PLAYLIST_DIAG_POOL`, `PLAYLIST_DIAG_SONIC` | Extra diagnostic logging for recency filtering, pool construction and sonic admission. |
| `PLAYLIST_DIAG_REPAIR_REFUSALS=1` | Log every edge-repair refusal, not just the summary. |
| `PLAYLIST_WATCHED_ARTISTS` | Comma-separated artists to trace through pool and beam logs. |

---

## `artifacts.sonic_variant_override`

Top-level section, absent by default (commented out in `config.example.yaml`).

MuQ is now the **sole** sonic embedding — SP-B removed the MERT and hand-built tower
(`rhythm`/`timbre`/`harmony`) code paths from `src/` entirely (archived, not deleted:
`data/archive/mert_2026/`). There is consequently **no `tower_weights` / `transition_weights`
config surface anymore** — both keys were deleted from `config.example.yaml` and the code
(`core.py` hardcodes the transition-weight lookup to `None`, and `TRANSITION_CALIB_BY_VARIANT`
now has a single `"muq"` entry). If you see either key referenced in an older doc or a stale
`config.yaml`, it's dead — don't re-add it.

```yaml
# artifacts:
#   sonic_variant_override: muq
```

- `sonic_variant_override` **wins over** the artifact-declared `X_sonic_variant` key when set.
  `analyze_library.py`'s own default is also `muq` now (`... or "muq"`), so leaving this key
  entirely absent already resolves to MuQ — the commented-out example is a seam for a **future**
  sonic variant (auditioning a new embedding) without re-baking the artifact's other keys, not a
  live rollback to something else.
- **A configured-but-missing `X_sonic_<variant>` key raises at load** — never a silent fallback
  (Layer 4's "a configured knob that can't act is a startup error").
- See `ARCHITECTURE.md`'s Sonic feature space section and `DESIGN_RATIONALE.md`'s "MuQ" entry for
  why MuQ replaced MERT (contrastive objective beats a bigger acoustic SSL model on fine-grained
  soundalike triplets: 86–89% vs MERT's 73%).

---

## See also

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — system map; the three-layer defaults framing referenced
  throughout this doc is defined there.
- [`PLAYLIST_ORDERING_TUNING.md`](PLAYLIST_ORDERING_TUNING.md) — tuning recipes and how to read
  the selected-edge audit log.
- [`DESIGN_RATIONALE.md`](DESIGN_RATIONALE.md) — why each lever above exists, with the
  experiments and rejected alternatives.
