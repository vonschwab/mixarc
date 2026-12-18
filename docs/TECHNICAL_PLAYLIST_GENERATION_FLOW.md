# Technical Playlist Generation Flow

**Purpose:** the code-level walkthrough of a single playlist generation, end to end. It cites
files and function names, not line numbers; grep the function.

This is the layer-2 companion to [`ARCHITECTURE.md`](ARCHITECTURE.md) (the orientation map —
read that first if you're new) and a sibling to [`DESIGN_RATIONALE.md`](DESIGN_RATIONALE.md)
(the **why** — experiments, results, rejected alternatives). This doc states **what runs, in
what order, in which file** for one generation. Where a mechanism is itself a deep subsystem
with its own document — the beam search, the weak-edge cascade knobs, genre data authority — this
doc describes it at the depth needed to follow the call chain and points to the deep-dive rather
than duplicating it.

> **Framing.** Multi-pier seed generation (2+ seeds, beam-searched bridges between them) is
> production and is the frame of this walkthrough. **Artist mode is one entry point that produces
> piers**, not a separate engine: an artist-mode request clusters one artist's catalog into piers
> and then hands off to the exact same pier-bridge builder a multi-seed request uses. Single-seed
> requests are the degenerate case (one pier, used as both start and end — an "arc"). There is
> only one playlist-construction engine in this codebase: `generate_playlist_ds`
> (`src/playlist/pipeline/core.py`) always takes the pier-bridge path.

| Doc | Covers |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | System map: offline pipeline, sonic space, genre, the four mode axes, GUI wiring. |
| **This doc** | Code-level walkthrough of one generation, phase by phase, by file and function. |
| [`DJ_BRIDGE_ARCHITECTURE.md`](DJ_BRIDGE_ARCHITECTURE.md) | Deep-dive on the beam's internal scoring math. **Caveat:** it documents the optional, off-by-default `dj_bridging` vector-mode/IDF/coverage genre-waypoint system (`dj_bridging.enabled: false` in `config.example.yaml`) — a *different*, older genre-routing lever than the taxonomy arc-steering described in Phase 5 below, which is what actually runs by default today. Read it for beam mechanics (pooling, scoring shape); don't take its genre-routing description as the current default. |
| [`DESIGN_RATIONALE.md`](DESIGN_RATIONALE.md) | Why each current method was chosen over the alternative that was tried. |
| [`PLAYLIST_ORDERING_TUNING.md`](PLAYLIST_ORDERING_TUNING.md) | Knob-by-knob tuning recipes for everything in Phases 5–6. |
| [`CONFIG.md`](CONFIG.md) | Full config key reference. |

---

## Phase 1 — Entry, config, and the CLI/policy split

There are two entry points, and they **do not go through the same config-derivation code**:

### 1.1 CLI (`main_app.py`)

`main()` (`main_app.py`) parses argparse flags — `--artist` / `--genre` (mutually exclusive,
`main_app.py`), `--track`, `--anchor-seed-ids`, `--tracks` (default 30), `--cohesion-mode`,
`--genre-mode` / `--sonic-mode` / `--pace-mode`, `--mode` (quick preset), and the `--pb-*`
experiment flags (`main_app.py`). Two flags that used to exist do **not**: there is no
`--seeds` (seed-track mode is GUI/worker-only — `GenerateMode = Literal["artist", "genre",
"seeds", "history"]`, `src/playlist/request_models.py`) and no `--sonic-variant` (the CLI
variant selector was retired with the towers/MERT removal; the sonic space is chosen in
`config.yaml` only, see Phase 2). `--pace-mode` also has one fewer choice than the other three
axes — `strict|narrow|dynamic|off`, no `discover` (`main_app.py`).

`PlaylistApp.__init__` (`main_app.py`) loads `Config(config_path)` (`src/config_loader.py`),
which on construction: loads the YAML, calls `_apply_mode_presets()` (resolves `genre_mode` /
`sonic_mode` / `pace_mode` strings into weights/floors via `mode_presets.py`), `_validate_config()`,
and `_publish_artifact_settings()` (config_loader.py) — the last one is Phase 2's entry
point.

CLI mode overrides are applied **directly onto the config dict**, not through a policy layer:

```python
# main_app.py
playlists_cfg = app.generator.config.config.setdefault('playlists', {})
if genre_mode:
    playlists_cfg['genre_mode'] = genre_mode
if sonic_mode:
    playlists_cfg['sonic_mode'] = sonic_mode
if pace_mode:
    playlists_cfg['pace_mode'] = pace_mode
if genre_mode or sonic_mode:
    apply_mode_presets(playlists_cfg)
```

This means the CLI **skips** every translation the policy layer does for the web path: recency
enable/lookback → `playlists.recently_played_filter.*`, artist-spacing preset →
`ds_pipeline.constraints.min_gap`, and tag-steering tags → `pier_bridge.tag_steering_tags` are all
policy-only (§1.2). A CLI run either sets these directly in `config.yaml`, or doesn't get them.

`GeneratePlaylistRequest.from_cli_args` (`main_app.py`, `src/playlist/request_models.py`)
normalizes the parsed args into one request object; `mode` dispatches to
`run_single_artist` / `run_single_genre` (`main_app.py+`).

### 1.2 Worker / web entry — the policy layer

The browser GUI never talks to `main_app.py`. It POSTs to FastAPI (`src/playlist_web/app.py`),
which calls the policy layer **before** building overrides for the worker:

```python
# src/playlist_web/app.py
policy = derive_runtime_config(ui, seed_artist_keys=seed_artist_keys)
...
overrides = policy.overrides
```

`derive_runtime_config` (`src/playlist_gui/policy.py`) is a pure function: `UIStateModel` in,
`PolicyDecisions` (overrides + human-readable notes) out. It resolves the four axes, tag-steering
chips (**capped at 3**), the Oops-All-Bangers sonic/pace baseline override, recency
enable/lookback/min-playcount, artist-spacing → `min_gap` via `SPACING_MAP`, One Each
(`artist_diversity_mode: one_per_artist` sets a playlist-wide cap of one track per artist), the
seed ordering (`seed_auto_order` → `dj_bridging.seed_ordering` `auto`/`fixed`), and the
`dj_bridging` gating rules (the *legacy* dj_bridging lever from §DJ_BRIDGE_ARCHITECTURE; see 5.3).

`POLICY_OWNED_KEYS` (`policy.py`) is the set of config paths policy **always wins** for,
even over anything the Advanced Panel set — `merge_overrides` enforces this
by deep-merging policy overrides last and then re-asserting each owned key.

> **Trap.** A test/harness that builds `ds_pipeline` overrides by hand and skips
> `derive_runtime_config` will see mode strings as **inert** — this is the multi-pier
> slider-calibration false-negative documented in the `playlist-testing` skill. Always route
> through policy (or the CLI's direct-set path) when exercising modes.

**Saved playlists and replacement memory (web server + worker).** Two small SQLite stores sit
next to `data/radio_history.db`, both under the app's data folder (`home.anchor_dir / "data"`, so
satellites and tests get their own; `data/*.db` is gitignored). The web server owns
`data/saved_playlists.db` (`src/playlist_web/saved_playlists.py`): every finished generation is stored
automatically (newest 200 unedited kept, edited ones never pruned), the browser `PUT`s the edited
playlist to `/api/jobs/{id}/playlist`, and the `replacements` table keeps the NET change per
position (original track vs current) for the listener's taste memory; it outlives the playlist. The job
list endpoints read the store, so jobs and edits survive a restart; `DELETE /api/jobs` keeps edited
playlists. The write runs in a thread, off the event loop and off the worker bridge's read loop. The
worker owns `data/replacement_context.db` (`src/playlist_gui/replacement_context.py`, newest 300): ids and
scalars only (artifact path, original track ids, candidate-pool track ids with Radio exclusions already
applied, transition scoring scalars, floor, artist rules). On a cache miss `find_replacement_suggestions`
rebuilds its cache from it, reloading BPM and the artifact, so Replace works after a restart and an artifact
rebuilt since still resolves. The web server tells the worker both paths in the command, so a command
that names none (CLI, tests) writes nothing. Spec:
`docs/superpowers/specs/2026-12-16-saved-playlists-replacement-memory-design.md`.

### 1.3 Tag-steering wiring (artist mode)

Tag-steering chips are the seed artist's own published genres, fetched via
`GET /api/genres/for_artist` (`app.py` → `authority.resolved_genres_for_artist`,
`src/genre/authority.py` — excludes `inferred_family` hub genres, top 12). Selected tags
(≤3) flow `UIStateModel.steering_tags` → `policy.py` →
`overrides["playlists"]["ds_pipeline"]["pier_bridge"]["tag_steering_tags"]`. This is a **web-only**
override; the CLI has no equivalent flag. See Phase 4.3 for what it does to the candidate pool and
Phase 3.1 for the pier-side lever.

**Seed mode** offers the same chips through its **genre lean** popover, listing the staged seeds'
genres most common first (`POST /api/genres/for_tracks` → `authority.genre_track_counts`). The tags
travel the same path. Because the piers are the user's seeds, the lean comes from tag-leaning
waypoints and a gentle beam nudge instead of pier selection
(`docs/PLAYLIST_ORDERING_TUNING.md` Knob 6d).

---

## Phase 2 — Loading the artifact bundle (MuQ, the sole sonic space)

### 2.1 Publishing the variant override

`Config._publish_artifact_settings` (`config_loader.py`) reads
`artifacts.sonic_variant_override` and calls `set_sonic_variant_override` (`src/features/
artifacts.py`), which stashes it in a process-wide global and clears the bundle cache if it
changed. The GUI worker does the same at startup (`src/playlist_gui/worker.py`) so both
entry points resolve the same sonic space without threading the override explicitly through every
call site.

### 2.2 `load_artifact_bundle`

Called from `generate_playlist_ds` (`src/playlist/pipeline/core.py`). The public function
(`artifacts.py`) resolves the override (explicit param > process-wide global) and delegates
to an `lru_cache(maxsize=2)`-wrapped loader (`artifacts.py`) — a single generation calls
this 3–7 times with the same path, and the cache collapses that into one NPZ decode.

Today the system has **one sonic embedding: MuQ** (`OpenMuQ/MuQ-MuLan-large`, 512-d, contrastive
audio-text, post-processed with `center_l2`). The hand-built rhythm/timbre/harmony towers and the
MERT embedding that replaced them were both deleted (archived under `data/archive/mert_2026/`); see
`ARCHITECTURE.md` § Sonic feature space and `DESIGN_RATIONALE.md` for the towers → MERT → MuQ arc.
`sonic_variant_override` defaults to `"muq"` when unset (`analyze_library.py`, `... or
"muq"`), and the artifact itself declares `X_sonic_variant="muq"` — override, artifact declaration,
and `config.yaml` all agree today.

### 2.3 Missing-key raise (a configured knob that can't act is a startup error)

```python
# artifacts.py
if sonic_variant_override:
    variant_key = f"X_sonic_{sonic_variant_override}"
    if variant_key not in data:
        raise ValueError(
            f"artifacts.sonic_variant_override='{sonic_variant_override}' is configured "
            f"but artifact {artifact_path} has no '{variant_key}' key. A configured knob "
            "that cannot act is a startup error — remove the override or fold the "
            "variant into the artifact first."
        )
```

If no override is set, the artifact-declared variant is used the same way, with a **warning**
(not a raise) falling back to plain `X_sonic` only if the declared variant's key is genuinely
absent (`artifacts.py`) — a legacy-artifact accommodation, not the normal path. Segment
matrices (`X_sonic_start/mid/end`) resolve the same variant-aware way, with a fallback to legacy
segment keys logged at INFO (`artifacts.py`).

For MuQ, an optional `<artifact stem>_muq_endpoints_10s.npz` companion in the same directory
supplies the exact intro and outro embeddings. Analyze Library's MuQ stage publishes it after
checking endpoint coverage independently from the middle-clip cache. The cached loader validates its model and
window length, aligns by track ID, and applies the artifact's existing MuQ transform. The middle
and whole-track vectors still come from the base artifact. Rows missing from the scan use their
whole-track vectors, and the loader logs coverage. Artifact and genre rebuilds leave this companion
in place. Removing the companion restores the legacy segment matrices on the next load.

### 2.4 What's in the bundle

`ArtifactBundle` (`artifacts.py`) carries, beyond the sonic matrices: `X_genre_raw` /
`X_genre_smoothed` (sparse tag-space matrices), `X_genre_dense` + `genre_emb` (the PMI-SVD dense
sidecar used for admission gating and genre steering), and the layered-graph shadow matrices
(`X_genre_leaf_idf`, `X_genre_family`, `X_genre_bridge`, `X_facet` + their vocabularies) used by
diagnostics and taxonomy steering. `sonic_pre_scaled=True` signals "this matrix is already the
final per-track vector, don't re-transform it" — read by `setup_embedding`
(`src/playlist/pipeline/embedding_setup.py`) to skip a spurious re-scale.

---

## Phase 3 — Seed → pier resolution

Two independent mechanisms decide which tracks become piers, and a third orders them.

### 3.1 Medoid clustering (`artist_style`) — artist mode only

When `playlists.ds_pipeline.artist_style.enabled` is true, `create_playlist_for_artist`
(`src/playlist_generator.py`) clusters the seed artist's own catalog into piers instead of
using a single seed track:

1. Build `ArtistStyleConfig` from `ds_cfg.get("artist_style", {})` (`playlist_generator.py–
   1747`) — includes `medoid_energy_weight`, `medoid_popularity_weight` (Last.fm hit bias), and
   `medoid_tag_weight` (`playlist_generator.py`, read from
   `pier_bridge.tag_steering_pier_weight`, default 0.3 — **the pier-side tag-steering lever**,
   applied inside cluster scoring at `src/playlist/artist_style.py` only when a
   `steering_target` is supplied and `medoid_tag_weight > 0`).
2. `cluster_artist_tracks` (`artist_style.py`) clusters and picks one medoid per cluster
   (`medoid_top_k` per cluster, `playlist_generator.py`). **Pier-support demotion**
   (Phase 2 Task 3): each cluster's candidate scoring also folds in a continuous rank penalty —
   `compute_within_artist_support(X_norm, artist_indices, pier_support_k=10)` scores every
   candidate by mean cosine similarity to its own `k` nearest tracks BY THE SAME ARTIST, normalized
   by the artist's median; `_support_penalty(support, pier_support_demotion_strength=1.0)` then
   demotes below-typical candidates (`max(0, 1-support) * strength`, never promotes, never excludes)
   inside `_medoids_for_cluster`'s existing combined score. This is what stops a sonically
   off-character track from a seed artist's own catalog (e.g. an outlier EP cut) from winning a
   medoid slot when a more representative alternative is competitive. `pier_support_enabled` (True)
   is the master switch; `pier_support_demotion_strength: 0.0` reproduces pre-Task-3 behavior
   byte-for-byte. `cluster_artist_tracks`'s return signature carries a 5th value,
   `support_by_index`, consumed by ordering (next step) and diagnostics. If every candidate in a
   cluster is below `pier_support_floor` (0.50, diagnostic-only), the best-available candidate is
   kept anyway and a `Pier support: cluster N has NO candidate with typical support` WARNING fires
   — never a hard filter.
3. If `popular_seeds_mode == "fire"`, the cluster medoids are overridden outright by
   `select_popular_piers` — pure top-N Last.fm hits, no clustering (`playlist_generator.py–
   1898`).
4. `order_clusters` (`artist_style.py`) orders the medoids; the result is capped to
   `target_pier_count` (`playlist_generator.py`) and becomes `anchor_seed_ids` fed
   into `generate_playlist_ds`. **Arc-aware terminal avoidance** (Phase 2 Task 3, see 3.3) then runs
   as a tie-break on top of this ordering when `pier_support_terminal_avoidance` is on.

> **Shipped default.** `config.example.yaml` ships `artist_style.enabled: true`, so artist mode
> clusters the catalog into piers. With it off, artist mode uses the per-seed pier path of 3.2.

### 3.2 Named genre and seed requests

Named-genre requests resolve the published genre and its taxonomy descendants before scoring audio.
Sonic character uses artist-balanced reference tracks to fit a regularized classifier against
neighboring published genres in MuQ space. Artist-disjoint fits prevent direct artist matches from
standing in for genre fit. A separate preference rewards artists with genre releases. Discovery
candidates must clear both the classifier margin and the similarity to genre references.

The resulting shortlist is a hard scope for ordering, including repair and automatic replacement.
The generator applies library and recency exclusions before it selects automatic anchors.
When the evidence cannot support a model, the shortlist uses published genre members. A thin
shortlist can use an artist-distinct short route with the shared calibrated transition score.
The Related genres option uses the taxonomy-neighbor scope and its existing relaxation ladder.

When `artist_style.enabled` is false, or for genre mode / seed mode / a
single explicit seed, piers come directly from the request: the primary `seed_track_id` plus any
`--anchor-seed-ids` (CLI) or explicit seed list (GUI seed mode). `resolve_pier_seeds`
(`src/playlist/pipeline/pier_resolver.py`, called at `pipeline/core.py`) maps those
track_ids to bundle indices, dedupes by `(artist, title)` track key, and guarantees the primary
seed is present (inserting it at position 0 if a caller's anchor list omitted it).

### 3.3 Pier ordering

Inside `build_pier_bridge_playlist` (`src/playlist/pier_bridge_builder.py`), the seed-plan stage
(`plan_seeds`, `src/playlist/pier_bridge/stage_seed_plan.py`) calls
`_order_seeds_by_bridgeability` (`src/playlist/pier_bridge/seeds.py`) to reorder the resolved
piers to maximize bridgeability: **exhaustive permutation search for ≤6 seeds**, greedy
nearest-neighbor for more. The per-pair score is the **whole-track** cosine between the two piers
(`_compute_bridgeability_score`), optionally blended with sonic and genre cosine
(`dj_seed_ordering_weight_{bridge,sonic,genre}`). Seed ordering and tag-anchor placement
(`anchor_placement.place_anchors_in_gaps`, which reuses the same score) never look at intro/outro
vectors: piers are not adjacent in the playlist, so one pier's endpoints say nothing about a
handoff. When `roam_corridors_enabled` is set the objective switches from *sum* of pair scores to
*min* (the weakest link is what matters, not the average).

**Seed locks.** In seeds mode the listener can pin a seed with the **First** or **Last** button
(request field `seed_positions`, `{seed track id: position}`, `0` first, `-1` last;
`GeneratePlaylistRequest.seed_positions` in `request_models.py`, passed down as `seed_locks`).
`pier_bridge/seed_locks.py::resolve_seed_slots` validates the locks against the ordered seeds and
returns a notice for each one it cannot honor (out of range, two seeds on one slot, not a seed of
this run); those are logged as warnings and shown to the listener, never fatal. After assembly the builder also
checks that every honored lock sits at its slot in the finished playlist; a miss is logged as an
error and shown the same way. `seeds.py::_order_with_locks`
then places the unlocked seeds for the best flow around the pinned ones (exact up to 10 free seeds,
greedy beyond); with the fixed seed ordering, `apply_locks_to_fixed_order` keeps the given order
and moves only the locked seeds. Bridge tracks, mini-pier waypoints and tag anchors are inserted
only *between* seeds, so a seed locked first is track 1 and one locked last is the final track.

A single seed becomes both start and end pier — an **arc** — by duplicating it
(`pier_bridge/stage_seed_plan.py`, `is_single_seed_arc`), producing one segment instead of zero.

**Arc-aware terminal avoidance** (Phase 2 Task 3, artist mode only —
`reorder_avoiding_low_support_terminal`, `artist_style.py`): once medoids are ordered and
capped to `target_pier_count` (`_cap_order`, `playlist_generator.py`, and the two other
ordering branches — tag-steering's `order_clusters` call and the direct legacy-path branch), the
pier with the lowest `support_by_index` value is checked against both terminal seats (index 0 and
-1). If it sits at a terminal seat, every alternate `order_clusters(start=...)` walk over the
*same* pier set (same greedy nearest-neighbor algorithm, different start node) is tried in order;
the first one that seats the low-support pier in the interior wins — logged as `Arc-aware
ordering: moved the lowest-support pier off the terminal seat`. This is a **tie-break, not an
override**: it never invents a topology `order_clusters` couldn't already produce, and it's a pure
no-op (original order kept) with `<3` piers or when no alternate walk avoids the terminal seat —
gated on `pier_support_terminal_avoidance` (True).

Structural mini-pier insertion (SP3) happens *after* this ordering step, splitting long segments
by pinning extra waypoint piers — that's part of anti-sag scoring, covered in Phase 6.1. Mini-pier
waypoint selection is **not** support-aware (deliberately, Phase 2 Task 3 decision) — a bridge
candidate isn't the seed artist's own catalog, so within-artist support has no meaning there; see
`docs/DESIGN_RATIONALE.md`.

### 3.4 Artist-link resolution (aliases & sibling projects)

Automatic normalization (the identity keys used across Phases 3–5) can't know that "Smog" is Bill
Callahan or that "(Sandy) Alex G" is "Alex G" — the strings are unrelated. A user-curated
`data/artist_aliases.yaml` (edited in the GUI's **Artist Links** tab) supplies that knowledge as a
**runtime resolution layer** — no `metadata.db` or artifact writes, and an empty/absent file is a
bit-for-bit no-op. `src/playlist/artist_aliases.py` loads it (LRU-cached, busted on GUI save) and
exposes `resolve_alias(key)` + `sibling_group_of(value)`. Two link types:

- **Alias** (same act, different spelling): full identity merge. `resolve_alias` maps every
  member's normalized key to one group key, applied at each identity chokepoint —
  `_artist_indices_in_bundle` (seed/pier gathering + Fire rows, `artist_style.py`),
  `normalize_primary_artist_key` (the beam/bridge semantic key, `identity_keys.py`), the
  candidate-pool per-artist cap (`candidate_pool.py`), and the Fire popularity cache
  (`popularity_runner.py`, which then fetches + merges every member's Last.fm top tracks). Seeding
  one name pulls the other's tracks and counts them as one artist everywhere.
- **Sibling** (one person, distinct projects): the projects stay **independent** — own per-artist
  budget, own seed/Fire catalog — but may not be placed within `min_gap` of each other, via a
  parallel `used_sibling_groups` set in the beam that mirrors the `used_artists` mechanism
  (Phase 5.4).

Each member is registered under **both** normalization families (`normalize_artist_key` structural +
`identity_keys._primary_artist_key_raw` semantic), since the two produce different strings for the
same name. The builder must use the *raw* semantic key, not `normalize_primary_artist_key` (which
itself applies `resolve_alias`), or loading a non-empty map recurses.

> **Known v1 limitations (Plan-1b backlog).** Sibling spacing (`min_gap`) is enforced at the beam
> admission gate — the same best-effort strength as normal artist `min_gap`; tail-DP and
> guaranteed-fill are not sibling-aware. The one hard sibling rule is **never directly adjacent**
> (siblings may share a playlist): edge repair and the manual Replace window refuse a candidate
> that shares a sibling group with the track before or after its slot (`sibling_adjacent`, in the
> `Edge repair decisions: ... refusal_reasons` tally; seed and pier neighbours count), edge delete
> checks sibling keys when it compresses a gap, and post-order validation warns on an adjacent pair
> (`sibling_adjacent_violation`; two adjacent seeds are the user's choice). Full design + backlog:
> `docs/archive/superpowers/specs/2026-07-09-artist-alias-linking-design.md`.

---

## Phase 4 — Candidate pool construction (`build_candidate_pool`)

`build_candidate_pool` (`src/playlist/candidate_pool.py`) is called once per generation
(twice if the Oops-All-Bangers relax-to-fill cascade needs a rebuild) from a closure in
`pipeline/core.py`. It admits tracks against **three independent axes** — sonic, genre,
pace — plus the tag-steering pool lever, and returns a ranked, capped pool.

### 4.1 The ranking embedding vs. the gating spaces

Two different vector spaces are in play, and it's easy to conflate them:

- **`embedding`** (the function's primary argument) is a legacy 32+32-dim PCA-reduced hybrid of
  sonic and genre (`setup_embedding` → `build_hybrid_embedding`,
  `src/similarity/hybrid.py`), built once per run in `pipeline/embedding_setup.py`. Its
  cosine to the seed(s) (`seed_sim_all`, `candidate_pool.py`) is the base ranking score
  used for per-artist ordering and pool truncation.
- **Admission floors** are computed separately against the *actual* current sonic/genre spaces:
  raw `X_sonic` (MuQ) cosine for the sonic hard floor (`candidate_pool.py`), and the dense
  PMI-SVD `X_genre_dense` sidecar (preferred) or sparse raw/smoothed cosine for the genre floor
  (`candidate_pool.py`).

### 4.2 Sonic admission

`sonic_seed_sim` = max-over-seeds cosine on raw `X_sonic` (`candidate_pool.py`). The gate
is either a fixed floor (`cfg.min_sonic_similarity`) or, when `sonic_admission_percentile` is set,
a **per-seed adaptive percentile floor** — distribution-relative, so it survives embedding
rebuilds instead of hardcoding a cosine value calibrated for a since-replaced space
(`candidate_pool.py`). A duration penalty/cutoff (geometric curve vs. median seed
duration, hard-excludes beyond `duration_cutoff_multiplier`) is applied to `seed_sim_all` before
any floor (`candidate_pool.py`).

### 4.3 Genre admission (+ the tag-steering pool lever)

When `X_genre_dense` is available, the dense path is preferred (`candidate_pool.py`):
either a **centroid** aggregate (mean of all seed dense vectors, the default) or a **per_seed**
union-of-neighborhoods aggregate (each seed contributes its own floor; a track passes if it clears
*any* seed's floor). Tag-steering forces `centroid` even if `per_seed` was requested
(`candidate_pool.py`, `core.py`) because the steering blend only makes sense
against one target vector.

The **tag-steering pool lever** blends the resolved tag target into the admission centroid:

```python
# candidate_pool.py
if steering_target is not None:
    _blend = float(np.clip(steering_blend, 0.0, 1.0))
    _steered = (1.0 - _blend) * seed_dense + _blend * np.asarray(steering_target, ...)
    ...
    seed_dense = _steered / _steered_norm
```

`steering_blend` defaults to 0.5 (`tag_steering_pool_blend`, `config.example.yaml`);
`steering_target` is resolved once per run in `pipeline/core.py` via
`src.playlist.tag_steering.resolve_tag_steering_target` — no tags selected means `steering_target
is None` and this whole block is a no-op (byte-identical to legacy). The dense genre admission
floor is itself either fixed (`min_genre_similarity`) or an adaptive percentile
(`genre_admission_percentile`) computed against the (possibly steered) centroid's similarity
distribution (`candidate_pool.py`).

### 4.4 Pace admission

Two independent hard gates, both log-distance based (`src/playlist/bpm_axis.py`):

- **BPM** (`candidate_pool.py`): rejects candidates whose log-BPM distance to the nearest
  seed exceeds `bpm_admission_max_log_distance`, *unless* BPM is missing (NaN) or
  `tempo_stability` is below `bpm_stability_min` — a beatless/ambient track's BPM reading is
  meaningless, so low-stability tracks bypass the gate rather than being wrongly rejected or
  wrongly admitted on a garbage BPM.
- **Onset rate** (`candidate_pool.py`): same log-distance mechanism, **NaN-only** bypass
  (no stability escape hatch — onset rate is the more trustworthy beat-presence signal on
  beatless material; see `DESIGN_RATIONALE.md`).

Tracks rejected *only* by these bands (not by sonic/genre) can be re-admitted by
`select_energy_rescue` (`src/playlist/energy_rescue.py`, called at `candidate_pool.py`),
evenly spaced across the sorted arousal distribution, up to `pace_rescue_k_energy` (0 in `dynamic`
mode — off by default; active in `strict`/`narrow`).

**Pace override plumbing (Phase 2 Task 4 fix).** `resolve_pace_mode(mode, overrides=...)`
(`mode_presets.py`) previously received no `overrides` argument at its `pipeline/core.py` call
site — a config value under `playlists.ds_pipeline.candidate_pool.*` or
`playlists.ds_pipeline.pier_bridge.*` for a pace-preset field (e.g.
`bpm_bridge_max_log_distance`, `energy_arc_band`, `pace_rescue_k_energy`) could never reach the
resolved preset; it was a dead outlet regardless of what `config.yaml` said. `_resolve_pace_overrides`
(`pipeline/core.py`) fixes this: it builds one flat override dict from two sources —
`_PACE_CANDIDATE_POOL_OVERRIDE_KEYS` (admission-side fields, which already had a real
`candidate_pool.*` override honored by `default_ds_config` but were being silently clobbered by
this module's later `replace(cfg.candidate, ...)` call — sourcing them here restores that override
instead of losing it) and `_PACE_PIER_BRIDGE_OVERRIDE_KEYS` (bridge-side + energy fields, previously
dead in both directions) — and passes it into `resolve_pace_mode` at `pipeline/core.py`. Only
numeric (non-bool) values are forwarded, so a malformed config value falls back to the preset
default rather than corrupting the resolved settings dict. All per-mode pace band knobs in
`PLAYLIST_ORDERING_TUNING.md` Knob 5 are yaml-reachable as a result, including
`pace_rescue_k_energy` (previously silently dead via the same missing-`overrides=` outlet, revived
as a side effect of this fix).

### 4.5 Diversity + recency (pre-order, never post-order)

Before this stage, `LocalLibraryClient.get_all_tracks` reuses a bounded process-local
snapshot (`src/library_snapshot.py`). A dedicated read-only SQLite connection's
`PRAGMA data_version` invalidates it on commits, including scans and blacklist edits.
Returned dictionaries are copied so caller annotations cannot alter a later request.
The first read retains the existing query and ordering; no production index or schema
change is required.

Runtime Last.fm history (`src/lastfm_client.py`, `src/lastfm_history.py`) skips refresh
for a fresh complete cache (default 60 seconds). Other refreshes share a soft deadline
(default 5 seconds), poll cancellation, and fall back to available history with a
freshness warning. Pagination fixes both time bounds. Failed pages never advance the
persistent checkpoint; pending pages resume within the worker process, and completion
records the original coverage end rather than the later save time. Restarting the
worker loses only pending work and retries from the last complete cache.
To refresh before each playlist, set `lastfm.history_cache_ttl_s` to `0` and
`lastfm.defer_history_refresh` to `false`. Setting `lastfm.history_refresh_budget_s`
to `0` as well disables the overall deadline and starts a new lookup if a pending
window ends before the current request.

The pool itself carries no per-artist cap: `build_candidate_pool` ranks artists but no longer
truncates (the `candidates_per_artist`, `target_artists`, `max_pool_size`, `min_pool_size` and
`seed_artist_bonus` knobs are retired and warn at startup). Artist diversity is enforced by the
beam — one track per artist per segment plus cross-segment `min_gap` (Phase 5.4) — and, when the
**One Each** checkbox is on, by a playlist-wide cap of one track per artist.

**Recency exclusion never happens inside `build_candidate_pool`.** It happens earlier, in
`restrict_bundle` (`src/playlist/pipeline/bundle_restrict.py`), which masks
`excluded_track_ids` (recently-played Last.fm keys, resolved in `playlist_generator.py`)
out of the bundle *before* the pool is ever built — a hard architectural rule (see CLAUDE.md's
"don't re-introduce post-order recency filtering" gotcha): seed tracks at pier positions may be
recently played but are explicitly requested, so recency must never re-filter after ordering.
The sliced bundle keeps its track durations (`restrict_bundle` slices them with every other
per-track array), so the long-track penalty and duration cutoff (4.2) act in a run that excludes
tracks exactly as they do in one that does not.

The browser's **Radio channel** selection loads the channel's programming rules and finalized
history from `data/radio_history.db` (`src/radio_programming.py::build_programming`, called by
the worker). Two independent rules each produce a set of library track IDs:

- **Artist rotation**: every library track whose canonical artist identities
  (`resolve_canonical_artist_keys`, the same resolver One Each uses) intersect those of the
  channel's last N finalized episodes (default 1).
- **Track cooldown**: tracks that aired on the channel within the cooldown (default 90 days),
  matched by track ID or by normalized artist and song credits.

Their union, minus explicit seed overrides, becomes `PlaylistGenerator.radio_excluded_track_ids`.
That one set is masked out of the bundle before automatic seed selection and candidate pooling,
so corridor pools, widening, variable bridges, mini-piers, tail-DP and edge repair can only
choose from eligible tracks; no stage re-admits an excluded one. Freshness is a separate set and
a separate switch. An explicit seed that conflicts with a rule is kept as a recorded override
when the channel allows overrides (it frees that track only), and otherwise fails the run with
the conflict named. A run that cannot build under the rules fails with the same diagnostic; the
rules are never relaxed. After ordering, `RadioProgramming.review` reports artist overlap, track
overlap, intentional overrides and unexpected violations. Generation only reads the history: an
episode enters it when it is marked as aired. The export checks the channel's rules again for
episodes finalized after generation while preserving the approved track order.

### 4.6 Oops-All-Bangers popularity gate (brief)

Separate from `popular_seeds_mode` (Phase 3's *pier* selection lever), `popularity_mode` gates
*pool admission*: `on`/`oops` hard-exclude below a Last.fm popularity-rank cutoff plus a beam soft
penalty. If the gated pool is too small, a relax-to-fill cascade loosens sonic → pace → genre →
popularity (in that order, popularity last — the only purity-breaking rung) and rebuilds
(`pipeline/core.py`). Off by default; see `ARCHITECTURE.md` and `CONFIG.md` for the full
knob set.

### 4.7 Output — narrowed role since corridor pooling (Phase 1, 2026-07)

`pool.eligible_indices` is deduped by `(artist, normalized title)` track key, keeping the
best-scored version per group (`dedupe_pool_by_track_key`, `pier_resolver.py`, called at
`pipeline/core.py`), producing `candidate_pool_indices`.

> **This is no longer the pier-bridge segment admission mechanism.** Through Phase 0 of the
> corridor-pooling work, `candidate_pool_indices` *was* what each segment's beam search chose
> from (via the now-deleted `SegmentCandidatePoolBuilder` / `_build_segment_candidate_pool_scored`
> KNN-union). Phase 1 replaced that with the **corridor** mechanism (5.0 below), which is built
> from its own, much wider **eligible universe** — intentionally bypassing this pool's sonic/
> genre-mode gating (see 5.0). `candidate_pool_indices` is still real and still computed every
> run, but it now only feeds three narrower, non-segment-admission consumers:
> mini-pier waypoint planning (`plan_pier_sequence`, Phase 6.2), dj-connector candidate selection
> (the opt-in, off-by-default `dj_bridging` lever, 5.3), and the absolute last-resort
> terminal-greedy fallback when a segment totally fails to produce a path. `build_candidate_pool`
> itself, `restrict_bundle` (4.5's recency/blacklist exclusion), and this section's admission
> logic were **not** deleted — grep-proven still load-bearing for these consumers and for the
> single-seed path, which shares this same call graph (`.superpowers/sdd/p1-task-8-report.md`).
> What *was* deleted: `build_balanced_candidate_pool` (Artist mode's per-cluster external pool —
> §3.1 above no longer has an external-pool step; medoid piers now flow straight into corridor's
> universe), `SegmentCandidatePoolBuilder`/`segment_pool_builder.py` (1129 lines), the
> `_build_segment_candidate_pool_{legacy,scored}` KNN-union builders, the segment-level
> infeasible-relaxation ladder (replaced by the corridor widening ladder, 5.0), and the
> `playlists.ds_pipeline.pier_bridge.pooling` dev flag itself (corridor is now the unconditional
> default — no legacy fallback exists on this codebase any more).

---

## Phase 5 — Per-segment beam search + transition scoring

For each adjacent pier pair (a "segment"), `build_pier_bridge_playlist`
(`pier_bridge_builder.py`) gets an interior length for it (`_segment_lengths` in
`pier_bridge/stage_seed_plan.py`: even split with remainder to earlier segments — see Phase 6.2 for
how variable-length flexing overrides this) and the segment stages call `_beam_search_segment`
(`src/playlist/pier_bridge/beam.py`, called from `pier_bridge/segment_search.py`) to fill it.

**Builder stages (run order).** `build_pier_bridge_playlist` only builds a `BuildRequest` and calls
these stages, in this order; the records they hand each other are in `pier_bridge/build_context.py`.
Every stage logs through the one logger `src.playlist.pier_bridge_builder`.

| # | Stage (module in `src/playlist/pier_bridge/`) | What it does |
|---|---|---|
| 1 | `resolve_build_config`, `resolve_seeds`, `build_track_universe` (`stage_universe.py`) | Settles the config (transition calibration, corridor width, steering vs dj_bridging), looks the seeds up, and builds the track universe: deduped pool, corridor universe with its relevance mask, duration and popularity gates, identity keys, replacement-memory penalty. |
| 2 | `apply_pace_gate`, `build_scoring_spaces` (`stage_spaces.py`) | Settles the pace-gate BPM band, then builds the transition metric context, the normalized sonic and genre spaces, genre IDF, the pairwise genre-edge provider and the genre graphs. |
| 3 | `plan_seeds` (`stage_seed_plan.py`) | Splits seeds from tag anchors, honors seed locks, orders the piers, places anchors, inserts mini-pier waypoints and divides the length over the segments. |
| 4 | `ArtistRules` (`artist_rules.py`) | Artist identities, the min_gap window (previous boundary plus upcoming piers) and the playlist-wide artist cap ledger. |
| 5 | `start_run_state` (`segment_loop.py`) | Creates the accumulators the segment loop fills and starts the relaxation clock. |
| 6 | `start_segment` (`segment_loop.py`) | Per segment: checks the generation deadline, names the piers, decides whether dj detours are allowed. |
| 7 | `build_segment` (`segment_length.py`) | Builds the genre-arc targets and runs the segment search at the nominal length, or at several lengths with `variable_bridge_length`, keeping the best worst edge. |
| 8 | `run_corridor_widening_ladder` (`segment_search.py`), `build_corridor_segment_pool` (`segment_pool.py`) | Under stage 7: builds the segment's corridor pool, runs the beam and widens the corridor until the worst edge clears the floor (5.0). |
| 9 | `note_relaxation_limits`, `place_fallback_path`, `infeasible_result` (`segment_fallback.py`) | Logs the segment's relaxation limits; when no path was found, tries a micro-pier split, then a guaranteed greedy fill, else the build returns the infeasible result. |
| 10 | `improve_segment_tail` (`segment_tail.py`) | Tail-DP: re-opens the last two interior slots of the accepted path (6.3). |
| 11 | `add_penalty_totals`, `record_segment`, `commit_segment` (`segment_record.py`) | Adds the penalty counters (just before stage 10), records the segment's diagnostics and logs, then marks its tracks as used and fixes the boundary artists for the next segment. |
| 12 | `assemble_and_repair` (`stage_finish.py`) | After the last segment: joins the segments, then edge repair and edge delete (6.3). |
| 13 | `build_result` (`stage_report.py`) | Turns the finished playlist into the `PierBridgeResult`: edge scores, seed positions, counts, lock check, stats. |

Stages 6 to 11 run once per segment, inside the loop in `pier_bridge_builder.py`.

**This doc describes the beam at the level needed to follow scoring; for the full beam-search
mechanics — the per-step scoring formula, transition calibration, anti-sag levers, and the
weak-edge recovery cascade — see [`DJ_BRIDGE_ARCHITECTURE.md`](DJ_BRIDGE_ARCHITECTURE.md), which
documents the current taxonomy-steering arc as well as the separate, off-by-default legacy
`dj_bridging` lever (the S1/S2/S3 IDF/coverage system).**

### 5.0 Corridor pooling: from eligible universe to per-segment candidates

Phase 1 of `docs/superpowers/specs/2026-07-12-corridor-first-pooling-design.md` (2026-07,
completed and flipped to the sole default): where each segment's beam candidates come from,
**before** any beam scoring happens. This replaced the KNN-union `SegmentCandidatePoolBuilder`
(deleted; see 4.7's note) with a percentile-membership corridor computed once per generation from
a library-wide eligible universe.

**1. The eligible universe (once per generation).** `build_eligible_universe`
(`src/playlist/pier_bridge/eligible_universe.py`) scans the **whole bundle** — deliberately
wider than the legacy candidate pool, bypassing its sonic/genre-mode gating entirely — and returns
an `EligibleUniverse` (`indices`, L2-normalized `X_norm`, and a `duration_rank_penalty` array) after
applying only **hard, structural** exclusions: recency/blacklist (already baked into `bundle` by
`restrict_bundle` before this function ever runs, so it passes `excluded_track_ids=set()` here —
not a second recency filter), duration hard cutoff, title hygiene, and — when `genre_mode` isn't
`"off"` — a genre relevance mask keyed to `genre_mode`'s floor (`strict`/`narrow` tighter,
`dynamic`/`discover` looser; see `_corridor_genre_relevance_floor` in `pier_bridge/stage_universe.py`). Seeds/piers are exempt from every
exclusion. `duration_rank_penalty` is a structural placeholder (always `1.0`; nothing reads it). The
long-track (C1) and Instrumental-lean (C10) soft penalties are not applied at this layer: C1 is
enforced by the beam's own per-candidate scoring (`beam.py`'s `duration_penalty_values`) and C10
by the beam's `voice_prob` penalty — single enforcement, so neither is counted twice.

**2. The per-segment corridor.** For each adjacent pier pair, `build_corridor`
(`src/playlist/pier_bridge/corridor.py`) takes the eligible universe (minus indices already
used elsewhere / structurally blocked for this segment) and computes, per candidate,
`corridor_score(x) = min(cos(pier_a, x), cos(pier_b, x))`. A candidate is a **corridor member**
when its score clears `quantile(min_sims, width_percentile)` — a **self-calibrating, per-anchor-
pair floor**, not a fixed global cosine value, so it survives embedding rebuilds. Membership is
ranked by harmonic mean of (sim_a, sim_b) — optionally blended with a genre harmonic mean when
`segment_pool_genre_weight > 0` — and capped at `segment_pool_max` (any `force_include` ids, e.g.
on-tag guarantees, are never evicted by that cap; see reseats below). Returns a `CorridorResult`
(`indices`, `min_sims`, `rank_scores`, `threshold`, `width_percentile`, `capped`, `stats`) logged
once per segment as the `Corridor[seg N]: size=... width=... widened=... support_a=... support_b=...
threshold=... capped=...` health line (contract F7; see `LOGGING.md`).

**3. Per-mode widths.** `width_percentile` is not a single global knob. `resolve_corridor_width_percentile`
(`src/playlist/pier_bridge/corridor.py`, pure function) maps `sonic_mode` → a concrete float,
with a **tuning escape hatch**: the plain `corridor_width_percentile` config field (`Optional[float]`,
default `None`) wins unconditionally over the mode mapping when set explicitly.

| `sonic_mode` | Resolves to | Basis |
|---|---|---|
| `strict` | `corridor_width_percentile_strict` (0.985) | Best mean\|Δmin_T\| of {0.985, 0.99, 0.995} probed on 4 home cells (Phase 1); Swirlies/home below_floor=0 held at every tested width |
| `narrow` | `corridor_width_percentile_narrow` (0.975) | **Pinned by direct probe** (Phase 2 Task 4): 3 artists (SADE, Swirlies, Alex G) × the `close` detent × 3 widths bracketing the old provisional 0.9675 interpolation — 0.975 won on both mean AND worst-case min_T, superseding (not merely confirming) the interpolation |
| `dynamic` | `corridor_width_percentile_dynamic` (0.95) | Best mean\|Δmin_T\| of {0.95, 0.97} probed on 4 open cells (Phase 1); matches the pre-per-mode flat pin (history continuity) |
| `discover` | `corridor_width_percentile_discover` (0.94) | **Pinned by direct probe** (Phase 2 Task 4): same method as `narrow`, using the `wander` detent — 0.94 won decisively on both mean and worst-case (Alex G/wander +0.074), superseding the old 0.93 interpolation |
| `off` | `0.0` (hardcoded, no config field) | percentile 0 = the whole eligible universe qualifies — no sonic narrowing at all |
| unset / unrecognized | falls back to `dynamic` | mirrors `policy.py`'s established sonic_mode fallback; a corridor must always resolve to a concrete float (unlike the genre relevance mask, which can legitimately be absent) |

`below_floor=0` held throughout the Task 4 narrow/discover probe (18 real generations). One
caveat carried forward from Phase 1: the `discover` width's win is partly confounded by
`segment_pool_max=800` cap saturation on 2 of 3 probe artists — the win traces to which candidates
enter the pre-cap top-800 ranking, not to post-cap size differentiation (same pattern Phase 1
flagged for `open`/`wander`). Full calibration method, probe tables, and the width history (0.90 →
0.85 pin → 0.95 flat re-pin → per-mode mapping → this re-pin) are in
`.superpowers/sdd/p1-permode-width-report.md`, `.superpowers/sdd/p2-task-4-report.md`, and
`PLAYLIST_ORDERING_TUNING.md`'s corridor knob table.

**4. The widening ladder — the sole segment-level recovery mechanism.**
`run_corridor_widening_ladder` (`pier_bridge/segment_search.py`) replaced the legacy
bridge-floor-backoff / transition-floor-relaxation / genre-arc-floor-relaxation tiers for
corridor segments (those tiers are gated off under corridor pooling — corridor is the only pooling
strategy left, so there's no "else" branch to gate). Deterministic, quality-triggered:

```
corridor = build(width)                       # initial (un-widened) width
path = beam(corridor)
if path is None: widen unconditionally to the full attempt budget   # hard infeasibility
elif path.min_edge_T < transition_floor:
    widen attempt 1 unconditionally           # trigger firing is signal enough
    while attempts < corridor_widen_attempts:
        if this attempt's improvement over the prior best > corridor_widen_improvement_epsilon:
            width -= corridor_widen_step      # percentile down = wider; capped at 0.0 = whole universe
            corridor = build(width); path = beam(corridor)
        else: STOP widening                  # empirically not paying for itself
if still failing: accept the best-min-edge-T path seen; log loudly (`CorridorWiden[seg N]
EXHAUSTED ...`); below_floor reporting + repair stack proceed unchanged
```

The empirical continue-gate (Task 6 remediation iteration 2) replaced an earlier predictive
anchor-support gate that a real cell (Alex G/home) falsified — see
`.superpowers/sdd/p1-task6-remediation-report.md`. **Known limitation** (Phase 1 Task 9
investigation, not yet fixed): when `variable_bridge_length` flexes a segment's interior length,
`choose_segment_length` (`var_bridge.py`) may try multiple interior lengths, each running its own
independent widening-ladder invocation — but the once-per-segment health-line/diagnostics gate
latches onto the **first** attempt tried, not necessarily the length var-bridge ultimately
chooses. The recorded `Corridor[seg N]:` line and `corridor_segments` diagnostic can therefore
describe a different corridor (different width/threshold) than the one that actually supplied the
segment's emitted tracks — a diagnostics-fidelity gap, not a candidate-legality one (every emitted
track is still a legitimate corridor member of *some* attempt). See
`.superpowers/sdd/p1-task-9-report.md` and `tests/integration/test_corridor_pooling.py`'s xfail'd
membership test for the full writeup.

**5. Reseats — features layered back onto the corridor path (Phase 1 Task 5).** Four mechanisms
that existed pre-corridor were re-homed onto the corridor universe/segment builders rather than
lost in the flip:

- **Bangers** (Oops-All-Bangers popularity gate): applied once at corridor **universe** build via
  `build_pier_bridge_playlist`'s `popularity_ranks`/`popularity_rank_cutoff` kwargs — the same
  array `core.py`'s `_run_pier_bridge` closure already resolved for the legacy pool. On-tag
  guarantee ids are unioned into the gate's keep-set (a guaranteed track must never be silently
  dropped by the popularity gate before it even reaches force_include — a Critical fix from the
  Task 5 review).
- **Tag-first pier / on-tag guarantee**: guarantee ids reach every segment's `build_corridor` call
  via `force_include` (never evicted by `segment_pool_max`), tracked by a `forced_included`
  diagnostics count (never a member-id dump, per the worker NDJSON line-size discipline).
- **Tail-DP**: already correct via the Task 3/4 `last_segment_candidates` chain — no new code
  needed, only a regression test.
- **Edge repair**: draws from the **union** of every segment's final corridor members (not any one
  segment's alone) — the design spec's sanctioned substitute for per-edge pool scoping, since
  `repair_playlist_edges` takes one candidate pool for its whole pass. A repaired track's home
  segment need not be the one it clears; per-union membership is the correct contract, checked via
  an OR-across-segments recheck in `test_corridor_repair_stack_draws_only_from_corridor_union`.

### 5.1 Per-candidate combined score

At each step, for each beam-surviving path, each candidate's score (`beam.py`) is:

```
combined_score = weight_bridge * bridge_score + weight_transition * trans_score
                - anti_center_penalty(...)          # SP2, Phase 6.1
                - pace_penalty                       # BPM/onset out-of-band soft demotion
                - progress_penalty                   # monotonic pull toward pier B
                + weight_genre * arc_sim              # taxonomy genre-arc vote, §5.4
                (+ genre_tiebreak / genre_penalty when steering is off)
```

`bridge_score` is the harmonic mean of cosine-to-pier-A and cosine-to-pier-B
(`beam.py`) — a candidate must be plausible toward *both* endpoints, not just closer to
one. `dest_pull` (`eta_destination_pull`) adds a small linear bias toward pier B
(`beam.py`).

### 5.2 Transition scoring: outro -> intro plus whole track

**Artifact reference (2026-11-01 correction).** Each cached `ArtifactBundle`
computes a small `SonicCentering` reference from the full resolved sonic matrices.
`bundle_restrict._slice_bundle` preserves that reference when recency, blacklist,
duration, or allowed-set filters remove rows. Search and repair center the retained
rows against the same means that final reporting and replacement suggestions use;
excluding an unrelated track cannot change a retained edge's T. The means are
runtime metadata; no artifact rebuild or database migration is needed.
End/start, mid/mid and full/full transition weights are serialized from the effective
pier config and applied by reporting and replacement scoring. These segment weights
are independent of the retired rhythm/timbre/harmony towers.

`trans_score` comes from `src/playlist/transition_metrics.py` — the **single source of truth**
shared by the beam, the builder's own edge-stat bookkeeping, the reporter (Phase 7), and the
edge-repair pass, so none of them can silently diverge on the same edge. `T` is the sum of two
terms, each rescaled through its own calibrated logistic (`_calibrate_transition_cos`,
`src/playlist/pier_bridge/vec.py`):

- **20% outro -> intro**: cosine between the outgoing track's last 10 s and the incoming track's
  first 10 s (the MuQ intro/outro companion file, Phase 2.3), on `ENDPOINT_TRANSITION_CALIB_BY_VARIANT`
  (`muq`: center 0.20, scale 0.10), because this cosine sits in a much lower band than the
  whole-track one.
- **80% whole track**: cosine between the two tracks' whole-track vectors, on the per-variant
  `TRANSITION_CALIB_BY_VARIANT` sigmoid (`muq`: center 0.594, scale 0.092). It is split evenly
  between the mid->mid and full->full terms, which are the same vector in the MuQ artifact
  (`DEFAULT_TRANSITION_WEIGHTS = (0.20, 0.40, 0.40)`).

The split is `pier_bridge.transition_scoring.endpoint_weight`
([`PLAYLIST_ORDERING_TUNING.md`](PLAYLIST_ORDERING_TUNING.md) Knob 3b). A track without an
intro/outro scan has its whole-track vector in the intro and outro slots, so a handoff touching it
is scored on the whole track only; the edge record carries `endpoint_scored` (true/false). After
each generation the reporter logs `Transition scoring: N of M handoffs scored on outro->intro`,
stores the same count in the playlist stats (`playlist.endpoint_scoring`), and, when a meaningful
share of handoffs fell back, adds a playlist warning that tells the listener to re-run Analyze
Library. `tools/doctor.py` runs the same coverage check on the library (`muq_endpoints`). Each
logistic has the form:

```python
z = gain * (value - center) / scale
sigmoid(z)   # numerically stable both branches
```

This replaced a linear `(x + 1) / 2` rescale that wasted its output range on negative cosines real
edges never produce, compressing the realistic band into a narrow slice near 0.6–0.75 (gap
between good and bad edges: 72% → 8%). Calibration is **keyed to the active sonic variant**
(`TRANSITION_CALIB_BY_VARIANT`, `transition_metrics.py`) — today only `"muq": (0.594,
0.092)` is registered (the MERT band was deleted along with MERT itself). `resolve_transition_calib`
**raises** for an unregistered variant rather than silently
reusing the wrong band — a mismatched calibration saturates every edge toward 1.0, which is a
much harder failure to notice than a startup error.

### 5.3 Genre during the beam: taxonomy arc steering (the default) vs. `dj_bridging` (opt-in, off)

Two *separate* genre mechanisms can influence beam scoring; only the first is on by default:

1. **Taxonomy arc steering** (`genre_steering_enabled: true`, `genre_steering_source: taxonomy` —
   `config.example.yaml`). `_require_usable_genre_steering`
   (`pier_bridge/stage_spaces.py`, called while the scoring spaces are built) raises loudly if a configured source
   can't act (e.g. `source=dense` with no dense sidecar) rather than silently producing zero
   targets on every segment. Under `taxonomy` (which can always act, reading in-artifact
   `X_genre_raw`), per-segment target vectors are built via
   `TaxonomySteering.build_taxonomy_genre_targets`
   (`src/playlist/pier_bridge/taxonomy_steering.py`) — it walks the shortest taxonomy path
   between the two piers' genres and produces smoothed per-step targets. In the beam, a
   candidate's cosine to that step's target (`arc_sim`) is added to `combined_score` weighted by
   `weight_genre`, gated by a per-segment on-arc percentile floor and an absolute
   `genre_arc_floor` safeguard (`beam.py`).
2. A **pairwise genre-edge soft floor** runs alongside arc steering when `genre_pair_floor > 0`:
   built from a **tag-level max-similarity provider**
   (`taxonomy_steering.build_taxonomy_pair_provider`, wired in `pier_bridge/stage_spaces.py`
   because the *smoothed-vector* cosine was shown unable to separate bad edges from good — see
   `DESIGN_RATIONALE.md` "genre metric = max"). Below-floor adjacent edges are **demoted, not
   rejected** (`genre_pair_penalty`, subtracted in `beam.py`) — a hard gate here was shown
   to detonate the relaxation cascade on broad-genre segments.

The legacy `dj_bridging` system (vector-mode/onehot targets, IDF weighting, coverage bonus —
fully documented in `DJ_BRIDGE_ARCHITECTURE.md`) is a **separate, mutually-independent** code
path gated by `dj_bridging_enabled` (dataclass default `False`, `pier_bridge/config.py`;
shipped `config.example.yaml` also `false`). It is not wired to run alongside taxonomy
steering in normal operation — leave it off unless you're specifically experimenting with the
legacy ladder-routing behavior that doc describes. The web policy sets `dj_bridging.enabled` for
seeds with two or more distinct artists, but the builder turns dj_bridging off whenever genre
steering is on (it logs `genre_steering_enabled=True supersedes dj_bridging_enabled`), so with the
shipped config it never acts.

### 5.4 Diversity enforcement during the beam

Per-segment one-track-per-artist and cross-segment `min_gap` are enforced **during** expansion,
not as a post-hoc filter: candidate artist identity is resolved via `resolve_artist_identity_keys`
(handles collaborations/ensemble suffixes) at each candidate-check site
(`beam.py`), and `disallow_seed_artist_in_interiors` blocks the seed
artist's own tracks from non-pier positions (`beam.py`) when configured. Boundary context
carried from the previous segment (`beam.py`) makes `min_gap` a true cross-segment constraint,
not a per-segment-only one. Manual **sibling-project links** (Phase 3.4) add a parallel
`used_sibling_groups` repulsion here so linked projects stay ≥ `min_gap` apart while keeping
independent per-artist budgets and catalogs.

---

## Phase 6 — Anti-sag scoring + the weak-edge recovery cascade

Long bridges tend to **sag**: interiors drift toward the dense, genre-blurred local average
instead of representing the piers' actual character. Two levers counter this at selection time;
a four-pass cascade cleans up whatever slips through.

### 6.1 Anti-center (SP2)

`seed_character_mode: anti_center` (dataclass default `"off"`,
`pier_bridge/config.py`; shipped `config.example.yaml` turns it on at strength 2.0).
Precomputed once per segment (`beam.py`): the local pool centroid is the mean of the
segment's L2-normalized candidates (piers excluded). Applied per candidate
(`beam.py`):

```python
# src/playlist/pier_bridge/seed_character.py
def anti_center_penalty(cand_center_sim, bridge_score, strength):
    return strength * max(0.0, cand_center_sim - bridge_score)
```

i.e. subtract a penalty proportional to *how much closer* a candidate sits to the pool's generic
center than to its own piers; zero penalty for a candidate that's more pier-like than central.
The "hubness" alternative (kNN in-degree deflation) was tested and retired (weak, didn't scale) —
`anti_center` is the only surviving mode besides `off`.

### 6.2 Mini-piers (SP3) — structural anti-sag

`mini_pier_enabled` (dataclass default `False`, `pier_bridge/config.py`; shipped
`config.example.yaml` = `true`). Where anti-center *nudges* scoring, mini-piers *structurally*
prevents sag: after pier ordering (Phase 3.3) and before segment-length allocation,
`plan_pier_sequence` (`src/playlist/pier_bridge/mini_pier_select.py`, called from
`pier_bridge/stage_seed_plan.py`) greedily splits the longest segment by pinning a
`select_waypoint` pick (`mini_pier_select.py`) as an extra pier — chosen as the most
"between" candidate (within `margin` of the best min-similarity-to-both-piers) that is *also* the
least central relative to that between-region (an anti-center pick among the smooth set), so the
inserted waypoint is on-character rather than the wallpaper average. Waypoint artists are excluded
from being the seed's or an existing pier's artist (`pier_bridge/stage_seed_plan.py`); a hard cap
(`total_tracks // 4`) bounds how many waypoints can be inserted.

Variable bridge length (see the cascade below) then still applies per-segment on top of this
structural split.

Automatic waypoint spacing is revalidated after the planned insertions redistribute
positions. `make_spacing_key_getter` (`src/playlist/spacing.py`) shares resolved
participant, alias, and sibling keys between waypoint placement and deletion recovery.
A conflicting generated waypoint is reseated, or dropped before beam construction
when no legal replacement exists. Original requested seed anchors are preserved.
The deletion pass protects both original piers and generated waypoints and checks
whether removing an interior track compresses an identity/sibling gap.

### 6.3 The weak-edge recovery cascade

After the beam assembles all segments, a **fixed four-pass cascade** lifts weak/broken transition
edges, escalating from least- to most-destructive. **It runs once, top to bottom — not a retry
loop**; each pass hands its (possibly mutated) playlist to the next, so a late deletion is never
re-optimized by an earlier pass.

| # | Pass | Where | Scope | Trigger |
|---|------|-----------|-------|---------|
| 1 | **Variable bridge length** (add-only) | gate check `pier_bridge/segment_length.py`; mechanics in `src/playlist/pier_bridge/var_bridge.py` | per-segment, pre-assembly | worst edge `< variable_bridge_min_edge` (0.30) |
| 2 | **Tail-DP** | `pier_bridge/segment_tail.py` (trigger resolved from `repair_triggers.compute_relative_trigger_floor`), engine `src/playlist/pier_bridge/tail_dp.py` | per-segment, pre-assembly (re-opens last ≤2 interior slots) | window min-edge below the **relative trigger floor** (Phase 2 Task 2, see below) |
| 3 | **Edge repair** (break-glass) | `pier_bridge/stage_finish.py` (after assembly; trigger resolved from `repair_triggers.compute_relative_trigger_floor`), engine `src/playlist/repair/edge_repair.py` (`repair_playlist_edges`) | global, post-assembly (swaps ONE interior track, never changes length) | `T <` the **relative trigger floor** (Phase 2 Task 2) **or** catastrophic `T_centered_cos < centered_cos_floor` (−0.5) |
| 4 | **Edge delete** (remove-only, last resort) | `pier_bridge/stage_finish.py`, engine `src/playlist/repair/edge_delete.py` | global, post-repair (deletes ONE interior endpoint) | worst `T` below `edge_delete.floor`, up to `max_deletions` |

**Relative repair triggers (Phase 2 Task 2).** Tail-DP and edge repair no longer gate on a single
fixed absolute floor. `compute_relative_trigger_floor` (`src/playlist/pier_bridge/repair_triggers.py`)
resolves the effective floor as `max(base_floor, reference_mean - relative_epsilon)` — the
`reference_mean` is the segment's own pre-swap mean `T` for tail-DP (`segment_mean_T`) and the
whole playlist's pre-repair mean `T` for edge repair (`playlist_mean_T`), both computed via the
same `score_transition_edge` currency the reporter and beam already share (single-source-of-truth
discipline, Layer 3 item 18). This closes the gap Task 1's mechanism probes found: an edge that
*clears* the absolute floor (0.30) but sits well below what the rest of the segment/playlist
actually achieved used to get no fixer attention at all — Parquet Courts segment 4's 0.394 cleared
`tail_dp_floor=0.3` while a ~0.7–0.8-class connector sat unused in the same admitted pool.
`tail_dp_relative_epsilon` / `edge_repair_relative_epsilon` (both default `0.25`) control the
margin; **`<= 0.0` is the legacy-rollback escape hatch** — effective floor becomes the absolute
floor exactly, regardless of `reference_mean` (byte-identical to pre-Task-2 behavior). A tie
(`relative_threshold == base_floor`) stays `"absolute"`, deterministically — no floating-point
flip-flop at the boundary. Both call sites log the resolved floor, its source
(`absolute`/`relative`), and the reference mean at DEBUG; the tail-DP swap and edge-repair summary
INFO lines both state which trigger fired (see `LOGGING.md`). **Escape-hatch caveat:** setting
`edge_repair_t_floor: 0` no longer fully disables edge repair's weak-`T` arm on its own once
`edge_repair_relative_epsilon > 0` — the relative arm doesn't know about that intent. The true
"fully legacy" rollback is `edge_repair_relative_epsilon: 0.0`, not `t_floor: 0` alone.

Variable bridge length works by building the nominal even-split segment, and if its bottleneck
edge (including the pier-return edge) is already `>= good_enough`, keeping it; otherwise it
greedily builds every interior length within `[nominal - flex, nominal + flex]` (deterministic
cap, `variable_bridge_max_flex_segments`), takes the best bottleneck, and prefers the length
closest to nominal within `epsilon` — a "prefer-N, don't pad for the sake of N" tie-break.
Edge-delete respects a bystander artist's `min_gap` (`_violates_min_gap_after_delete`,
`edge_delete.py`) so a deletion can't silently create an artist-spacing violation elsewhere.

Full knob table, per-pass config keys, the "fixer deadzone" (0.30–~0.75, where an
ugly-but-legal edge gets no fixer attention), and the edge-repair-vs-reporter `T`-mismatch caveat
are in [`PLAYLIST_ORDERING_TUNING.md`](PLAYLIST_ORDERING_TUNING.md) Knob 4. Dataclass rollback
defaults are **off** for variable-bridge and edge-repair, **on** for tail-DP and edge-delete;
`config.example.yaml` turns all four on.

**Time budget.** `generation_budget_s` (dataclass default 60.0, `pier_bridge/config.py`; live
`0` = disabled) bounds the whole generation, computed once as a shared deadline
(`pipeline/core.py`) so every segment loop and relaxation retry inside
`build_pier_bridge_playlist` shares one budget instead of resetting its own clock. `<= 0` disables
both the soft deadline and the per-build relaxation cap entirely — "quality-first while tuning."
See Knob 10 in `PLAYLIST_ORDERING_TUNING.md`.

---

## Phase 7 — Reporter / quality metrics

`src/playlist/reporter.py` computes and logs post-hoc quality metrics from the **final assembled
order** — independent of whatever the beam scored internally, so a beam-vs-reporter mismatch is
itself a diagnostic signal (see the `T-mismatch` warning below).

### 7.1 Edge scores

`compute_edge_scores_from_artifact` (`reporter.py`) re-loads the artifact, resolves the
transition calibration for the active variant exactly as the beam did
(`resolve_transition_calib`, `reporter.py`, mirroring `resolve_build_config` in `pier_bridge/stage_universe.py`), builds a
`TransitionMetricContext` (`reporter.py`), and scores every adjacent pair with
`score_transition_edge` — the same function the beam and edge-repair use
(`transition_metrics.score_transition_edge`). Each edge dict carries `T`, `T_raw`,
`T_centered_cos`, `S` (sonic), `G` (genre), and `H` (hybrid).

### 7.2 Percentile summary + weakest edges

`print_playlist_report` (`reporter.py`) logs, per generation:

- **T / S / G distributions**: mean, p10, p50, p90, p99, min (`_summ`, `reporter.py`) —
  the project convention is to report the **distribution and the floor**, never just the mean
  (Design Principle 21 — a strong mean can hide one broken edge).
- **`below_floor` count** against `transition_floor`.
- **Weakest transitions (bottom 3 by T)** with both endpoints' artist/title
  (`reporter.py`) — the first thing to read when a playlist "feels" wrong.
- **`diagnose_t_mismatch`** (`reporter.py`): warns when the beam's own recorded
  `trans_score_in_beam` disagrees with the final reporter `T` on a below-floor edge — a real
  regression signal (the beam and reporter should never diverge on the same edge; see CLAUDE.md's
  "don't change `transition_weights` without `tower_weights`" gotcha for the historical version of
  this failure mode, now moot post-tower-removal but the shared-metric discipline that replaced it
  still applies).
- **BPM summary**, distinct-artist count, and (with `verbose_edges`) baseline library percentiles
  for comparison.

`emit_selected_edge_audit` (`reporter.py`) and `emit_edge_repair_log`
(`reporter.py`) are opt-in per-edge diagnostic dumps (full scoring breakdown per edge;
repair swap accept/reject log) — see the `playlist-testing` skill's "diagnosing a generation
outcome" section for when to reach for these instead of trusting summary metrics alone.

### 7.3 What ships in the report

The DS runner refreshes minimum, mean, P10, and P90 from the same final emitted edge
values and serializes them to the worker/API metrics. The text report reuses the
structured distinct-artist count. Per-playlist logging scopes its correlation ID to
the request, restores the prior context on exit, and keeps overlapping request logs
separate (`src/logging_utils.py`).

Artist-mode finalization (`src/playlist/final_metrics.py`) reuses the final DS edges
and computed identity counts when the emitted order is unchanged. If content changes,
it refreshes edge distributions and canonical primary artist counts together. This
prevents raw display spellings such as `Cate le Bon` / `Cate Le Bon` from overwriting
the canonical count on the way to the text report and API. A surviving below-target
transition gets a quality WARNING separate from hard-invariant degradation; allowed
variable-length output remains informational.

`build_pier_bridge_playlist`'s own `stats` dict (`pier_bridge/stage_report.py`) carries
`min_transition`/`mean_transition`, per-segment bridge-floor/backoff usage, edge-repair and
edge-delete logs, soft-genre-penalty hit counts, and the full effective config snapshot — this is
what `docs/run_audits/` audit reports and the GUI diagnostics panel read from.

---

## Phase 8 — Export

### 8.1 M3U

`M3UExporter.export_playlist` (`src/m3u_exporter.py`) writes an EXTM3U file with one
`#EXTINF` + file-path line per track, plus a non-standard `#EXTVARIANT:<sonic_variant>` line
per track for provenance. The filename gets a `_sonic-<variant>` suffix when the variant isn't
`"raw"` (`m3u_exporter.py`). Called from `main_app.py` for CLI runs (worker/web calls
the equivalent export path after generation).

### 8.2 Plex (optional)

`PlexExporter.export_playlist` (`src/plex_exporter.py`) is called only if a Plex exporter was
configured (`main_app.py`) and only when `dry_run` is false. Failures are caught and
logged, never fatal to the generation itself — Plex export is a local-first *enrichment* of the
result, never a gate (Design Principle 14).

### 8.3 TIDAL (optional)

The browser can match the current edited playlist against TIDAL and create a new
unlisted playlist after explicit confirmation. The server reads local track
metadata, holds OAuth tokens in memory, and saves confirmed write receipts in a
separate export journal. See [Direct TIDAL export](TIDAL_EXPORT.md) for setup,
match preview, and recovery.

---

## See also

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — system map, the four mode axes, GUI wiring, offline
  pipeline.
- [`DJ_BRIDGE_ARCHITECTURE.md`](DJ_BRIDGE_ARCHITECTURE.md) — beam pooling/scoring deep-dive
  (with the `dj_bridging`-vs-taxonomy caveat above).
- [`DESIGN_RATIONALE.md`](DESIGN_RATIONALE.md) — why each current method beat its predecessor.
- [`PLAYLIST_ORDERING_TUNING.md`](PLAYLIST_ORDERING_TUNING.md) — knob-by-knob tuning recipes for
  Phases 5–6.
- [`CONFIG.md`](CONFIG.md) — full config key reference.
- [`GOLDEN_COMMANDS.md`](GOLDEN_COMMANDS.md) — canonical CLI invocations, including the analyze
  pipeline stage list.

**End of document.**
