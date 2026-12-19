# MixArc

Build intentional, arc-shaped playlists from your own music library — a learned sonic-similarity
embedding fused with a real genre taxonomy graph. Not a shuffle, not a "similar artists" API.

## Install & run

```bash
pipx install mixarc      # or: pip install mixarc
mixarc                   # opens a browser wizard to set up your library
```

The first run opens a setup wizard: pick your music folder, optionally connect Last.fm / Discogs /
Plex, choose a genre backend, and MixArc analyzes your library and starts building playlists. It's a
local, single-user app — your library never leaves your machine.

Use **Restart** in the browser header to restart MixArc. Your current
playlist reopens in the same tab when MixArc is ready.

Use **Quit** next to it to stop MixArc completely: the server, its worker and the launcher all exit, and
nothing starts it again until you open MixArc from its shortcut. Quit is the way to pick up a changed
environment variable (for example `MIXARC_MIXCLOUD_ACCESS_TOKEN`); Restart keeps the old environment.
Quit is offered only in a tab opened on the host computer, and waits for running work to finish.

## What it does

Point it at a folder of music and a seed (an artist, a genre, or a set of tracks in the GUI). It
builds a playlist that:

- **Sounds like a DJ set, not a shuffle.** Sonic similarity comes from **MuQ**, a learned
  contrastive audio-text embedding — not hand-built rhythm/timbre/harmony features. Seeds anchor
  the playlist as fixed "piers"; a beam search builds a smoothly-transitioning bridge between each
  pair, so the whole thing moves somewhere instead of wandering.
- **Preserves your taste, not the algorithm's average.** Genres are resolved against a real
  taxonomy graph, not free-text tags — multi-genre signatures ("shoegaze + dreampop + slowcore")
  survive instead of collapsing to "indie rock."
- **Doesn't sag into generic filler.** Long bridges are actively kept from drifting into the
  dense, "sounds like everything" middle of the sound space, and any transition that still comes
  out weak gets one more pass to fix it before the playlist ships.
- **Respects diversity as a hard rule.** Per-artist caps, minimum spacing, and collaboration-aware
  identity resolution (so "Bill Evans Trio" and "Bill Evans feat. X" count as the same artist) are
  enforced, not just recommended.

## Requirements

- Python 3.11+
- A local folder of music files
- ~8 GB RAM for sonic analysis; SSD recommended for feature extraction
- A GPU is not required for MuQ extraction but speeds it up considerably
- Optional: Last.fm / Discogs / Plex accounts enrich genres & popularity (never required)

## Run from source (developers)

```bash
pip install -e ".[web,dev]"
python tools/serve_web.py
pytest -m "not slow"
```
Deeper design docs: `docs/TECHNICAL_PLAYLIST_GENERATION_FLOW.md`. For the full install-extras
matrix, the 15-stage analyze pipeline, and CLI generation examples, see **Quick Start** below.

## Features

- **Learned sonic similarity (MuQ).** The sole sonic embedding is `OpenMuQ/MuQ-MuLan-large`, a
  512-dimensional contrastive audio-text model — it beats an earlier acoustic embedding (MERT) and
  the original hand-built towers on trusted soundalike triplets. There's no runtime variant switch
  anymore; the old rhythm/timbre/harmony towers and MERT were removed from the codebase (archived,
  not deleted) once MuQ replaced them outright.
- **Intro and outro scoring.** With a completed MuQ intro/outro scan installed, each transition is
  scored 20% on how the outgoing track's last 10 seconds match the incoming track's first 10
  seconds and 80% on whole-track similarity. Tracks without a scan are scored on the whole track.
  Every generation reports how many of its transitions were scored on the outro-to-intro match
  (a warning appears when many fell back), and `python tools/doctor.py` checks how much of the
  library has been scanned. Choosing the order of your seeds and placing tag anchors use
  whole-track similarity only.
- **Pier-bridge beam search with collapse prevention.** Seeds become fixed piers; a constrained
  beam search fills each segment between them. Two levers keep long bridges from sagging into a
  generic local average instead of representing the seeds' character: an **anti-center** scoring
  penalty (demotes candidates that drift toward the pool's centroid instead of the piers), and
  **mini-piers** (splits an over-long segment by pinning a high-character waypoint as an extra
  pier, so the beam structurally can't drift past it).
- **Weak-edge recovery cascade.** After the beam finishes, a fixed four-pass cascade — lengthen the
  bridge, re-optimize the last couple of interior slots, swap one interior track (break-glass
  repair), or delete one interior track as a last resort — lifts any transition that's still weak,
  escalating from least- to most-destructive.
- **Genre graph authority.** Genres come from `release_effective_genres`, a single published table
  written only by the enrichment pipeline's `publish` stage and resolved against a living taxonomy
  graph (`data/layered_genre_taxonomy.yaml`). Multi-genre signatures are preserved end to end, and
  a hub guard keeps broad genres ("rock", "indie") from gluing the whole similarity matrix
  together.
- **Four independent axes.** `cohesion_mode` controls beam tightness; `genre_mode`, `sonic_mode`,
  and `pace_mode` independently gate what's allowed into the candidate pool. Mix and match — e.g.
  same genre with varied sonic texture, or tight sound across genre boundaries.
- **Tag-steering (artist mode).** When seeding from an artist, the GUI offers chips of that
  artist's own published genres — pick up to three to softly lean the playlist toward that facet of
  their catalog. It's an additive nudge, never a hard filter, and with no tags picked the run is
  byte-identical to not using it.
- **Multi-artist blend (artist mode).** Name two or more artists and the playlist finds the sonic
  and genre ground they share, instead of traveling from one artist's catalog to the other's.
  Jointly-credited records get seated as their own pier when they exist. The second and later
  artist chips share the same name autocomplete as the primary artist field, so a name typed in
  the wrong form doesn't silently fail to resolve.
- **One Each and Instrumental.** The **One Each** checkbox allows at most one track per artist in
  the whole playlist; seed artists count toward it. The **Instrumental** checkbox leans the
  tracks added between your seeds away from vocals. It is a preference, not a filter: in a
  measurement over 11 seed sets, 45% of added tracks had a voice probability above 0.5 with the
  checkbox off and 28% with it on, and with mostly sung seeds about half still had vocals. Tracks
  with no voice analysis count as the library average.
- **Pace as tempo + rhythmic density.** Pace is gated independently of the sonic embedding, using
  BPM and onset-rate log-distance bands plus a soft rhythm penalty — so it keeps working the same
  way regardless of what the sonic embedding is doing, and survives beatless/ambient seeds where
  BPM alone is meaningless.
- **Artist identity resolution.** Ensemble suffixes ("Trio", "Quartet"), collaborations ("X feat.
  Y"), and "The"-prefixes are normalized before anything counts diversity, dedups, or excludes the
  seed artist from bridge interiors.
- **Manual artist links (aliases & sibling projects).** Beyond automatic normalization, you can
  hand-link names no algorithm can reconcile: an **alias** (same act, different spelling — "Alex G"
  / "(Sandy) Alex G") merges into one identity everywhere, while a **sibling** link (one person,
  distinct projects — "Smog" / "Bill Callahan", "Mount Eerie" / "The Microphones") keeps each
  project independent: the beam spaces them `min_gap` apart where it can, and no repair swap or manual
  replacement ever puts them directly next to each other (they may still share a playlist). Curated in the GUI's
  "Artist Links" tab, stored in a local `data/artist_aliases.yaml` (not under version control); empty file = no effect,
  no database or artifact rebuild.
- **Multisource genre enrichment.** `scripts/analyze_library.py` runs the full pipeline —
  MusicBrainz/Discogs/Last.fm collection, Claude-based album-grain genre adjudication, publish —
  as one resumable, fingerprint-gated command. Claude calls run through the Agent SDK against a
  Claude subscription, no separate API billing.
- **Four sections in the centre column (desktop).** The centre column is Settings, Seeds, Map
  and Tracks, each with its own scroll. Every section folds to one line with its button, and
  Seeds and Map can be made taller or shorter with the bar under them (drag it, or focus it and use
  the arrow keys; Enter or a double-click puts the size back). Settings keeps its first two rows
  and folds the rest behind a one-line reminder; it folds by itself once a playlist is on screen,
  and says "Changed since this playlist" when the form no longer matches what made it. Your sizes
  and folds are remembered. The **Map** is a read-only chart of the whole playlist: an energy line,
  your seeds as large dots, the bridges between them as bands, and a yellow badge on each of the
  five weakest handoffs under 0.70. Click a dot or a band and those tracks light up in the list.
  A playlist made before the Map existed shows a sentence instead; generate again to get one.
  On a phone the sections do not resize, and the Map is a folded, look-only strip above the tracks.
- **Browser GUI.** Generate playlists, run library analysis/enrichment, review and adjudicate
  genres, and edit the taxonomy graph — all from a local web app. No desktop GUI dependency.

### Radio Mode

Choose a **Radio channel** in the generation controls before you click **Generate**.
Use **Archives** next to the dropdown to create channels, set a channel's programming
rules, browse past episodes, and import older tracklists. Each channel keeps its own
history and applies two rules before MixArc selects seeds or bridge tracks:

- **Artist rotation** (on, previous 1 episode): every artist in the channel's most recent
  finalized episode rests. Artists from two or more episodes ago are eligible again.
  Aliases and collaborations resolve to the same artist identities the rest of MixArc uses.
- **Track cooldown** (on, 90 days): a track that aired on the channel stays out until the
  cooldown has passed.

Both rules, and the number of episodes or days, are set per channel. They are separate from
each other, from Artist gap and One Each (which work inside one playlist), and from
the Last.fm Freshness controls: radio rules still apply with Freshness off. A line under
the channel selector shows what is in force, for example
`Bummer Camp — Episode 002 · Artist rotation: previous 1 episode · 26 artists excluded`.

A seed you pick yourself is never removed or swapped. If it conflicts with a rule, MixArc
names the conflict and the earlier episode. With **Allow explicit seed overrides** on (the
default), the seed is kept and recorded as an override; other tracks by that artist stay
excluded. With it off, generation stops and asks you to replace the seed. If the rules
leave too few candidates, generation reports the conflict; it does not relax the rules.

Only finalized episodes count. Generating a playlist, however many times, adds nothing to
a channel's history. An episode is finalized when you **Mark as aired** (or import a past
tracklist), and the history stores the tracklist as it aired, including your edits.
Finalizing the same tracklist twice is refused. In **Archives** you can open an episode's
tracklist, correct its air date, or **Remove from history** an episode that was finalized
by mistake or never published; its exported files are kept.

For a past episode, enter its air date and paste the tracklist in `Artist - Song - HH:MM:SS`
format. A tab between artist and title also works. After an upload is available to listeners,
select its actual air date and **Mark as aired**. You can also confirm a pending upload from
**Archives**. Drafts leave the channel's rules untouched.
Pending uploads still prevent an accidental second upload with the same tracks.

Open **Radio Mode** in the playlist’s export controls. MixArc checks the current order for
Mixcloud’s Featured Artist Rules and identifies tracks that need attention. Its all-listener
check allows up to three tracks per credited artist and three per release. Keep a 30-second
break from the release between groups if you play three tracks from it. The show must run
longer than 15 minutes. A runtime around 90 minutes is a programming choice.

The dialog follows the playlist on screen. After a show is rendered it stays in the dialog
while that same playlist is loaded, so you can upload it or confirm its air date. Load or
generate a different playlist and Radio Mode opens a new export for it; if the earlier show
is not finalized yet, **Go to it** brings it back.

Install `ffmpeg` and `ffprobe` on the MixArc host. **Render locally** joins the full tracks
in their current order. Each completed render creates a permanent episode folder under
its channel in `exports/radio/` in your MixArc home. It contains the show audio, ordered
`playlist.m3u8`, timestamped `tracklist.txt`, and `episode.json`. The manifest records
the channel and track IDs, credits, and publication state. Exports without a selected
channel go under `_unassigned`. On restart, MixArc can rebuild episode history from the
saved manifests. Back up `data/radio_history.db` alongside the channel folders to preserve
channel settings and older history without manifests.

Choose lossless FLAC or 320 kbps MP3. MixArc uses existing track
ReplayGain and peak tags when available, measures loudness and peaks when needed, and
applies gain while rendering with peak headroom. Source files are opened read-only.

For **Render and upload**, create a **Read and write** personal access token in the
[Mixcloud developer dashboard](https://www.mixcloud.com/developers/) and set it as
`MIXARC_MIXCLOUD_ACCESS_TOKEN` in the environment that launches MixArc. The export
defaults to anyone with the link. You can open the existing **TIDAL** export with the
approved order while it is still the current playlist. If Mixcloud cannot confirm an
upload, inspect your shows and drafts before starting a new export. Use accurate
credits and lawfully released recordings, and keep song titles in the tracklist.
[Mixcloud terms](https://www.mixcloud.com/terms/)

**Tags and cover art.** Mixcloud takes up to five tags per show. The channel name is always
sent as the first tag, so every episode of a channel can be found by it. The dialog lists the
most common genres across the show's tracks (from your library's published genres) with the
number of tracks that carry each; the most common ones are selected to fill the remaining
tags, and you can change the selection. **Cover art** takes a JPEG or PNG up to 10 MB. The
tags and a copy of the image (`cover.jpg` or `cover.png`) are saved in the episode folder
and its `episode.json`. For a show rendered locally you can still change both before
**Upload to Mixcloud**. MixArc sends them only at upload: it does not edit a show that is
already on Mixcloud.

## What's new

- **MuQ is now the only sonic embedding.** The earlier MERT embedding and the original hand-built
  towers are gone from the runtime path (code removed, artifacts archived under
  `data/archive/mert_2026/`) — there's no `--sonic-variant` flag or config switch to pick between
  them anymore.
- **Collapse prevention shipped on.** Anti-center scoring and mini-piers (structural waypoint
  insertion) both ship active in `config.example.yaml`, along with variable-length bridges that
  flex a segment to land on a better edge instead of forcing a rigid even split.
- **Tag-steering.** Artist-mode playlists can now be softly steered toward specific genre facets of
  the seed artist's own catalog, picked from chips in the GUI.
- **Pace rebuilt on tempo + rhythmic density.** BPM and onset-rate bands replaced an old
  rhythm-cosine floor that was near-noise and unsatisfiable for ambient/beatless artists.
- **Manual artist links.** A new "Artist Links" GUI tab lets you declare aliases (full identity
  merge) and sibling projects (independent catalogs, kept spaced apart) for names automatic
  normalization can't catch — a runtime resolution layer with no `metadata.db` or artifact changes.
- **Rebuilt candidate pooling fixes broken transitions.** Each segment's candidates are now drawn
  from the whole library relative to that segment's two anchor tracks, instead of a fixed
  neighborhood decided before the playlist's shape was known — this closes the small number of
  cases where a genuinely bad, "sticks out" transition used to ship even though a much better
  connecting track existed in your library. The weak-edge recovery pass now also catches an edge
  that's merely *worse than what the rest of the playlist achieved*, not only edges that are
  outright broken. A seed artist's own outlier/one-off tracks are now less likely to be picked as
  the playlist's very first or last track when a more representative track from their catalog is
  available.

## Quick Start

```bash
# 1. Install (Python 3.11+ required)
pip install -e .[web]         # browser GUI + generation (recommended baseline)
pip install -e .[web,ai]      # + Claude Agent SDK, needed for genre enrichment
pip install -e .[web,ai,muq]  # + muq/torch, needed to BUILD the MuQ embedding (analyze only —
                               # not needed just to generate against an artifact that already has it)
pip install -e .[web,dev]     # contributors: + pytest, ruff, mypy, pre-commit (combine with any of the above)

# 2. Configure
cp config.example.yaml config.yaml
# Edit config.yaml: music_directory, database_path, API keys

# 3. Verify environment
python tools/doctor.py

# 4. Scan + enrich + build the artifact — one command, 15 ordered stages
python scripts/analyze_library.py
#   or a subset:  python scripts/analyze_library.py --stages scan,muq,artifacts,verify
#   see the stage list:  python scripts/analyze_library.py --help

# 5. Generate playlists
python main_app.py --artist "Slowdive" --tracks 30
python main_app.py --genre "shoegaze" --tracks 30
# Note: there is no --seeds flag. Multi-track seed playlists ("DJ Bridge" mode) are GUI-only —
# pick several tracks in the browser GUI and generate from there.

# 6. Launch the browser GUI (http://127.0.0.1:8770)
python tools/serve_web.py
```

On Windows, run `powershell.exe -NoProfile -File tools\make_shortcut.ps1` from the checkout
to add **MixArc** to the Start menu. If you use a custom Python environment, activate it
first or pass its `python.exe` path with `-PythonExe`. Search for **MixArc**, right-click
it, and choose **Pin to taskbar**. Clicking the icon starts the local server if needed
and opens MixArc in your default browser.

For phone access on a private network, set `MIXARC_LAN_ADDRESS` to the PC's private
IPv4 address and `MIXARC_LAN_PASSWORD` to a dedicated password in the environment
that starts MixArc. Open the LAN address on your phone and sign in as `mixarc` with
that password. The same server keeps its desktop address at `127.0.0.1` for local
use. With an explicit non-loopback `--host`, MixArc refuses to start unless
`MIXARC_LAN_PASSWORD` is set, and then applies the password to all browser requests. Use
HTTPS on a shared network. The environment variables are listed in
[docs/CONFIG.md](docs/CONFIG.md) under "Environment variables".

See [docs/GOLDEN_COMMANDS.md](docs/GOLDEN_COMMANDS.md) for the full command reference and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how it all fits together.

## Playlist modes

Four independent axes control cohesion vs. discovery. Each can be set in the GUI or via CLI
flags. `cohesion_mode` drives the beam search itself; the other three shape what's allowed into
the candidate pool before the beam ever runs.

### Playlists from a named genre (`--genre`)

**Sonic character** learns what distinguishes the named genre from nearby styles in your library.
It favors artists with releases in the genre and admits only strong sound matches from outside
that group. The playlist can be shorter when the library has too few eligible artists.
Choose **Related genres** in the browser or pass `--genre-strategy related` to use the
taxonomy-neighbor pool.

### Cohesion mode (`--cohesion-mode`)
Overall beam tightness — how strictly the bridge search holds to a coherent path.

| Mode | Behaviour |
|---|---|
| `strict` | Tightest beam — minimal drift between piers |
| `narrow` | Cohesive |
| `dynamic` | Balanced (default) |
| `discover` | Loosest — allows more exploratory bridges |

### Genre mode (`--genre-mode`)
How closely candidates must match the seed's genre profile, blended against sonic similarity:

| Mode | Genre weight | Behaviour |
|---|---|---|
| `strict` | 0.80 | Ultra-tight genre coherence — stay within the seed genre |
| `narrow` | 0.65 | Close to seed genre with some flexibility |
| `dynamic` | 0.50 | Balanced genre exploration (default) |
| `discover` | 0.35 | Venture into related genres |
| `off` | 0.00 | Sonic-only — ignore genre completely |

### Sonic mode (`--sonic-mode`)
Sonic-similarity admission floor and blend weight in the MuQ space:

| Mode | Sonic weight | Behaviour |
|---|---|---|
| `strict` | 0.85 | Very similar sound, minimal variation |
| `narrow` | 0.70 | Familiar sound, strict coherence |
| `dynamic` | 0.50 | Balanced (default) |
| `discover` | 0.35 | Broader sonic palette, varied textures |
| `off` | 0.00 | No sonic floor — genre-only |

### Pace mode (`--pace-mode`)
Tempo + rhythmic-density fidelity, independent of the sonic embedding — two hard log-distance
bands (BPM, onset rate) plus a soft penalty that widens on backoff so pace never blows the
generation budget. No `discover` level on this axis (only `strict` / `narrow` / `dynamic` / `off`).

| Mode | BPM band (admission / bridge, log₂) | Onset band (admission / bridge, log₂) | Soft penalty strength |
|---|---|---|---|
| `strict`  | 0.30 / 0.40 | 0.30 / 0.40 | 0.50 |
| `narrow`  | 0.50 / 0.60 | 0.50 / 0.60 | 0.40 |
| `dynamic` | 0.75 / 0.85 | 0.75 / 0.85 | 0.30 (default) |
| `off`     | ∞ / ∞ | ∞ / ∞ | 0 |

Because pace reads BPM/onset-rate database features rather than the sonic embedding, it works
identically no matter what the sonic space is doing — including on beatless/ambient seeds where a
raw BPM comparison would be meaningless (handled via an onset-rate trust gate).

### Examples

```bash
# Tight shoegaze/slowcore — stays slow, stays cohesive
python main_app.py --artist "Slowdive" \
    --cohesion-mode narrow --genre-mode narrow --pace-mode strict --tracks 30

# Same genre, explore varied sonic textures
python main_app.py --artist "Bill Evans" \
    --genre-mode narrow --sonic-mode discover --tracks 30

# Pure sonic similarity, no genre constraint
python main_app.py --genre "ambient" \
    --genre-mode off --sonic-mode dynamic --tracks 30
```

## Multi-seed ("DJ Bridge") playlists

Every playlist — single-artist or multi-seed — is built on the same pier-bridge topology: seeds
become fixed piers, and a beam search fills the bridge between each adjacent pair with a smooth
transition and a genre arc routed across the taxonomy graph. Multi-track seed lists are currently
**GUI-only** — select several tracks in the browser GUI to build a playlist that bridges between
all of them in sequence. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full pier-bridge
walkthrough.

**Seed locks.** With two or more seeds, each seed row has **First** and **Last** buttons. A
seed set to First opens the playlist and one set to Last closes it; the other seeds are placed
where they flow best. MixArc says so when a lock cannot be honored (for example, two seeds asked
for the same slot).

**Genre lean.** In Seeds mode, **genre lean** lists the genres of your staged seeds, most common
first, with the number of seeds that carry each. Pick up to three to nudge the tracks between your
seeds toward them: ambient for an ambient show whose seeds are also tagged spiritual jazz, say. It
is a lean, not a filter. Your seeds stay exactly as chosen, tracks that fit the sound can still
appear without carrying the tag, and transitions are held to the same standard as an unsteered
playlist. The selection resets when a chosen genre is no longer among the seeds.

## Project structure

```
.
├── main_app.py                  # CLI entry point
├── config.example.yaml          # Configuration template (copy to config.yaml)
├── src/
│   ├── playlist/                # Generation pipeline
│   │   ├── pipeline/            # DS pipeline orchestration
│   │   ├── pier_bridge/         # Beam search, anti-sag scoring, pace gate, recovery cascade
│   │   ├── repair/              # Post-beam edge repair (weak-edge cascade)
│   │   ├── candidate_pool.py    # Admission filtering (sonic, genre, pace, IDF, tag-steering)
│   │   ├── tag_steering.py      # Artist-mode soft genre lean
│   │   ├── genre_idf.py         # IDF computation for genre weighting
│   │   └── mode_presets.py      # Cohesion/genre/sonic/pace mode presets
│   ├── analyze/                 # MuQ extraction runner + intro/outro scan
│   ├── features/                # Audio feature extraction + artifact resolution
│   ├── genre/                   # Genre authority, taxonomy graph adapter, granularity
│   ├── ai_genre_enrichment/     # Multisource enrichment (collection + adjudication)
│   ├── playlist_web/            # FastAPI web app (Generate / Tools / Genre Review / Taxonomy)
│   └── playlist_gui/            # Generation worker (NDJSON) + shared policy layer
├── web/                         # React + TypeScript + Vite browser front-end
├── scripts/                     # analyze_library orchestrator, artifact/fold scripts
├── tools/
│   ├── doctor.py                # Environment validator
│   └── serve_web.py             # Browser GUI launcher
├── tests/                       # pytest suite (smoke / integration / golden / slow markers)
└── docs/                        # See docs/ARCHITECTURE.md for the current map
```

## Diagnostics

```yaml
# config.yaml — enable per-edge audit
playlists:
  ds_pipeline:
    pier_bridge:
      emit_selected_edge_audit: true   # per-edge transition/sonic/genre/bridge breakdown in logs
```

- **Edge audit** (`emit_selected_edge_audit: true`): logs the transition, sonic, genre, and bridge
  score for every transition, plus BPM distance and title flags.
- **Weakest-edge report**: always on — shows the lowest-transition edges with artist names.
- **Quality metrics**: every generation reports transition stats (min / mean / p10 / p90) and
  distinct-artist count.

### Track replacement (GUI)
Right-click any non-pier track in the playlist table → **Replace this track…**. The dialog offers
Search, Best Match, Different Pace, Different Genre, and Different Sound — the auto modes require
the replacement to clear the transition floor against both neighbours.

Replacements are saved as you make them. Finished playlists stay in the Jobs list across restarts,
edited ones are marked, and **restore** brings back the edited version. **Clear** keeps edited
playlists. When a later run starts from similar-sounding seeds, it leans away from tracks you
replaced. That is a preference, not a ban: a track that nothing else can stand in for may return
(`docs/PLAYLIST_ORDERING_TUNING.md`, Knob 14).

### Genre Review & Taxonomy (GUI)
The **Genre Review** and **Taxonomy** sub-tabs (under the Advanced panel) let you adjudicate
enrichment suggestions per release and grow/edit the taxonomy graph itself, respectively —
decisions persist immediately and feed back into the next generation.

### Artist Links (GUI)
The **Artist Links** sub-tab (under the Advanced panel) links artist names that should count as one
act. Pick a type — **Alias** (same act, different spelling → treated as one artist for seeds,
diversity, dedup, and Fire popularity) or **Same artist** (distinct projects → kept independent but
never placed within `min_gap` of each other) — add two or more members via typeahead over your
library's artists, and Save. Links take effect on the next generation (`data/artist_aliases.yaml`);
no re-scan or artifact rebuild.

## License

MIT — see [LICENSE](LICENSE).
