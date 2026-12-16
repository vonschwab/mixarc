# Genre Enrichment and Publishing

How album genres get from raw tags to the genres playlist generation reads. This describes the
code as it runs today. For the table that generation reads, see the `genre-data-authority`
skill and `src/genre/authority.py`; for the taxonomy the stages resolve against, see
[`LAYERED_GENRE_GRAPH_SPEC.md`](LAYERED_GENRE_GRAPH_SPEC.md).

## What it does

Genre enrichment is an offline step in the Analyze Library pipeline. Playlist generation never
calls it and never waits on it (local-first). Its output is one table in `data/metadata.db`,
`release_effective_genres`, written by the `publish` stage. Generation reads genres only from
there.

```
file tags, MusicBrainz, Discogs, Last.fm   (stages: scan, genres, discogs, lastfm)
        |  raw tags in metadata.db (track_genres, album_genres, artist_genres)
        |  Discogs/Last.fm evidence in the sidecar data/ai_genre_enrichment.db
        v
adjudicate  -> album-level genre proposals            (sidecar, `adjudications`)
apply       -> graph assignments, or a review queue   (sidecar)
publish     -> release_effective_genres               (metadata.db)
```

`enrich` (opt-in, not in the default run) classifies source tags and materializes graph
assignments by a tag-level route that `adjudicate` + `apply` replaced.

## Safety

- `data/metadata.db` is written only by `publish` (and by the scan/genre-fetch stages). Before the
  first stage in a run that writes it, Analyze Library takes a checked backup and stops if that
  fails (see [`GOLDEN_COMMANDS.md`](GOLDEN_COMMANDS.md) "Backup before the first write").
- `publish` is one transaction, idempotent, and limited to the derived genre tables. It does not
  touch `tracks`, sonic data or the raw `*_genres` tables. A dry run rolls back.
- Everything else (source pages, adjudications, review queue, user overrides) lives in the
  sidecar `data/ai_genre_enrichment.db`.
- Music files are never written.
- Keys come from the environment or `config.yaml`; none are committed.

## Providers

`ai_genre.provider` in `config.yaml` (the `PG_AI_PROVIDER` environment variable overrides it):

| Provider | Needs | Behavior |
|---|---|---|
| `zero_touch` (shipped default) | nothing | No LLM and no account. `adjudicate` and `apply` skip with a logged reason. `enrich`, if run, still classifies tags deterministically and leaves unknown tags unmapped. Genres come from file tags and the Discogs/Last.fm/MusicBrainz fetches. |
| `claude_code` | Claude Code signed in, `pip install -e .[ai]` | Claude Agent SDK on your subscription. No per-token billing. No web search. This is also what the code uses when `ai_genre.provider` is absent. |
| `anthropic_api` | `ANTHROPIC_API_KEY`, `.[ai]` | The same client, authenticated by your API key. |
| `openai` | `OPENAI_API_KEY` | Used by the OpenAI-only commands (`extract-bandcamp`, `model-prior*`). |
| `skip` | nothing | No enrichment: `adjudicate`, `apply` skip and `enrich` leaves unknown tags unmapped. |

`ai_genre.claude_model` (`haiku`, `sonnet`, `opus`) sets the model for `enrich` and ad hoc calls. The
`adjudicate` and `apply` stages take `--adjudicate-model` (default `sonnet`).

Analyze Library's pre-flight checks the configured provider before running `adjudicate`.

## The stages

**`adjudicate`.** One call per album that has no complete adjudication under the current prompt
version. The model returns a tight set of specific genres (about 3 to 6, each `core` or
`secondary`), with mood, texture, instrumentation, era and similar descriptors split out as facets.
Broad parents are not stored; the graph derives them. File tags are ground truth: a tag the model
drops sets `escalate`. Results go to the sidecar `adjudications` table. A rate-limit wall pauses the
stage and the next run resumes. `--force` re-adjudicates everything; `--limit N` caps albums.

**`apply`.** Deterministic, no LLM. Reads complete adjudications, maps each proposed term onto the
taxonomy (canonical, alias, or gap), and writes graph assignments for albums that did not escalate.
An escalated album goes to the review queue (`adjudication_escalations` in the sidecar) and still
gets a reduced-confidence assignment. Adjudications for albums that a rescan deleted are pruned
first.

**`publish`.** Builds `release_effective_genres` in one transaction. For each album it uses graph
assignments when the release has them, otherwise the raw per-source tags resolved through the
taxonomy (`source = 'legacy'`), then applies human overrides (`source = 'user'`). It re-syncs the
sidecar taxonomy from `data/layered_genre_taxonomy.yaml` first, runs
`scripts/validate_published_genres.py` afterwards, and logs
`publish: SUCCESS ... albums: N total, G graph, L legacy, U user-override`. When
`genre_source: graph` is configured, a real publish marks the genre inputs dirty so the `artifacts`
stage rebuilds in the same run.

**`enrich` (opt-in).** Classifies extracted source tags (genre or style, descriptor, instrument,
place, format, mood), asks the model only about tags the deterministic rules cannot place (unless
the provider is `zero_touch` or `skip`), and materializes graph assignments. A release whose
evidence has not changed since its last materialization is skipped unless `--force`, so a routine
run does not rewrite hand-corrected genres.

## Human review

- The browser's Genre Review tab lists escalated albums. Accept, edit, reject or revert records the
  decision in the sidecar queue and writes the album's assignments. The **Publish decided** button
  takes a checked backup of `metadata.db` and then runs `publish`. Publishing from the browser is
  for the canonical checkout (port 8770).
- The edit-genres dialog on an album, and `scripts/apply_reviewed_genre_decisions.py` (dry run by
  default, `--apply` to write), store a durable override in `ai_genre_user_overrides` (genres to add
  and remove per release). Every `publish` reapplies it, so a later run does not revert the
  decision. An override wins over every automatic source.
- `python scripts/ai_genre_enrich.py review-escalated` reviews escalations at the command line;
  `review` walks unclassified tags.

## Sidecar database

`data/ai_genre_enrichment.db`. `release_key` is `normalized_artist::normalized_album` (punctuation
stripped, lowercased).

| Table | Holds |
|---|---|
| `adjudications` | One album-level proposal per album and prompt version, with status, response and input hash. |
| `adjudication_escalations` | Held-back proposals awaiting a decision, with the reason and any dropped file tags. |
| `ai_genre_user_overrides` | `release_key`, `genres_add_json`, `genres_remove_json`. |
| `enriched_genres`, `enriched_genre_signatures` | Accepted genre or style rows and the per-release signature from the tag route. |
| `ai_genre_source_pages` | Source pages (Last.fm tags, Bandcamp tags, local ingest) with their tags. |
| `ai_genre_release_checks`, `ai_genre_suggestions`, `ai_genre_run_log` | Per-release recommendations and run counters from `ai_genre_enrich.py run`. |
| `ai_genre_model_priors`, `ai_genre_model_prior_terms` | Provisional no-web priors from `model-prior`; never authoritative and never read by artifact builds. |

## Source policy for the tag route

Use local metadata first. When outside evidence is needed it comes from release-specific sources:
the artist or label page, Bandcamp release tags, release notes. MusicBrainz, Discogs and Last.fm
already arrive through their own stages, so they are not rediscovered. User-tag clouds, streaming
mood tags, Wikipedia summaries, SEO and lyrics pages, review aggregators and artist biographies
are not primary evidence. Store source URLs and short evidence, never full page text. Bandcamp tags
are read from a supplied release URL; the tool does not crawl.

A recommendation declares its basis (`local_metadata`, `authoritative_source`, `hybrid`,
`model_knowledge`, `review_context`). Only `authoritative_source` and `hybrid` additions can ever be
auto-apply eligible, and the `auto_apply_eligible` flag is advisory: nothing applies a
recommendation without `apply` or a human decision.

## Commands

Analyze stages (the normal route):

```bash
python scripts/analyze_library.py --stages genres,discogs,lastfm,adjudicate,apply,publish
python scripts/analyze_library.py --stages adjudicate --adjudicate-model sonnet --limit 50
python scripts/analyze_library.py --stages publish --dry-run
```

The sidecar tool, `scripts/ai_genre_enrich.py` (global flags `--metadata-db`, `--sidecar-db`,
`--model`):

```bash
python scripts/ai_genre_enrich.py discover --limit 50 --dry-run
python scripts/ai_genre_enrich.py run --limit 100 --web-mode off
python scripts/ai_genre_enrich.py run-one --artist "Takashi Kokubo" --album "太陽風～オーロラの神秘～" --web-mode required --dry-run
python scripts/ai_genre_enrich.py report
python scripts/ai_genre_enrich.py review-escalated --limit 20
python scripts/ai_genre_enrich.py model-prior-one --artist "Duster" --album "Stratosphere" --dry-run
```

Other subcommands: `prepare-batch`, `collect-batch` (a stub), `extract-tags`, `classify-tags`,
`build-enriched`, `show-enriched`, `ingest-local`, `extract-lastfm`, `extract-bandcamp`, `review`,
`graduate-reviewed`, `graduate-ai`, `model-prior`, `model-prior-report`, `graph-init`,
`graph-report`, `graph-build-assignments`, `graph-show-release`, `graph-fixture-report`,
`hybrid-enrich-one`, `propose-growth`. Run `python scripts/ai_genre_enrich.py <command> --help` for
the flags. Web modes other than `off` need the OpenAI provider; `claude_code` raises on them.

Install the optional SDK before real calls: `pip install -e .[ai]`.
