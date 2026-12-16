# Playlist audit fixes — 2026-10-30

Implementation follow-up to `audit/playlist_log_review_2026-10-30.md`.
Existing uncommitted work was preserved. No production database, music file, live
configuration, scoring-weight, repair-threshold, or mini-pier-budget changes were made.

| Finding | Implementation |
| --- | --- |
| F1: mini-pier spacing | Revalidate final redistributed anchor positions. Reseat or drop conflicting automatic waypoints before beam construction; preserve original requested anchors. Use existing identity and alias/sibling resolution. |
| F2: history coverage gaps | Freeze pagination bounds. Stop at an incomplete page; retain the previous persistent cache checkpoint. Resume pending work in a bounded process-local store. Persist only a complete window, with its actual coverage end. |
| F3: history retry latency | Default soft refresh budget of 5 seconds, 60-second complete-cache freshness interval, cooperative cancellation, and freshness warnings with available-history fallback. Cold backfills can progress across requests/clients in the same worker. |
| F4: recovery identity mismatch | Deletion recovery compares participant/alias/sibling key sets, matches the minimum-gap boundary, and cannot compress an existing breach. Both seed piers and generated mini-piers are protected from deletion. |
| F5: repeated library loading | Bounded process-local snapshot cache with read-only SQLite `data_version` monitoring. Any database commit conservatively invalidates the snapshot. Return independent dictionaries in the original order. |
| F6: log correlation | Request-scoped `ContextVar` IDs, teardown restoration, per-file request filtering, collision-safe file creation, and completion timing. CLI logging receives a run ID when none is supplied. |
| F7: missing GUI percentiles | Compute P10/P90 from finite final transition scores and serialize through the existing worker/API fields. |
| F8: HTTP/key leakage risk | Runtime history client uses HTTPS. Request-error logs include exception types/statuses rather than URLs or query strings; permanent HTTP 4xx errors are not retried. |
| F9: inconsistent artist counts | Text reporting prefers the structured pipeline count, with the existing canonical primary-identity normalizer as fallback. |

The shared spacing helper reuses the existing identity resolver, alias map, and
sibling lookup. Snapshot invalidation uses SQLite and the standard library; logging
uses `contextvars`. No application dependencies or lint/type ignores were added.

## Verification

- **178 targeted tests passed** in 4.52 seconds, covering pagination loss/resumption,
  cache compatibility/freshness, mocked HTTP failures and cancellation, mini-pier
  spacing, alias/collaboration/sibling identity, deletion recovery, snapshot
  invalidation/mutation isolation, overlapping request logs, reporting, and API metrics.
- **Live-artifact GUI-fidelity Kiwi regression passed** in 129.58 seconds. It reused
  the logged ten Kiwi piers with the production GUI config chain, 60 tracks,
  strong artist spacing, and Bangers. All SQLite handles were forced read-only
  with `query_only`. It returned 60 tracks with no non-seed artist-gap violations
  and no transitions below the configured floor. This is a seeds-mode reproduction
  with logged artist piers, not a rerun of artist clustering or live Last.fm recency.
- Ruff passed for all `src`, `main_app.py`, and the changed test files.
- Configured mypy check passed across 199 source files.
- `git diff --check` passed for the changed tracked code/config/test paths.
- No full-suite pass is claimed. The live-artifact test also reports the existing
  explicit-seed cap notice (ten requested Kiwi anchors versus the seed-mode cap
  of eight); it does not assert a notice-free artist-mode request.

The first test attempts were blocked by unavailable dependencies and temporary
directory permissions. The successful runs used the isolated `.venv-audit-fixes`
environment and workspace-local test temporary files. Dependencies came from the
repository's existing `.[web,dev]` extra.

## Performance measurement

A read-only production-library benchmark bypassed client/schema initialization:

| Rows | First read in this measurement | Snapshot hit | Output validation |
| ---: | ---: | ---: | --- |
| 44,055 | 1.1674 s | **0.0121 s** | Identical rows/order, independent dictionaries |

Raw result: `audit/playlist_audit_fixes_benchmark_2026-10-30.json`.
The first query still runs on a cache miss. This measurement does not establish
cold-disk performance or promise an end-to-end generation speedup. History-cache
commits also conservatively invalidate the library snapshot.

## Operational notes

- Restart the web app/worker to load these Python changes. The running app was
  not restarted during verification.
- `lastfm.history_refresh_budget_s` and `lastfm.history_cache_ttl_s` are documented
  in `docs/CONFIG.md` and the example config. Existing live config files need no
  migration; missing keys use the new defaults.
- The refresh budget is a cooperative soft deadline, with bounded socket timeout
  settings, not a hard process-level wall-clock cutoff.
- Incomplete history is reported through freshness logs and `history_status`;
  it is not misclassified as a playlist artist-spacing/cap invariant breach.
- Up to four pending history windows are retained in the worker process. A worker
  restart or eviction can require fetching pending pages again; the last complete
  persistent checkpoint stays intact. Existing legacy cache gaps are not repaired
  retroactively without a new full history fetch.
- A thin waypoint pool can now produce fewer automatic mini-piers to preserve
  identity spacing. Original seeds remain fixed and interiors are reallocated.
- The audit's repair-epsilon, mini-pier-count, and search-budget tuning experiments
  remain separate; their current live settings were preserved.
