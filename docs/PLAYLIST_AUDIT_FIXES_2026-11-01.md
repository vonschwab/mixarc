# Stephen Steinbrink audit fixes — 2026-11-01

Follow-up to `audit/playlist_log_review_2026-11-01_steinbrink.md`.
Existing uncommitted work was preserved. The Last.fm API key was retained as requested.
No production database, music file, or live configuration changes were made.

## Implemented corrections

| Problem | Resulting behavior |
| --- | --- |
| Exclusions changed transition coordinates | A cached full artifact computes immutable `SonicCentering` means once. Allowed/excluded/nested bundle restrictions retain those means. Beam search, tail/global repair, reporting, and replacement scoring use the same artifact coordinate system. |
| Segment weights silently ignored downstream | Effective end/start, mid/mid, and full/full weights are serialized in playlist statistics and applied by reporting and replacement suggestions. Explicit `centered=False` is preserved. These weights describe track segments, independently of the removed sonic towers. |
| Final artist counts reverted to raw display credits | Core preserves the builder's computed primary identities. Artist-mode finalization reuses final edges and identity counts when the emitted order is unchanged. Changed content refreshes canonical counts and all four transition summaries together. |
| Successful HTTP DEBUG messages exposed credentials | Both entry points suppress HTTP request-detail logging. Owned console, shared-file, playlist-file, and worker handlers use `CredentialRedactingFormatter`, which redacts after argument interpolation and exception formatting. This also protects an explicitly re-enabled DEBUG logger. |
| Allowed length flexibility generated misleading warnings | Allowed variable-length builder output and orchestration validation are INFO. A mismatch with variable length disabled remains a builder WARNING. |
| Weak transitions lacked an actionable log summary | The DS runner emits a quality WARNING with final minimum T, target, and below-target count. This remains separate from recency/artist hard-invariant degradation. |
| Negative collaboration / inflated swap count diagnostics | Collaboration counts use the same retained membership set. Repair diagnostics report accepted swaps, refusal counts, and refusal reasons separately. |

The new helpers are `src/features/sonic_centering.py` and
`src/playlist/final_metrics.py`. Artifact means are runtime metadata: no NPZ rebuild
or database migration is required. Finalization also avoids an unnecessary full-artifact
edge/PCA recomputation when the final order already matches the DS result.

Fixing the scoring context can change newly generated playlists because search now
optimizes the same score that the listener sees. Existing exported playlists are not
modified. Historical logs are retained unchanged; formatter protection applies to
new output.

## Validation

- **206 focused tests passed**, covering allowed/excluded/nested restrictions,
  custom segment weights, artifact loading, pipeline plumbing/goldens, repair,
  recency resilience, spacing, worker replacement cache, artist-mode finalization,
  API metric serialization, request logging, and credential protection.
- **Live-artifact Steinbrink generation regression passed** in 124.63 seconds.
  It used the logged twelve artist piers, the real GUI policy/config chain,
  dynamic axes, strong spacing, Bangers, and deterministic pre-order exclusions.
  Every SQLite handle was read-only with `query_only`. Final builder/repair T
  values and report T values agreed within **1e-8**; computed artist counts were
  preserved, all anchors remained, no excluded track returned, and identity
  spacing held. This run tests the scoring regression; it does not replay the
  original Last.fm checkpoint or recluster the artist's catalog.
- Credential tests exercise successful urllib3 DEBUG output, forcibly re-enabled
  DEBUG logging, warning exception tracebacks, structured/quoted credentials,
  CLI arguments, and Bearer/Basic values. Synthetic keys are used throughout.
- Ruff passed for source and changed tests; configured mypy passed for 201 source
  files; `git diff --check` passed for the changed paths.
- No full-suite pass is claimed. The focused run reports an existing synthetic
  zero-variance PCA warning, and the environment reports an asyncio fixture-scope
  deprecation notice. An initial live-test assertion incorrectly compared reference
  object identity across an artifact-cache reload; it was corrected to compare
  reference values. Subsequent live scoring/count/spacing assertions passed.

## Weak-transition recommendation

The original playlist's “Step's Disappearing Coin” anchor remains a separate
quality problem. Making its scores agree does not establish that it now connects
well. The original local probe found that replacing only this anchor while keeping
its two neighbors made the worst adjacent transition worse.

The recommended next experiment is a **bounded automatic-anchor reselection pass**:

1. After ordinary recovery, select one automatic artist anchor still touching a
   below-target edge. Keep explicit listener-selected seeds fixed and carry anchor
   provenance explicitly rather than assuming every seed is replaceable.
2. Try a small number of unused, eligible tracks from the same artist, favoring
   compatible cluster coverage and stronger catalog support.
3. Rebuild both adjacent bridges for each trial using the same GUI-derived config,
   artifact coordinate system, exclusions, popularity policy, and identity rules.
4. Accept a trial only when the playlist's weakest edge improves by the existing
   recovery margin, the other quality summaries remain acceptable, all hard
   constraints hold, and the artist-presence count is preserved.
5. Bound trials and total recovery work; log candidates, refusals, score changes,
   elapsed time, and whether the original anchor was retained. Compare Stephen
   Steinbrink with representative artist/genre/seed cases before enabling a new
   default.

No automatic-anchor selection policy, scoring threshold, repair margin, or artist
presence setting was changed in this patch. The quality WARNING makes an unresolved
case visible while that experiment remains separate from the confirmed fixes.

Restart the web app/worker to load these Python changes. The running app was not
restarted by the validation process.
