# MixArc MuQ transition handoff

December 15, 2026 · Windows checkout `C:\Users\Dylan\Desktop\PLAYLIST_GENERATOR_V3` · branch observed during handoff `feat/followup-open-items`

## Outcome (same day)

Resolved for now: the live default is **20% outro->intro on its own sigmoid (center 0.20, scale 0.10), 80% middle of track**, tunable at `playlists.ds_pipeline.pier_bridge.transition_scoring` (recipe: `PLAYLIST_ORDERING_TUNING.md` Knob 3b).

- **Cause.** The end->start term shared a sigmoid fitted to the middle-of-track cosine band (realistic candidates: median 0.56 vs 0.25 for end->start). At 70% it was near zero for ~60% of candidates, so the search chased rare outro/intro matches, gave up whole-track fit, and dragged mean `T` from ~0.85 to ~0.58, leaving the relative tail-DP and repair triggers on their 0.30 floor.
- **Blind clips (34, 20 s each side).** No real handoff was rated rough. The end->start cosine tracked ratings (Spearman +0.52); middle similarity did not. A 20-second window was no better than 10.
- **Blind whole playlists (six-seed case).** Dylan ranked middle-only first, 35% own-sigmoid a close second, and the live 70% order clearly worst. He chose 20% as the split.
- **Still open.** 20% has not been listened to yet. Fade-out outros score ~0.15 lower on end->start whatever follows.

Evidence, scripts and playlists: `test-results/muq-weight-study/`. The snippet at the bottom reproduces the *rollout* scoring, so it now passes that scoring's shared sigmoid explicitly; on today's library every track is scanned, while the frozen 12:50 p.m. artifact the table was computed on had 332 unscanned tracks.

## Takeover

Dylan heard worse transitions after the rollout of real 10-second intros and outros. Take over the **ordering and scoring investigation**. The audio extraction and incremental Analyze Library integration are already working. The evidence supports keeping the exact boundary measurements and testing how much influence they get in playlist generation. The 20-second evidence supports a later context experiment on a small sample. A library-wide 20-second scan is deferred.

Read [AGENTS.md](../AGENTS.md), especially its production database and music file rules. The checkout has substantial existing modifications and untracked files from multiple tasks. Work with the existing tree and preserve unrelated changes. Music files are read-only. Queries against production `data/metadata.db` must use read-only SQLite connections during diagnosis. Follow the repository's explicit authorization and backup rules before any write or migration. The normal Windows shell uses `py`.

## What changed in the two reported runs

- [12:40 p.m. baseline log](../logs/playlists/2026-12-15_124055_seeds_630fc7.log#L290) and [1:18 p.m. endpoint log](../logs/playlists/2026-12-15_131849_seeds_88f630.log#L339) used the same six seeds, resolved seed order, random seed 0, requested length 25, effective pier configuration, and candidate-pool settings. Both used dynamic genre, sonic and pace modes, One Each artist diversity, and a 10,600-track deduplicated pool. Their only shared tracks were the six seeds. They shared zero directed handoffs.
- The earlier artifact populated whole-track, intro, middle, and outro MuQ matrices with the same middle-of-track vector. The live loader now supplies real intro and outro vectors. Whole-track and middle vectors continue to come from the base artifact. Both logs show blend weights of 0.70 end-to-start, 0.15 middle-to-middle, and 0.15 whole-to-whole, with the MuQ sigmoid center 0.594, scale 0.092 and gain 1.0. The 0.70 term therefore started exerting a genuinely different preference at rollout.
- The baseline emitted 25 tracks. The endpoint run emitted 27 under the existing variable-bridge policy, including one segment extended from four to six interior tracks. Mean whole-track sonic similarity `S` fell from **0.794 to 0.699**. Its minimum fell from **0.650 to 0.450**. Mean genre similarity `G` rose from **0.815 to 0.830**. Both logs reported zero handoffs below the displayed **0.20** floor. That threshold did not flag the rough handoff described below.

### Fixed-order rescoring

Each row below uses the exact emitted track IDs in order. Both playlists were scored under each metric with the same historical blend and calibration. The diagonal reproduced the logged means to within 1e-6. The endpoint scorer preferred the newer order, and the middle scorer preferred the earlier order. This measures a tradeoff in the objectives. Dylan's listening feedback is the perceptual evidence.

| Playlist order | Middle scorer mean / p10 / min | Endpoint scorer mean / p10 / min |
| --- | --- | --- |
| 12:40 p.m. baseline | 0.866 / 0.728 / 0.640 | 0.357 / 0.257 / 0.195 |
| 1:18 p.m. endpoint | 0.698 / 0.503 / 0.139 | 0.606 / 0.407 / 0.263 |

The strongest failure example is [SPIRIT OF THE BEEHIVE — THE DOOR IS CLOSING → Tanukichan — The Blue Sky](../logs/playlists/2026-12-15_131849_seeds_88f630.log#L345). It scored **0.263** under the endpoint blend with a raw centered end-to-start cosine of **0.217**. The same pair scored **0.838** under the middle blend. The outgoing final 10 seconds measured −23.2 dBFS RMS versus −10.8 dBFS in the preceding 10 seconds. Its last four one-second bins were approximately −57, −68, −70, and −70 dBFS. The incoming first 10 seconds measured −12.4 dBFS RMS.

The endpoint run's repair trigger was **0.345**, down from **0.602** because the relative trigger follows the playlist's pre-repair mean. Repair flagged two handoffs, fixed one, and left the weakest in place after testing replacements. The swap rule requires enough improvement across the candidate's neighboring handoffs and enforces the artist and other eligibility constraints. Skipping “The Blue Sky” would have created a worse direct handoff to The Mary Onettes' “Evil Coast” at **0.193**. The weak edge therefore survived the existing repair cascade. [Repair log](../logs/playlists/2026-12-15_131849_seeds_88f630.log#L288)

## Listening and offline evidence before rollout

- The original [247-track pilot report](../test-results/muq-transition-pilot-final/muq-transition-pilot-rf_f3l7c/report.json) covered 433 handoffs across 15 saved playlists. The actual endpoint vectors changed the weakest edge in 12 of 15 comparisons. This established that the endpoints carried materially different information.
- The [tail-only audit](../test-results/muq-endpoint-ordering/tail-audit.json) exercised 17 tails across 14 playlists. It changed three orders and improved the weakest overall edge in zero cases. The [partial-coverage audit](../test-results/muq-endpoint-ordering/live-checkpoint-tail-audit.json) checked 11,850 edges without endpoint coverage and validated fallback behavior.
- In the first 12-clip blind round, endpoint-only flagged clips averaged **2.4/5** and middle-only flagged clips averaged **3.4/5**. In the [30-clip round](../test-results/transition-round-2/blind-listening/site-ratings.json), the corresponding means were **2.6** and **4.0**. Five of ten numerically rated endpoint-only flags were rough at 1 or 2, compared with zero of twelve middle-only flags. The user also flagged one speech clip and one silence clip. These rounds sampled clips to compare which scorer surfaced weak handoffs.
- The [15-case 70% beam comparison](../test-results/muq-endpoint-ordering/beam-fixed-seed-audit.json) improved the weakest blended edge in 15 of 15 cases when judged with a common 70%-endpoint metric, with a median gain of **0.0394**. Raw weakest endpoint cosine rose in 12 of 15, with a median gain of **0.2397**. Median genre similarity changed by **−0.0104**. The [35%](../test-results/muq-endpoint-ordering/beam-fixed-weight-035.json) and [50%](../test-results/muq-endpoint-ordering/beam-fixed-weight-050.json) runs are available. The 50% run matched the 70% run's median weakest blended gain, while the 70% run did better on the raw weakest endpoint cosine. This was a controlled comparison with fixed seed order and narrowed, fixed candidate sets.
- The [five-style holdout](../test-results/muq-whole-playlist-audition/holdout-beam-audit.json) gave the 70% version a higher weakest blended edge and p10 in 5 of 5 cases under the endpoint evaluation. Its median genre change was **−0.0008**. The ten 30-track blind playlists were prepared on disk. Dylan explicitly withdrew the tentative Jangle B vote because he had only listened to part of the playlist. The holdout has no completed whole-playlist preference to use as validation.
- The [boundary-level audit](../test-results/muq-whole-playlist-audition/boundary-coverage.json) found that **51/189** outros were at least 10 dB quieter than their preceding 10 seconds. The analogous intro count was **6/189**. Radiator Hospital's “Absolutely Positive” ended nearly silently, 52 dB below its preceding window. Adding an adjacent window to 11 quiet Jangle boundaries shifted 6 of 55 distinct handoff cosines by more than 0.10 in the [fixed-order context check](../test-results/muq-whole-playlist-audition/jangle-context-scores.json).
- In the [15-handoff longer-context blind round](../test-results/muq-context-audition/context-results.json), Dylan heard 30 seconds of outgoing and incoming audio. MuQ's ordering agreed with **35/63** unequal-rating comparisons for 10 seconds, **45/63** for 20 seconds, and **46/63** for 30 seconds. For quiet outros, 10 seconds got 4/7 and both longer lengths got 7/7. Ratings in this round were all 3–5. The 20- and 30-second representations averaged, then normalized, two or three successive 10-second MuQ windows, matching the input duration used in [MuQ-MuLan training](https://arxiv.org/html/2501.01108v1). Dylan agreed that 20 seconds was enough for musical context.
- The [rough-handoff follow-up](../test-results/muq-context-audition/rough-handoff-results.json) applied 10- and 20-second scores to 40 older rated handoffs, including ten rough and 22 smooth. Across 220 rough-versus-smooth comparisons, 10 seconds agreed with **202/220** and 20 seconds with **197/220**. Each put six of the ten rough entries in its lowest-scoring ten. Their union covered seven rough entries. Dylan heard only 10 seconds per side in these earlier rounds. This supports keeping the exact handoff score available while testing how to use longer context for musical flow.

The offline beam evaluations scored both arms using a metric that rewarded endpoint matching. They established that search responded to the new input. Dylan's live feedback is the first reported complete real-use comparison in this exact configuration, so the pilot scores alone cannot settle the production weighting or perceptual calibration.

## Code and data already in place

| Area | Where to look |
| --- | --- |
| Active loader and fallback | [src/features/artifacts.py](../src/features/artifacts.py#L108) loads a companion named `<artifact stem>_muq_endpoints_10s.npz`. [src/features/muq_endpoints.py](../src/features/muq_endpoints.py#L18) aligns by track ID and applies the saved whole-track MuQ transform. Missing endpoints fall back to the whole-track vector for that row. Use `use_muq_endpoints=False` for an in-process baseline. |
| Search, reporting, and repair | [src/playlist/transition_metrics.py](../src/playlist/transition_metrics.py#L186) defines the shared directed score. [src/playlist/pier_bridge/config.py](../src/playlist/pier_bridge/config.py#L82) defines the segment weights. [src/playlist/pier_bridge_builder.py](../src/playlist/pier_bridge_builder.py), [src/playlist/reporter.py](../src/playlist/reporter.py#L251), and the replacement and repair paths consume this scoring. The tail DP was corrected to fall back to whole-track similarity for invalid endpoint or middle pairs. Preserve parity across scalar, batch, and reporter paths. |
| Audio and incremental analysis | [src/analyze/muq_runner.py](../src/analyze/muq_runner.py#L146) reads true first and last windows, independently resamples to 24 kHz, and pads short tracks away from the boundary. [src/analyze/muq_endpoint_scan.py](../src/analyze/muq_endpoint_scan.py#L112) validates that both vectors exist and that path, size, and modification time still match. [scripts/analyze_library.py](../scripts/analyze_library.py#L2312) checks the middle and endpoint caches independently even when the catalog track-ID fingerprint is unchanged. Successful pairs are reused, interrupted work is checkpointed, and the companion is published atomically. |
| Audit and audition tools | [tools/muq_endpoint_beam_audit.py](../tools/muq_endpoint_beam_audit.py), [tools/muq_endpoint_order_audit.py](../tools/muq_endpoint_order_audit.py), [tools/serve_transition_audition.py](../tools/serve_transition_audition.py), and [the longer-context experiment](../test-results/muq-context-audition/experiment.py). Local tests and exports live under `test-results/` in this checkout. |

- The full snapshot completed at **11:15 a.m. Central on December 15**, with **45,142** successes and zero failures. Its reusable SQLite checkpoint is `data/artifacts/muq_endpoints_10s/endpoints.sqlite3`. The exported NPZ is `data/artifacts/muq_endpoints_10s/endpoints.npz`. The installed companion is `data/artifacts/beat3tower_32k/data_matrices_step1_muq_endpoints_10s.npz`, next to the base `data_matrices_step1.npz`. At rollout it matched **45,140 of 45,472** artifact rows, with **332** using the fallback. Those counts are tied to the earlier snapshot.
- At **1:30 p.m. Central** when this handoff was assembled, a later Analyze Library endpoint run was already in progress. It reported **45,039** cached tracks and **140** newly processed out of a **45,486**-track catalog, with zero failures at that checkpoint. Read the [current scan status](../data/artifacts/muq_endpoints_10s/status.json) before doing any maintenance. Let an active update keep its checkpoint and finish normally.
- Integration verification included 41 targeted tests and real Jazz/Jangle generation through the normal pipeline, with builder and reporter scores matching. The Analyze Library change passed 34 focused tests and a real MuQ smoke test on a temporary WAV and catalog. The first run filled missing endpoints for a track with a pre-existing middle embedding, and the second reused them. A cancellation regression test confirms that completed pairs survive interruption. The web build passed and the running app was restarted and verified healthy after integration. [Generation test log](../test-results/muq-10s-generation.log) · [Analyze Library smoke log](../test-results/analyze-muq-endpoints-smoke.log)

## Where to pick up

1. Reproduce this six-seed case through the normal generator and score every output on both signals, using the same seed order, candidate set, artist constraints, requested length, and random seed. Freeze the actual length for the controlled comparisons, then verify the winner under the normal variable-length policy.
2. Test lower endpoint shares, including 35% and 50%, and a design in which middle similarity guides ordering and exact endpoints contribute a weak-handoff penalty or repair signal. Measure p10 and worst edges under both scorers, along with audible weak moments. Inspect whether the legacy sigmoid and tail, repair, and deletion thresholds need their own endpoint calibration. Reuse the same score definition through beam, repair, reports and replacements.
3. Use fresh blind examples for listening validation and include fades, quiet intros, clear control edges and genuinely rough handoffs. Ask for complete playlist preferences or specific handoffs. Keep genre fusion and the user's One Each artist constraints intact. Treat a 20-second context blend as a separate pilot with cached 10-second endpoints plus one additional window per side on a small candidate set.

## Reproduce the fixed-order scores

The track IDs below were resolved from the logs by artist, title, duration, and each run's printed edge scores. This avoids choosing the wrong release when two tracks have the same display name. Run from the repository in its Python environment. The script reads the current artifacts only. Later analysis can update artifact contents, so preserve the historical values above when interpreting small score differences.

```python
from pathlib import Path

import numpy as np

from src.features.artifacts import load_artifact_bundle
from src.playlist.transition_metrics import build_transition_metric_context, score_transition_edge

orders = {
    "12:40 baseline": """
        93b9f6d7c65b2db399efd78f89844ee0 6c50056001f7374fb6df0943e0d87ab0 b1910558b515936721b97aaa99475b68 faa5ab6b3fd98d88063915aa6194db33 d0dd519c121ddac74255a1681618e4a9
        5e4e5861aceb15df866029478535c53a 70f98fce5a47c327af4bae6c272f65c7 96cd178e6c71015abfb5abd837401d0b 28b6116a19dc9c61d8bf05229a535853 28b19d8a1ea771765f0bc6168980ca93
        175d0fb78ae18d20c5777712be8d59e5 b85aa6882425acb15020677b4d9efc48 5030a1c4d979063e41c9ec50e06747d4 b382bad1906edec4805e991a5233d170 797825886f3a0a6a59123541a2da4e5c
        ca799d2839b82c04101bfdf183e41558 2783219d5e45cff89d95fe1c82307cda 656c4cdeea817d7c6c41ecf475c7306a b3d750f321609b77797de0249641c3ae fe199ffd77eca93c54395b160a4e4df1
        3b8f01ef9b5c6c9ff7454f5c856bef7f 2f046f31d0216e7c300cdeb18ae34239 ea3f473453efb176914de15434400188 306bd7b6c693610b7401e67a80294467 93e1adb8bf9ce20cc944223fb9450c6f
    """.split(),
    "13:18 endpoint": """
        93b9f6d7c65b2db399efd78f89844ee0 c10bc88204d09f4aa4eb5888c0b2c3af 17d3c1b26eb349c3bff709a0e093f940 8143eebbae85685a80b2ad9b2ec45319 874a7dda1d7205168e46d97c37f19c2a
        5e4e5861aceb15df866029478535c53a c3094ffaac1c006cdf7d58a572257f64 4d79aae92a682adfe14503afc6fcf710 ea15fe4cc8dff8eebe5aed363e541176 3a46f7fd81ea08838f75b44212aadf10
        175d0fb78ae18d20c5777712be8d59e5 3861a051dad45883dd00c58e06d8f632 d86697e5e6f917336ebe7ff61d3d17e4 2b7e122875e948ba5fd5da33892c703c 2ed14d4000f99babcb81170dd33161ae
        20c9e67cd99acebd0747c74317d42e75 4946a7431d69992400cf5f1bf22ca861 ca799d2839b82c04101bfdf183e41558 84ca3cae60b4de77df7096211d7c7bbb e3537c83101884775d511a94f35135e1
        757ac615e22837cb8c4760542d36de2f dd34a18789cd996be72cf1936568481c 3b8f01ef9b5c6c9ff7454f5c856bef7f 64a551c3428a002e64d4ae0ae59bff38 c2436101a3864b4b715413836db7fe93
        a9e1ac14ab4f07767232cc3fc1265e7a 93e1adb8bf9ce20cc944223fb9450c6f
    """.split(),
}
artifact = Path("data/artifacts/beat3tower_32k/data_matrices_step1.npz")
for use_endpoints in (False, True):
    bundle = load_artifact_bundle(artifact, sonic_variant_override="muq", use_muq_endpoints=use_endpoints)
    context = build_transition_metric_context(
        X_sonic=bundle.X_sonic,
        X_start=bundle.X_sonic_start,
        X_mid=bundle.X_sonic_mid,
        X_end=bundle.X_sonic_end,
        sonic_centering=bundle.sonic_centering,
        center_transitions=True,
        weight_end_start=0.70,
        weight_mid_mid=0.15,
        weight_full_full=0.15,
        calib_center=0.594,
        calib_scale=0.092,
        calib_gain=1.0,
        endpoint_calib_center=0.594,  # rollout scoring: one sigmoid for every term
        endpoint_calib_scale=0.092,
    )
    for name, track_ids in orders.items():
        rows = [bundle.track_id_to_index[track_id] for track_id in track_ids]
        scores = [score_transition_edge(context, src, dst)["T"] for src, dst in zip(rows, rows[1:])]
        print(name, "endpoint" if use_endpoints else "middle",
              f"mean={np.mean(scores):.3f} p10={np.percentile(scores, 10):.3f} min={min(scores):.3f}")
```
