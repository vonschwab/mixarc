import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { programmingLines } from "../lib/radioRules";
import type { RadioProgramming } from "../lib/types";

interface Props {
  /** Selected Radio channel id; empty when generating without a channel. */
  channel: string;
  seedTrackIds: string[];
  /** Seed artists (artist mode). */
  artists: string[];
  /** The personal Last.fm freshness switch: shown, because it is a separate rule. */
  freshnessEnabled: boolean;
  /** Bumped when the channel's rules or history change, to re-read the summary. */
  revision?: number;
}

/**
 * Concise pre-generation readout of a Radio channel's programming rules: which
 * episode this would be, what the channel's finalized history keeps out, and any
 * seed that conflicts with it. Read-only — asking never writes channel history.
 */
export function RadioProgrammingSummary({ channel, seedTrackIds, artists, freshnessEnabled, revision = 0 }: Props) {
  const [plan, setPlan] = useState<{ key: string; data: RadioProgramming }>();
  const key = channel ? JSON.stringify([channel, seedTrackIds, artists, revision]) : "";

  useEffect(() => {
    if (!key) return;
    const [id, seeds, names] = JSON.parse(key) as [string, string[], string[]];
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void api.radioProgramming(id, { seed_track_ids: seeds, artists: names }, controller.signal)
        .then((data) => { if (!controller.signal.aborted) setPlan({ key, data }); })
        // Advisory only: the generation itself logs and enforces the rules.
        .catch(() => undefined);
    }, 250);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [key]);

  const data = plan && plan.data.channel_id === channel ? plan.data : undefined;
  if (!channel || !data) return null;
  const refused = !data.rules.allow_seed_overrides;
  return (
    <div data-testid="radio-programming" className="px-3 pb-2 text-2xs text-muted">
      <div className="flex flex-wrap gap-x-3 gap-y-0.5">
        <span className="font-medium text-text wrap-anywhere">
          {data.channel_name} — Episode {String(data.episode_number).padStart(3, "0")}
        </span>
        {programmingLines(data, freshnessEnabled).map((line) => <span key={line}>{line}</span>)}
      </div>
      {data.seed_conflicts.length > 0 && (
        <ul role="status" className="mt-1 list-disc space-y-0.5 pl-4 text-warn">
          {data.seed_conflicts.map((conflict) => (
            <li key={`${conflict.kind}-${conflict.track_id ?? conflict.artist}`} className="wrap-anywhere">
              {conflict.message}
              {refused
                ? ". This channel does not allow seed overrides: replace the seed, or allow overrides under Archives."
                : ". Replace the seed to avoid it; other tracks by this artist stay excluded."}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
