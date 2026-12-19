import { useState, type Ref } from "react";
import type { MetricsOut, Receipt, TrackOut } from "../lib/types";
import { btnCompact } from "../lib/ui";

const fmt = (n?: number | null) => (n == null ? "—" : n.toFixed(2));

export interface QualityStatsProps {
  metrics?: MetricsOut;
  receipt?: Receipt | null;
  count: number;
  tracks: TrackOut[];
  onExportM3U8: () => void;
  onExportPlex: () => void;
  onExportTidal: () => void;
  onExportRadio?: () => void;
  radioChannelName?: string;
  tidalButtonRef: Ref<HTMLButtonElement>;
}

export function ReceiptLine({ receipt }: { receipt: Receipt | null | undefined }) {
  const [open, setOpen] = useState(false);
  if (!receipt) return null;
  const bits: string[] = [];
  if (receipt.range.pool != null) bits.push(`Range: ${receipt.range.pool} tracks in reach`);
  if (receipt.flow.worst != null)
    bits.push(`Flow: roughest seam ${receipt.flow.worst.toFixed(2)}` +
      (receipt.flow.mean != null ? ` (avg ${receipt.flow.mean.toFixed(2)})` : ""));
  if (receipt.pace.bpm_std != null) bits.push(`Pace: ±${Math.round(receipt.pace.bpm_std)} BPM`);
  if (!bits.length && !receipt.notes.length) return null;
  return (
    <div className="text-xs text-faint mt-1">
      <span>⚙ {bits.join(" · ")}</span>
      {receipt.notes.length > 0 && (
        <button type="button" className="ml-2 text-muted" onClick={() => setOpen((v) => !v)}>
          ⚠ {receipt.notes.length} note{receipt.notes.length > 1 ? "s" : ""} {open ? "▴" : "▾"}
        </button>
      )}
      {open && (
        <ul className="mt-1 list-disc pl-5">
          {receipt.notes.map((n, i) => <li key={i}>{n}</li>)}
        </ul>
      )}
    </div>
  );
}

const stat = (label: string, value: string) => (
  // Spans, so the numbers can sit inside a button (the Tracks fold button) without invalid markup.
  <span className="flex min-w-0 max-w-full shrink-0 flex-col">
    <span className="max-w-48 truncate text-2xs uppercase tracking-wide text-faint" title={label}>{label}</span>
    <span className="font-mono text-accent text-xs">{value}</span>
  </span>
);

/** The numbers, as a run of stats with no wrapper (the caller owns the row they sit in). */
export function PlaylistStats({ metrics, count, tracks, radioChannelName }: {
  metrics?: MetricsOut;
  count: number;
  tracks: TrackOut[];
  radioChannelName?: string;
}) {
  if (!metrics || count === 0) return null;
  return (
    <>
      {stat("tracks", String(count))}
      {stat("mean T", fmt(metrics.mean_transition))}
      {stat("min T", fmt(metrics.min_transition))}
      {metrics.p10_transition != null && stat("p10", fmt(metrics.p10_transition))}
      {metrics.p90_transition != null && stat("p90", fmt(metrics.p90_transition))}
      {stat("artists", String(metrics.distinct_artists ?? "—"))}
      {radioChannelName && stat(radioChannelName, `${Math.round(tracks.reduce((ms, track) => ms + (track.duration_ms ?? 0), 0) / 60000)} min · 90 min target`)}
    </>
  );
}

export function ExportButtons({ disabled, onExportM3U8, onExportPlex, onExportTidal, onExportRadio, tidalButtonRef }: {
  disabled: boolean;
  onExportM3U8: () => void;
  onExportPlex: () => void;
  onExportTidal: () => void;
  onExportRadio?: () => void;
  tidalButtonRef: Ref<HTMLButtonElement>;
}) {
  return (
    <div aria-label="Playlist exports" role="group" className="flex flex-wrap gap-1.5">
      <button type="button" data-testid="export-m3u8" onClick={onExportM3U8} disabled={disabled} className={btnCompact}>
        ↓ M3U8
      </button>
      <button type="button" data-testid="export-plex" onClick={onExportPlex} disabled={disabled} className={btnCompact}>
        → Plex
      </button>
      <button type="button" data-testid="export-tidal" ref={tidalButtonRef} onClick={onExportTidal} disabled={disabled} className={btnCompact}>
        → TIDAL
      </button>
      {onExportRadio && (
        <button type="button" data-testid="export-radio" onClick={onExportRadio} disabled={disabled} className={btnCompact}>
          Radio Mode
        </button>
      )}
    </div>
  );
}

export function QualityStats({
  metrics, receipt, count, tracks, onExportM3U8, onExportPlex, onExportTidal, onExportRadio, radioChannelName, tidalButtonRef,
}: QualityStatsProps) {
  if (!metrics || count === 0) return null;

  return (
    <div className="@container flex flex-col px-3 py-2 border-b border-border bg-panel2">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <PlaylistStats metrics={metrics} count={count} tracks={tracks} radioChannelName={radioChannelName} />
        <div className="w-full @xl:ml-auto @xl:w-auto">
          <ExportButtons
            disabled={tracks.length === 0}
            onExportM3U8={onExportM3U8}
            onExportPlex={onExportPlex}
            onExportTidal={onExportTidal}
            onExportRadio={onExportRadio}
            tidalButtonRef={tidalButtonRef}
          />
        </div>
      </div>
      <ReceiptLine receipt={receipt} />
    </div>
  );
}
