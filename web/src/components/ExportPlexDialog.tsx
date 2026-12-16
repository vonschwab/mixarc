import * as Dialog from "@radix-ui/react-dialog";
import { friendlyError } from "../lib/errors";
import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { btnGhost, btnPrimary } from "../lib/ui";
import type { PlexExportResponse, TrackOut } from "../lib/types";

export interface ExportPlexDialogProps {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  tracks: TrackOut[];
  defaultName: string;
}

export function ExportPlexDialog(props: ExportPlexDialogProps) {
  const [name, setName] = useState("");
  const [status, setStatus] = useState<"idle" | "exporting" | "done" | "error">("idle");
  const [msg, setMsg] = useState("");
  const [result, setResult] = useState<PlexExportResponse | null>(null);

  useEffect(() => {
    if (props.open) { setName(props.defaultName); setStatus("idle"); setMsg(""); setResult(null); }
  }, [props.open, props.defaultName]);

  const doExport = async () => {
    setStatus("exporting"); setMsg(""); setResult(null);
    try {
      const r = await api.exportPlex({ title: name, tracks: props.tracks });
      setResult(r);
      setStatus("done");
    } catch (e) { setStatus("error"); setMsg(friendlyError(e)); }
  };

  return (
    <Dialog.Root open={props.open} onOpenChange={props.onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/60 z-40" />
        <Dialog.Content
          data-testid="export-plex-dialog"
          className="fixed left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 z-50 w-[420px] max-w-[90vw] max-h-[85dvh] overflow-y-auto bg-panel border border-border rounded-lg shadow-2xl"
        >
          <div className="px-5 py-3 border-b border-border flex items-baseline justify-between">
            <Dialog.Title className="text-text text-sm font-semibold">Export to Plex</Dialog.Title>
            <Dialog.Close className="text-faint text-lg leading-none p-1 -m-1 inline-flex items-center justify-center pointer-coarse:min-w-11 pointer-coarse:min-h-11">×</Dialog.Close>
          </div>
          <div className="px-5 py-4">
            <div className="text-faint text-2xs uppercase tracking-wide mb-2">Playlist name</div>
            <input
              data-testid="plex-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full bg-panel2 border border-border rounded text-xs text-text px-2.5 py-1.5"
            />
            {status === "error" && <div className="text-danger text-xs mt-2">{msg}</div>}
            {status === "done" && result && <PlexResult result={result} />}
          </div>
          <div className="px-5 py-3 border-t border-border flex justify-end gap-2 bg-panel2">
            <Dialog.Close className={btnGhost}>Close</Dialog.Close>
            <button
              onClick={doExport}
              disabled={status === "exporting" || !name.trim()}
              className={btnPrimary}
            >
              {status === "exporting" ? "Exporting…" : "Export"}
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function PlexResult({ result }: { result: PlexExportResponse }) {
  const replaced = result.replaced ? " It replaced the playlist of the same name." : "";
  const warnings = result.warnings ?? [];
  // Without a match report there is nothing to say about how many tracks made it.
  if (result.unmatched === undefined || result.matched === undefined) {
    return (
      <div data-testid="plex-result" className="mt-2 text-xs">
        <div className="text-accent">Playlist exported to Plex.{replaced}</div>
        {warnings.map((w) => (
          <div key={w} role="alert" className="mt-1 text-warn">{w}</div>
        ))}
      </div>
    );
  }
  const unmatched = result.unmatched;
  const missing = unmatched.length;
  return (
    <div data-testid="plex-result" className="mt-2 text-xs">
      {missing === 0 ? (
        <div className="text-accent">Exported all {result.matched} tracks to Plex.{replaced}</div>
      ) : (
        <div role="alert" className="text-warn">
          Partial export: {result.matched} of {result.total} tracks are in the Plex playlist.{replaced}{" "}
          {missing === 1 ? "This track was" : `These ${missing} tracks were`} not found in Plex:
          <ul data-testid="plex-unmatched" className="mt-1 max-h-32 overflow-y-auto text-muted list-disc pl-4">
            {unmatched.map((t, i) => (
              <li key={i}>{t.artist ? `${t.artist} — ${t.title}` : t.title}</li>
            ))}
          </ul>
        </div>
      )}
      {warnings.map((w) => (
        <div key={w} role="alert" className="mt-1 text-warn">{w}</div>
      ))}
    </div>
  );
}
