import * as Dialog from "@radix-ui/react-dialog";
import { useRef, useState } from "react";
import { api } from "../lib/api";
import { friendlyError } from "../lib/errors";
import { btnGhost, btnPrimary } from "../lib/ui";

const WAIT_MS = 30_000;
const HOST_NAMES = new Set(["localhost", "127.0.0.1", "[::1]", "::1"]);

interface Props {
  /** The hostname this tab was opened on. Quit is for the host computer only. */
  host?: string;
  pollMs?: number;
}

type Phase = "idle" | "stopping" | "stopped";

/**
 * Stop MixArc completely: the server, its worker and its launcher all exit, and
 * nothing starts it again. Restart keeps the launcher (and its environment) alive.
 */
export function QuitMixarc({ host = window.location.hostname, pollMs = 500 }: Props) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const inFlight = useRef(false);

  // A phone on the LAN could not start MixArc again, so it is never offered there.
  if (!HOST_NAMES.has(host)) return null;

  async function waitUntilStopped() {
    const deadline = Date.now() + WAIT_MS;
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, pollMs));
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 2_000);
      try {
        await api.mixarcInstance(controller.signal);
      } catch {
        return true;  // No answer: the server is gone.
      } finally {
        clearTimeout(timeout);
      }
    }
    return false;
  }

  async function quit() {
    if (inFlight.current) return;
    inFlight.current = true;
    setError("");
    try {
      if (phase === "idle") await api.quitMixarc();
      setPhase("stopping");
      if (await waitUntilStopped()) setPhase("stopped");
      else setError("MixArc is taking longer than expected to stop. Check again in a moment.");
    } catch (err) {
      setError(friendlyError(err));
    } finally {
      inFlight.current = false;
    }
  }

  const working = phase === "stopping" && !error;
  return (
    <Dialog.Root onOpenChange={(open) => { if (open && phase === "idle") setError(""); }}>
      <Dialog.Trigger type="button" aria-label="Quit MixArc" className={`${btnGhost} min-h-6 whitespace-nowrap max-sm:hidden`}>
        Quit
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content
          className="fixed left-1/2 top-1/2 z-50 w-[420px] max-w-[90vw] max-h-[85dvh] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-panel p-5 shadow-2xl"
          onEscapeKeyDown={(event) => { if (working) event.preventDefault(); }}
          onPointerDownOutside={(event) => { if (working) event.preventDefault(); }}
        >
          <Dialog.Title className="text-sm font-semibold text-text">Quit MixArc</Dialog.Title>
          <Dialog.Description className="mt-2 text-sm text-muted">
            {phase === "stopped"
              ? "MixArc has stopped. You can close this tab. Start it again from the MixArc shortcut."
              : "MixArc will stop completely and this tab will go offline. Start it again from the MixArc shortcut."}
          </Dialog.Description>
          {working && <p role="status" className="mt-3 text-sm text-muted">Stopping MixArc…</p>}
          {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}
          <div className="mt-4 flex justify-end gap-2">
            <Dialog.Close className={btnGhost} disabled={working}>{phase === "idle" ? "Cancel" : "Close"}</Dialog.Close>
            {phase !== "stopped" && (
              <button type="button" className={btnPrimary} disabled={working} onClick={() => void quit()}>
                {phase === "idle" ? "Quit" : "Check again"}
              </button>
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
