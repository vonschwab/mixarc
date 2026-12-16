import * as Dialog from "@radix-ui/react-dialog";
import { useRef, useState } from "react";
import { api, type ApiError } from "../lib/api";
import { friendlyError } from "../lib/errors";
import { btnGhost, btnPrimary } from "../lib/ui";

const WAIT_MS = 120_000;
const POLL_MS = 1_000;

export function RestartMixarc() {
  const [working, setWorking] = useState(false);
  const [instance, setInstance] = useState<string>();
  const [error, setError] = useState("");
  const inFlight = useRef(false);

  async function waitForMixarc(previous: string) {
    const deadline = Date.now() + WAIT_MS;
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, POLL_MS));
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 3_000);
      try {
        const replacement = await api.mixarcInstance(controller.signal);
        if (replacement.instance_id && replacement.instance_id !== previous) {
          window.location.reload();
          return;
        }
      } catch (err) {
        // After a LAN restart, navigation lets the browser refresh its sign-in.
        if ((err as ApiError).status === 401) {
          window.location.reload();
          return;
        }
      } finally {
        clearTimeout(timeout);
      }
    }
    setError("MixArc is taking longer than expected. Check again or open it from its launcher.");
  }

  async function restart() {
    if (inFlight.current) return;
    inFlight.current = true;
    setWorking(true);
    setError("");
    try {
      const previous = instance ?? (await api.restartMixarc()).instance_id;
      setInstance(previous);
      await waitForMixarc(previous);
    } catch (err) {
      const status = (err as ApiError).status;
      setError(status === 404 || status === 405
        ? "This MixArc server was started before GUI restart was available. Exit the running server and open MixArc again."
        : friendlyError(err));
    } finally {
      inFlight.current = false;
      setWorking(false);
    }
  }

  return (
    <Dialog.Root onOpenChange={(open) => { if (open && !instance) setError(""); }}>
      <Dialog.Trigger type="button" aria-label="Restart MixArc" className={`${btnGhost} min-h-6 whitespace-nowrap`}>
        Restart
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content
          className="fixed left-1/2 top-1/2 z-50 w-[420px] max-w-[90vw] max-h-[85dvh] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-panel p-5 shadow-2xl"
          onEscapeKeyDown={(event) => { if (working) event.preventDefault(); }}
          onPointerDownOutside={(event) => { if (working) event.preventDefault(); }}
        >
          <Dialog.Title className="text-sm font-semibold text-text">Restart MixArc</Dialog.Title>
          <Dialog.Description className="mt-2 text-sm text-muted">
            MixArc will briefly go offline. This tab will reload when it comes back.
          </Dialog.Description>
          {working && <p role="status" className="mt-3 text-sm text-muted">Waiting for MixArc to come back…</p>}
          {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}
          <div className="mt-4 flex justify-end gap-2">
            <Dialog.Close className={btnGhost} disabled={working}>{instance ? "Close" : "Cancel"}</Dialog.Close>
            <button type="button" className={btnPrimary} disabled={working} onClick={() => void restart()}>
              {instance ? "Check connection" : "Restart"}
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
