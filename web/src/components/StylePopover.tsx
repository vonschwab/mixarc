import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

/** A genre chip. `detail` is the hover text; `count`, when given, is shown on the chip. */
export type LeanTag = { name: string; detail: string; count?: number };

/**
 * Genre-lean popover: a trigger that opens a floating card holding the
 * genre-lean chips. Artist mode lists the artist's genres ("style"); Seed mode lists the genres of
 * the staged seeds, most common first ("genre lean").
 *
 * The card is PORTALED to document.body and positioned `fixed` under the
 * trigger, so it escapes the toolbar's `overflow-hidden` ancestors (the
 * App content wrapper and mobile scroller) instead of being clipped.
 * Presentational only — all steering state is owned by the parent
 * (GenerateControls), which threads it into the generate request.
 */
export function StylePopover({
  label = "style",
  triggerTitle = "Style: which of the artist's genres to lean toward.",
  emptyText = "No published genres for this artist — run enrichment publish to enable tag steering.",
  artistTags,
  steeringTags,
  onToggleTag,
  tagsFetched,
  onOpen,
}: {
  label?: string;
  triggerTitle?: string;
  emptyText?: string;
  artistTags: LeanTag[];
  steeringTags: string[];
  onToggleTag: (name: string) => void;
  tagsFetched: boolean;
  onOpen?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);

  // Position the card under the trigger (viewport-fixed) while open; keep it
  // pinned to the trigger through resize / ancestor scroll.
  useLayoutEffect(() => {
    if (!open) return;
    function place() {
      const trigger = triggerRef.current;
      if (!trigger?.getClientRects().length) {
        setOpen(false);
        return;
      }
      const r = trigger.getBoundingClientRect();
      // Clamp to the viewport: the trigger sits in a wrapping toolbar, so on
      // a narrow phone the card would otherwise run past the right edge.
      const width = 280;
      const margin = 8;
      const left = Math.max(margin, Math.min(r.left, window.innerWidth - width - margin));
      setPos({ top: r.bottom + 4, left });
    }
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true); // capture: catch ancestor scrolls
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [open]);

  // Close on outside-click (trigger and portaled card are separate trees) / Escape.
  useEffect(() => {
    if (!open) return;
    function onOutside(e: MouseEvent) {
      const t = e.target as Node;
      if (triggerRef.current?.contains(t) || cardRef.current?.contains(t)) return;
      setOpen(false);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") setOpen(false);
    }
    document.addEventListener("mousedown", onOutside);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onOutside);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const count = steeringTags.length;

  const card =
    open && pos
      ? createPortal(
          <div
            ref={cardRef}
            id="style-popover-card"
            style={{ position: "fixed", top: pos.top, left: pos.left }}
            className="z-50 w-[280px] max-h-[70dvh] overflow-y-auto bg-panel border border-border rounded shadow-xl p-3 flex flex-col gap-3"
          >
            {/* Genre lean */}
            <div className="flex flex-col gap-1.5">
              <span className="uppercase tracking-wide text-2xs text-muted">
                lean toward genres · {count} of 3
              </span>
              {artistTags.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1.5" data-testid="steering-chips">
                  {artistTags.map((t) => {
                    const on = steeringTags.includes(t.name);
                    const capped = !on && steeringTags.length >= 3;
                    return (
                      <button
                        key={t.name}
                        type="button"
                        disabled={capped}
                        onClick={() => onToggleTag(t.name)}
                        aria-pressed={on}
                        title={t.detail}
                        className={
                          "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs transition-colors pointer-coarse:min-h-11 " +
                          (on
                            ? "border-accent bg-accent/15 text-accent"
                            : capped
                              ? "border-border text-muted opacity-70 cursor-not-allowed"
                              : "border-border text-muted hover:bg-rowsel")
                        }
                      >
                        {t.name}
                        {t.count !== undefined && <span className="tabular-nums opacity-70">{t.count}</span>}
                      </button>
                    );
                  })}
                </div>
              ) : tagsFetched ? (
                <p className="text-xs text-faint">{emptyText}</p>
              ) : (
                <p className="text-xs text-faint">Loading…</p>
              )}
            </div>
          </div>,
          document.body,
        )
      : null;

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        aria-expanded={open}
        aria-controls="style-popover-card"
        onClick={() => setOpen((v) => { if (!v) onOpen?.(); return !v; })}
        title={triggerTitle}
        className="flex items-center gap-1.5 bg-well border border-border rounded text-xs text-text px-2.5 py-[3px] pointer-coarse:min-h-9"
      >
        <span className="uppercase tracking-wide text-2xs text-muted">{label}</span>
        {count > 0 && (
          <span className="inline-flex items-center justify-center min-w-[16px] h-[16px] px-1 rounded-full bg-accent text-bg text-2xs font-bold leading-none">
            {count}
          </span>
        )}
        <span className="text-faint">▾</span>
      </button>
      {card}
    </>
  );
}
