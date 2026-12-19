import type { ReactNode, Ref } from "react";

/**
 * A foldable section: a header row (fold button + optional right slot) over a body.
 * When the summary and the right slot do not fit on one line, the right slot drops to a second
 * line of the header instead of squeezing the summary. The body stays mounted when folded so
 * its state survives. The section sets no overflow and no z-index/opacity/transform, so a
 * suggestion list opened from the header can paint over the section below it.
 */
export function Section(p: {
  id: string;
  title: string;
  summary?: ReactNode; // text only: it sits inside the fold button, which it describes (the title names it)
  right?: ReactNode; // outside the button, so its own controls are not nested in it
  folded: boolean;
  onToggle: () => void;
  // Tracks: takes what is left, and never less than its header plus bodyMin. The body's size
  // ignores its content (contain-size), so a long list cannot stretch the section: it scrolls
  // inside. No min-h-0 here: a section that could shrink below header + bodyMin would let its
  // body spill over the edge below it.
  grow?: boolean;
  bodyHeight?: number; // px, for a section that does not grow
  bodyMin: number;
  bodyRef?: Ref<HTMLDivElement>;
  bodyScrolls?: boolean; // default true
  // The fold button is 44 px tall on every pointer, not only a coarse one (the phone's Map strip).
  tallHeader?: boolean;
  children: ReactNode;
}) {
  const scrolls = p.bodyScrolls ?? true;
  const takesRest = p.grow === true && !p.folded;
  const bodyStyle = takesRest
    ? { minHeight: p.bodyMin }
    : { height: p.grow ? undefined : p.bodyHeight, minHeight: p.bodyMin };
  return (
    <section
      data-testid={`section-${p.id}`}
      data-folded={p.folded ? "" : undefined}
      className={`flex flex-col border-b border-border ${takesRest ? "flex-1" : "shrink-0"}`}
    >
      {/* relative: the drag bar above overlaps this header by 4 px; the header wins that overlap,
          so a click near its top edge folds. */}
      <div className="relative flex flex-wrap items-center border-b border-hairline bg-panel">
        <button
          type="button"
          data-testid={`fold-${p.id}`}
          aria-expanded={!p.folded}
          aria-controls={`${p.id}-body`}
          aria-labelledby={`${p.id}-title`}
          aria-describedby={p.summary != null ? `${p.id}-summary` : undefined}
          onClick={p.onToggle}
          className={`flex min-w-0 flex-auto items-center gap-2 px-3 text-left text-xs enabled:hover:bg-rowsel ${
            p.tallHeader ? "min-h-11" : "min-h-9 pointer-coarse:min-h-11"
          }`}
        >
          <span aria-hidden="true" className="w-3 shrink-0 text-faint">
            {p.folded ? "▸" : "▾"}
          </span>
          <span id={`${p.id}-title`} className="shrink-0 font-medium text-text">{p.title}</span>
          {p.summary != null && (
            <span id={`${p.id}-summary`} className="min-w-0 truncate text-muted">{p.summary}</span>
          )}
        </button>
        {p.right != null && <div className="ml-auto flex shrink-0 items-center gap-2 px-3 py-0.5">{p.right}</div>}
      </div>
      <div
        id={`${p.id}-body`}
        data-testid={`body-${p.id}`}
        ref={p.bodyRef}
        hidden={p.folded}
        style={bodyStyle}
        className={`${takesRest ? "flex-1 contain-size" : ""} ${scrolls ? "overflow-y-auto overscroll-contain" : ""}`}
      >
        {p.children}
      </div>
    </section>
  );
}
