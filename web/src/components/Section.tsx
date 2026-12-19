import type { ReactNode, Ref } from "react";

/**
 * A foldable section: a header row (fold button + optional right slot) over a body.
 * The body stays mounted when folded so its state survives. The section sets no
 * overflow and no z-index/opacity/transform, so a suggestion list opened from the
 * header can paint over the section below it.
 */
export function Section(p: {
  id: string;
  title: string;
  summary?: ReactNode; // text only: it sits inside the fold button
  right?: ReactNode; // outside the button, so its own controls are not nested in it
  folded: boolean;
  onToggle: () => void;
  grow?: boolean; // Tracks: takes what is left
  bodyHeight?: number; // px, for a section that does not grow
  bodyMin: number;
  bodyRef?: Ref<HTMLDivElement>;
  bodyScrolls?: boolean; // default true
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
      className={`flex flex-col border-b border-border ${takesRest ? "min-h-0 flex-1" : "shrink-0"}`}
    >
      <div className="flex items-center border-b border-hairline bg-panel">
        <button
          type="button"
          data-testid={`fold-${p.id}`}
          aria-expanded={!p.folded}
          aria-controls={`${p.id}-body`}
          onClick={p.onToggle}
          className="flex min-h-9 min-w-0 flex-1 items-center gap-2 px-3 text-left text-xs enabled:hover:bg-rowsel pointer-coarse:min-h-11"
        >
          <span aria-hidden="true" className="w-3 shrink-0 text-faint">
            {p.folded ? "▸" : "▾"}
          </span>
          <span className="shrink-0 font-medium text-text">{p.title}</span>
          {p.summary != null && <span className="min-w-0 truncate text-muted">{p.summary}</span>}
        </button>
        {p.right != null && <div className="flex shrink-0 items-center gap-2 px-3">{p.right}</div>}
      </div>
      <div
        id={`${p.id}-body`}
        data-testid={`body-${p.id}`}
        ref={p.bodyRef}
        hidden={p.folded}
        style={bodyStyle}
        className={`${takesRest ? "min-h-0 flex-1" : ""} ${scrolls ? "overflow-y-auto overscroll-contain" : ""}`}
      >
        {p.children}
      </div>
    </section>
  );
}
