import { useCallback, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { DEFAULT_LAYOUT, fitHeights, SEEDS_MIN, TRACKS_MIN, type CentreLayout, type SectionId } from "../lib/centreLayout";
import { ResizeBar } from "./ResizeBar";
import type { SeedPanel } from "./SeedTrackSection";

/**
 * The desktop centre column under Settings: Seeds (foldable, resizable) over whatever else the
 * column shows. It fills the rest of the column and scrolls on its own when the minimum heights
 * of its sections do not fit.
 *
 * "Free" is the height left for section bodies: this column's height minus the headers and drag
 * bars inside it. Where nothing can be measured (jsdom reports 0 for everything) the wanted
 * heights pass straight through.
 */
export function CentreStack(p: {
  layout: CentreLayout;
  toggleFold: (id: SectionId) => void;
  setHeight: (id: "seeds" | "map", px: number) => void;
  seeds: ((panel: SeedPanel) => ReactNode) | null; // null outside Seeds mode
  children: ReactNode; // what goes under Seeds
}) {
  const stackRef = useRef<HTMLDivElement>(null);
  const seedsBodyRef = useRef<HTMLDivElement>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const restRef = useRef<HTMLDivElement>(null);
  const [free, setFree] = useState(0);

  const hasSeeds = p.seeds !== null;
  const seedsFolded = p.layout.folded.seeds;
  const seedsOpen = hasSeeds && !seedsFolded;

  // Re-measure after every commit (a header, a bar or the notices above can change size) and
  // whenever the column itself is resized. Only a changed value causes another render.
  const measure = useCallback(() => {
    const stack = stackRef.current;
    if (!stack) return;
    const total = stack.clientHeight;
    if (total <= 0) {
      setFree((f) => (f === 0 ? f : 0)); // not laid out (hidden, or jsdom): nothing to fit against
      return;
    }
    const body = seedsBodyRef.current;
    const section = body?.closest("section") ?? null;
    // Header and borders of Seeds: its whole height less its body (a folded body counts 0).
    const seedsChrome = section && body ? Math.max(section.offsetHeight - body.offsetHeight, 0) : 0;
    const bar = barRef.current?.offsetHeight ?? 0;
    // 1 rather than 0 when the chrome fills the column: 0 would read as "not measured".
    const next = Math.max(total - seedsChrome - bar, 1);
    setFree((f) => (f === next ? f : next));
  }, []);

  useLayoutEffect(measure);

  useLayoutEffect(() => {
    const stack = stackRef.current;
    if (!stack || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(stack);
    return () => observer.disconnect();
  }, [measure]);

  const fitted = fitHeights({
    free,
    seeds: seedsOpen ? p.layout.seedsH : null,
    map: null,
    tracksOpen: true,
  });
  const seedsHeight = fitted.seeds ?? p.layout.seedsH;

  const panel: SeedPanel = {
    folded: seedsFolded,
    onToggle: () => p.toggleFold("seeds"),
    height: seedsHeight,
    bodyRef: seedsBodyRef,
  };

  // Both are read by the drag bar after each commit and when a drag starts, so they must
  // survive a body that is not mounted yet.
  const getActual = () => {
    const h = seedsBodyRef.current?.offsetHeight ?? 0;
    return h > 0 ? h : seedsHeight;
  };
  // Until Tracks has a body of its own, the room is what the area under Seeds has beyond its minimum.
  const getRoom = () => Math.max((restRef.current?.offsetHeight ?? 0) - TRACKS_MIN, 0);

  return (
    <div
      ref={stackRef}
      data-testid="centre-stack"
      className="flex min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden overscroll-contain"
    >
      {p.seeds !== null && p.seeds(panel)}
      {seedsOpen && (
        <div ref={barRef} className="shrink-0">
          <ResizeBar
            id="seeds"
            label="Resize the seed list"
            controls="seeds-body"
            min={SEEDS_MIN}
            defaultValue={DEFAULT_LAYOUT.seedsH}
            getActual={getActual}
            getRoom={getRoom}
            onChange={(px) => p.setHeight("seeds", px)}
          />
        </div>
      )}
      <div ref={restRef} className="flex flex-1 flex-col" style={{ minHeight: TRACKS_MIN }}>
        {p.children}
      </div>
    </div>
  );
}
