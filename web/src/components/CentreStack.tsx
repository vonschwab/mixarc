import { useCallback, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { DEFAULT_LAYOUT, fitHeights, MAP_MIN, SEEDS_MIN, TRACKS_MIN, type CentreLayout, type SectionId } from "../lib/centreLayout";
import { GeneratingIndicator } from "./GeneratingIndicator";
import { ResizeBar } from "./ResizeBar";
import { Section } from "./Section";
import type { SeedPanel } from "./SeedTrackSection";

/**
 * The desktop centre column under Settings: Seeds and the Map (each foldable, resizable) over
 * Tracks, or over the progress indicator while a playlist is being built (the Map waits for it). It fills the rest of the column, keeps at
 * least 132 px, and scrolls on its own when the minimum heights of its sections do not fit.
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
  busy: boolean; // a generation is running: the progress indicator replaces Tracks
  busyStatus?: string;
  map: { summary: string; body: ReactNode } | null; // null = no playlist, so no Map section
  tracks: {
    header: { summary: ReactNode; right: ReactNode; warnings: number };
    body: ReactNode;
  };
}) {
  const stackRef = useRef<HTMLDivElement>(null);
  const seedsBodyRef = useRef<HTMLDivElement>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const mapBodyRef = useRef<HTMLDivElement>(null);
  const mapBarRef = useRef<HTMLDivElement>(null);
  const busyRef = useRef<HTMLDivElement>(null);
  const tracksBodyRef = useRef<HTMLDivElement>(null);
  const [free, setFree] = useState(0);

  const hasSeeds = p.seeds !== null;
  const seedsFolded = p.layout.folded.seeds;
  const seedsOpen = hasSeeds && !seedsFolded;
  const tracksFolded = p.layout.folded.tracks;
  const mapFolded = p.layout.folded.map;
  const hasMap = p.map !== null && !p.busy;
  const mapOpen = hasMap && !mapFolded;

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
    // Header and borders of a section: its whole height less its body (a folded body counts 0).
    const chrome = (body: HTMLElement | null) => {
      const section = body?.closest("section") ?? null;
      return section && body ? Math.max(section.offsetHeight - body.offsetHeight, 0) : 0;
    };
    const bars = (barRef.current?.offsetHeight ?? 0) + (mapBarRef.current?.offsetHeight ?? 0);
    // 1 rather than 0 when the chrome fills the column: 0 would read as "not measured".
    const next = Math.max(
      total - chrome(seedsBodyRef.current) - chrome(mapBodyRef.current) - chrome(tracksBodyRef.current) - bars,
      1,
    );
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
    map: mapOpen ? p.layout.mapH : null,
    tracksOpen: !tracksFolded,
  });
  const seedsHeight = fitted.seeds ?? p.layout.seedsH;
  const mapHeight = fitted.map ?? p.layout.mapH;

  const panel: SeedPanel = {
    folded: seedsFolded,
    onToggle: () => p.toggleFold("seeds"),
    height: seedsHeight,
    bodyRef: seedsBodyRef,
  };

  // Both are read by the drag bar after each commit and when a drag starts, so they must
  // survive a body that is not mounted yet.
  const shown = (body: HTMLElement | null, fallback: number) => {
    const h = body?.offsetHeight ?? 0;
    return h > 0 ? h : fallback;
  };
  const getSeedsActual = () => shown(seedsBodyRef.current, seedsHeight);
  const getMapActual = () => shown(mapBodyRef.current, mapHeight);
  // What the Tracks body (or the progress area) has beyond its minimum; with Tracks folded, the
  // empty space under its header.
  const spare = () => {
    if (p.busy) return Math.max((busyRef.current?.offsetHeight ?? 0) - TRACKS_MIN, 0);
    if (!tracksFolded) return Math.max((tracksBodyRef.current?.offsetHeight ?? 0) - TRACKS_MIN, 0);
    return Math.max(free - (seedsOpen ? getSeedsActual() : 0) - (mapOpen ? getMapActual() : 0), 0);
  };
  // How far a bar may still grow its section. Seeds may also take what the Map has above its
  // minimum (fitHeights gives the Map way first). The Map may not take from Seeds: a Map that is
  // squeezed already has no room, and a taller wish would only be squeezed back.
  const getSeedsRoom = () => spare() + (mapOpen ? Math.max(getMapActual() - MAP_MIN, 0) : 0);
  const getMapRoom = () => spare();

  const { header } = p.tracks;
  const warned = tracksFolded && header.warnings > 0;

  return (
    <div
      ref={stackRef}
      data-testid="centre-stack"
      className="flex min-h-[132px] flex-1 flex-col overflow-y-auto overflow-x-hidden overscroll-contain"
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
            getActual={getSeedsActual}
            getRoom={getSeedsRoom}
            onChange={(px) => p.setHeight("seeds", px)}
          />
        </div>
      )}
      {hasMap && p.map && (
        <>
          <Section
            id="map"
            title="Map"
            summary={p.map.summary}
            folded={mapFolded}
            onToggle={() => p.toggleFold("map")}
            bodyHeight={mapHeight}
            bodyMin={MAP_MIN}
            bodyScrolls={false}
            bodyRef={mapBodyRef}
          >
            {p.map.body}
          </Section>
          {mapOpen && (
            <div ref={mapBarRef} className="shrink-0">
              <ResizeBar
                id="map"
                label="Resize the map"
                controls="map-body"
                min={MAP_MIN}
                defaultValue={DEFAULT_LAYOUT.mapH}
                getActual={getMapActual}
                getRoom={getMapRoom}
                onChange={(px) => p.setHeight("map", px)}
              />
            </div>
          )}
        </>
      )}
      {p.busy ? (
        <div ref={busyRef} className="flex-1 overflow-auto overscroll-contain" style={{ minHeight: TRACKS_MIN }}>
          <GeneratingIndicator status={p.busyStatus} />
        </div>
      ) : (
        <Section
          id="tracks"
          title="Tracks"
          summary={
            <span className="flex items-center gap-x-4 whitespace-nowrap">
              {header.summary}
              {warned && (
                <span
                  data-testid="tracks-warnings"
                  role="img"
                  aria-label={`${header.warnings} playlist warning${header.warnings === 1 ? "" : "s"}`}
                  className="text-warn"
                >
                  ⚠ {header.warnings}
                </span>
              )}
            </span>
          }
          right={header.right}
          folded={tracksFolded}
          onToggle={() => p.toggleFold("tracks")}
          grow
          bodyMin={TRACKS_MIN}
          bodyScrolls={false}
          bodyRef={tracksBodyRef}
        >
          {p.tracks.body}
        </Section>
      )}
    </div>
  );
}
