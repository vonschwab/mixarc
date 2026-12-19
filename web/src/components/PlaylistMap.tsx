import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent, ReactNode } from "react";
import { buildMapModel, selectionRange, type MapModel, type MapSelection } from "../lib/playlistMap";
import {
  FALLBACK_BOX, LABEL_H, MAX_HIT, bandLabel, bandLabelFits, bandSpan, dotLabel, dotRadius, energyRuns,
  hitWidth, keepSeedLabels, linePath, nullY, placeBadges, plotX, plotY, stepOf,
} from "../lib/playlistMapLayout";
import type { TrackOut } from "../lib/types";
import type { WithDataAttrs } from "../lib/dataAttrs";

const NO_MAP =
  "No map for this playlist. It was made before the map existed, or MixArc has not been restarted since the map was added. Generate again to see it.";
const NO_ENERGY = "None of these tracks has an energy reading, so there is no line to draw.";

/**
 * A read-only chart of the whole playlist: the energy line, the seeds as large dots, the bridges
 * between them as bands, and a badge on each weak handoff. It draws a MapModel in pixels (it
 * measures its own box, so text is never stretched) and knows nothing about the table around it.
 * Interactive, every dot and band is a button; display-only (the phone strip) none is.
 */
export function PlaylistMap(p: {
  tracks: TrackOut[];
  selection: MapSelection | null;
  onSelect: (selection: MapSelection | null) => void;
  interactive?: boolean;
}) {
  const model = useMemo(() => buildMapModel(p.tracks), [p.tracks]);
  if (model.state === "empty") return null;
  if (model.state === "ok") return <MapPlot model={model} selection={p.selection} onSelect={p.onSelect} interactive={p.interactive ?? true} />;
  return (
    <div className="h-full overflow-y-auto overscroll-contain p-3">
      <p data-testid="map-message" className="text-xs text-muted">{model.state === "no-energy" ? NO_ENERGY : NO_MAP}</p>
    </div>
  );
}

/** A dot or a band: a button when interactive (Enter selects once, Space and a click through the browser), a plain box otherwise. */
function Hit(p: WithDataAttrs<{
  interactive: boolean;
  label: string;
  pressed: boolean;
  onActivate: () => void;
  className: string;
  style: CSSProperties;
  children?: ReactNode;
}>) {
  const { interactive, label, pressed, onActivate, className, style, children, ...data } = p;
  if (!interactive) return <div {...data} className={className} style={style}>{children}</div>;
  return (
    <button
      {...data}
      type="button"
      aria-label={label}
      title={label}
      aria-pressed={pressed}
      onClick={onActivate}
      onKeyDown={(e: KeyboardEvent<HTMLButtonElement>) => {
        // Enter selects here and the browser's own Enter-click is suppressed, so it never fires twice.
        if (e.key === "Enter") { e.preventDefault(); onActivate(); }
      }}
      className={className}
      style={style}
    >
      {children}
    </button>
  );
}

function MapPlot(p: { model: MapModel; selection: MapSelection | null; onSelect: (s: MapSelection | null) => void; interactive: boolean }) {
  const { model, selection, interactive } = p;
  const plotRef = useRef<HTMLDivElement>(null);
  const [measured, setMeasured] = useState({ w: 0, h: 0, font: 10 });

  // The plot measures itself after every commit that could change it and whenever it is resized.
  // A folded (hidden) or unlaid-out box measures 0, and then the assumed size is drawn.
  useLayoutEffect(() => {
    const el = plotRef.current;
    if (!el) return;
    const read = () => {
      const font = parseFloat(getComputedStyle(el).fontSize);
      const next = { w: el.clientWidth, h: el.clientHeight, font: Number.isFinite(font) && font > 0 ? font : 10 };
      setMeasured((m) => (m.w === next.w && m.h === next.h && m.font === next.font ? m : next));
    };
    read();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(read);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const known = measured.w > 0 && measured.h > 0;
  const width = known ? measured.w : FALLBACK_BOX.w;
  const height = known ? measured.h : FALLBACK_BOX.h;
  const charW = measured.font * 0.6;

  const count = model.points.length;
  const step = stepOf(count, width);
  const hit = hitWidth(step);
  const scale = model.scale!; // "ok" always has one
  const xs = model.points.map((point) => plotX(point.x, width));
  const ys = model.points.map((point) => (point.energy === null ? nullY(height) : plotY(point.energy, scale, height)));
  const radii = model.points.map((point) => dotRadius(step, point.isSeed));
  const runs = energyRuns(model.points.map((point) => point.energy));

  const bands = model.bridges.map((bridge) => {
    const { left, right } = bandSpan(bridge, xs, step, width);
    const label = bandLabel(bridge);
    return { bridge, left, width: right - left, label, text: `Bridge ${bridge.n}` };
  });
  const labelled = bands.map((band) => bandLabelFits(band.width, band.text, charW));
  const obstacles = bands.flatMap((band, i) =>
    labelled[i] ? [{ left: band.left + 4, top: 2, width: band.text.length * charW, height: LABEL_H }] : []);
  const badges = placeBadges({ badges: model.badges, xs, ys, radii, height, width, charW, obstacles });
  const seedLabels = keepSeedLabels(
    model.points.filter((point) => point.isSeed).map((point) => ({ index: point.index, x: xs[point.index], text: point.artist || point.title })),
    width, charW,
  );

  const pressedPoint = (i: number) =>
    selection !== null && selection.kind !== "bridge" && selection.index === i;
  const range = selectionRange(model, selection);
  const caption = !range || !selection ? "" : selection.kind === "bridge" ? bands[selection.bridge].label : dotLabel(model.points[selection.index]);

  return (
    <div data-testid="map-plot" role="group" aria-label="Playlist map: energy by track" className="flex h-full min-h-0 flex-col overflow-hidden">
      <div ref={plotRef} className="relative min-h-0 flex-1 overflow-hidden text-2xs">
        {bands.map((band, i) => {
          const pressed = selection?.kind === "bridge" && selection.bridge === i;
          return (
            <Hit
              key={band.bridge.n}
              interactive={interactive}
              label={band.label}
              pressed={pressed}
              onActivate={() => p.onSelect(pressed ? null : { kind: "bridge", bridge: i })}
              data-testid="map-band"
              className={`absolute inset-y-0 text-left ${
                pressed ? "bg-accent/20 ring-1 ring-inset ring-accent" : i % 2 === 0 ? "bg-panel" : "bg-hairline"
              } ${interactive ? "hover:bg-rowsel" : ""}`}
              style={{ left: band.left, width: band.width, minWidth: 0, minHeight: 0 }}
            >
              {labelled[i] && (
                <span className="pointer-events-none absolute left-1 top-0.5 whitespace-nowrap leading-3.5 text-faint">{band.text}</span>
              )}
            </Hit>
          );
        })}

        <svg width={width} height={height} aria-hidden="true" className="pointer-events-none absolute inset-0">
          <path
            data-testid="map-line"
            data-segments={runs.length}
            d={linePath(runs, xs, ys)}
            fill="none"
            strokeWidth={1.5}
            strokeLinejoin="round"
            strokeLinecap="round"
            className="stroke-accent"
          />
        </svg>

        {model.points.map((point, i) => {
          const pressed = pressedPoint(i);
          const r = radii[i];
          const look = point.energy === null
            ? "border border-muted"
            : point.isSeed ? "bg-accent" : "bg-muted";
          const ring = pressed ? "ring-2 ring-text" : point.isSeed ? "ring-2 ring-bg" : "";
          return (
            <Hit
              key={point.index}
              interactive={interactive}
              label={dotLabel(point)}
              pressed={pressed}
              onActivate={() => p.onSelect(pressed ? null : { kind: point.isSeed ? "seed" : "track", index: i })}
              data-testid="map-dot"
              data-seed={point.isSeed ? "true" : undefined}
              data-energy={point.energy === null ? "none" : undefined}
              className="group absolute"
              style={{ left: xs[i] - hit / 2, top: ys[i] - MAX_HIT / 2, width: hit, height: MAX_HIT, minWidth: 0, minHeight: 0 }}
            >
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute rounded-full ${look} ${ring} ${interactive ? "group-hover:ring-2 group-hover:ring-text" : ""}`}
                style={{ width: r * 2, height: r * 2, left: hit / 2 - r, top: MAX_HIT / 2 - r }}
              />
            </Hit>
          );
        })}

        {badges.map((badge) => (
          <span
            key={badge.index}
            data-testid="map-badge"
            aria-hidden="true"
            className="pointer-events-none absolute flex items-center justify-center rounded-full border border-warn bg-panel font-mono leading-none text-warn"
            style={{ left: badge.left, top: badge.top, width: badge.width, height: badge.height }}
          >
            {badge.score.toFixed(2)}
          </span>
        ))}
      </div>

      <div className="relative h-4 shrink-0 text-2xs text-muted">
        {seedLabels.map((label) => (
          <span
            key={label.index}
            data-testid="map-seed-label"
            className="absolute top-0 truncate text-center leading-4"
            style={{ left: label.left, width: label.width }}
          >
            {label.text}
          </span>
        ))}
      </div>

      {interactive && (
        <p data-testid="map-caption" aria-live="polite" className="h-5 shrink-0 truncate px-3 text-xs leading-5 text-muted">
          {caption}
        </p>
      )}
    </div>
  );
}
