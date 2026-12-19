import { useRef } from "react";
import type { KeyboardEvent, PointerEvent } from "react";
import { KEY_STEP, nextHeight } from "../lib/centreLayout";

/**
 * The drag bar between two sections: an 8 px strip with a 16 px pointer target.
 * Pointer drag, arrow keys (16 px), Home / End, Enter or double-click for the default.
 * It only reports a wanted height; the caller owns what that means.
 */
export function ResizeBar(p: {
  id: string;
  label: string;
  controls: string; // id of the body it resizes
  min: number;
  defaultValue: number;
  getActual: () => number; // the body's height on screen now
  getRoom: () => number; // px it may still grow right now
  onChange: (px: number) => void;
}) {
  const drag = useRef<{ startY: number; start: number; room: number } | null>(null);

  const now = Math.max(p.min, Math.round(p.getActual()));
  const max = now + Math.max(p.getRoom(), 0);

  function moveTo(target: (start: number, room: number) => number) {
    const start = p.getActual();
    const room = p.getRoom();
    p.onChange(nextHeight({ start, delta: target(start, room) - start, min: p.min, room }));
  }

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    switch (e.key) {
      case "ArrowDown": moveTo((s) => s + KEY_STEP); break;
      case "ArrowUp": moveTo((s) => s - KEY_STEP); break;
      case "Home": moveTo(() => p.min); break;
      case "End": moveTo((s, room) => s + Math.max(room, 0)); break;
      case "Enter": moveTo(() => p.defaultValue); break;
      default: return; // leave every other key (Tab above all) to the browser
    }
    e.preventDefault();
  }

  function onPointerDown(e: PointerEvent<HTMLDivElement>) {
    // jsdom (and very old browsers) have no pointer capture.
    if (typeof e.currentTarget.setPointerCapture === "function") e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { startY: e.clientY, start: p.getActual(), room: p.getRoom() };
    e.preventDefault();
  }

  function onPointerMove(e: PointerEvent<HTMLDivElement>) {
    const d = drag.current;
    if (!d) return;
    p.onChange(nextHeight({ start: d.start, delta: e.clientY - d.startY, min: p.min, room: d.room }));
  }

  function endDrag(e: PointerEvent<HTMLDivElement>) {
    if (!drag.current) return;
    drag.current = null;
    const el = e.currentTarget;
    if (typeof el.releasePointerCapture === "function" && el.hasPointerCapture?.(e.pointerId)) {
      el.releasePointerCapture(e.pointerId);
    }
  }

  return (
    <div
      role="separator"
      aria-orientation="horizontal"
      tabIndex={0}
      data-testid={`resize-${p.id}`}
      aria-label={p.label}
      aria-controls={p.controls}
      aria-valuenow={now}
      aria-valuemin={p.min}
      aria-valuemax={max}
      aria-valuetext={`${now} pixels`}
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      onDoubleClick={() => moveTo(() => p.defaultValue)}
      className="relative h-2 shrink-0 cursor-row-resize touch-none bg-hairline before:absolute before:inset-x-0 before:-inset-y-1 before:content-[''] hover:bg-border focus-visible:bg-accent active:bg-accent"
    />
  );
}
