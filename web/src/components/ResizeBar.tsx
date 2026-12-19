import { useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent } from "react";
import { KEY_STEP, nextHeight } from "../lib/centreLayout";

function finiteOr0(n: number): number {
  return Number.isFinite(n) ? n : 0;
}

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
  const drag = useRef<{ pointerId: number; startY: number; start: number; room: number } | null>(null);
  // What the body measures on screen, read after each commit (never while rendering:
  // the body's height is only final once React has committed it).
  const [shown, setShown] = useState({ now: p.min, max: p.min });

  useLayoutEffect(() => {
    const actual = p.getActual();
    if (!Number.isFinite(actual)) return;
    const now = Math.max(p.min, Math.round(actual));
    const max = now + Math.max(finiteOr0(p.getRoom()), 0);
    setShown((s) => (s.now === now && s.max === max ? s : { now, max }));
  }, [p]); // p is a new object on every parent render, so this runs after each one

  // The one place a height is reported, for keys and pointer alike: a non-finite
  // start or delta reports nothing, a non-finite room counts as no room.
  function report(start: number, delta: number, room: number) {
    if (!Number.isFinite(start) || !Number.isFinite(delta)) return;
    p.onChange(nextHeight({ start, delta, min: p.min, room: finiteOr0(room) }));
  }

  function moveTo(target: (start: number, room: number) => number) {
    const start = p.getActual();
    const room = finiteOr0(p.getRoom());
    report(start, target(start, room) - start, room);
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
    if (e.button !== 0 || drag.current) return; // primary button only; one drag at a time
    // jsdom (and very old browsers) have no pointer capture.
    if (typeof e.currentTarget.setPointerCapture === "function") e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { pointerId: e.pointerId, startY: e.clientY, start: p.getActual(), room: p.getRoom() };
    e.preventDefault();
  }

  function onPointerMove(e: PointerEvent<HTMLDivElement>) {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointerId) return;
    report(d.start, e.clientY - d.startY, d.room);
  }

  function endDrag(e: PointerEvent<HTMLDivElement>) {
    if (!drag.current || e.pointerId !== drag.current.pointerId) return;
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
      aria-valuenow={shown.now}
      aria-valuemin={p.min}
      aria-valuemax={shown.max}
      aria-valuetext={`${shown.now} pixels`}
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      onLostPointerCapture={endDrag}
      onDoubleClick={() => moveTo(() => p.defaultValue)}
      className="relative h-2 shrink-0 cursor-row-resize touch-none bg-hairline before:absolute before:inset-x-0 before:-inset-y-1 before:content-[''] hover:bg-border focus-visible:bg-accent active:bg-accent"
    />
  );
}
