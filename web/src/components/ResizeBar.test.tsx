import { describe, it, expect, afterEach, beforeAll, vi } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { ResizeBar } from "./ResizeBar";

afterEach(() => cleanup());

// jsdom has no PointerEvent, so fireEvent would send a bare Event without
// clientY / pointerId. A MouseEvent carrying pointerId is what a browser sends.
beforeAll(() => {
  if (typeof window.PointerEvent === "undefined") {
    class PointerEventShim extends MouseEvent {
      pointerId: number;
      constructor(type: string, init: MouseEventInit & { pointerId?: number } = {}) {
        super(type, init);
        this.pointerId = init.pointerId ?? 0;
      }
    }
    Object.defineProperty(window, "PointerEvent", { value: PointerEventShim, configurable: true });
  }
});

function setup(over: Partial<React.ComponentProps<typeof ResizeBar>> = {}) {
  const onChange = vi.fn();
  render(
    <ResizeBar
      id="seeds"
      label="Resize Seeds"
      controls="seeds-body"
      min={72}
      defaultValue={166}
      getActual={() => 166}
      getRoom={() => 40}
      onChange={onChange}
      {...over}
    />,
  );
  return { onChange, bar: screen.getByTestId("resize-seeds") };
}

describe("ResizeBar", () => {
  it("is a keyboard-reachable horizontal separator with pixel values", () => {
    const { bar } = setup();
    expect(bar.getAttribute("role")).toBe("separator");
    expect(bar.getAttribute("aria-orientation")).toBe("horizontal");
    expect(bar.getAttribute("tabindex")).toBe("0");
    expect(bar.getAttribute("aria-label")).toBe("Resize Seeds");
    expect(bar.getAttribute("aria-controls")).toBe("seeds-body");
    expect(bar.getAttribute("aria-valuemin")).toBe("72");
    expect(bar.getAttribute("aria-valuenow")).toBe("166");
    expect(bar.getAttribute("aria-valuemax")).toBe("206");
    expect(bar.getAttribute("aria-valuetext")).toBe("166 pixels");
  });

  it("takes keyboard focus", () => {
    const { bar } = setup();
    bar.focus();
    expect(document.activeElement).toBe(bar);
  });

  it("steps 16 px with the arrow keys", () => {
    const { bar, onChange } = setup();
    fireEvent.keyDown(bar, { key: "ArrowDown" });
    expect(onChange).toHaveBeenLastCalledWith(182);
    fireEvent.keyDown(bar, { key: "ArrowUp" });
    expect(onChange).toHaveBeenLastCalledWith(150);
  });

  it("Home goes to the minimum and End to the most room allows", () => {
    const { bar, onChange } = setup();
    fireEvent.keyDown(bar, { key: "Home" });
    expect(onChange).toHaveBeenLastCalledWith(72);
    fireEvent.keyDown(bar, { key: "End" });
    expect(onChange).toHaveBeenLastCalledWith(206);
  });

  it("Enter and a double click restore the default", () => {
    const { bar, onChange } = setup({ getActual: () => 150 });
    fireEvent.keyDown(bar, { key: "Enter" });
    expect(onChange).toHaveBeenLastCalledWith(166);
    onChange.mockClear();
    fireEvent.doubleClick(bar);
    expect(onChange).toHaveBeenCalledWith(166);
  });

  it("clamps the default to the room it has", () => {
    const { bar, onChange } = setup({ getActual: () => 100, getRoom: () => 10 });
    fireEvent.doubleClick(bar);
    expect(onChange).toHaveBeenLastCalledWith(110);
  });

  it("ignores other keys and leaves them to the browser", () => {
    const { bar, onChange } = setup();
    fireEvent.keyDown(bar, { key: "a" });
    fireEvent.keyDown(bar, { key: "Tab" });
    expect(onChange).not.toHaveBeenCalled();
  });

  it("drags: follows the pointer and stops at the room", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).toHaveBeenLastCalledWith(196);
    fireEvent.pointerMove(bar, { clientY: 400, pointerId: 1 });
    expect(onChange).toHaveBeenLastCalledWith(206);
    fireEvent.pointerMove(bar, { clientY: -900, pointerId: 1 });
    expect(onChange).toHaveBeenLastCalledWith(72);
  });

  it("reads the height and room once, at pointer down", () => {
    const getActual = vi.fn(() => 166);
    const getRoom = vi.fn(() => 40);
    const { bar } = setup({ getActual, getRoom });
    const renderCalls = getActual.mock.calls.length;
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    const afterDown = getActual.mock.calls.length;
    expect(afterDown).toBe(renderCalls + 1);
    fireEvent.pointerMove(bar, { clientY: 110, pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 120, pointerId: 1 });
    expect(getActual.mock.calls.length).toBe(afterDown);
    expect(getRoom).toHaveBeenCalled();
  });

  it("ignores a move with no pointer down, and a move after release", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    fireEvent.pointerUp(bar, { pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).not.toHaveBeenCalled();
  });

  it("captures the pointer when the browser supports it", () => {
    const { bar } = setup();
    const capture = vi.fn();
    (bar as unknown as { setPointerCapture: typeof capture }).setPointerCapture = capture;
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 7 });
    expect(capture).toHaveBeenCalledWith(7);
  });

  it("is built for touch and mouse: no scroll gesture, row cursor, 8 px strip", () => {
    const { bar } = setup();
    expect(bar.className).toContain("touch-none");
    expect(bar.className).toContain("cursor-row-resize");
    expect(bar.className).toContain("h-2");
  });
});
