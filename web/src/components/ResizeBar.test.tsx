import { useRef, useState } from "react";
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

  it("reads the height and room once at pointer down, not on each move", () => {
    const getActual = vi.fn(() => 166);
    const getRoom = vi.fn(() => 40);
    const { bar } = setup({ getActual, getRoom });
    getActual.mockClear();
    getRoom.mockClear();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    expect(getActual).toHaveBeenCalledTimes(1);
    expect(getRoom).toHaveBeenCalledTimes(1);
    fireEvent.pointerMove(bar, { clientY: 110, pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 120, pointerId: 1 });
    expect(getActual).toHaveBeenCalledTimes(1);
    expect(getRoom).toHaveBeenCalledTimes(1);
  });

  it("ignores moves after pointercancel", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    fireEvent.pointerCancel(bar, { pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).not.toHaveBeenCalled();
  });

  it("ends a drag when the browser takes the pointer away, so the next drag works", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    fireEvent.lostPointerCapture(bar, { pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.pointerDown(bar, { clientY: 200, pointerId: 2 });
    fireEvent.pointerMove(bar, { clientY: 210, pointerId: 2 });
    expect(onChange).toHaveBeenLastCalledWith(176);
  });

  it("starts a drag only with the primary button", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1, button: 2 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).not.toHaveBeenCalled();
  });

  it("follows only the pointer that started the drag", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 2 });
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.pointerUp(bar, { pointerId: 2 });
    fireEvent.pointerCancel(bar, { pointerId: 2 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).toHaveBeenLastCalledWith(196); // drag 1 is still alive
    fireEvent.pointerUp(bar, { pointerId: 1 });
    fireEvent.pointerMove(bar, { clientY: 140, pointerId: 1 });
    expect(onChange).toHaveBeenCalledTimes(1);
  });

  it("ignores a second pointerdown during a drag instead of re-baselining", () => {
    const { bar, onChange } = setup();
    fireEvent.pointerDown(bar, { clientY: 100, pointerId: 1 });
    fireEvent.pointerDown(bar, { clientY: 150, pointerId: 2 });
    fireEvent.pointerMove(bar, { clientY: 130, pointerId: 1 });
    expect(onChange).toHaveBeenLastCalledWith(196); // baseline is still y=100
  });

  it("never reports NaN: a non-finite height reports nothing, a non-finite room counts as 0", () => {
    const bad = setup({ getActual: () => NaN });
    fireEvent.keyDown(bad.bar, { key: "ArrowDown" });
    fireEvent.keyDown(bad.bar, { key: "End" });
    fireEvent.doubleClick(bad.bar);
    fireEvent.pointerDown(bad.bar, { clientY: 100, pointerId: 1 });
    fireEvent.pointerMove(bad.bar, { clientY: 130, pointerId: 1 });
    expect(bad.onChange).not.toHaveBeenCalled();
    expect(bad.bar.getAttribute("aria-valuenow")).not.toContain("NaN");
    expect(bad.bar.getAttribute("aria-valuemax")).not.toContain("NaN");
    cleanup();

    const noRoom = setup({ getRoom: () => NaN });
    expect(noRoom.bar.getAttribute("aria-valuemax")).toBe("166");
    fireEvent.keyDown(noRoom.bar, { key: "ArrowDown" });
    expect(noRoom.onChange).toHaveBeenLastCalledWith(166); // cannot grow
    fireEvent.keyDown(noRoom.bar, { key: "ArrowUp" });
    expect(noRoom.onChange).toHaveBeenLastCalledWith(150);
  });

  it("reports the new height and room after the change is committed, not the old one", () => {
    // The body is a real element whose height React sets on commit, as in the
    // app. A bar that reads it while rendering sees the height from before.
    function Harness() {
      const [h, setH] = useState(166);
      const body = useRef<HTMLDivElement>(null);
      return (
        <div>
          <div ref={body} id="seeds-body" style={{ height: h }} />
          <ResizeBar
            id="seeds"
            label="Resize Seeds"
            controls="seeds-body"
            min={72}
            defaultValue={166}
            getActual={() => (body.current ? parseFloat(body.current.style.height) : 0)}
            getRoom={() => 40}
            onChange={setH}
          />
        </div>
      );
    }
    render(<Harness />);
    const bar = screen.getByTestId("resize-seeds");
    expect(bar.getAttribute("aria-valuenow")).toBe("166");
    expect(bar.getAttribute("aria-valuemax")).toBe("206");
    fireEvent.keyDown(bar, { key: "ArrowDown" });
    expect(bar.getAttribute("aria-valuenow")).toBe("182");
    expect(bar.getAttribute("aria-valuemax")).toBe("222");
    expect(bar.getAttribute("aria-valuetext")).toBe("182 pixels");
    fireEvent.keyDown(bar, { key: "Home" });
    expect(bar.getAttribute("aria-valuenow")).toBe("72");
    expect(bar.getAttribute("aria-valuemax")).toBe("112");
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
