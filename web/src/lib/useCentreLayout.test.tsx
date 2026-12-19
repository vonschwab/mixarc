import { describe, it, expect, afterEach, beforeEach } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { DEFAULT_LAYOUT, LAYOUT_KEY } from "./centreLayout";
import { useCentreLayout } from "./useCentreLayout";

function Probe({ hasPlaylist }: { hasPlaylist: boolean }) {
  const c = useCentreLayout(hasPlaylist);
  return (
    <div>
      <output data-testid="layout">{JSON.stringify(c.layout)}</output>
      <output data-testid="settings">{String(c.settingsFolded)}</output>
      <button onClick={() => c.toggleFold("map")}>fold map</button>
      <button onClick={() => c.toggleSettings()}>toggle settings</button>
      <button onClick={() => c.setHeight("seeds", 9999)}>tall seeds</button>
      <button onClick={() => c.setHeight("map", 200.4)}>map 200</button>
    </div>
  );
}

const layoutOf = () => JSON.parse(screen.getByTestId("layout").textContent ?? "null");

beforeEach(() => localStorage.clear());
afterEach(() => cleanup());

describe("useCentreLayout", () => {
  it("returns the defaults when nothing is stored", () => {
    render(<Probe hasPlaylist={false} />);
    expect(layoutOf()).toEqual(DEFAULT_LAYOUT);
  });

  it("returns the defaults when the stored layout is not JSON", () => {
    localStorage.setItem(LAYOUT_KEY, "{not json");
    render(<Probe hasPlaylist={false} />);
    expect(layoutOf()).toEqual(DEFAULT_LAYOUT);
  });

  it("repairs a stored layout from another version rather than crashing", () => {
    localStorage.setItem(LAYOUT_KEY, JSON.stringify({ seedsH: 0, mapH: 9999, folded: null, extra: 1 }));
    render(<Probe hasPlaylist={false} />);
    expect(layoutOf()).toEqual({ ...DEFAULT_LAYOUT, seedsH: 72, mapH: 2000 });
  });

  it("remembers a fold across a re-mount", () => {
    const first = render(<Probe hasPlaylist={false} />);
    fireEvent.click(screen.getByText("fold map"));
    expect(layoutOf().folded.map).toBe(true);
    first.unmount();
    render(<Probe hasPlaylist={false} />);
    expect(layoutOf().folded.map).toBe(true);
  });

  it("stores a height clamped and whole", () => {
    render(<Probe hasPlaylist={false} />);
    fireEvent.click(screen.getByText("tall seeds"));
    fireEvent.click(screen.getByText("map 200"));
    expect(layoutOf().seedsH).toBe(2000);
    expect(layoutOf().mapH).toBe(200);
    expect(JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "{}").mapH).toBe(200);
  });

  it("without a playlist, Settings folds for the session only and is not stored", () => {
    render(<Probe hasPlaylist={false} />);
    expect(screen.getByTestId("settings").textContent).toBe("false");
    fireEvent.click(screen.getByText("toggle settings"));
    expect(screen.getByTestId("settings").textContent).toBe("true");
    const stored = localStorage.getItem(LAYOUT_KEY);
    if (stored !== null) {
      const v = JSON.parse(stored).settingsFoldedWithPlaylist;
      expect(v === true || v === false).toBe(false);
    }
    expect(layoutOf().settingsFoldedWithPlaylist).toBeNull();
  });

  it("with a playlist, Settings starts folded and his choice is stored", () => {
    const first = render(<Probe hasPlaylist={true} />);
    expect(screen.getByTestId("settings").textContent).toBe("true");
    fireEvent.click(screen.getByText("toggle settings"));
    expect(screen.getByTestId("settings").textContent).toBe("false");
    expect(JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "{}").settingsFoldedWithPlaylist).toBe(false);
    first.unmount();
    render(<Probe hasPlaylist={true} />);
    expect(screen.getByTestId("settings").textContent).toBe("false");
  });
});
