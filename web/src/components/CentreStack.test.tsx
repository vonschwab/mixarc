import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { CentreStack } from "./CentreStack";
import { DEFAULT_LAYOUT, type CentreLayout } from "../lib/centreLayout";
import type { SeedPanel } from "./SeedTrackSection";

afterEach(() => cleanup());

function renderStack(over: {
  layout?: CentreLayout;
  seeds?: ((panel: SeedPanel) => React.ReactNode) | null;
  toggleFold?: (id: "seeds" | "map" | "tracks") => void;
  setHeight?: (id: "seeds" | "map", px: number) => void;
  busy?: boolean;
  busyStatus?: string;
  warnings?: number;
} = {}) {
  const setHeight = over.setHeight ?? vi.fn();
  const toggleFold = over.toggleFold ?? vi.fn();
  const seeds =
    over.seeds === undefined
      ? (panel: SeedPanel) => (
          <section data-testid="section-seeds" data-height={panel.height}>
            <button data-testid="fold-seeds" onClick={panel.onToggle}>fold</button>
            <div data-testid="body-seeds" ref={panel.bodyRef} hidden={panel.folded} />
          </section>
        )
      : over.seeds;
  render(
    <CentreStack
      layout={over.layout ?? DEFAULT_LAYOUT}
      toggleFold={toggleFold}
      setHeight={setHeight}
      seeds={seeds}
      busy={over.busy ?? false}
      busyStatus={over.busyStatus}
      tracks={{
        header: {
          summary: <span data-testid="tracks-summary">30 tracks</span>,
          right: <button data-testid="export-m3u8">export</button>,
          warnings: over.warnings ?? 0,
        },
        body: <p data-testid="below">stats and tracks</p>,
      }}
    />,
  );
  return { setHeight, toggleFold };
}

describe("CentreStack", () => {
  it("renders the Seeds section, the drag bar under it, and the children", () => {
    renderStack();
    expect(screen.getByTestId("centre-stack")).toBeTruthy();
    expect(screen.getByTestId("section-seeds")).toBeTruthy();
    expect(screen.getByTestId("resize-seeds").getAttribute("aria-label")).toBe("Resize the seed list");
    expect(screen.getByTestId("below")).toBeTruthy();
  });

  it("hands Seeds its wanted height when nothing can be measured (jsdom)", () => {
    renderStack();
    expect(screen.getByTestId("section-seeds").getAttribute("data-height")).toBe(String(DEFAULT_LAYOUT.seedsH));
  });

  it("has no drag bar while Seeds is folded", () => {
    renderStack({ layout: { ...DEFAULT_LAYOUT, folded: { ...DEFAULT_LAYOUT.folded, seeds: true } } });
    expect(screen.getByTestId("section-seeds")).toBeTruthy();
    expect(screen.queryByTestId("resize-seeds")).toBeNull();
  });

  it("has no Seeds section outside Seeds mode but still shows the children", () => {
    renderStack({ seeds: null });
    expect(screen.queryByTestId("section-seeds")).toBeNull();
    expect(screen.queryByTestId("resize-seeds")).toBeNull();
    expect(screen.getByTestId("below")).toBeTruthy();
  });

  it("reports a keyboard resize through setHeight", () => {
    const { setHeight } = renderStack();
    fireEvent.keyDown(screen.getByTestId("resize-seeds"), { key: "ArrowUp" });
    expect(setHeight).toHaveBeenCalledWith("seeds", DEFAULT_LAYOUT.seedsH - 16);
    fireEvent.keyDown(screen.getByTestId("resize-seeds"), { key: "ArrowDown" });
    expect(setHeight).toHaveBeenCalledTimes(2);
    expect(setHeight).toHaveBeenLastCalledWith("seeds", expect.any(Number));
  });

  it("folds Seeds through toggleFold", () => {
    const { toggleFold } = renderStack();
    fireEvent.click(screen.getByTestId("fold-seeds"));
    expect(toggleFold).toHaveBeenCalledWith("seeds");
  });

  it("scrolls on its own and keeps the overscroll to itself", () => {
    renderStack();
    const cls = screen.getByTestId("centre-stack").className;
    expect(cls).toContain("overflow-y-auto");
    expect(cls).toContain("overscroll-contain");
  });

  it("shows the Tracks section with its summary, export buttons and body", () => {
    renderStack();
    expect(screen.getByTestId("section-tracks")).toBeTruthy();
    expect(screen.getByTestId("tracks-summary")).toBeTruthy();
    expect(screen.getByTestId("below")).toBeTruthy();
  });

  it("shows the progress indicator and no Tracks section while busy", () => {
    renderStack({ busy: true, busyStatus: "scoring bridges" });
    expect(screen.queryByTestId("section-tracks")).toBeNull();
    expect(screen.getByTestId("generating-indicator")).toBeTruthy();
    expect(screen.getByText("scoring bridges")).toBeTruthy();
  });

  it("marks a folded Tracks section that has warnings", () => {
    renderStack({ layout: { ...DEFAULT_LAYOUT, folded: { ...DEFAULT_LAYOUT.folded, tracks: true } }, warnings: 2 });
    const mark = screen.getByTestId("tracks-warnings");
    expect(mark.textContent).toBe("\u26a0 2");
    expect(mark.getAttribute("aria-label")).toBe("2 playlist warnings");
    expect(screen.getByTestId("fold-tracks").contains(mark)).toBe(true);
  });

  it("says warning in the singular for one", () => {
    renderStack({ layout: { ...DEFAULT_LAYOUT, folded: { ...DEFAULT_LAYOUT.folded, tracks: true } }, warnings: 1 });
    expect(screen.getByTestId("tracks-warnings").getAttribute("aria-label")).toBe("1 playlist warning");
  });

  it("has no warning mark while Tracks is open", () => {
    renderStack({ warnings: 2 });
    expect(screen.queryByTestId("tracks-warnings")).toBeNull();
  });

  it("has no warning mark when folded with no warnings", () => {
    renderStack({ layout: { ...DEFAULT_LAYOUT, folded: { ...DEFAULT_LAYOUT.folded, tracks: true } }, warnings: 0 });
    expect(screen.queryByTestId("tracks-warnings")).toBeNull();
  });

  it("keeps the export buttons out of the fold button", () => {
    renderStack();
    expect(screen.getByTestId("fold-tracks").contains(screen.getByTestId("export-m3u8"))).toBe(false);
    expect(screen.getByTestId("section-tracks").contains(screen.getByTestId("export-m3u8"))).toBe(true);
  });

  it("folds Tracks through toggleFold", () => {
    const { toggleFold } = renderStack();
    fireEvent.click(screen.getByTestId("fold-tracks"));
    expect(toggleFold).toHaveBeenCalledWith("tracks");
  });

  it("keeps the Tracks body mounted while folded", () => {
    renderStack({ layout: { ...DEFAULT_LAYOUT, folded: { ...DEFAULT_LAYOUT.folded, tracks: true } } });
    expect(screen.getByTestId("below")).toBeTruthy();
    expect(screen.getByTestId("body-tracks").hasAttribute("hidden")).toBe(true);
  });
});
