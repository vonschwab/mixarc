import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import { TrackTable } from "./TrackTable";
import { PlayerProvider } from "../contexts/PlayerContext";
import type { TrackOut } from "../lib/types";

afterEach(() => cleanup());

function track(overrides: Partial<TrackOut> = {}): TrackOut {
  return {
    position: 0,
    artist: "Phoebe Bridgers",
    title: "Scott Street",
    album: "Stranger in the Alps",
    duration_ms: 1000,
    file_path: "/x.mp3",
    genres: ["indie folk"],
    popularity_rank: 2,
    ...overrides,
  };
}

describe("TrackTable responsive columns", () => {
  it("hides the Last.fm column on narrow containers", () => {
    render(
      <PlayerProvider>
        <TrackTable tracks={[track()]} />
      </PlayerProvider>,
    );
    const header = screen.getByText("Last.fm");
    expect(header.className).toContain("@max-md:hidden");
  });

  it("caps genre chips to 3 on the phone with a +N overflow pill", () => {
    // jsdom has no matchMedia -> useMediaQuery reports mobile.
    render(
      <PlayerProvider>
        <TrackTable tracks={[track({ genres: ["shoegaze", "dreampop", "slowcore", "noise pop", "c86"] })]} />
      </PlayerProvider>,
    );
    expect(screen.getByText("shoegaze")).toBeTruthy();
    expect(screen.getByText("slowcore")).toBeTruthy();
    // The 4th/5th fold into the overflow pill (not rendered as chips).
    expect(screen.queryByText("noise pop")).toBeNull();
    expect(screen.getByTestId("genre-overflow").textContent).toBe("+2");
  });

  it("keeps the row-actions kebab visible on coarse pointers", () => {
    render(
      <PlayerProvider>
        <TrackTable tracks={[track()]} />
      </PlayerProvider>,
    );
    // Hover-reveal is desktop-only affordance; touch needs it always visible
    // (docs/UI_UX_DISCIPLINE.md T3).
    expect(screen.getByTestId("kebab-btn").className).toContain("pointer-coarse:opacity-60");
  });
});

describe("TrackTable track lengths", () => {
  const lengths = () => screen.getAllByTestId("track-length").map((cell) => cell.textContent);

  it("shows each track's length as minutes and seconds, and a dash when it is unknown", () => {
    render(
      <PlayerProvider>
        <TrackTable tracks={[
          track({ duration_ms: 245_000 }), track({ position: 1, duration_ms: 3_903_400 }), track({ position: 2, duration_ms: 0 }),
        ]} />
      </PlayerProvider>,
    );
    expect(lengths()).toEqual(["4:05", "65:03", "—"]);
  });

  it("sorts by length from the column header", () => {
    render(
      <PlayerProvider>
        <TrackTable tracks={[
          track({ duration_ms: 200_000 }), track({ position: 1, duration_ms: 90_000 }), track({ position: 2, duration_ms: 400_000 }),
        ]} />
      </PlayerProvider>,
    );
    fireEvent.click(screen.getByText("Length"));
    expect(lengths()).toEqual(["6:40", "3:20", "1:30"]);
  });
});

describe("TrackTable sticky header", () => {
  const headers = () => screen.getAllByRole("columnheader");

  it("sticks every header cell when asked, on an opaque panel background", () => {
    render(
      <PlayerProvider>
        <TrackTable tracks={[track()]} stickyHeader />
      </PlayerProvider>,
    );
    for (const th of headers()) {
      expect(th.className.split(/\s+/)).toContain("sticky");
      expect(th.className.split(/\s+/)).toContain("bg-panel");
    }
  });

  it("leaves the header cells alone by default", () => {
    render(
      <PlayerProvider>
        <TrackTable tracks={[track()]} />
      </PlayerProvider>,
    );
    for (const th of headers()) expect(th.className.split(/\s+/)).not.toContain("sticky");
  });
});

describe("TrackTable highlight", () => {
  const four = () => ["Alpha", "Bravo", "Charlie", "Delta"].map((title, position) => track({ position, title, artist: `Artist ${position}`, duration_ms: 100_000 * (4 - position) }));
  const highlighted = () => screen.getAllByRole("row").slice(1).filter((r) => r.getAttribute("data-highlighted") === "true");
  const titles = (rows: HTMLElement[]) => rows.map((r) => ["Alpha", "Bravo", "Charlie", "Delta"].find((t) => r.textContent?.includes(t)));

  it("marks exactly the rows inside the range, with a visible highlight", () => {
    render(<PlayerProvider><TrackTable tracks={four()} highlight={{ start: 1, end: 2 }} /></PlayerProvider>);
    expect(titles(highlighted())).toEqual(["Bravo", "Charlie"]);
    expect(highlighted()[0].className).toContain("bg-rowsel");
    expect(highlighted()[0].className).toContain("shadow-[inset_3px_0_0_var(--color-accent)]");
  });

  it("marks nothing without a range", () => {
    render(<PlayerProvider><TrackTable tracks={four()} /></PlayerProvider>);
    expect(highlighted()).toHaveLength(0);
  });

  it("follows the tracks, not the row positions, when the table is sorted", () => {
    render(<PlayerProvider><TrackTable tracks={four()} highlight={{ start: 1, end: 2 }} /></PlayerProvider>);
    fireEvent.click(screen.getByText("Length")); // longest first, which is the order it already has
    fireEvent.click(screen.getByText("Length")); // shortest first: the rows are now in reverse
    const order = screen.getAllByRole("row").slice(1).map((r) => ["Alpha", "Bravo", "Charlie", "Delta"].find((t) => r.textContent?.includes(t)));
    expect(order).not.toEqual(["Alpha", "Bravo", "Charlie", "Delta"]);
    expect(titles(highlighted()).sort()).toEqual(["Bravo", "Charlie"]);
  });

  it("reports the original index of a clicked row, even after sorting", () => {
    const onRowSelect = vi.fn();
    render(<PlayerProvider><TrackTable tracks={four()} onRowSelect={onRowSelect} /></PlayerProvider>);
    fireEvent.click(screen.getAllByRole("row")[4]);
    expect(onRowSelect).toHaveBeenCalledWith(3);
    fireEvent.click(screen.getByText("Length"));
    fireEvent.click(screen.getByText("Length"));
    const first = screen.getAllByRole("row")[1];
    const expectedIndex = ["Alpha", "Bravo", "Charlie", "Delta"].findIndex((t) => first.textContent?.includes(t));
    fireEvent.click(first);
    expect(onRowSelect).toHaveBeenLastCalledWith(expectedIndex);
  });

  it("does not report a click on the play button or the row menu", () => {
    const onRowSelect = vi.fn();
    render(<PlayerProvider><TrackTable tracks={four()} onRowSelect={onRowSelect} onContextAction={() => {}} /></PlayerProvider>);
    fireEvent.click(screen.getAllByTestId("play-btn")[2]);
    fireEvent.click(screen.getAllByTestId("kebab-btn")[2]);
    expect(onRowSelect).not.toHaveBeenCalled();
  });

  it("scrolls the first row of a new range into view, clear of a pinned header", () => {
    const scrollIntoView = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoView;
    const view = render(<PlayerProvider><TrackTable tracks={four()} stickyHeader highlight={null} /></PlayerProvider>);
    expect(scrollIntoView).not.toHaveBeenCalled();
    view.rerender(<PlayerProvider><TrackTable tracks={four()} stickyHeader highlight={{ start: 2, end: 3 }} /></PlayerProvider>);
    expect(scrollIntoView).toHaveBeenCalledTimes(1);
    expect(scrollIntoView).toHaveBeenCalledWith({ block: "nearest" });
    expect(scrollIntoView.mock.contexts[0]).toBe(screen.getAllByRole("row")[3]);
    // A pinned header covers the top of the scroll box: the row keeps a margin of its height.
    expect((scrollIntoView.mock.contexts[0] as HTMLElement).style.scrollMarginTop).toMatch(/px$/);
    // The same range again, or a range cleared, does not scroll.
    view.rerender(<PlayerProvider><TrackTable tracks={four()} stickyHeader highlight={{ start: 2, end: 3 }} /></PlayerProvider>);
    view.rerender(<PlayerProvider><TrackTable tracks={four()} stickyHeader highlight={null} /></PlayerProvider>);
    expect(scrollIntoView).toHaveBeenCalledTimes(1);
    Reflect.deleteProperty(Element.prototype, "scrollIntoView");
  });

  it("does not fail where the browser has no scrollIntoView", () => {
    Reflect.deleteProperty(Element.prototype, "scrollIntoView");
    const view = render(<PlayerProvider><TrackTable tracks={four()} highlight={null} /></PlayerProvider>);
    expect(() => view.rerender(<PlayerProvider><TrackTable tracks={four()} highlight={{ start: 1, end: 1 }} /></PlayerProvider>)).not.toThrow();
  });
});
