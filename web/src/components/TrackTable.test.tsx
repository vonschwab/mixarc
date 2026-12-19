import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import { TrackTable } from "./TrackTable";
import { PlayerProvider } from "../contexts/PlayerContext";
import type { TrackOut } from "../lib/types";

// Tests here stub scrollIntoView; whatever they leave behind must not leak into later tests,
// even when an assertion fails halfway.
const realScrollIntoView = Element.prototype.scrollIntoView;
afterEach(() => {
  cleanup();
  if (realScrollIntoView) Element.prototype.scrollIntoView = realScrollIntoView;
  else Reflect.deleteProperty(Element.prototype, "scrollIntoView");
});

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

  describe("scrolling a new range into view", () => {
    // jsdom lays nothing out, so each test gives the scroll box, the pinned header and the rows a
    // position. The box shows y 100..400 and the pinned header cells cover 100..130. The box's own
    // scrollTop starts at 50 (a plain property here; the real browser clamps it).
    const rect = (el: Element, top: number, bottom: number) => {
      (el as HTMLElement).getBoundingClientRect = () =>
        ({ top, bottom, left: 0, right: 0, width: 0, height: bottom - top, x: 0, y: top, toJSON() {} }) as DOMRect;
    };
    const box = () => screen.getByTestId("scroller");
    const place = (rowTops: number[]) => {
      rect(box(), 100, 400);
      rect(document.querySelector("thead th")!, 100, 130); // the cells stick; the thead itself scrolls away
      screen.getAllByRole("row").slice(1).forEach((row, i) => rect(row, rowTops[i], rowTops[i] + 60));
      Object.defineProperty(box(), "scrollTop", { value: 50, writable: true, configurable: true });
    };
    const ui = (h: { start: number; end: number } | null, sticky = true) => (
      <PlayerProvider>
        <div data-testid="scroller" style={{ overflowY: "auto" }}>
          <TrackTable tracks={four()} stickyHeader={sticky} highlight={h} />
        </div>
      </PlayerProvider>
    );
    const scrolling = (highlight: { start: number; end: number } | null, rowTops: number[]) => {
      const view = render(ui(null));
      place(rowTops);
      view.rerender(ui(highlight));
      return view;
    };
    const scrollTop = () => (box() as unknown as { scrollTop: number }).scrollTop;
    // The page around the list must never be scrolled: only the box's own scrollTop may change.
    const scrollIntoView = () => (Element.prototype.scrollIntoView as unknown as ReturnType<typeof vi.fn>);
    const stubScrollIntoView = () => { Element.prototype.scrollIntoView = vi.fn(); };

    it("does not scroll when the whole range is already between the pinned header and the bottom of the box", () => {
      stubScrollIntoView();
      scrolling({ start: 1, end: 2 }, [140, 200, 260, 320]); // rows 1 and 2 sit at 200..320
      expect(scrollTop()).toBe(50);
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("scrolls the box so the first highlighted row is directly under the pinned header, when the last row is below the box", () => {
      stubScrollIntoView();
      scrolling({ start: 2, end: 3 }, [0, 140, 300, 360]); // row 3 ends at 420 > 400; row 2 starts at 300
      expect(scrollTop()).toBe(50 + (300 - 130));
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("scrolls back up when the first row is hidden behind the pinned header", () => {
      stubScrollIntoView();
      scrolling({ start: 1, end: 1 }, [0, 110, 200, 260]); // row 1 starts at 110 < 130
      expect(scrollTop()).toBe(50 + (110 - 130));
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("scrolls a range taller than the box, starting at its top", () => {
      stubScrollIntoView();
      scrolling({ start: 0, end: 3 }, [300, 360, 420, 480]);
      expect(scrollTop()).toBe(50 + (300 - 130));
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("takes the first and last highlighted rows as they are in the table now, when it is sorted", () => {
      stubScrollIntoView();
      const view = render(ui(null));
      fireEvent.click(screen.getByText("Length"));
      fireEvent.click(screen.getByText("Length")); // shortest first: Delta, Charlie, Bravo, Alpha
      place([140, 200, 260, 320]);
      rect(screen.getAllByRole("row")[2], 150, 210); // Charlie stays inside the box ...
      rect(screen.getAllByRole("row")[3], 500, 560); // ... Bravo, the last highlighted row in the table, is far below
      view.rerender(ui({ start: 1, end: 2 }));
      expect(scrollTop()).toBe(50 + (150 - 130)); // Charlie is first in the table now
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("measures against the top of the box when the header is not pinned", () => {
      stubScrollIntoView();
      const view = render(ui(null, false));
      place([0, 0, 450, 0]); // row 2 is below the box (100..400)
      view.rerender(ui({ start: 2, end: 2 }, false));
      expect(scrollTop()).toBe(50 + (450 - 100));
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("scrolls only when the range changes, not on the same range again, a clear, or a re-render", () => {
      stubScrollIntoView();
      const view = scrolling({ start: 2, end: 3 }, [0, 140, 300, 360]);
      const after = scrollTop();
      expect(after).toBe(220);
      (box() as unknown as { scrollTop: number }).scrollTop = 7; // the listener scrolls on their own
      view.rerender(ui({ start: 2, end: 3 }));
      view.rerender(ui(null));
      expect(scrollTop()).toBe(7);
    });

    it("waits while the list is folded away, then brings the range into view when it is opened", () => {
      stubScrollIntoView();
      const folded = (h: { start: number; end: number } | null, showing: boolean) => (
        <PlayerProvider>
          <div data-testid="scroller" style={{ overflowY: "auto" }}>
            <TrackTable tracks={four()} stickyHeader highlight={h} showing={showing} />
          </div>
        </PlayerProvider>
      );
      const view = render(folded(null, false));
      place([0, 140, 300, 360]);
      view.rerender(folded({ start: 2, end: 3 }, false)); // picked while folded: nothing to measure
      expect(scrollTop()).toBe(50);
      view.rerender(folded({ start: 2, end: 3 }, true)); // opened: row 3 ends below the box
      expect(scrollTop()).toBe(50 + (300 - 130));
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });

    it("does nothing when no ancestor scrolls", () => {
      stubScrollIntoView();
      const view = render(<PlayerProvider><TrackTable tracks={four()} highlight={null} /></PlayerProvider>);
      view.rerender(<PlayerProvider><TrackTable tracks={four()} highlight={{ start: 1, end: 1 }} /></PlayerProvider>);
      expect(scrollIntoView()).not.toHaveBeenCalled();
    });
  });

  it("does not fail where the browser has no scrollIntoView", () => {
    Reflect.deleteProperty(Element.prototype, "scrollIntoView");
    const view = render(<PlayerProvider><TrackTable tracks={four()} highlight={null} /></PlayerProvider>);
    expect(() => view.rerender(<PlayerProvider><TrackTable tracks={four()} highlight={{ start: 1, end: 1 }} /></PlayerProvider>)).not.toThrow();
  });
});
