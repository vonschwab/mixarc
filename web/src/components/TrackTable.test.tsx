import { describe, it, expect, afterEach } from "vitest";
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
