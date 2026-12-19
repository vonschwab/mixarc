import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import { SeedTrackSection, seedsSummary, type SeedPanel } from "./SeedTrackSection";
import { PlayerProvider } from "../contexts/PlayerContext";
import { api } from "../lib/api";
import type { SeedPositions, SeedTrack } from "../lib/types";

vi.mock("../lib/api", () => ({
  api: {
    searchTracks: vi.fn(async () => ({ items: [], has_more: false })),
    trackGenres: vi.fn(async () => ({})),
  },
}));

afterEach(() => cleanup());

const seed: SeedTrack = {
  track_id: "t1",
  title: "Sundown",
  artist: "Acetone",
  album: "York Blvd",
  duration_ms: 1000,
  file_path: "/x.mp3",
  genres: ["slowcore"],
};
const second: SeedTrack = { ...seed, track_id: "t2", title: "Cobalt", artist: "Seam", album: "The Problem with Me" };

function panelOf(over: Partial<SeedPanel> = {}): SeedPanel {
  return { folded: false, onToggle: () => {}, height: 166, bodyRef: { current: null }, ...over };
}

// The component has two renderings: the desktop panel (a `panel` prop, the default here) and the phone.
function renderSection(props: Partial<Parameters<typeof SeedTrackSection>[0]> = {}) {
  return render(
    <PlayerProvider>
      <SeedTrackSection
        tracks={[seed, second]}
        onAdd={() => {}}
        onRemove={() => {}}
        onClear={() => {}}
        locks={{}}
        onToggleLock={() => {}}
        panel={panelOf()}
        {...props}
      />
    </PlayerProvider>,
  );
}

function renderPhone(props: Partial<Parameters<typeof SeedTrackSection>[0]> = {}) {
  return renderSection({ panel: undefined, ...props });
}

it("shows albums in search results so the listener can pick the right release", async () => {
  const compilation = { ...seed, track_id: "t2", album: "Acetone (Compilation)" };
  vi.mocked(api.searchTracks).mockResolvedValueOnce({ items: [seed, compilation], has_more: false });
  const onAdd = vi.fn();
  renderSection({ tracks: [], onAdd });

  fireEvent.change(screen.getByTestId("seed-search-input"), { target: { value: "Acetone Sundown" } });
  expect(await screen.findByText(seed.album)).toBeTruthy();
  fireEvent.click(screen.getByText(compilation.album));
  expect(onAdd).toHaveBeenCalledExactlyOnceWith(compilation);
});

describe("SeedTrackSection touch affordances", () => {
  it("keeps the remove-seed button visible on coarse pointers", () => {
    renderSection({ tracks: [seed] });
    // Hover-reveal is desktop-only; touch needs it visible (discipline T3).
    expect(screen.getByTitle("Remove seed").className).toContain("pointer-coarse:opacity-60");
  });
});

describe("SeedTrackSection guidance text", () => {
  it("does not claim the seed order guides the playlist", () => {
    renderSection({ tracks: [] });
    expect(screen.queryByText(/order guides/i)).toBeNull();
    expect(screen.getByText(/flows best/i)).toBeTruthy();
  });

  it("explains First, Last and floating seeds once there are two seeds", () => {
    renderSection();
    expect(screen.getByTestId("seed-lock-hint").textContent).toMatch(/other seeds are placed where the playlist flows best/i);
  });
});

describe("SeedTrackSection First/Last locks", () => {
  it("starts each button's accessible name with its visible word (voice control)", () => {
    renderSection();
    for (const title of ["Sundown", "Cobalt"]) {
      for (const word of ["First", "Last"]) {
        const button = screen.getByRole("button", { name: new RegExp(`^${word}: .*${title}$`) });
        expect(button.getAttribute("aria-label")?.startsWith(word)).toBe(true);
        expect(button.textContent).toContain(word);
      }
    }
  });

  it("offers First and Last on every row once there are two seeds", () => {
    renderSection();
    for (const title of ["Sundown", "Cobalt"]) {
      expect(screen.getByRole("button", { name: `First: open the playlist with ${title}` }).textContent).toMatch(/First/);
      expect(screen.getByRole("button", { name: `Last: close the playlist with ${title}` }).textContent).toMatch(/Last/);
    }
  });

  it("hides the buttons and the hint with a single seed", () => {
    renderSection({ tracks: [seed] });
    expect(screen.queryByRole("button", { name: /First: open the playlist with/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /Last: close the playlist with/ })).toBeNull();
    expect(screen.queryByTestId("seed-lock-hint")).toBeNull();
  });

  it("reports the pressed state with aria-pressed and a visible mark", () => {
    const locks: SeedPositions = { t1: 0, t2: -1 };
    renderSection({ locks });
    const first = screen.getByRole("button", { name: "First: open the playlist with Sundown" });
    const lastOfFirst = screen.getByRole("button", { name: "Last: close the playlist with Sundown" });
    const last = screen.getByRole("button", { name: "Last: close the playlist with Cobalt" });
    expect(first.getAttribute("aria-pressed")).toBe("true");
    expect(lastOfFirst.getAttribute("aria-pressed")).toBe("false");
    expect(last.getAttribute("aria-pressed")).toBe("true");
    // Not color alone: the active label carries a check mark, the idle one does not.
    expect(first.textContent).toContain("✓");
    expect(lastOfFirst.textContent).not.toContain("✓");
  });

  it("asks to toggle the matching slot for the pressed seed", () => {
    const onToggleLock = vi.fn();
    renderSection({ onToggleLock });
    fireEvent.click(screen.getByRole("button", { name: "First: open the playlist with Cobalt" }));
    expect(onToggleLock).toHaveBeenLastCalledWith("t2", "first");
    fireEvent.click(screen.getByRole("button", { name: "Last: close the playlist with Sundown" }));
    expect(onToggleLock).toHaveBeenLastCalledWith("t1", "last");
  });

  it("keeps a fixed width so the check mark never moves the buttons on desktop", () => {
    const { rerender } = renderSection({ locks: {} });
    const widthClasses = (name: string) =>
      screen.getByRole("button", { name }).className.split(/\s+/).filter((c) => /^(w|min-w|max-w)-/.test(c));
    const idle = widthClasses("First: open the playlist with Sundown");
    expect(idle).toContain("w-16");
    rerender(
      <PlayerProvider>
        <SeedTrackSection tracks={[seed, second]} onAdd={() => {}} onRemove={() => {}} onClear={() => {}} locks={{ t1: 0 }} onToggleLock={() => {}} panel={panelOf()} />
      </PlayerProvider>,
    );
    expect(widthClasses("First: open the playlist with Sundown")).toEqual(idle);
    expect(widthClasses("Last: close the playlist with Sundown")).toEqual(idle);
  });

  it("is always visible, not hover-only, on the desktop layout", () => {
    renderSection();
    const button = screen.getByRole("button", { name: "First: open the playlist with Sundown" });
    expect(button.className).not.toContain("opacity-0");
    expect(button.className).not.toContain("group-hover");
  });

  it("uses 44px targets on the phone layout and a compact target on desktop", () => {
    const { unmount } = renderPhone();
    expect(screen.getByRole("button", { name: "First: open the playlist with Sundown" }).className).toContain("min-h-11");
    unmount();
    renderSection();
    const desktop = screen.getByRole("button", { name: "First: open the playlist with Sundown" });
    expect(desktop.className).toContain("min-h-6");
    expect(desktop.className).toContain("pointer-coarse:min-h-11");
  });
});

const manyGenres = ["dream pop", "shoegaze", "slowcore", "indie pop", "folk", "ambient"];
const rich: SeedTrack = { ...seed, genres: manyGenres };


describe("seedsSummary", () => {
  const named = (id: string, title: string): SeedTrack => ({ ...seed, track_id: id, title });

  it("says so when there are no seeds", () => {
    expect(seedsSummary([], {})).toBe("No seeds yet");
  });

  it("counts one seed and several", () => {
    expect(seedsSummary([seed], {})).toBe("1 seed");
    expect(seedsSummary([seed, second], {})).toBe("2 seeds");
  });

  it("names the seed locked first and the one locked last", () => {
    const tracks = [named("a", "Ontario Gothic"), named("b", "B"), named("c", "C"), named("d", "D"), named("e", "Another 9 Days")];
    expect(seedsSummary(tracks, { a: 0, e: -1 })).toBe("5 seeds \u00b7 Ontario Gothic first \u00b7 Another 9 Days last");
  });

  it("names a lone last lock", () => {
    expect(seedsSummary([named("a", "A"), named("b", "B")], { a: -1 })).toBe("2 seeds \u00b7 A last");
  });
});

describe("SeedTrackSection as a panel (desktop)", () => {
  it("renders as a Seeds section with the summary in its header", () => {
    renderSection({ panel: panelOf(), locks: { t1: 0 } });
    expect(screen.getByTestId("section-seeds")).toBeTruthy();
    expect(screen.getByTestId("fold-seeds").textContent).toContain("2 seeds \u00b7 Sundown first");
  });

  it("caps genre chips at three and counts the rest", () => {
    renderSection({ tracks: [rich], panel: panelOf() });
    const row = screen.getByTestId("seed-row");
    for (const g of manyGenres.slice(0, 3)) expect(row.textContent).toContain(g);
    expect(row.textContent).not.toContain("indie pop");
    expect(screen.getByTestId("genre-overflow").textContent).toBe("+3");
  });

  it("keeps every row on one line and gives the full text as a title", () => {
    renderSection({ tracks: [{ ...rich, title: "A very long recording title" }], panel: panelOf() });
    const row = screen.getByTestId("seed-row");
    expect(row.className).toContain("whitespace-nowrap");
    const titled = row.querySelector('[title="A very long recording title"]');
    expect(titled).toBeTruthy();
    expect(titled!.className).toContain("truncate");
  });

  it("keeps the rows mounted and the search usable while folded", () => {
    renderSection({ panel: panelOf({ folded: true }) });
    const body = screen.getByTestId("body-seeds");
    expect(body.hasAttribute("hidden")).toBe(true);
    expect(body.querySelectorAll('[data-testid="seed-row"]').length).toBe(2);
    const input = screen.getByTestId("seed-search-input");
    expect(input.closest("[hidden]")).toBeNull();
  });

  it("folds from the header button", () => {
    const onToggle = vi.fn();
    renderSection({ panel: panelOf({ onToggle }) });
    fireEvent.click(screen.getByTestId("fold-seeds"));
    expect(onToggle).toHaveBeenCalledTimes(1);
  });

  it("gives the play and remove buttons a 24 px target on a mouse", () => {
    renderSection({ tracks: [seed] });
    for (const el of [screen.getByRole("button", { name: "Play Sundown" }), screen.getByTitle("Remove seed")]) {
      expect(el.className).toContain("min-h-6");
      expect(el.className).toContain("min-w-6");
    }
  });

  it("gives every genre chip its full name as a title, since a long one is cut", () => {
    renderSection({ tracks: [rich] });
    for (const g of manyGenres.slice(0, 3)) expect(screen.getByText(g).getAttribute("title")).toBe(g);
  });

  it("offers Clear all in the header and says so when empty", () => {
    const onClear = vi.fn();
    const { unmount } = renderSection({ panel: panelOf(), onClear });
    fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
    expect(onClear).toHaveBeenCalledTimes(1);
    unmount();
    renderSection({ tracks: [], panel: panelOf() });
    expect(screen.queryByRole("button", { name: "Clear all" })).toBeNull();
    expect(screen.getByText(/Search for tracks to add as seeds/)).toBeTruthy();
  });

  it("still adds a track from the search list", async () => {
    vi.mocked(api.searchTracks).mockResolvedValueOnce({ items: [rich], has_more: false });
    const onAdd = vi.fn();
    renderSection({ tracks: [], panel: panelOf({ folded: true }), onAdd });
    fireEvent.change(screen.getByTestId("seed-search-input"), { target: { value: "sun" } });
    fireEvent.click(await screen.findByText(rich.album));
    expect(onAdd).toHaveBeenCalledExactlyOnceWith(rich);
  });
});

describe("SeedTrackSection on the phone (no panel)", () => {
  it("has no section chrome and shows two genre chips then a count", () => {
    renderPhone({ tracks: [rich] });
    const row = screen.getByTestId("seed-row");
    for (const g of manyGenres.slice(0, 2)) expect(row.textContent).toContain(g);
    expect(row.textContent).not.toContain("slowcore");
    expect(screen.getByTestId("genre-overflow").textContent).toBe("+4");
    expect(screen.queryByTestId("section-seeds")).toBeNull();
  });

  it("keeps remove a visible 44 px target and states the seed count", () => {
    renderPhone();
    const remove = screen.getAllByTitle("Remove seed")[0];
    expect(remove.className).toContain("size-11");
    expect(remove.className).not.toContain("opacity-0");
    expect(screen.getByRole("status").textContent).toContain("2 seeds selected");
  });
});
