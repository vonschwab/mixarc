import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { GenerateControls } from "./GenerateControls";

afterEach(() => { cleanup(); localStorage.clear(); vi.restoreAllMocks(); });

type Props = Parameters<typeof GenerateControls>[0];

function renderControls(props: Partial<Props> = {}) {
  return render(
    <GenerateControls
      mode="artist"
      onModeChange={() => {}}
      seedTrackIds={[]}
      seedDisplays={[]}
      onSubmit={() => {}}
      busy={false}
      {...props}
    />,
  );
}

const ROWS = ["settings-row-radio", "settings-row-artist", "settings-row-freshness"];
const isHidden = (el: HTMLElement) => el.className.split(/\s+/).includes("hidden");

// The request the default controls make, as the server stores it (every field filled in).
function defaultRequest(): Record<string, unknown> {
  const onSubmit = vi.fn();
  const view = renderControls({ onSubmit });
  fireEvent.click(screen.getByTestId("generate-playlist"));
  view.unmount();
  return { ...onSubmit.mock.calls[0][0], artists: [], genre: null, genre_strategy: null, seed_tracks: [], seed_track_ids: [] };
}

describe("GenerateControls fold", () => {
  it("hides the three optional rows but keeps them mounted, and shows the reminder line", () => {
    renderControls({ fold: { folded: true, onToggle: () => {} } });
    for (const id of ROWS) {
      const row = screen.getByTestId(id);
      expect(isHidden(row)).toBe(true);
      expect(document.body.contains(row)).toBe(true);
    }
    // The first row and the dials row are never hidden.
    expect(screen.getByLabelText("Generation mode").closest(".hidden")).toBeNull();
    const range = screen.getByRole("button", { name: "Home" });
    expect(range.closest(".hidden")).toBeNull();
    const summary = screen.getByTestId("settings-summary");
    expect(summary.textContent).toBe("Freshness 14d");
    expect(summary.getAttribute("title")).toBe("Freshness 14d"); // one line, cut with an ellipsis: the title has it all
    expect(summary.className.split(/\s+/)).toContain("truncate");
    // The reminder line sits directly after the dials row.
    expect(summary.previousElementSibling?.contains(range)).toBe(true);
    const toggle = screen.getByTestId("fold-settings");
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(toggle.textContent).toContain("Settings");
    expect(toggle.getAttribute("aria-controls")).toBe("settings-row-radio settings-row-artist settings-row-freshness");
  });

  it("lists only the row ids that exist outside Artist mode", () => {
    renderControls({ mode: "seeds", fold: { folded: false, onToggle: () => {} } });
    expect(screen.queryByTestId("settings-row-artist")).toBeNull();
    expect(screen.getByTestId("fold-settings").getAttribute("aria-controls"))
      .toBe("settings-row-radio settings-row-freshness");
  });

  it("calls onToggle from the Settings button and from the reminder line", () => {
    const onToggle = vi.fn();
    renderControls({ fold: { folded: true, onToggle } });
    fireEvent.click(screen.getByTestId("fold-settings"));
    expect(onToggle).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByTestId("settings-summary"));
    expect(onToggle).toHaveBeenCalledTimes(2);
  });

  it("shows the rows and no reminder line when open", () => {
    renderControls({ fold: { folded: false, onToggle: () => {} } });
    for (const id of ROWS) expect(isHidden(screen.getByTestId(id))).toBe(false);
    expect(screen.queryByTestId("settings-summary")).toBeNull();
    expect(screen.getByTestId("fold-settings").getAttribute("aria-expanded")).toBe("true");
  });

  it("keeps what was typed in a folded row", () => {
    const view = renderControls({ fold: { folded: false, onToggle: () => {} } });
    fireEvent.change(screen.getByLabelText("Tracks"), { target: { value: "42" } });
    fireEvent.click(screen.getByLabelText("freshness"));
    view.rerender(
      <GenerateControls mode="artist" onModeChange={() => {}} seedTrackIds={[]} seedDisplays={[]}
        onSubmit={() => {}} busy={false} fold={{ folded: true, onToggle: () => {} }} />,
    );
    expect((screen.getByLabelText("Tracks") as HTMLInputElement).value).toBe("42");
    expect(screen.getByTestId("settings-summary").textContent).toBe("Freshness off");
  });

  it("does not change the Generate label", () => {
    renderControls({ fold: { folded: true, onToggle: () => {} } });
    expect(screen.getByTestId("generate-playlist").textContent).toBe("▸ Generate");
  });
});

describe("GenerateControls changed tag", () => {
  it("is absent while the controls still match the playlist's request, and appears after a change", () => {
    const stored = defaultRequest();
    localStorage.clear();
    renderControls({ fold: { folded: true, onToggle: () => {} }, playlistRequest: stored });
    expect(screen.queryByTestId("settings-changed")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Free" }));
    const tag = screen.getByTestId("settings-changed");
    expect(tag.textContent).toBe("Changed since this playlist");
  });

  it("shows when open as well as folded", () => {
    const stored = defaultRequest();
    localStorage.clear();
    renderControls({ fold: { folded: false, onToggle: () => {} }, playlistRequest: stored });
    fireEvent.click(screen.getByRole("button", { name: "Free" }));
    expect(screen.getByTestId("settings-changed")).toBeTruthy();
  });

  it("never shows when the request is not known", () => {
    renderControls({ fold: { folded: true, onToggle: () => {} }, playlistRequest: null });
    fireEvent.click(screen.getByRole("button", { name: "Free" }));
    expect(screen.queryByTestId("settings-changed")).toBeNull();
  });

  it("does not count a typed artist name against the playlist when it is the same name", () => {
    const stored = { ...defaultRequest(), artist: "Acetone" };
    localStorage.clear();
    renderControls({ fold: { folded: true, onToggle: () => {} }, playlistRequest: stored });
    expect(screen.getByTestId("settings-changed")).toBeTruthy(); // the box is still empty
    fireEvent.change(screen.getByTestId("seed-input"), { target: { value: "Acetone" } });
    expect(screen.queryByTestId("settings-changed")).toBeNull();
  });
});

describe("GenerateControls without fold", () => {
  it("has no fold button, no reminder line and no hidden row", () => {
    renderControls();
    expect(screen.queryByTestId("fold-settings")).toBeNull();
    expect(screen.queryByTestId("settings-summary")).toBeNull();
    // Nothing about the DOM changes: the rows carry no fold ids and none is hidden.
    for (const id of ROWS) expect(screen.queryByTestId(id)).toBeNull();
    expect(document.getElementById("settings-row-radio")).toBeNull();
    for (const name of ["artist presence", "freshness", "Radio channel"]) {
      expect(screen.getByText(name, { exact: false }).closest(".hidden")).toBeNull();
    }
  });
});
