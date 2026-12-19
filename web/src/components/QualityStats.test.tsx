import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import { createRef } from "react";
import { ExportButtons, PlaylistStats, QualityStats } from "./QualityStats";
import type { TrackOut } from "../lib/types";

afterEach(() => cleanup());

const TRACKS: TrackOut[] = [
  { position: 0, artist: "A", title: "One", album: "X", duration_ms: 60000, file_path: "/1", genres: [] },
];
const METRICS = { mean_transition: 0.8, min_transition: 0.5, distinct_artists: 1 };

function handlers() {
  return { onExportM3U8: vi.fn(), onExportPlex: vi.fn(), onExportTidal: vi.fn(), onExportRadio: vi.fn() };
}

describe("QualityStats", () => {
  it("still renders the stats and the four export buttons with the same test ids", () => {
    render(<QualityStats metrics={METRICS} count={1} tracks={TRACKS} tidalButtonRef={createRef()} {...handlers()} />);
    expect(screen.getByText("mean T")).toBeTruthy();
    expect(screen.getByText("0.80")).toBeTruthy();
    for (const id of ["export-m3u8", "export-plex", "export-tidal", "export-radio"]) {
      expect(screen.getByTestId(id)).toBeTruthy();
    }
  });

  it("renders nothing without metrics or without tracks", () => {
    const { container, rerender } = render(
      <QualityStats count={1} tracks={TRACKS} tidalButtonRef={createRef()} {...handlers()} />,
    );
    expect(container.innerHTML).toBe("");
    rerender(<QualityStats metrics={METRICS} count={0} tracks={[]} tidalButtonRef={createRef()} {...handlers()} />);
    expect(container.innerHTML).toBe("");
  });
});

describe("PlaylistStats", () => {
  it("renders the numbers and no button", () => {
    render(<PlaylistStats metrics={METRICS} count={1} tracks={TRACKS} />);
    expect(screen.getByText("tracks")).toBeTruthy();
    expect(screen.getByText("0.50")).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("renders nothing without metrics", () => {
    const { container } = render(<PlaylistStats count={1} tracks={TRACKS} />);
    expect(container.innerHTML).toBe("");
  });
});

describe("ExportButtons", () => {
  it("renders the buttons and calls each handler", () => {
    const h = handlers();
    render(<ExportButtons disabled={false} tidalButtonRef={createRef()} {...h} />);
    fireEvent.click(screen.getByTestId("export-m3u8"));
    fireEvent.click(screen.getByTestId("export-plex"));
    fireEvent.click(screen.getByTestId("export-tidal"));
    fireEvent.click(screen.getByTestId("export-radio"));
    expect(h.onExportM3U8).toHaveBeenCalledTimes(1);
    expect(h.onExportPlex).toHaveBeenCalledTimes(1);
    expect(h.onExportTidal).toHaveBeenCalledTimes(1);
    expect(h.onExportRadio).toHaveBeenCalledTimes(1);
  });

  it("omits Radio Mode without a handler and disables every button when told to", () => {
    const h = handlers();
    render(<ExportButtons disabled tidalButtonRef={createRef()} onExportM3U8={h.onExportM3U8}
      onExportPlex={h.onExportPlex} onExportTidal={h.onExportTidal} />);
    expect(screen.queryByTestId("export-radio")).toBeNull();
    expect((screen.getByTestId("export-m3u8") as HTMLButtonElement).disabled).toBe(true);
  });
});
