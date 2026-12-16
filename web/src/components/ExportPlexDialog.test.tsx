import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { PlexExportResponse, TrackOut } from "../lib/types";
import { ExportPlexDialog } from "./ExportPlexDialog";

const tracks: TrackOut[] = ["a", "b", "c"].map((id, position) => ({
  rating_key: id, position, artist: `Artist ${id}`, title: `Song ${id}`, album: "LP", duration_ms: 1000,
  file_path: `/m/${id}.flac`, genres: [],
}));
const full: PlexExportResponse = {
  ok: true, playlist_key: "900", matched: 3, total: 3, unmatched: [], replaced: false, warnings: [],
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

async function exportIt(result: PlexExportResponse) {
  vi.spyOn(api, "exportPlex").mockResolvedValue(result);
  render(<ExportPlexDialog open onOpenChange={vi.fn()} tracks={tracks} defaultName="Mix" />);
  fireEvent.click(screen.getByRole("button", { name: "Export" }));
  await waitFor(() => expect(screen.getByTestId("plex-result")).toBeTruthy());
  return screen.getByTestId("plex-result");
}

describe("Plex export result", () => {
  it("reports a complete export as complete", async () => {
    const box = await exportIt(full);
    expect(box.textContent).toContain("Exported all 3 tracks to Plex.");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("never reports a partial export as complete, and lists what is missing", async () => {
    const box = await exportIt({
      ...full, matched: 1, unmatched: [{ artist: "Artist b", title: "Song b" }, { artist: "", title: "Song c" }],
    });
    expect(box.textContent).toContain("Partial export: 1 of 3 tracks are in the Plex playlist.");
    expect(box.textContent).not.toContain("Exported all");
    expect(screen.getByTestId("plex-unmatched").textContent).toContain("Artist b — Song b");
    expect(screen.getByTestId("plex-unmatched").textContent).toContain("Song c");
    expect(screen.getByRole("alert")).toBeTruthy();
  });

  it("shows server warnings such as a kept old playlist", async () => {
    await exportIt({ ...full, warnings: ["Kept the existing 'Mix' playlist: the new playlist holds 2 of the 3 matched tracks."] });
    expect(screen.getByText(/Kept the existing 'Mix' playlist/)).toBeTruthy();
  });

  it("handles an older server that answers with only ok and playlist_key", async () => {
    const box = await exportIt({ ok: true, playlist_key: "900" } as PlexExportResponse);
    expect(box.textContent).toContain("Playlist exported to Plex.");
    expect(box.textContent).not.toContain("all");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows the server's no-match refusal as an error", async () => {
    vi.spyOn(api, "exportPlex").mockRejectedValue(new Error("None of the 3 tracks were found in Plex, so nothing was exported."));
    render(<ExportPlexDialog open onOpenChange={vi.fn()} tracks={tracks} defaultName="Mix" />);
    fireEvent.click(screen.getByRole("button", { name: "Export" }));
    expect(await screen.findByText(/None of the 3 tracks were found in Plex/)).toBeTruthy();
    expect(screen.queryByTestId("plex-result")).toBeNull();
  });
});
