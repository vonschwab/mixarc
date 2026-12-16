import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { RadioJob, TrackOut } from "../lib/types";
import { ExportRadioDialog } from "./ExportRadioDialog";

const tracks: TrackOut[] = ["second", "first"].map((id, position) => ({
  rating_key: id, position, artist: id, title: "A Track", album: "A Release", duration_ms: 480_000,
  file_path: `/library/${id}.flac`, genres: [],
}));
const completed: RadioJob = {
  id: "test-radio", status: "uploaded", title: "Night Radio", track_ids: ["second", "first"], unlisted: true,
  position: 2, count: 2, error: null, url: "https://www.mixcloud.com/example/show/", duration_ms: 960_000, has_audio: true,
  upload_available: true,
};

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.restoreAllMocks();
});

describe("Radio Mode", () => {
  it("checks the edited order, waits for confirmation, and links to the same order on TIDAL", async () => {
    const preview = vi.spyOn(api, "previewRadio").mockResolvedValue({
      issues: [], duration_ms: 960_000, render_available: true, upload_available: true,
    });
    const start = vi.spyOn(api, "startRadio").mockResolvedValue({ ...completed, status: "rendering", url: null });
    vi.spyOn(api, "radioJob").mockResolvedValue(completed);
    const tidal = vi.fn();
    render(<ExportRadioDialog open onOpenChange={vi.fn()} defaultName="Night Radio" tracks={tracks} onExportTidal={tidal} />);
    const upload = screen.getByRole<HTMLButtonElement>("button", { name: "Render and upload" });
    expect(upload.disabled).toBe(true);
    await waitFor(() => expect(upload.disabled).toBe(false));
    expect(preview).toHaveBeenCalledWith(expect.objectContaining({ track_ids: ["second", "first"] }), expect.anything());
    expect(start).not.toHaveBeenCalled();
    fireEvent.click(upload);
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ upload: true, unlisted: true, audio_format: "flac" }));
    expect(await screen.findByRole("link", { name: "Open on Mixcloud" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Download tracklist" }).getAttribute("href")).toContain("test-radio");
    fireEvent.click(screen.getByRole("button", { name: "Export to TIDAL" }));
    expect(tidal).toHaveBeenCalledWith("Night Radio");
  });

  it("keeps both actions disabled for a playlist that fails preflight", async () => {
    vi.spyOn(api, "previewRadio").mockResolvedValue({
      issues: ["Tracks 1 and 2 have missing credits."], duration_ms: 960_000, render_available: true, upload_available: true,
    });
    render(<ExportRadioDialog open onOpenChange={vi.fn()} defaultName="Night Radio" tracks={tracks} onExportTidal={vi.fn()} />);
    expect(await screen.findByText("Tracks 1 and 2 have missing credits.")).toBeTruthy();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Render locally" }).disabled).toBe(true);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Render and upload" }).disabled).toBe(true);
  });
});

describe("Radio Mode follows the playlist on screen", () => {
  const bummerCamp = { id: "bc", name: "Bummer Camp" };
  const roomTone = { id: "rt", name: "Room Tone" };
  const earlier: RadioJob = {
    ...completed, id: "earlier", title: "Bummer Camp — 2026-12-14", track_ids: ["x", "y", "z"], count: 3,
    channel_id: "bc", channel_name: "Bummer Camp", has_playlist: true, archived: true,
  };

  function openFor(job: RadioJob, props: Partial<Parameters<typeof ExportRadioDialog>[0]> = {}) {
    sessionStorage.setItem("mixarc-radio-job", job.id);
    vi.spyOn(api, "radioJob").mockResolvedValue(job);
    vi.spyOn(api, "previewRadio").mockResolvedValue({
      issues: [], duration_ms: 960_000, render_available: true, upload_available: true,
    });
    render(<ExportRadioDialog open onOpenChange={vi.fn()} defaultName="Room Tone — 2026-12-15" tracks={tracks}
      channel={roomTone} onExportTidal={vi.fn()} {...props} />);
  }

  it("starts a new export when the last one was another playlist's finished show", async () => {
    openFor(earlier);
    const start = vi.spyOn(api, "startRadio").mockResolvedValue(
      { ...completed, id: "new", status: "rendering", url: null, channel_id: "rt", channel_name: "Room Tone" });
    const render_ = await screen.findByRole<HTMLButtonElement>("button", { name: "Render locally" });
    await waitFor(() => expect(render_.disabled).toBe(false));
    expect(screen.getByText("Radio channel · Room Tone")).toBeTruthy();
    expect(screen.getByLabelText<HTMLInputElement>("Show title").value).toBe("Room Tone — 2026-12-15");
    expect(screen.queryByText(/Bummer Camp/)).toBeNull();
    expect(screen.queryByText(/Finalized/)).toBeNull();
    fireEvent.click(render_);
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ radio_channel_id: "rt", track_ids: ["second", "first"] }));
  });

  it("keeps an unfinished earlier show one step away instead of dropping it", async () => {
    openFor({ ...earlier, status: "ready", url: null, archived: false });
    expect(await screen.findByRole("button", { name: "Render locally" })).toBeTruthy();
    expect(screen.getByText(/Bummer Camp — 2026-12-14/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Go to it" }));
    expect(await screen.findByRole("button", { name: "Mark as aired" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Render locally" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "New export" }));
    expect(await screen.findByRole("button", { name: "Render locally" })).toBeTruthy();
    expect(screen.queryByText(/Bummer Camp/)).toBeNull();
  });

  it("still shows a render in progress, whichever playlist it belongs to", async () => {
    openFor({ ...earlier, status: "rendering", url: null, archived: false, has_audio: false, position: 2 });
    expect(await screen.findByText("Rendering track 2 of 3…")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Render locally" })).toBeNull();
  });

  it("returns to this playlist's own show", async () => {
    openFor({ ...earlier, track_ids: ["second", "first"], count: 2 }, { channel: bummerCamp });
    expect(await screen.findByText("Finalized: recorded in this channel’s history.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Render locally" })).toBeNull();
  });
});
